"""
Pyxel Dino Runner
Chrome恐竜ゲーム (chrome://dino/) 風の横スクロールアクション
LLMを活用したNPCセリフ生成機能付き
"""
import json
import multiprocessing
import os
import queue
import random
import time
import tomllib
from pathlib import Path

import pyxel
from llama_cpp import Llama

# 画面・ゲーム定数
SCREEN_W = 256
SCREEN_H = 64 + 16
FLOOR_Y = 52  # 地面の上面Y座標

# スプライト背景の透明色定数
COLKEY_PLAYER = 15
COLKEY_ENEMY = 8

# キャラクタサイズ定数
PLAYER_W = 32
PLAYER_H = 32
ENEMY_W = 32
ENEMY_H = 32
JUMP_CLEARANCE_MIN = 8
JUMP_DIRECTION_THRESHOLD = 1.0
DUCK_MARGIN_FRAMES = 4

NPC_EXPRESSIONS = {
    "通常": (0, 160),
    "悲しい": (48, 160),
    "嬉しい": (96, 160),
    "驚き": (0, 208),
    "呆れ": (48, 208),
    "嘆き": (96, 208),
}

# 状態定数
STATE_START = 0
STATE_PLAY = 1
STATE_GAMEOVER = 2

# 障害物種別
OBS_SHORT_CACTUS = 0  # 短いサボテン
OBS_TALL_CACTUS = 1   # 長いサボテン
OBS_NARROW_THORN = 2   # トゲトゲ草
OBS_WIDE_THORN = 3  # 幅広いトゲトゲ草
OBS_FLOAT_SEED = 4    # 浮遊種子

# 障害物スプライト・配置定義 (u, v, w, h, y, box: 当たり判定オフセット)
OBSTACLE_INFO = {
    OBS_SHORT_CACTUS: {"name": "短いサボテン", "u": 0, "v": 80, "w": 8, "h": 16, "y": FLOOR_Y - 16, "box": (1, 1, 6, 15)},
    OBS_TALL_CACTUS:  {"name": "長いサボテン", "u": 8, "v": 64, "w": 8, "h": 32, "y": FLOOR_Y - 32, "box": (1, 2, 6, 30)},
    OBS_NARROW_THORN:  {"name": "トゲトゲ草", "u": 16, "v": 80, "w": 24, "h": 8,  "y": FLOOR_Y - 8,  "box": (1, 1, 22, 7)},
    OBS_WIDE_THORN: {"name": "幅広いトゲトゲ草", "u": 16, "v": 88, "w": 48, "h": 8,  "y": FLOOR_Y - 8,  "box": (1, 1, 46, 7)},
    OBS_FLOAT_SEED:   {"name": "浮遊種子",     "u": 16, "v": 64, "w": 16, "h": 16, "y": FLOOR_Y - 34, "box": (2, 2, 12, 12)},
}

# イベント定数 (戻り値でイベントを伝播)
RET_NONE = 0
RET_HIT = 1
RET_OUT = 2

# パス解決設定
BASE_DIR = Path(__file__).resolve().parent
FONT_PATH = str(BASE_DIR / "assets" / "font" / "umplus_j10r.bdf")
RESOURCE_PATH = str(BASE_DIR / "assets" / "osekkai2.pyxres")
PROMPT_PATH = BASE_DIR / "npc_prompt.toml"

# LLMモデルパス
MODEL_PATH = Path("../models/LFM2.5-1.2B-JP-202606-Q4_K_M.gguf")
# MODEL_PATH = Path("../models/Qwen3.5-0.8B-Q4_K_M.gguf")
# MODEL_PATH = Path("../models/Phi-4-mini-instruct-Q4_K_M.gguf")

def btn_jump():
    return (
        pyxel.btn(pyxel.KEY_SPACE)
        or pyxel.btn(pyxel.KEY_UP)
        or pyxel.btn(pyxel.KEY_Z)
        or pyxel.btn(pyxel.GAMEPAD1_BUTTON_A)
    )


def btn_jump_pressed():
    return (
        pyxel.btnp(pyxel.KEY_SPACE)
        or pyxel.btnp(pyxel.KEY_UP)
        or pyxel.btnp(pyxel.KEY_Z)
        or pyxel.btnp(pyxel.GAMEPAD1_BUTTON_A)
    )


def btn_duck():
    return (
        pyxel.btn(pyxel.KEY_DOWN)
        or pyxel.btn(pyxel.KEY_S)
        or pyxel.btn(pyxel.GAMEPAD1_BUTTON_DPAD_DOWN)
    )


# ----------------------------------------------------------------------
# LLM推論サブプロセス関連関数
# ----------------------------------------------------------------------
def stream_reply(llm, messages):
    """LLMからトークンをストリーミング生成して逐次返す"""
    result = llm.create_chat_completion(
        messages=messages,
        max_tokens=32,
        temperature=0.2,
        top_p=0.9,
        repeat_penalty=1.2,
        stream=True,
    )
    for chunk in result:
        text = chunk["choices"][0]["delta"].get("content")
        if text:
            yield text


def describe_error(exc):
    """エラー内容の説明文を生成"""
    detail = str(exc)
    if isinstance(exc, ValueError) and "exceed context window" in detail:
        return (
            f"入力が長すぎます。\n{detail}\n"
            "対処: プロンプトを短くするか n_ctx を増やしてください。"
        )
    return f"{type(exc).__name__}: {detail}"


def build_messages(prompt_config, input_data):
    """イベント情報からシステムプロンプトとユーザーメッセージを構築"""
    event_name = input_data.get("イベント")
    event_prompt = prompt_config["events"].get(event_name)
    if event_prompt is None:
        raise ValueError(f"未定義のイベントです: {event_name}")

    system_prompt = "\n\n".join(
        (
            prompt_config["common_prompt"],
            f"{event_prompt['prompt']}"
        )
    )

    # 入力＆返答例をuserとassistantのメッセージに分けて追加する
    examples = []
    for example in event_prompt["examples"]:
        examples.append({"role": "user", "content": f"{example['input']}"})
        examples.append({"role": "assistant", "content": f"{example['response']}"})

    # 最後にユーザーメッセージとして実際の入力データを追加
    return [
        {"role": "system", "content": system_prompt},
        *examples,
        {
            "role": "user",
            "content": json.dumps(input_data, ensure_ascii=False, indent=2),
        },
    ]

def llm_proc(in_q, out_q, model_path_str, prompt_path_str):
    """LLMのロードと推論を別プロセスで実行するワーカー"""
    prompt_file = Path(prompt_path_str)
    try:
        prompt_config = tomllib.loads(prompt_file.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        out_q.put(("ERROR", None, f"プロンプト読込失敗: {exc}"))
        return

    try:
        llm = Llama(model_path_str, n_ctx=1024, n_threads=2, verbose=False)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        out_q.put(("ERROR", None, f"モデル読込失敗: {describe_error(exc)}"))
        return

    out_q.put(("READY", None, "準備完了モフ！ジャンプしてみてモフ！"))

    request = in_q.get()
    while request is not None:
        if not isinstance(request, tuple) or len(request) != 3:
            out_q.put(("ERROR", None, f"不正なリクエスト: {request}"))
            request = in_q.get()
            continue

        request_id, priority, input_data = request
        if not isinstance(input_data, dict) or "イベント" not in input_data:
            out_q.put(("ERROR", request_id, "リクエストに「イベント」がありません"))
            request = in_q.get()
            continue

        deferred_request = None
        priority_request = None
        start_time = time.perf_counter()
        try:
            messages = build_messages(prompt_config, input_data)
            print("\n=== [LLM Request] ===")
            print(json.dumps(messages, ensure_ascii=False))
            print("=== [NPC Output] ===")
            for chunk in stream_reply(llm, messages):
                try:
                    queued_request = in_q.get_nowait()
                except queue.Empty:
                    queued_request = False

                if queued_request is None:
                    return
                if queued_request:
                    if queued_request[1]:
                        priority_request = queued_request
                        break
                    deferred_request = queued_request

                out_q.put(("TOKEN", request_id, chunk))

            elapsed_sec = time.perf_counter() - start_time
            if priority_request is None:
                out_q.put(("DONE", request_id, elapsed_sec))
                print(f"\n[生成完了: {elapsed_sec:.2f}秒]")
        except (KeyError, RuntimeError, TypeError, ValueError) as exc:
            out_q.put(("ERROR", request_id, f"生成失敗: {describe_error(exc)}"))

        if priority_request is not None:
            request = priority_request
        elif deferred_request is not None:
            request = deferred_request
        else:
            request = in_q.get()


# ----------------------------------------------------------------------
# 障害物クラス
# ----------------------------------------------------------------------
class Obstacle:
    def __init__(self, x, kind):
        self.x = x
        self.kind = kind
        info = OBSTACLE_INFO[kind]
        self.w = info["w"]
        self.h = info["h"]
        self.y = info["y"]
        self.box = info["box"]
        # 通過判定・行動追跡用フラグ
        self.passed = False
        self.dodged_by_jump = False
        self.dodged_by_duck = False
        self.jump_checked = False
        self.jump_clearance = None
        self.jump_dy = 0.0
        self.duck_start_margin = None
        self.duck_end_margin = None
        self.pending_dialogue = False
        self.duck_after_pass_frames = 0

    @staticmethod
    def random_kind(score):
        # 最初から登場する障害物
        OBS_LIST = [OBS_SHORT_CACTUS, OBS_NARROW_THORN]

        # スコアが500を超えると浮遊種子が登場
        if score > 500:
            OBS_LIST = OBS_LIST + [OBS_FLOAT_SEED]

        # スコアが1000を超えると背の高いサボテンが登場
        if score > 1000:
            OBS_LIST = OBS_LIST + [OBS_TALL_CACTUS]

        # スコアが1500を超えると幅広いトゲトゲ草が登場
        if score > 1500:
            OBS_LIST = OBS_LIST + [OBS_WIDE_THORN]

        return random.choice(OBS_LIST)

    @classmethod
    def spawn(cls, x, score):
        return cls(x, cls.random_kind(score))

    def update(self, speed, player_box):
        """移動と当たり判定の更新 (イベント定数を返す)"""
        self.x -= speed

        # 画面外判定
        if self.x < -self.w:
            return RET_OUT

        # 矩形当たり判定 (少しだけ甘めに判定して理不尽感を防ぐ)
        px, py, pw, ph = player_box
        bx, by, bw, bh = self.box
        ex = self.x + bx
        ey = self.y + by
        ew = bw
        eh = bh

        if (
            ex < px + pw
            and ex + ew > px
            and ey < py + ph
            and ey + eh > py
        ):
            return RET_HIT

        return RET_NONE

    def draw(self):
        """障害物の描画 (アニメーションなし固定スプライト)"""
        info = OBSTACLE_INFO[self.kind]
        pyxel.blt(self.x, self.y, 0, info["u"], info["v"], info["w"], info["h"], COLKEY_ENEMY)


# ----------------------------------------------------------------------
# プレイヤークラス
# ----------------------------------------------------------------------
class Player:
    def __init__(self):
        self.reset()

    def reset(self):
        self.x = 24
        self.y = FLOOR_Y - PLAYER_H
        self.dy = 0.0
        self.landing = True
        self.is_ducking = False
        self.duck_frames = 0

    def get_hitbox(self):
        """当たり判定用矩形 (x, y, w, h) - 32x32キャラクタに合わせて調整"""
        if self.is_ducking and self.landing:
            return self.x + 8, self.y + 16, 14, 14
        return self.x + 8, self.y + 4, 12, 26

    def update(self):
        """プレイヤーの状態更新。ジャンプから着地した瞬間に True を返す"""
        self.is_ducking = btn_duck()
        self.duck_frames = self.duck_frames + 1 if self.is_ducking else 0
        was_landing = self.landing

        if self.landing and btn_jump():
            self.dy = -5.0
            self.landing = False
            pyxel.play(0, 0)

        if not self.landing and not btn_jump() and self.dy < -2.0:
            self.dy = -2.0

        if not self.landing and self.is_ducking:
            self.dy = max(self.dy, 4.0)

        self.y += self.dy
        self.dy = min(self.dy + 0.35, 6.0)

        ground_y = FLOOR_Y - PLAYER_H
        just_landed = False
        if self.y >= ground_y:
            self.y = ground_y
            self.dy = 0.0
            self.landing = True
            if not was_landing:
                just_landed = True

        return just_landed

    def draw(self, anim_frame, state):
        py = self.y
        if state == STATE_GAMEOVER:
            u, v = 64, 0
        elif state == STATE_START:
            u, v = 0, 0
        elif not self.landing:
            u, v = 32, 0
        else:
            u, v = anim_frame * PLAYER_W, 32

        if state == STATE_PLAY and self.is_ducking and self.landing:
            pyxel.blt(self.x, py + 16, 0, u, v + 16, PLAYER_W, PLAYER_H / 2, COLKEY_PLAYER)
            pyxel.blt(self.x + 4, py + 8, 0, u, v, PLAYER_W, PLAYER_H / 2, COLKEY_PLAYER)
        else:
            pyxel.blt(self.x, py, 0, u, v, PLAYER_W, PLAYER_H, COLKEY_PLAYER)


# ----------------------------------------------------------------------
# NPCクラス (LLMによるリアルタイムセリフ生成・ストリーミング描画対応)
# ----------------------------------------------------------------------
class NPC:
    def __init__(self, in_q, out_q):
        self.in_q = in_q
        self.out_q = out_q
        self.face_u = 0
        self.face_v = 160
        self.dialogue = "モデル読み込み中モフ..."
        self.status = "LOADING"  # LOADING, READY, GENERATING, ERROR
        self.chunk_count = 0
        self.utterance_started = False
        self.discard_response = False
        self.next_request_id = 0
        self.current_request_id = None

    def _append_dialogue(self, text):
        text = text.replace("\r", "").replace("\n", "")
        if not self.utterance_started:
            self.dialogue += "#"
            self.utterance_started = True
        self.dialogue += text
        while len(self.dialogue) > 60:
            self.dialogue = self.dialogue[20:]

    def clear_dialogue(self):
        self.dialogue = ""
        self.utterance_started = False
        self.discard_response = self.status == "GENERATING"
        self.face_u, self.face_v = NPC_EXPRESSIONS["通常"]

    def update(self):
        """サブプロセスからの通知を受信し、セリフをストリーミング更新"""
        while True:
            try:
                event, request_id, payload = self.out_q.get_nowait()
            except queue.Empty:
                break

            if request_id is not None and request_id != self.current_request_id:
                continue

            if event == "READY":
                if self.current_request_id is not None:
                    continue
                self.status = "READY"
                self.dialogue = ""
                self.face_u, self.face_v = NPC_EXPRESSIONS["通常"]
            elif event == "TOKEN":
                if not self.discard_response:
                    self._append_dialogue(payload)
                self.chunk_count += 1
                pyxel.play(1, 1)
                print(payload, end="", flush=True)
            elif event == "DONE":
                self.status = "READY"
                self.discard_response = False
            elif event == "ERROR":
                self.status = "ERROR"
                if not self.discard_response:
                    self.face_u, self.face_v = NPC_EXPRESSIONS["嘆き"]
                    self._append_dialogue(payload)
                self.discard_response = False
                print(f"\n[NPCエラー] {payload}", flush=True)

    def request_dialogue(self, input_data=None, priority=False):
        """
        NPCの会話生成をLLMにリクエストする。
        生成中は通常リクエストを防ぎ、優先リクエストなら現在の生成を中断する。
        """
        if self.status == "GENERATING" and not priority:
            return False

        if input_data is None:
            input_data = {
                "イベント": "障害物回避成功",
                "障害物": "短いサボテン",
                "行動": "ジャンプ",
                "評価": "完璧",
                "表情": "嬉しい",
            }

        expression = input_data.get("表情", "通常")
        if expression not in NPC_EXPRESSIONS:
            raise ValueError(f"未定義のNPC表情です: {expression}")
        self.next_request_id += 1
        request_id = self.next_request_id
        self.current_request_id = request_id
        self.face_u, self.face_v = NPC_EXPRESSIONS[expression]
        self.status = "GENERATING"
        if priority:
            self.dialogue = f"{self.dialogue}#…おっと、" if self.dialogue else "…おっと、"
            self.utterance_started = True
            self.discard_response = False
        else:
            self.utterance_started = False
        self.chunk_count = 0
        self.in_q.put((
            request_id,
            priority,
            {key: value for key, value in input_data.items() if key != "表情"},
        ))
        return True

    def draw(self, font):
        """顔アイコンと画面最下段のセリフ（ストリーミング表示対応）を描画"""
        # 1. 右下にNPCの顔グラフィックを描画
        face_x = SCREEN_W - 48
        face_y = SCREEN_H - 48
        pyxel.blt(face_x, face_y, 0, self.face_u, self.face_v, 48, 48, 11)

        # 2. 地面下（最下段）のテキスト領域背景をクリア（文字をくっきり見せる）
        text_area_w = SCREEN_W - 48
        #pyxel.rect(0, FLOOR_Y + 1, text_area_w, SCREEN_H - FLOOR_Y - 1, 7)

        # 3. 発話履歴を改行なしで折り返し、最新の3行を表示
        display_lines = [
            self.dialogue[i:i + 20] for i in range(0, len(self.dialogue), 20)
        ]

        # 生成中の場合は末尾に点滅カーソルを表示
        if self.status == "GENERATING" and (pyxel.frame_count // 6) % 2 == 0:
            if not self.discard_response:
                if display_lines:
                    display_lines[-1] += "_"
                else:
                    display_lines.append("_")

        # 最下段に最新の3行を表示 (y=53, 62, 71 の9pxピッチで地面下28px内に綺麗に配置)
        lines_to_draw = display_lines[-3:] if len(display_lines) > 3 else display_lines
        color = 8 if self.status == "ERROR" else 0
        for i, line in enumerate(lines_to_draw):
            pyxel.text(4, 53 + i * 9, line, color, font)


# ----------------------------------------------------------------------
# メインアプリケーション
# ----------------------------------------------------------------------
class App:
    def __init__(self, in_q, out_q):
        pyxel.init(SCREEN_W, SCREEN_H, title="Pyxel Dino Runner - LLM NPC")

        # リソースファイルの読み込み
        if os.path.exists(RESOURCE_PATH):
            pyxel.load(RESOURCE_PATH)
        else:
            pyxel.load("assets/dino_game.pyxres")

        self.in_q = in_q
        self.out_q = out_q
        self.npc = NPC(self.in_q, self.out_q)

        self.high_score = 0
        self.state = STATE_START
        self.reset()
        pyxel.run(self.update, self.draw)

    def reset(self):
        self.score = 0
        self.speed = 2.5
        self.scroll_x = 0
        self.player = Player()

        # 障害物リストと生成タイマー (技法: リストによる配列管理)
        self.obstacles = []
        self.spawn_timer = 50

        # 回避成功カウント
        self.dodge_count = 0

        # 背景の雲
        self.clouds = [(40, 10), (120, 14), (200, 8)]

    def update(self):
        if pyxel.btnp(pyxel.KEY_Q):
            pyxel.quit()

        # NPCの状態更新（LLMサブプロセスのトークン受信・ストリーミング反映）
        self.npc.update()

        # 1. スタート待ち画面
        if self.state == STATE_START:
            if btn_jump_pressed():
                self.state = STATE_PLAY
                pyxel.play(2, 2)
            return

        # 2. ゲームオーバー画面
        if self.state == STATE_GAMEOVER:
            if pyxel.btnp(pyxel.KEY_SPACE):
                self.reset()
                self.npc.clear_dialogue()
                self.state = STATE_START
            return

        # 3. プレイ中更新
        self.score += 1
        if self.score > self.high_score:
            self.high_score = self.score

        # 速度の微増 (難易度上昇)
        self.speed = min(2.5 + self.score * 0.001, 5.0)
        self.scroll_x += self.speed

        # プレイヤーの更新
        was_ducking = self.player.is_ducking
        self.player.update()

        # 障害物の通過・アクション追跡
        player_left = self.player.x
        player_right = self.player.x + PLAYER_W

        for obs in self.obstacles:
            obs_left = obs.x
            obs_right = obs.x + obs.w

            # 障害物とプレイヤーの中心が重なるフレームのジャンプ状態を記録
            player_center = self.player.x + PLAYER_W / 2
            obs_center = obs.x + obs.w / 2
            if (
                not obs.jump_checked
                and obs_center >= player_center
                and obs_center - self.speed <= player_center
            ):
                obs.jump_checked = True
                obs.jump_clearance = obs.y - (self.player.y + PLAYER_H)
                obs.jump_dy = self.player.dy

            # 接近〜交差中の行動と、しゃがみ開始・解除時の余裕を記録
            if obs_left <= player_right + self.speed * DUCK_MARGIN_FRAMES and obs_right > player_left:
                if not self.player.landing:
                    obs.dodged_by_jump = True
                if self.player.is_ducking:
                    obs.dodged_by_duck = True
                    if obs.duck_start_margin is None:
                        obs.duck_start_margin = (
                            (obs_left - player_right) / self.speed
                            + self.player.duck_frames - 1
                        )

            if (
                was_ducking
                and not self.player.is_ducking
                and obs.dodged_by_duck
                and obs.duck_end_margin is None
            ):
                obs.duck_end_margin = (player_left - obs_right) / self.speed

            if obs.pending_dialogue:
                if self.player.is_ducking:
                    obs.duck_after_pass_frames += 1
                    if obs.duck_after_pass_frames >= DUCK_MARGIN_FRAMES:
                        obs.duck_end_margin = DUCK_MARGIN_FRAMES
                        obs.pending_dialogue = False
                        self._handle_obstacle_passed(obs)
                else:
                    obs.pending_dialogue = False
                    self._handle_obstacle_passed(obs)

            # 【障害物の終端がプレイヤーを通り過ぎた瞬間を発話トリガーとする】
            if not obs.passed and obs_right <= player_left:
                obs.passed = True
                self.dodge_count += 1
                if (
                    obs.kind == OBS_FLOAT_SEED
                    and obs.dodged_by_duck
                    and self.player.is_ducking
                ):
                    obs.pending_dialogue = True
                else:
                    self._handle_obstacle_passed(obs)

        # 障害物の定期生成
        self.spawn_timer -= 1
        if self.spawn_timer <= 0:
            self.obstacles.append(Obstacle.spawn(SCREEN_W, self.score))
            self.spawn_timer = random.randint(45, 80)

        # 障害物リストの更新
        hitbox = self.player.get_hitbox()
        for i in reversed(range(len(self.obstacles))):
            ret = self.obstacles[i].update(self.speed, hitbox)
            if ret == RET_HIT:
                self.state = STATE_GAMEOVER
                pyxel.play(3, 3)
                # ゲームオーバー時のNPCセリフ生成
                self.npc.request_dialogue({
                    "イベント": "ゲームオーバー",
                    "連続成功回数": self.dodge_count,
                    "スコア": self.score,
                    "表情": "嘆き",
                }, priority=True)
                break
            elif ret == RET_OUT:
                del self.obstacles[i]

    def _handle_obstacle_passed(self, obs):
        """障害物の終端がプレイヤーを通り過ぎた時にNPCの会話生成メソッドを呼び出す"""
        # 節目の連続成功回数（5, 10, 15, 20...）なら連続成功数達成イベントを優先
        if self.dodge_count in (5, 10, 15, 20):
            self.npc.request_dialogue({
                "イベント": "連続成功数達成",
                "連続成功回数": self.dodge_count,
                "表情": "嬉しい",
            })
            return

        obs_name = OBSTACLE_INFO[obs.kind]["name"]

        # 1. 浮遊種子の場合 (潜り抜けたか、ジャンプで避けたか)
        if obs.kind == OBS_FLOAT_SEED:
            if obs.dodged_by_jump and not obs.dodged_by_duck:
                # 浮遊種子をジャンプで飛び越えた（危険行動）
                event_data = {
                    "イベント": "危険行動",
                    "危険行動": "浮遊種子をジャンプで回避",
                }
                event_data.update(self._jump_assessment(obs))
            else:
                # しゃがんで潜り抜けた
                event_data = {
                    "イベント": "障害物回避成功",
                    "障害物": obs_name,
                    "行動": "しゃがむ",
                }
                event_data.update(self._duck_assessment(obs))

        # 2. サボテン系の場合 (ジャンプで飛び越えた)
        else:
            event_data = {
                "イベント": "障害物回避成功",
                "障害物": obs_name,
                "行動": "ジャンプ",
            }
            event_data.update(self._jump_assessment(obs))

        # 評価の良い悪いで”イベント"の中身"障害物回避成功"を書き換える
        if event_data["イベント"] == "障害物回避成功" and "評価" in event_data:
            if event_data["評価"] == "完璧":
                event_data["イベント"] = "障害物回避成功(完璧)"
            else:
                event_data["イベント"] = "障害物回避成功(改善点あり)"

        if event_data["イベント"] == "危険行動":
            event_data["表情"] = "驚き"
        else:
            event_data["表情"] = (
                "嬉しい" if event_data["評価"] == "完璧" else "悲しい"
            )

        # NPCの会話生成メソッドを呼び出す
        self.npc.request_dialogue(event_data)

    @staticmethod
    def _jump_assessment(obs):
        if not obs.jump_checked:
            reason = "中心判定時にジャンプしていない"
        elif obs.jump_dy >= JUMP_DIRECTION_THRESHOLD:
            reason = "ジャンプのタイミングが早い"
        elif obs.jump_dy <= -JUMP_DIRECTION_THRESHOLD:
            reason = "ジャンプのタイミングが遅い"
        else:
            if obs.jump_clearance is not None and obs.jump_clearance >= JUMP_CLEARANCE_MIN:
                return {"評価": "完璧"}
            else:
                reason = "ジャンプの高さがギリギリ"
        return {"評価": "改善点あり", "改善点": reason}

    @staticmethod
    def _duck_assessment(obs):
        reasons = []
        if obs.duck_start_margin is None or obs.duck_start_margin < DUCK_MARGIN_FRAMES:
            reasons.append("しゃがみ開始が遅い")
        if obs.duck_end_margin is None or obs.duck_end_margin < DUCK_MARGIN_FRAMES:
            reasons.append("しゃがみ解除が早い")

        if reasons:
            return {"評価": "改善点あり", "改善点": "・".join(reasons)}
        return {"評価": "完璧"}

    def draw(self):
        # 技法: 描画順の制御 (背景 -> 地面 -> 障害物 -> プレイヤー -> UI -> NPC)
        pyxel.cls(7)  # 白背景 (Chrome恐竜風)

        # 1. 雲 (ゆっくりスクロール)
        for cx, cy in self.clouds:
            x = (cx - self.scroll_x * 0.2) % (SCREEN_W + 32) - 16
            pyxel.rect(x, cy + 2, 14, 4, 13)
            pyxel.rect(x + 3, cy, 8, 3, 13)

        # 2. 地面ライン & スクロールする小石
        pyxel.line(0, FLOOR_Y, SCREEN_W, FLOOR_Y, 9)
        for i in range(16):
            gx = (i * 20 - int(self.scroll_x)) % SCREEN_W
            pyxel.pset(gx, FLOOR_Y + 3 + (i % 3) * 2, 9)
            if i % 2 == 0:
                pyxel.line(gx, FLOOR_Y + 2, gx + 2, FLOOR_Y + 2, 9)

        # 3. 障害物
        for obs in self.obstacles:
            obs.draw()

        # 4. プレイヤー (32x32ドット)
        if self.state == STATE_PLAY:
            anim_frame = (pyxel.frame_count // 5) % 4
        else:
            anim_frame = 0
        self.player.draw(anim_frame, self.state)

        # 5. UI (スコア表示)
        score_str = f"HI {self.high_score:05d}  {self.score:05d}"
        pyxel.text(SCREEN_W - 74, 4, score_str, 0)

        # 状態メッセージ
        if self.state == STATE_START:
            pyxel.text(80, 24, "PRESS SPACE TO START", 0)
            pyxel.text(76, 34, "UP/SPACE:JUMP  DOWN:DUCK", 5)
        elif self.state == STATE_GAMEOVER:
            pyxel.text(96, 20, "G A M E   O V E R", 0)
            pyxel.text(80, 32, "PRESS SPACE TO RESTART", 5)

        # 6. NPC描画 (最下段のストリーミングセリフ＆顔グラフィック)
        self.npc.draw(font)


# ----------------------------------------------------------------------
# エントリーポイント
# ----------------------------------------------------------------------
if __name__ == "__main__":
    multiprocessing.freeze_support()  # Windows対応

    # LLMプロセス間通信用キュー
    in_q = multiprocessing.Queue()
    out_q = multiprocessing.Queue()

    # LLMバックグラウンドプロセスの開始
    worker_proc = multiprocessing.Process(
        target=llm_proc,
        args=(in_q, out_q, str(MODEL_PATH), str(PROMPT_PATH)),
        daemon=True,
    )
    worker_proc.start()

    # フォントとPyxelアプリケーションの開始
    font = pyxel.Font(FONT_PATH)
    try:
        App(in_q, out_q)
    finally:
        # 終了時にプロセスを安全に停止
        in_q.put(None)
