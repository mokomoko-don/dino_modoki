import json
import multiprocessing
import queue
import time
import tomllib
import random
from pathlib import Path

import pyxel
from llama_cpp import Llama

#MODEL_PATH = "../models/gemma-3n-E2B-it-Q4_K_M.gguf"
#MODEL_PATH = "../models/LFM3-1.7B-Q4_K_M.gguf"

#MODEL_PATH = "../models/gemma-3-1b-it-Q4_K_M.gguf"
#MODEL_PATH = "../models/gemma-3-1b-it_Q4_K_M.gguf"
#MODEL_PATH = "../models/gemma-2-2b-jpn-it-Q4_K_M.gguf"
#MODEL_PATH = "../models/Qwen3-0.6B-Q8_0.gguf"

#MODEL_PATH = "../models/Qwen3.5-0.8B-Q4_K_M.gguf"
#MODEL_PATH = "../models/Phi-4-mini-instruct-Q4_K_M.gguf"
MODEL_PATH = "../models/LFM2.5-1.2B-JP-202606-Q4_K_M.gguf"
#MODEL_PATH = "../models/llama-3.2-1b-instruct-q4_k_m.gguf"
#MODEL_PATH = "../models/Qwen3.5-4B-Q4_K_M.gguf"

FONT_PATH = "./assets/font/umplus_j12r.bdf"
PROMPT_PATH = Path(__file__).with_name("npc_prompt.toml")

def generate_input_sample(kind):

    # kind = ["障害物回避成功(完璧)", "障害物回避成功(改善点あり)", "障害物回避失敗", "連続成功数達成", "危険行動", "ゲームオーバー"]

    if kind == "障害物回避成功(完璧)" or kind == "障害物回避成功(改善点あり)":
        sample = {
            "イベント": kind,
            "障害物": random.choice(["背の高いサボテン", "浮遊種子", "短いサボテン", "トゲトゲ草", "幅広いトゲトゲ草"]),
            "行動": random.choice(["ジャンプ", "しゃがむ"]),
        }
        if kind == "障害物回避成功(改善点あり)":
            reasons = (
                ["早い（下降中）", "遅い（上昇中）", "ジャンプの高さがギリギリ"]
                if sample["行動"] == "ジャンプ"
                else ["しゃがみ開始が遅い", "しゃがみ解除が早い"]
            )
            sample["悪い理由"] = random.choice(reasons)
        return sample
    elif kind == "障害物回避失敗":
        sample = {
            "イベント": kind,
            "障害物": random.choice(["背の高いサボテン", "浮遊種子", "短いサボテン", "トゲトゲ草", "幅広いトゲトゲ草"]),
            "行動": random.choice(["ジャンプ", "しゃがむ"]),
            "評価": "悪い",
        }
        reasons = (
            ["早い（下降中）", "遅い（上昇中）", "ジャンプの高さがギリギリ"]
            if sample["行動"] == "ジャンプ"
            else ["しゃがみ開始が遅い", "しゃがみ解除が早い"]
        )
        sample["悪い理由"] = random.choice(reasons)
        return sample
    elif kind == "連続成功数達成":
        return {
            "イベント": kind,
            "連続成功回数": random.randint(5, 20),
        }
    elif kind == "危険行動":
        return {
            "イベント": kind,
            "危険行動": random.choice(["浮遊種子をジャンプで回避", "浮遊種子の上で立ち上がる","何もないところでたくさんジャンプする"]),
        }
    elif kind == "ゲームオーバー":
        return {
            "イベント": kind,
            "連続成功回数": random.randint(0, 10),
            "スコア": random.randint(0, 1000),
        }
    else:
        raise ValueError(f"不明なイベント種別です: {kind}")

def stream_reply(llm, messages):
    result = llm.create_chat_completion(
        messages=messages,
        max_tokens=32,
        temperature=0.2,
        top_p=0.9,
        repeat_penalty=1.1,
        stream=True,
    )
    for chunk in result:
        text = chunk["choices"][0]["delta"].get("content")
        if text:
            yield text


def describe_error(exc):
    detail = str(exc)
    if isinstance(exc, ValueError) and "exceed context window" in detail:
        return (
            f"入力が長すぎます。\n{detail}\n"
            "対処: プロンプトを短くするか n_ctx を増やしてください。"
        )
    return f"{type(exc).__name__}: {detail}"


def build_messages(prompt_config, input_data):
    event_name = input_data.get("イベント")
    event_prompt = prompt_config["events"].get(event_name)
    if event_prompt is None:
        raise ValueError(f"未定義のイベントです: {event_name}")

    system_prompt = "\n\n".join(
        (
            prompt_config["common_prompt"],
            f"{event_prompt['prompt']}",
        )
    )

    examples = []
    for example in event_prompt["examples"]:
        examples.append({"role": "user", "content": example["input"]})
        examples.append({"role": "assistant", "content": example["response"]})

    return [
        {"role": "system", "content": system_prompt},
        *examples,
        {
            "role": "user",
            "content": json.dumps(input_data, ensure_ascii=False, indent=2),
        },
    ]


# in_q: LLMに指示を送るためのキュー
# out_q: LLMの出力を受け取るためのキュー
def llm_proc(in_q, out_q):
    """LLMのロードと生成を行うサブプロセス"""
    try:
        prompt_config = tomllib.loads(PROMPT_PATH.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        out_q.put(("ERROR", f"プロンプトの読み込みに失敗しました: {exc}"))
        return

    try:
        llm = Llama(MODEL_PATH, n_ctx=1024, n_threads=2, verbose=False)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        out_q.put(("ERROR", f"モデルの読み込みに失敗しました。\n{describe_error(exc)}"))
        return

    out_q.put(("READY", "READY. [SPACE] TO GENERATE"))
    while True:
        request = in_q.get()
        if request == "GEN":
            kind = ["障害物回避成功(完璧)", "障害物回避成功(改善点あり)", "障害物回避失敗", "連続成功数達成", "危険行動", "ゲームオーバー"]
            selected_kind = random.choice(kind)
            input_data = generate_input_sample(selected_kind)

        elif isinstance(request, dict):
            input_data = request
        else:
            out_q.put(("ERROR", f"不明なリクエストです: {request}"))
            continue

        if not isinstance(input_data, dict) or "イベント" not in input_data:
            out_q.put(("ERROR", "入力に「イベント」がありません"))
            continue

        start_time = time.perf_counter()
        try:
            messages = build_messages(prompt_config, input_data)
            print("=== PROMPT ===")
            print(messages[0]["content"])
            print("=== INPUT ===")
            print(messages[1]["content"])
            print("=== OUTPUT ===")
            for chunk in stream_reply(llm, messages):
                out_q.put(("TOKEN", chunk))
            elapsed_sec = time.perf_counter() - start_time
            out_q.put(("DONE", elapsed_sec))
        except (KeyError, RuntimeError, TypeError, ValueError) as exc:
            out_q.put(("ERROR", f"生成に失敗しました。\n{describe_error(exc)}"))

# グローバル状態管理
in_q = multiprocessing.Queue()
out_q = multiprocessing.Queue()
status, text = "LOADING", "LOADING MODEL..."
chunk_count = 0
x, dx = 0, 2
font = None
start_time = 0.0
elapsed_sec = 0.0

def update():
    global x, dx, status, text, chunk_count
    # ボールの往復運動
    x += dx
    if x <= 0 or x >= pyxel.width - 10:
        dx = -dx
    
    # サブプロセスからの通知を受信
    while True:
        try:
            event, payload = out_q.get_nowait()
        except queue.Empty:
            break
        if event == "READY":
            status, text = "READY", payload
        elif event == "TOKEN":
            text += payload
            chunk_count += 1
            print(payload, end="", flush=True)
        elif event == "DONE":
            print(f"\nelapsed_sec: {payload:.2f}秒", flush=True)
            status = "READY"
        elif event == "ERROR":
            status, text = "ERROR", payload
            print(f"\n{payload}", flush=True)
        
    # スペースキーで生成開始
    if pyxel.btnp(pyxel.KEY_SPACE) and status in {"READY", "ERROR"}:
        status, text, chunk_count = "GENERATING", "", 0
        in_q.put("GEN")

def draw():
    pyxel.cls(1)
    pyxel.rect(0, 0, pyxel.width, 30, 0)
    pyxel.text(10, 4, f"Status: {status}", 7)
    pyxel.text(10, 16, f"Chunks: {chunk_count}", 7)
    pyxel.circ(x + 5, 38, 5, 10)

    display_lines = []
    for paragraph in text.splitlines():
        if not paragraph:
            display_lines.append("")
            continue
        display_lines.extend(
            paragraph[i:i + 18] for i in range(0, len(paragraph), 18)
        )
    color = 8 if status == "ERROR" else 7
    for line_number, line in enumerate(display_lines[:12]):
        pyxel.text(10, 50 + line_number * 10, line, color, font)

if __name__ == "__main__":
    multiprocessing.freeze_support() # Windows用の設定
    # バックグラウンドプロセス起動
    multiprocessing.Process(target=llm_proc, args=(in_q, out_q), daemon=True).start()
    
    pyxel.init(240, 180, title="LLM Pyxel Demo")
    font = pyxel.Font(FONT_PATH)
    pyxel.run(update, draw)
