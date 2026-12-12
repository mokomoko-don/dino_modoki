"""
このプログラムは、LLaMAモデルを使用して、与えられたゲームの状況に基づいてアドバイザの感情を評価するものです。具体的には、ユーザーがゲーム内でどのような行動を取ったかに応じて、アドバイザがどの感情（喜び、怒り、哀しみ、呆れ、驚き）を示すかを確率分布として出力します。
"""

import math
import time
from llama_cpp import Llama

# 1. 確実にロードできる軽量モデルを読み込む (logits_all=Trueが肝です)
llm = Llama(
    # model_path="../models/llama-3.2-1b-instruct-q4_k_m.gguf", 
    model_path = "../models/LFM2.5-1.2B-JP-202606-Q4_K_M.gguf",
    n_ctx=1024,
    n_threads=4,
    logits_all=True, # 全トークンの確率（スコア）を保持する
    verbose=False
)

# 2. ファンタジーアクションゲームの戦況（State）
#state_text = (
#    "【戦況】プレイヤーの残りHPは20%で瀕死。盾を構えてジャストガードを狙っている。\n"
#    "ボス（敵）の残りHPは80%で余裕がある。距離は中距離。現在、周囲に濃霧が発生中。\n"
#)

#state_text = (
#    "【状況】ひたすら右に走りながら障害物を避けている。いま、userが背の低いサボテンを飛び越えるためにジャンプしたら、飛び越えられたものの、ジャンプのタイミングがちょっと遅かったので、ぶつかりそうになってしまった。\n"
#    "【アドバイス】うわー！ちょっと遅いかも！？タイミング早く！モフ！\n"
#)

state_text = (
    "【状況】ひたすら右に走りながら障害物を避けている。いま、userが背の高いサボテンを飛び越えるためにジャンプした。丁度良いタイミングで飛び越えられた。\n"
    "【アドバイス】完璧に飛び越えたモフ！素晴らしいモフ！\n"
)

# モデルが「A」「B」「C」のいずれかを直後に出力しやすいようにプロンプトを整形
prompt = (
    f"{state_text}\n"
    "【指示】上記の状況で、アドバイスする際にふさわしい表情をA〜Eから1つだけ選び、その記号を答えなさい。\n"
    "A: 喜しい\n"
    "B: 怒り\n"
    "C: 哀しみ\n"
    "D: 呆れ\n"
    "E: 驚き\n\n"
    "選択:" # この直後に「A」「B」「C」のどれが来るかの確率を調べる
)

# 3. 評価したい選択肢トークン
target_choices = ["A", "B", "C", "D", "E"]

# 4. プロンプトを評価し、次トークン候補のスコアを取得
t_s = time.perf_counter()
tokens = llm.tokenize(prompt.encode('utf-8'))
t_e1 = time.perf_counter() - t_s
t_s = time.perf_counter()
llm.eval(tokens)
t_e2 = time.perf_counter() - t_s

# 最終トークン位置（「選択:」の直後）の生のスコア（Logits）を取得
logits = llm._scores[-1]

# 5. 各選択肢の確率（Softmax）を計算
raw_scores = []
for choice in target_choices:
    # 記号トークン（"A"など）のIDを取得
    choice_token_id = llm.tokenize(choice.encode('utf-8'), add_bos=False)[0]
    raw_scores.append(logits[choice_token_id])

# 指数関数で確率分布に正規化（Softmax処理）
exp_scores = [math.exp(s) for s in raw_scores]
sum_exp = sum(exp_scores)
probabilities = [e / sum_exp for e in exp_scores]

# 6. 結果の出力
print("--- アドバイザの感情（確率分布） ---")
actions = [
    "A: 喜しい",
    "B: 怒り",
    "C: 哀しみ",
    "D: 呆れ",
    "E: 驚き"
]
for choice, action, prob in zip(target_choices, actions, probabilities):
    print(f"[{choice}] {action}: {prob * 100:.2f}%")

print(f"次トークン評価: {t_e2:.4f}秒 (プロンプトのトークナイズ: {t_e1:.4f}秒)")

# 7. 同じ状況から短い文章を生成し、全体の時間を計測
generation_prompt = (
    f"{state_text}\n"
    "【指示】上記の状況にふさわしいアドバイスを、短い一文だけで答えてください。\n"
    "【アドバイス】"
)
llm.reset()
t_s = time.perf_counter()
result = llm.create_completion(
    prompt,
    max_tokens=64,
    temperature=0.2,
    stop=["。"],
)
generation_time = time.perf_counter() - t_s
generated_text = result["choices"][0]["text"].strip()
generation_tokens = result["usage"]["completion_tokens"]
if result["choices"][0]["finish_reason"] == "stop" and generated_text:
    generated_text += "。"
print(f"\n--- 文章生成 ---\n{generated_text}")
print(f"文章全体の生成: {generation_time:.4f}秒 ({generation_tokens}トークン)")
