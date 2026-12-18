# 同人誌「君のジャンプは踏切が早すぎる ～NPCのセリフをローカルAIに生成させてプレイ中にお節介アドバイスさせてみた～」サンプルコード

ローカルLLMを使って、Pyxelの横スクロールアクションゲームにリアルタイムなNPCセリフを追加するサンプルコードです。

ゲーム内のジャンプや障害物回避などの状況をLLMに渡し、プレイヤーの腕前に応じた短いアドバイスを生成します。LLMはインターネット接続なしで動作し、GGUF形式のモデルをローカルから読み込みます。

## 特徴

- Pyxelによるシンプルな横スクロールアクションゲーム
- `llama-cpp-python`によるローカルLLM推論
- マルチプロセスで推論中もゲーム画面を更新
- LLMの生成結果をストリーミング表示
- `npc_prompt.toml`でイベントごとのプロンプトと会話例を管理
- 生成AIを利用しないゲームロジックと、LLMによるセリフ生成を分離

## 動作環境

- Python 3.11以上
- [uv](https://docs.astral.sh/uv/)
- Pyxelが動作するデスクトップ環境

`llama-cpp-python`は環境によってビルドに時間がかかる場合があります。CPUのみで利用する場合は、通常のインストール手順で構いません。

## セットアップ

リポジトリを取得し、プロジェクトディレクトリへ移動します。

```bash
git clone <repository-url>
cd <repository-directory>
```

必要なパッケージをインストールします。

```bash
uv init
uv add pyxel llama-cpp-python
uv sync
```

日本語を表示するためのフォントを配置します。

```bash
uv run pyxel copy_examples
mkdir assets
cp pyxel_examples/assets/umplus_j10r.bdf assets/
```

Windowsで`cp`が使えない場合は、`pyxel_examples/assets/umplus_j10r.bdf`を`assets/umplus_j10r.bdf`へコピーしてください。

## LLMモデルの配置

Hugging FaceなどからGGUF形式の日本語対応モデルをダウンロードし、`models`ディレクトリへ配置します。

```text
models/
└── <model-name>.gguf
```

モデルファイル名や配置先は、ソースコード内の`MODEL_PATH`と一致させてください。量子化方式は`Q4_K_M`などを使用すると、メモリ使用量と推論速度のバランスを取りやすいです。

## 実行方法

LLMの文章生成単体を確認する場合は、次を実行します。

```bash
uv run llm_part_test.py
```

ゲームを起動する場合は、次を実行します。

```bash
uv run dino_game.py
```

ゲーム中は、ジャンプや障害物回避の結果に応じてNPCがセリフを生成します。

## ファイル構成

```text
.
├── dino_game.py          # PyxelのアクションゲームとNPC表示
├── llm_part_test.py      # ローカルLLMの推論テスト
├── npc_prompt.toml       # イベント別プロンプトと会話例
├── assets/
│   ├── dino_game.pyxres  # Pyxelのゲームリソース
│   └── umplus_j10r.bdf   # 日本語フォント
└── models/
    └── <model-name>.gguf # ローカルLLMモデル
```

## 注意事項

- モデルやライブラリの仕様は更新されるため、動作しない場合は各パッケージの最新版と互換性を確認してください。
- このサンプルコードは学習・検証用途です。実際のゲームへの組み込みでは、エラー処理、入力検証、推論結果の安全性、パフォーマンスなどを追加してください。
- モデルのライセンスや利用規約は、ダウンロード元の規約を確認してください。

## ライセンス

- **ソースコード**: MIT License（詳細は `LICENSE` を参照してください）
- **画像アセット（`assets/` 内の画像素材）**: All Rights Reserved（著作権は作者に帰属します）。
  サンプルの動作確認・学習目的での閲覧やローカル実行以外の無断転載、再配布、別作品への流用・改変を禁止します。