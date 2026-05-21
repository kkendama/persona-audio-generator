# persona-audio-generator

ASRモデル学習用に、**一貫した声色で長文を読む**合成音声データを作るパイプライン。
既存ASRデータが約10秒中心で長めの発話が不足しているため、Qwen3-TTSで青空文庫
のような長文を読ませ、文/段落チャンク単位のセグメントと連結長尾音声を生成する。

## 仕組み

1. `chunking` が長文を文/段落で分割。話速ドリフト（[Qwen3-TTS #239](https://github.com/QwenLM/Qwen3-TTS/issues/239)）
   を避けるため、各チャンクを `target_chars`〜`max_chars`（既定80〜100字）に収める。
2. `tts` が短い参照クリップを1本だけ生成して**凍結**し、全チャンクをその参照で
   voice clone（Base）する。参照wavはディスクに永続化され、再生成でも音色が一致。
   参照生成はペルソナの声の説明文から声を設計する**VoiceDesign**を既定とし、
   固定話者を使う**CustomVoice**は `reference_engine` で選べる。
3. `pipeline` が各セグメントをWhisperで文字起こしし、**漢字一致率**（元の漢字と転写の一致、
   `kanji_error_rate`）が閾値を超えたチャンクだけ、ASR差分の**誤読漢字をMeCab読み（ひらがな）に
   置換**して、そのチャンクのみ再生成する。判定にCERを使わないのは、かな置換後は
   かな(合成文) vs 漢字(ASR) でCERが過大になるため（CERは情報用に併記）。
4. 各チャンクをセグメント（audio+transcript）として保存し、連結wavと区間タイムスタンプ
   manifestを出力する。

`text`（漢字を保持した正解ラベル）と `synthesis_text`（TTSに渡す読み修正済みテキスト）を
分けて持つので、漢字をひらがなに置換して読ませても正解ラベルは漢字のまま保てる。

## セットアップ

```bash
uv sync                 # dry-runとテスト（CPU。fugashiで読み修正もテスト可能）
uv sync --extra gpu     # 実音声生成（CUDA環境: qwen-tts / torch / whisper / fugashi）
uv sync --extra data    # batch用にHF datasets（Nemotron / aozorabunko-clean）
uv sync --extra hub     # HF Hubへのcheckpoint upload/download
```

## read: 単一テキストを読む（dry-runはGPU不要）

```bash
uv run persona-audio-generator read \
  --text "吾輩は猫である。名前はまだ無い。どこで生れたかとんと見当がつかぬ。" \
  --doc-id wagahai --output data/runs/dry_run
```

実音声生成は CUDA環境で `--speech-engine qwen --asr-engine whisper` を付ける:

```bash
uv run persona-audio-generator read \
  --text-file path/to/aozora.txt --doc-id aozora_0001 \
  --speech-engine qwen --asr-engine whisper \
  --output data/runs/aozora_0001
```

出力: `chunks.json` / `segments/*.{txt,wav}` / `segments.jsonl` / `transcriptions.json` /
`quality_report.json` / `manifest.json`（実音声時は `concat.wav` / `concat.jsonl` も）。

## batch: ペルソナ×青空文庫でデータセット生成

テキスト（`--text-source wiki`=現代Wikipedia / `aozora`=青空文庫）に Nemotron ペルソナを
割り当てて一括生成する。**文語の青空文庫は難読・誤読が多いため、現代文の `wiki` を推奨**:

```bash
uv run persona-audio-generator batch \
  --text-source wiki \
  --num-docs 50 --doc-max-chars 2000 \
  --speech-engine qwen --asr-engine whisper \
  --output data/runs/dataset
```

出力に `dataset_manifest.json`（run一覧）と `dataset_segments.jsonl`
（全セグメントを束ねたASR学習用manifest: audio / text / duration / doc_id / voice_id）が加わる。
各ペルソナの `persona` 要約文をそのままVoiceDesignのinstruct（声の説明）として渡し、
その記述から声を設計する（`persona_voice.py`）。音色などを造語で足すことはせず、
ペルソナデータをそのまま使う（要約文が空のときだけ性別・年代・職業の事実文に退避）。

## Colab L4 Notebook

`notebooks/colab_l4_qwen3_tts_batch.ipynb` は、Colab L4で `wiki` × Nemotron persona
をQwen3-TTS実音声で生成するためのNotebook。主なセル内設定:

- `REPO_URL`: GitHubにpushしたこのリポジトリのURL
- `HF_REPO_ID`: checkpointを置くHugging Face dataset repo
- `BATCH_SIZE`: Qwen3-TTS `generate_voice_clone(text=[...])` に渡すチャンク数（`0` は1記事の全チャンクを1回で渡す。OOM時は8/4/2へ下げる）
- `CHECKPOINT_EVERY_N_DOCS` / `CHECKPOINT_EVERY_MINUTES`: HF Hubへuploadする間隔

再開はドキュメント単位。HFから `OUT_DIR` を復元し、`pairs.jsonl` の固定順に対して
`manifest.json` があるrunをskipする。Colabが途中で落ちた場合、完了済みドキュメントは保持され、
生成中だった1件だけ次回再生成される。

## GitHub公開前チェック

```bash
uv sync --frozen --dev
uv run ruff format --check
uv run ruff check
uv run pytest
git ls-files --others --exclude-standard
```

GitHub Actionsでも同じlint/testを走らせる（`.github/workflows/ci.yml`）。生成音声・実行結果・
HF token等のローカル設定は `.gitignore` で除外する。

ライセンスは未選択。公開リポジトリにする場合は、コード用のライセンス（例: MIT/Apache-2.0等）を
選んで `LICENSE` を追加すること。生成データセットと利用元データセットの帰属・ライセンス表記は
下記の「ライセンス上の注意」に従う。

## 品質管理

```bash
uv run ruff format && uv run ruff check && uv run pytest
```

## ライセンス上の注意

nvidia/Nemotron-Personas-Japan・globis-university/aozorabunko-clean とも CC BY 4.0。
生成データセットには帰属表示を入れること。aozorabunko-clean は `meta.文字遣い種別` が
`新字新仮名` の作品のみ使う（旧仮名は読みが破綻するため。`--include-historical` で解除可能）。
