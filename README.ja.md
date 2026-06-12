# static-embed-runner

[English](README.md) | **日本語**

Static Embedding / Bag-of-Embeddings 系の文埋め込みモデルを **numpy だけ**で高速に動かす軽量 runner。

torch / transformers / sentence-transformers を使わず、依存合計 ~50 MB・純 Python で
「トークン化 → 平均プーリング → (任意の head) → L2 正規化」のパイプラインを実行します。
ネイティブビルドが一切不要なので OS を選びません(コンパイラやランタイム DLL の問題が
起きがちな Windows でも `pip install` だけで動きます)。

## 動作確認済みモデル

`tokenizer.json` + safetensors 形式の静的埋め込みモデルをディレクトリまたは
Hugging Face Hub の repo id 指定でロードできます。日英混合 224 文 + エッジケースで、
各モデルの参照実装と突き合わせて検証済み:

この検証とベンチマーク手順は Windows 11 と WSL Ubuntu 24.04.3 LTS の両方で実行確認済みです。

| モデル                                                                                                                                                                      | 形式            | 検証内容                                                       |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------- | --------------------------------------------------------------- |
| [sentence-transformers/static-retrieval-mrl-en-v1](https://huggingface.co/sentence-transformers/static-retrieval-mrl-en-v1)(英語検索用、公式)                               | StaticEmbedding | トークン ID 224/224 一致、埋め込み最大誤差 5.2e-8(vs sentence-transformers) |
| [sentence-transformers/static-similarity-mrl-multilingual-v1](https://huggingface.co/sentence-transformers/static-similarity-mrl-multilingual-v1)(多言語・日本語対応、公式) | StaticEmbedding | トークン ID 224/224 一致、埋め込み最大誤差 4.5e-8(下記ベンチ対象)           |
| [minishlab/potion-base-8M](https://huggingface.co/minishlab/potion-base-8M) など Model2Vec 系                                                                               | Model2Vec       | トークン ID 224/224 一致、埋め込み最大誤差 1.2e-7(vs `model2vec` 参照実装)  |
| [RikkaBotan/quantized-stable-static-embedding-fast-retrieval-mrl-bilingual-ja-en](https://huggingface.co/RikkaBotan/quantized-stable-static-embedding-fast-retrieval-mrl-bilingual-ja-en)(日英バイリンガル、4bit 量子化) | SSE q4          | トークン ID 224/224 一致、埋め込み最大誤差 6e-8(vs sentence-transformers)   |

Model2Vec 形式では、参照実装と同じく未知語トークンをプーリング前に除外する挙動を再現しています。

トークナイザは Unigram(Viterbi、byte_fallback)と WordPiece(BertNormalizer /
BertPreTokenizer 含む)を純 Python で実装しており、範囲外の構成は `tokenizers`
パッケージがあれば自動フォールバックします。

## インストール

```powershell
pip install static-embed-runner         # 依存は numpy のみ
pip install static-embed-runner[rust]   # 任意: Rust トークナイザ・バックエンド
```

## 使い方

```python
from static_embed_runner import StaticEmbedRunner, similarity

# HF Hub の repo id でもローカルディレクトリでも可(Hub の場合は必要ファイルだけ
# urllib でダウンロードして ~/.cache/static-embed-runner にキャッシュ)
runner = StaticEmbedRunner.load("minishlab/potion-base-8M")

emb = runner.encode(["こんにちは", "Hello"])         # (2, dim) float32, L2 正規化済み
emb64 = runner.encode("こんにちは", truncate_dim=64) # MRL 対応モデルなら次元切り詰め

sim = similarity(emb, emb)                           # おまけのコサイン類似度 (2, 2)
```

CLI:

```powershell
static-embed-runner minishlab/potion-base-8M "今日は良い天気" --bench --out emb.npy
```

### API スコープ

このライブラリの提供物は **L2 正規化済みの生の埋め込みベクトル(numpy 配列)** です。
類似度計算・検索は基本的に caller の責務ですが、正規化済みベクトルなら内積 = コサインなので、
薄いヘルパー `similarity(a, b)` だけ同梱しています(実体はほぼ `a @ b.T`)。
ANN インデックス、ストレージ、リランキング等はスコープ外です(faiss / hnswlib /
sqlite-vec 等と numpy 配列でそのまま接続できます)。

### オプション

- `table="q4"`(既定): 4bit 量子化モデルの場合、テーブルを 4bit のまま保持(RAM 約 26 MB)。
  参照行だけを逐次デコード。
- `table="f32"`: ロード時に全展開(RAM 約 200 MB)。ルックアップ最速。
- `tokenizer_backend="lite"`(既定 auto): 純 Python トークナイザ。`"rust"` は `tokenizers` パッケージ使用。
- `encode(..., normalize=False)`: 正規化前のベクトルが必要な場合。

## ベンチマーク

対象モデル: [sentence-transformers/static-similarity-mrl-multilingual-v1](https://huggingface.co/sentence-transformers/static-similarity-mrl-multilingual-v1)
(公式の多言語静的埋め込みモデル、語彙 105,879 × 1024 次元)。
ベースライン: 同一モデルを sentence-transformers + torch (CPU) で実行。
環境: Windows 11 / i7-14700 (20C/28T) / Python 3.13。コーパス: 日英混合 224 文(`bench/texts.py`)。
runner の出力はベースラインと**トークン ID 完全一致(224/224)**、埋め込み最大誤差 4.5e-8
(float32 丸めのみ)。

| 構成                                              |  依存サイズ |     単発 p50 | バッチ ms/件 | スループット |
| ------------------------------------------------- | ----------: | -----------: | -----------: | -----------: |
| ベースライン: sentence-transformers + torch (CPU) |    993.6 MB |     0.419 ms |       0.0246 |  40,587 文/s |
| **runner (numpy のみ)**                           | **52.5 MB** | **0.020 ms** |   **0.0159** |  62,848 文/s |
| runner + `tokenizers` (任意)                      |     96.4 MB |     0.047 ms |       0.0216 |  46,301 文/s |

- 依存サイズ: **約 1/19**(52.5 MB vs 993.6 MB)
- 単発レイテンシ: **約 21 倍高速**
- バッチスループット: **1.5 倍**
- ロード: 0.28 s vs ベースライン import+load 7.0 s(HF キャッシュ warm 時)

コールド時(プロセス起動直後・キャッシュ空)は単発 p50 0.049 ms。バッチの初回呼び出しのみ
一回限りの約 0.1 s のウォームアップ(433 MB テーブルへの初回アクセス + BLAS スレッド起動)が
かかり、以降は上記の定常値になる。

4bit 量子化モデル(SSE 形式)でも同傾向(`table="q4"` ならテーブルを約 26 MB のままメモリ保持)。

単語キャッシュ導入後は、一般的なコーパスならバッチも純 Python 側が速い。`[rust]`
バックエンド(+44 MB)が効くのは、繰り返しの少ないテキストの大量インデクシングと、
組み込みサブセット範囲外の `tokenizer.json` 構成を使う場合。

高速化はすべてアルゴリズムと BLAS によるもので、特定 OS 向けの最適化は使っていません。

### ローカルでのベンチ実行

モデル重みはこのリポジトリに含めていません。実モデルを使う smoke test は既定で
`./model` を見に行き、存在しなければ skip されます。`./model` を手で準備しなくても、
`RUNNER_MODEL` に Hugging Face の repo id またはローカルモデルディレクトリを渡せば実行できます:

```bash
python -m venv .venv
.venv/bin/python -m pip install -e . pytest
RUNNER_MODEL=sentence-transformers/static-similarity-mrl-multilingual-v1 \
  .venv/bin/python -m pytest -q
RUNNER_MODEL=sentence-transformers/static-similarity-mrl-multilingual-v1 \
  .venv/bin/python bench/bench_runner.py
```

`bench_runner.py` は runner に必要なファイルだけをダウンロードし、再現用の成果物を
`results/` 以下に出力します。結果名には検出したモデル形式、実際のテーブル保持方式、
トークナイザ backend が入ります。例:
`runner_format=static-embedding_table=f32_tok=lite`、
`runner_format=sse-q4_table=q4_tok=lite`。

sentence-transformers baseline は依存サイズ計測を混ぜないため、別環境で実行します:

```bash
python -m venv .venv-baseline
.venv-baseline/bin/python -m pip install sentence-transformers
BASELINE_MODEL=sentence-transformers/static-similarity-mrl-multilingual-v1 \
  .venv-baseline/bin/python bench/bench_baseline.py
```

## 実装の要点

パイプラインは `tokenize → 平均プーリング → head(あれば)→ MRL 切り詰め → L2 正規化`。
すべて CPU で完結し、GPU は使わない(静的埋め込みはテーブル参照 + 平均だけで演算量が極小なので、
GPU だと転送オーバーヘッドのほうが大きい。ベースラインも `device="cpu"` で公平に比較している)。

### 1. 依存を numpy だけにする(993.6 MB → 52.5 MB)

静的埋め込みモデルの実体は「埋め込みテーブル + 数式 3 行」なのに、ベースラインは torch(518 MB)、
scipy、transformers などを引き連れてくる。そこで周辺機能をすべて自前実装した:

- **safetensors リーダー**(`safetensors_lite.py`、約 40 行): 形式は
  「8 バイトのヘッダ長 + JSON メタデータ + 生バッファ」だけなので、`struct` + `json` + numpy で読める。
- **トークナイザ**(`hf_tokenizer_lite.py`): `tokenizer.json` 駆動の純 Python 実装。
  Unigram(Viterbi、byte_fallback、unk ペナルティ)と WordPiece、主要な
  normalizer / pre_tokenizer をサポート。範囲外の構成だけ `tokenizers` パッケージへ自動フォールバック。
- **EmbeddingBag / head / 正規化**: numpy の数行で等価(`beta * tanh(alpha * x + bias)` など)。

### 2. 純 Python トークナイザを Rust 並列実装と戦える速度にする

当初はバッチで Rust トークナイザ(rayon で 20 コア並列)に 6 倍負けていた。効いた工夫:

- **先頭文字 → 候補ピース長テーブル**: Viterbi の内側ループで「この位置から始まり得るピース長」
  だけを試す。辞書ミスの空振りが激減する。
- **チャンク分割 + メモ化**(Unigram): 語彙を検査し、`▁` を内部に含むピースが「▁ の連続」だけであることを
  確認できた場合、最適セグメンテーションが `単語末 → ▁` の境界を跨げないことが保証される。
  そこで入力を `▁+単語` 単位に分割し、チャンク単位で Viterbi 結果をキャッシュする
  (厳密性を保ったままの分割統治。貪欲法などの近似ではない)。
  英語や繰り返しの多いコーパスでは大半がキャッシュヒットになる。
- **文字単位メモ化の正規化 + 生単語キャッシュ**(WordPiece): BertNormalizer の各変換
  (クリーニング / CJK パディング / アクセント除去 / 小文字化)はすべて 1 文字単位で
  作用するので、パイプライン全体を「文字 → 置換文字列」の遅延構築テーブルに畳み込める。
  全文字が `unicodedata` を通る CJK テキストで特に効く。さらに正規化が文字単位である
  ことから空白分割と可換なので、入力の生単語をそのままキーにした結果キャッシュも併用する。
- 細かい点: piece → `(id, score)` を 1 つの辞書にまとめて参照回数を半減、
  バックトラック配列のタプル割り当て排除など。

### 3. バッチプーリングを BLAS 行列積に変換(reduceat 比 約3倍)

素朴な実装(全トークンの埋め込みを gather して `np.add.reduceat` で区間和)はプロファイルの結果
最大のボトルネックだった。Bag-of-Embeddings は順序情報を使わないので、数式を変形して

> バッチ内ユニークトークンのカウント行列 `C (B×U)` @ ユニーク埋め込み `E (U×dim)`

の 1 回の sgemm にした。これで (a) BLAS がマルチコアを使う、(b) gather と 4bit デコードが
全トークン数ではなくユニークトークン数 U で済む、の二重の効果が出る。
あわせて整数除算による **float64 への暗黙昇格を排除**(tanh / 行列積のコストが倍になっていた)。

### 4. 4bit テーブルは LUT 一発デコード + 2 つの保持モード

- パック済みバイト値(0–255)→ 逆量子化済み `(hi, lo)` float32 ペアの **256×2 LUT** を事前計算し、
  ファンシーインデックス 1 回で展開(ビット演算を行ごとに繰り返さない)。
- `table="q4"`(既定): テーブルを 4bit のまま保持(RAM 約 26 MB)し、参照行だけデコード。
- `table="f32"`: ロード時に全展開(RAM 約 200 MB)して参照を純粋な gather にする。最速。

### 5. 正しさはベースラインとの突き合わせで保証

高速化のたびに、トークン ID 列の完全一致(全角文字・ZWJ 絵文字・制御文字・ソフトハイフン
などのエッジケース込み)と埋め込みの最大絶対誤差(≤6e-8 = float32 丸めのみ)を検証している。
空文字列の扱い(`tokenizers` は空の ID 列を返す)のような端ケースもここで検出して合わせた。

## ライセンス

MIT
