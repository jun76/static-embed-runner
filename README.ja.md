# static-embed-runner

[English](README.md) | **日本語**

Static Embedding / Bag-of-Embeddings 系の文埋め込みモデルを **numpy だけ**で高速に動かす軽量 runner。

torch / transformers / sentence-transformers を使わず、依存合計 ~50 MB・純 Python で
「トークン化 → 平均プーリング → (任意の head) → L2 正規化」のパイプラインを実行します。
ネイティブビルドが一切不要なので OS を選びません(コンパイラやランタイム DLL の問題が
起きがちな Windows でも `pip install` だけで動きます)。

## 対応モデル

`tokenizer.json` + safetensors 形式の静的埋め込みモデルをディレクトリまたは
Hugging Face Hub の repo id 指定でロードできます。動作確認済み:

| モデル                                                                                                                                                                      | 形式            | 検証内容                                        |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------- | ----------------------------------------------- |
| [sentence-transformers/static-retrieval-mrl-en-v1](https://huggingface.co/sentence-transformers/static-retrieval-mrl-en-v1)(英語検索用、公式)                               | StaticEmbedding | トークン ID 224/224 一致                        |
| [sentence-transformers/static-similarity-mrl-multilingual-v1](https://huggingface.co/sentence-transformers/static-similarity-mrl-multilingual-v1)(多言語・日本語対応、公式) | StaticEmbedding | トークン ID 224/224 一致(日本語含む)            |
| [minishlab/potion-base-8M](https://huggingface.co/minishlab/potion-base-8M) など Model2Vec 系                                                                               | Model2Vec       | トークン ID 224/224 一致 + 類似度の妥当性       |
| 4bit 量子化 SSE 形式(`embedding.q4_k_m.bin` + `model_rest.safetensors`、日英バイリンガル)                                                                                   | SSE q4          | sentence-transformers 比で埋め込み最大誤差 6e-8 |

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

ベースライン: 同一モデルを sentence-transformers + torch (CPU) で実行。
対象モデル: 日英バイリンガルの 4bit 量子化静的埋め込みモデル(語彙 96,867 × 512 次元)。
環境: Windows 11 / i7-14700 (20C/28T) / Python 3.13。コーパス: 日英混合 224 文(`bench/texts.py`)。
出力はベースラインと**トークン ID 完全一致**、埋め込み最大誤差 6e-8(float 丸めのみ)。

| 構成                                              |  依存サイズ |     単発 p50 | バッチ ms/件 | スループット |
| ------------------------------------------------- | ----------: | -----------: | -----------: | -----------: |
| ベースライン: sentence-transformers + torch (CPU) |    993.6 MB |     0.664 ms |       0.0355 |  28,160 文/s |
| **runner (numpy のみ, q4 テーブル)**              | **52.5 MB** | **0.068 ms** |   **0.0206** |  48,476 文/s |
| **runner (numpy のみ, f32 テーブル)**             | **52.5 MB** | **0.024 ms** |   **0.0154** |  65,099 文/s |
| runner + `tokenizers` (任意, f32)                 |     96.4 MB |     0.034 ms |   **0.0127** |  78,909 文/s |

- 依存サイズ: **約 1/19**(52.5 MB vs 993.6 MB)
- 単発レイテンシ: **約 28 倍高速**(f32)/ 9.8 倍(q4)
- バッチスループット: **2.3 倍**(f32)/ 1.7 倍(q4)

`[rust]` バックエンドは依存が +44 MB 増える代わりに**バッチ最速**(rayon による並列トークン化)。
一方**単発レイテンシは純 Python の方が速い**(Rust 側は呼び出しごとの FFI オーバーヘッドが
支配的になるため)。大量テキストのインデクシングが主なら `[rust]`、クエリ単発の応答速度や
依存最小を重視するなら numpy のみ、が使い分けの目安。

チャンクキャッシュが効かないコールド状態でも 単発 0.100 ms / バッチ 0.0337 ms/件 で、
いずれもベースラインの warm 値より速い。ロードは 0.16 s(q4)/ 0.40 s(f32)
vs ベースライン import+load 12.5 s。

高速化はすべてアルゴリズムと BLAS によるもので、特定 OS 向けの最適化は使っていません。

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
- **チャンク分割 + メモ化**: 語彙を検査し、`▁` を内部に含むピースが「▁ の連続」だけであることを
  確認できた場合、最適セグメンテーションが `単語末 → ▁` の境界を跨げないことが保証される。
  そこで入力を `▁+単語` 単位に分割し、チャンク単位で Viterbi 結果をキャッシュする
  (厳密性を保ったままの分割統治。貪欲法などの近似ではない)。
  英語や繰り返しの多いコーパスでは大半がキャッシュヒットになる。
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

高速化のたびに、トークン ID 列の完全一致(Unigram / WordPiece とも 224/224)と
埋め込みの最大絶対誤差(6e-8 = float32 丸めのみ)を検証している。
空文字列の扱い(`tokenizers` は空の ID 列を返す)のような端ケースもここで検出して合わせた。

## ライセンス

MIT
