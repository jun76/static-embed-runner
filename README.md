# static-embed-runner

**English** | [日本語](README.ja.md)

A lightweight runner for static-embedding / bag-of-embeddings sentence models, powered by **numpy only**.

It runs the full pipeline — tokenize → mean pooling → (optional head) → L2 normalization —
in pure Python with a total dependency footprint of ~50 MB, without torch / transformers /
sentence-transformers. No native build step is required, so it runs anywhere
(including Windows, where compiler toolchains and runtime DLLs are a common source of pain —
here `pip install` is all you need).

## Supported models

Loads static-embedding models in `tokenizer.json` + safetensors form, from a local
directory or a Hugging Face Hub repo id. Verified to work with:

| Model                                                                                                                                                              | Format          | Verification                                       |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------- | -------------------------------------------------- |
| [sentence-transformers/static-retrieval-mrl-en-v1](https://huggingface.co/sentence-transformers/static-retrieval-mrl-en-v1) (English retrieval, official)           | StaticEmbedding | token ids match 224/224                             |
| [sentence-transformers/static-similarity-mrl-multilingual-v1](https://huggingface.co/sentence-transformers/static-similarity-mrl-multilingual-v1) (multilingual, official) | StaticEmbedding | token ids match 224/224 (incl. Japanese)            |
| [minishlab/potion-base-8M](https://huggingface.co/minishlab/potion-base-8M) and other Model2Vec models                                                              | Model2Vec       | token ids match 224/224 + sane similarities         |
| 4-bit quantized SSE format (`embedding.q4_k_m.bin` + `model_rest.safetensors`, ja/en bilingual)                                                                     | SSE q4          | max embedding diff 6e-8 vs sentence-transformers    |

The tokenizer is a pure-Python implementation driven by `tokenizer.json`, covering
Unigram (Viterbi, byte_fallback) and WordPiece (including BertNormalizer /
BertPreTokenizer). Configurations outside this subset automatically fall back to the
`tokenizers` package when installed.

## Installation

```powershell
pip install static-embed-runner         # numpy is the only dependency
pip install static-embed-runner[rust]   # optional: Rust tokenizer backend
```

## Usage

```python
from static_embed_runner import StaticEmbedRunner, similarity

# Accepts a HF Hub repo id or a local directory. For Hub ids, only the files
# the runner needs are downloaded (via urllib) and cached under
# ~/.cache/static-embed-runner.
runner = StaticEmbedRunner.load("minishlab/potion-base-8M")

emb = runner.encode(["こんにちは", "Hello"])         # (2, dim) float32, L2-normalized
emb64 = runner.encode("Hello", truncate_dim=64)      # Matryoshka truncation (MRL models)

sim = similarity(emb, emb)                           # bundled cosine-similarity helper (2, 2)
```

CLI:

```powershell
static-embed-runner minishlab/potion-base-8M "Hello world" --bench --out emb.npy
```

### API scope

What this library produces is **raw, L2-normalized embedding vectors (numpy arrays)**.
Similarity computation and search are fundamentally the caller's responsibility, but since
dot product = cosine for normalized vectors, a thin `similarity(a, b)` helper is bundled
(essentially `a @ b.T`). ANN indexes, storage, and reranking are out of scope — the numpy
arrays plug directly into faiss / hnswlib / sqlite-vec and friends.

### Options

- `table="q4"` (default): for 4-bit quantized models, keeps the table packed in memory
  (~26 MB RAM) and dequantizes only the rows actually looked up.
- `table="f32"`: dequantizes the whole table at load time (~200 MB RAM). Fastest lookups.
- `tokenizer_backend="lite"` (default: auto): pure-Python tokenizer. `"rust"` uses the
  `tokenizers` package.
- `encode(..., normalize=False)`: when you need pre-normalization vectors.

## Benchmarks

Baseline: the same model running on sentence-transformers + torch (CPU).
Target model: a ja/en bilingual 4-bit quantized static embedding model
(vocab 96,867 × 512 dims). Environment: Windows 11 / i7-14700 (20C/28T) / Python 3.13.
Corpus: 224 mixed ja/en sentences (`bench/texts.py`). Output matches the baseline with
**identical token ids** and a max embedding diff of 6e-8 (float rounding only).

| Configuration                                    |   Deps size |   Single p50 | Batch ms/text |    Throughput |
| ------------------------------------------------ | ----------: | -----------: | ------------: | ------------: |
| Baseline: sentence-transformers + torch (CPU)    |    993.6 MB |     0.664 ms |        0.0355 |  28,160 txt/s |
| **runner (numpy only, q4 table)**                | **52.5 MB** | **0.068 ms** |    **0.0206** |  48,476 txt/s |
| **runner (numpy only, f32 table)**               | **52.5 MB** | **0.024 ms** |    **0.0154** |  65,099 txt/s |
| runner + `tokenizers` (optional, f32)            |     96.4 MB |     0.034 ms |    **0.0127** |  78,909 txt/s |

- Dependency size: **~1/19** (52.5 MB vs 993.6 MB)
- Single-text latency: **~28× faster** (f32) / 9.8× (q4)
- Batch throughput: **2.3×** (f32) / 1.7× (q4)

The `[rust]` backend adds +44 MB of dependencies in exchange for the **fastest batch
throughput** (parallel tokenization via rayon). **Single-text latency is actually faster in
pure Python**, where the per-call FFI overhead of the Rust binding dominates. Rule of
thumb: use `[rust]` for bulk indexing workloads; stay numpy-only for query latency and
minimal dependencies.

Even fully cold (no chunk cache), the runner does 0.100 ms single / 0.0337 ms/text batch —
both still faster than the baseline's warm numbers. Load time is 0.16 s (q4) / 0.40 s (f32)
vs 12.5 s import+load for the baseline.

All speedups come from algorithms and BLAS; no OS-specific optimizations are used.

## Implementation notes

The pipeline is `tokenize → mean pooling → head (if any) → MRL truncation → L2 normalize`.
Everything runs on CPU; no GPU is used (static embeddings are just table lookups plus a
mean, so transfer overhead would dwarf the compute on a GPU; the baseline was also run
with `device="cpu"` for fairness).

### 1. numpy as the only dependency (993.6 MB → 52.5 MB)

A static embedding model is really just "an embedding table plus three lines of math",
yet the baseline drags in torch (518 MB), scipy, transformers, and more. So everything
around the table is reimplemented from scratch:

- **safetensors reader** (`safetensors_lite.py`, ~40 lines): the format is just
  "8-byte header length + JSON metadata + raw buffer", readable with `struct` + `json` + numpy.
- **Tokenizer** (`hf_tokenizer_lite.py`): pure-Python, driven by `tokenizer.json`.
  Supports Unigram (Viterbi, byte_fallback, unk penalty) and WordPiece plus the major
  normalizers / pre-tokenizers. Anything outside this subset falls back to the
  `tokenizers` package.
- **EmbeddingBag / head / normalization**: a few lines of numpy each
  (e.g. `beta * tanh(alpha * x + bias)`).

### 2. Making a pure-Python tokenizer compete with parallel Rust

Initially the batch path lost 6× to the Rust tokenizer (rayon across 20 cores).
What closed the gap:

- **First-char → candidate-piece-length table**: the Viterbi inner loop only tries piece
  lengths that can actually start at the current position, drastically cutting failed
  dict probes.
- **Chunking + memoization**: the vocab is inspected, and if the only pieces containing a
  non-leading `▁` are pure `▁` runs, the optimal segmentation provably never crosses a
  word-end → `▁` boundary. The input is then split into `▁+word` chunks and Viterbi
  results are cached per chunk (an exact divide-and-conquer, not a greedy approximation).
  On English or repetitive corpora most chunks become cache hits.
- Smaller wins: a single piece → `(id, score)` dict halves lookups; tuple allocations
  eliminated from the backtracking arrays.

### 3. Batch pooling as a BLAS matmul (~3× over reduceat)

The naive version (gather all token embeddings, then `np.add.reduceat` segment sums) was
the biggest bottleneck in profiles. Since bag-of-embeddings discards order, the math
rearranges into a single sgemm:

> count matrix over the batch's unique tokens `C (B×U)` @ unique embeddings `E (U×dim)`

This wins twice: (a) BLAS uses all cores, and (b) gathering and 4-bit decoding only touch
the U unique tokens instead of every token occurrence. An implicit **float64 promotion via
integer division was also eliminated** (it had been doubling the cost of tanh and the matmul).

### 4. 4-bit table: one-shot LUT decode + two storage modes

- A precomputed **256×2 LUT** maps each packed byte (0–255) to its dequantized `(hi, lo)`
  float32 pair, so unpacking is a single fancy-index — no per-row bit twiddling.
- `table="q4"` (default): keep the table packed (~26 MB RAM), decode only referenced rows.
- `table="f32"`: dequantize everything at load (~200 MB RAM), making lookups a pure gather. Fastest.

### 5. Correctness pinned against the baseline

After every optimization, two checks run against the reference implementation: exact
token-id equality (224/224 for both Unigram and WordPiece) and max absolute embedding
error (6e-8 = float32 rounding only). Edge cases like empty strings (`tokenizers`
returns an empty id list) were caught and matched this way.

## License

MIT
