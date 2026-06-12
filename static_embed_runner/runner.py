"""Static Embedding / Bag-of-Embeddings runner.

Runs sentence-transformers-style *static* embedding models (token embedding
lookup + mean pooling + optional elementwise head) with numpy as the only
hard dependency. Supported model layouts, auto-detected from the model dir:

  1. SSE quantized (RikkaBotan stable-static-embedding):
       embedding.q4_k_m.bin   per-row absmax 4-bit table [packed | f32 scales]
       model_rest.safetensors SeparableDyT params (dyt.alpha/beta/bias)
       tokenizer.json
  2. Plain StaticEmbedding (sentence-transformers):
       model.safetensors (or 0_StaticEmbedding/model.safetensors) holding
       "embedding.weight", + tokenizer.json. No head.

Pipeline: tokenize -> mean of token embeddings (empty -> zeros) -> head
(DyT: beta*tanh(alpha*x+bias), or identity) -> optional MRL truncation ->
optional L2 normalization.
"""
from __future__ import annotations

import os

import numpy as np

from .safetensors_lite import load_safetensors
from .hf_tokenizer_lite import LiteTokenizer, UnsupportedTokenizerError

# LUT: byte value -> the two dequantized (pre-scale) nibble values, hi then lo.
_NIBBLE = np.arange(16, dtype=np.float32) / 7.5 - 1.0
_Q4_LUT = np.empty((256, 2), dtype=np.float32)
_Q4_LUT[:, 0] = _NIBBLE[np.arange(256) >> 4]
_Q4_LUT[:, 1] = _NIBBLE[np.arange(256) & 0xF]


class _Q4Table:
    """Lazy 4-bit embedding table: rows are dequantized only on lookup."""

    def __init__(self, packed: np.ndarray, scales: np.ndarray):
        self.packed = packed          # (vocab, dim//2) uint8
        self.scales = scales          # (vocab, 1) f32
        self.vocab_size = packed.shape[0]
        self.dim = packed.shape[1] * 2

    def gather(self, ids: np.ndarray) -> np.ndarray:
        rows = self.packed[ids]                      # (n, dim//2)
        w = _Q4_LUT[rows].reshape(len(ids), self.dim)  # (n, dim)
        w *= self.scales[ids]
        return w

    def dequantize(self) -> np.ndarray:
        return self.gather(np.arange(self.vocab_size))


class _DenseTable:
    def __init__(self, weight: np.ndarray):
        self.weight = np.ascontiguousarray(weight, dtype=np.float32)
        self.vocab_size, self.dim = self.weight.shape

    def gather(self, ids: np.ndarray) -> np.ndarray:
        return self.weight[ids]


def _load_q4_bin(path: str, dim: int):
    raw = np.fromfile(path, dtype=np.uint8)
    bytes_per_row = dim // 2 + 4
    vocab = raw.size // bytes_per_row
    packed_size = vocab * (dim // 2)
    packed = raw[:packed_size].reshape(vocab, dim // 2)
    scales = raw[packed_size:packed_size + vocab * 4].view(np.float32).reshape(vocab, 1)
    return packed, scales


def _make_tokenizer(path: str, backend: str):
    if backend in ("auto", "lite"):
        try:
            return LiteTokenizer.from_file(path), "lite"
        except UnsupportedTokenizerError:
            if backend == "lite":
                raise
    # rust backend (optional accelerator / fallback for exotic configs)
    from tokenizers import Tokenizer  # optional dependency

    tok = Tokenizer.from_file(path)
    tok.no_padding()

    class _RustAdapter:
        def __init__(self, t):
            self._t = t

        def encode(self, text):
            return self._t.encode(text, add_special_tokens=False).ids

        def encode_batch(self, texts):
            return [e.ids for e in self._t.encode_batch(texts, add_special_tokens=False)]

    return _RustAdapter(tok), "rust"


def _unk_id_from_tokenizer_json(path: str):
    import json
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    model = cfg.get("model", {})
    if model.get("type") == "Unigram":
        return model.get("unk_id")
    unk_token = model.get("unk_token")
    vocab = model.get("vocab")
    if unk_token is not None and isinstance(vocab, dict):
        return vocab.get(unk_token)
    return None


class StaticEmbedRunner:
    def __init__(self, table, head, tokenizer, tokenizer_backend: str,
                 ignore_ids: frozenset = frozenset(),
                 model_format: str = "unknown",
                 table_storage: str = "f32"):
        self.table = table
        self.head = head            # None or (alpha, beta, bias) f32 arrays
        self.tokenizer = tokenizer
        self.tokenizer_backend = tokenizer_backend
        self.dim = table.dim
        self.ignore_ids = ignore_ids
        self.model_format = model_format
        self.table_storage = table_storage

    # ------------------------------------------------------------------ load
    @classmethod
    def load(cls, model_dir: str, *, table: str = "q4",
             tokenizer_backend: str = "auto", revision: str = "main",
             cache_dir: str | None = None) -> "StaticEmbedRunner":
        """Load from a local directory or a Hugging Face repo id (org/name).

        table: "q4" keeps the packed 4-bit table in memory (~26 MB),
        "f32" dequantizes once at load for fastest lookup (~200 MB)."""
        from .hub import is_repo_id, snapshot_download

        if is_repo_id(model_dir):
            model_dir = snapshot_download(model_dir, revision=revision,
                                          cache_dir=cache_dir)
        tok_path = os.path.join(model_dir, "tokenizer.json")
        tokenizer, backend = _make_tokenizer(tok_path, tokenizer_backend)

        q4_path = os.path.join(model_dir, "embedding.q4_k_m.bin")
        head = None
        if os.path.exists(q4_path):
            model_format = "sse-q4"
            table_storage = "q4"
            rest = load_safetensors(os.path.join(model_dir, "model_rest.safetensors"))
            alpha = rest["dyt.alpha"].astype(np.float32)
            dim = alpha.shape[0]
            packed, scales = _load_q4_bin(q4_path, dim)
            tbl = _Q4Table(packed, scales)
            if table == "f32":
                tbl = _DenseTable(tbl.dequantize())
                table_storage = "f32"
            head = (alpha, rest["dyt.beta"].astype(np.float32),
                    rest["dyt.bias"].astype(np.float32))
        else:
            st_path = None
            for cand in ("model.safetensors", "0_StaticEmbedding/model.safetensors"):
                p = os.path.join(model_dir, cand)
                if os.path.exists(p):
                    st_path = p
                    break
            if st_path is None:
                raise FileNotFoundError(f"no static embedding weights found in {model_dir}")
            weights = load_safetensors(st_path)
            key = "embedding.weight" if "embedding.weight" in weights else next(iter(weights))
            tbl = _DenseTable(weights[key])
            model_format = "model2vec" if key == "embeddings" else "static-embedding"
            table_storage = "f32"

        # Model2Vec stores its table under "embeddings" and its reference
        # implementation drops the unknown token before pooling — mirror that.
        ignore_ids = frozenset()
        if not os.path.exists(q4_path) and key == "embeddings":
            unk = _unk_id_from_tokenizer_json(tok_path)
            if unk is not None:
                ignore_ids = frozenset({unk})

        return cls(tbl, head, tokenizer, backend, ignore_ids, model_format, table_storage)

    # ---------------------------------------------------------------- encode
    def encode(self, texts, *, normalize: bool = True,
               truncate_dim: int | None = None) -> np.ndarray:
        single = isinstance(texts, str)
        if single:
            texts = [texts]

        id_lists = self.tokenizer.encode_batch(texts)
        if self.ignore_ids:
            ig = self.ignore_ids
            id_lists = [[i for i in ids if i not in ig] for ids in id_lists]

        if len(texts) == 1:
            ids = id_lists[0]
            if ids:
                vecs = self.table.gather(np.asarray(ids, dtype=np.int64))
                out = vecs.mean(axis=0, dtype=np.float32)[None]
            else:
                out = np.zeros((1, self.dim), dtype=np.float32)
        else:
            counts = np.array([len(ids) for ids in id_lists], dtype=np.int64)
            flat = np.array([i for ids in id_lists for i in ids], dtype=np.int64)
            if flat.size:
                # Bag-of-embeddings as a dense matmul: per-text token counts
                # over the unique ids in the batch, times their embeddings.
                # This keeps the gather small and lets BLAS do the pooling.
                uniq, inv = np.unique(flat, return_inverse=True)
                emb = self.table.gather(uniq)               # (U, dim) f32
                text_idx = np.repeat(np.arange(len(texts)), counts)
                cmat = np.zeros((len(texts), uniq.size), dtype=np.float32)
                np.add.at(cmat, (text_idx, inv), 1.0)
                out = cmat @ emb
                out /= np.maximum(counts, 1).astype(np.float32)[:, None]
            else:
                out = np.zeros((len(texts), self.dim), dtype=np.float32)

        if self.head is not None:
            alpha, beta, bias = self.head
            out = beta * np.tanh(out * alpha + bias)

        if truncate_dim is not None:
            out = out[:, :truncate_dim]
        if normalize:
            norms = np.linalg.norm(out, axis=1, keepdims=True)
            np.maximum(norms, 1e-12, out=norms)
            out /= norms

        return out[0] if single else out


def similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity matrix between two sets of embeddings.

    Convenience helper: with encode()'s default normalize=True this is just
    a @ b.T, but inputs are re-normalized here so it is safe either way.
    Accepts (dim,) or (n, dim); returns (n_a, n_b).
    """
    a = np.atleast_2d(np.asarray(a, dtype=np.float32))
    b = np.atleast_2d(np.asarray(b, dtype=np.float32))
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    return a @ b.T
