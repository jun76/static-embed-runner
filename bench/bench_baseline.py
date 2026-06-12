# -*- coding: utf-8 -*-
"""Baseline: sentence-transformers + torch running the SSE quantized model."""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "model"))

import numpy as np
from texts import TEXTS, QUERY_TEXTS
from common import bench, site_packages_size, save_results

MODEL = os.environ.get("BASELINE_MODEL",
                       os.path.join(os.path.dirname(__file__), "..", "model"))
TAG = os.environ.get("BENCH_TAG", "")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT_DIR, exist_ok=True)

t0 = time.perf_counter()
from sentence_transformers import SentenceTransformer  # noqa: E402
import_s = time.perf_counter() - t0

t0 = time.perf_counter()
if os.path.isdir(MODEL) and os.path.exists(os.path.join(MODEL, "SSE_quantize.py")):
    import SSE_quantize  # local copy of the repo's custom module
    # Let sentence-transformers resolve "SSE_quantize.SSEQ" from modules.json
    sys.modules.setdefault("SSE_quantize", SSE_quantize)
model = SentenceTransformer(MODEL, device="cpu")
load_s = time.perf_counter() - t0

import torch  # noqa: E402
torch.set_num_threads(os.cpu_count() or 4)


def encode_single(text):
    return model.encode([text], normalize_embeddings=True, show_progress_bar=False)


def encode_batch(texts):
    return model.encode(texts, normalize_embeddings=True, batch_size=64,
                        show_progress_bar=False)


results = {
    "name": f"baseline_sentence_transformers{TAG}",
    "model": MODEL,
    "import_s": import_s,
    "load_s": load_s,
    "deps": site_packages_size(),
    "bench": bench(encode_single, encode_batch, TEXTS, QUERY_TEXTS),
}

emb = encode_batch(TEXTS)
np.save(os.path.join(OUT_DIR, f"emb_baseline{TAG}.npy"), np.asarray(emb, dtype=np.float32))

# Token ids for tokenizer-parity checking
tok = model[0].tokenizer
ids = [tok.encode(t, add_special_tokens=False).ids for t in TEXTS]
import json
with open(os.path.join(OUT_DIR, f"ids_baseline{TAG}.json"), "w") as f:
    json.dump(ids, f)

save_results(os.path.join(OUT_DIR, f"baseline{TAG}.json"), results)
