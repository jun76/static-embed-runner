# -*- coding: utf-8 -*-
"""Custom runner benchmark (numpy-only)."""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from texts import TEXTS, QUERY_TEXTS
from common import bench, site_packages_size, save_results

MODEL_DIR = os.environ.get("RUNNER_MODEL",
                           os.path.join(os.path.dirname(__file__), "..", "model"))
TAG = os.environ.get("BENCH_TAG", "")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "results")

TABLE = os.environ.get("RUNNER_TABLE", "q4")           # q4 | f32
BACKEND = os.environ.get("RUNNER_TOKENIZER", "lite")   # lite | rust | auto

t0 = time.perf_counter()
from static_embed_runner import StaticEmbedRunner  # noqa: E402
import_s = time.perf_counter() - t0

t0 = time.perf_counter()
runner = StaticEmbedRunner.load(MODEL_DIR, table=TABLE, tokenizer_backend=BACKEND)
load_s = time.perf_counter() - t0


def encode_single(text):
    return runner.encode(text)


def encode_batch(texts):
    return runner.encode(texts)


results = {
    "name": f"runner_table={TABLE}_tok={runner.tokenizer_backend}{TAG}",
    "model": MODEL_DIR,
    "import_s": import_s,
    "load_s": load_s,
    "deps": site_packages_size(),
    "bench": bench(encode_single, encode_batch, TEXTS, QUERY_TEXTS),
}

emb = encode_batch(TEXTS)
np.save(os.path.join(OUT_DIR, f"emb_runner_{TABLE}_{runner.tokenizer_backend}{TAG}.npy"), emb)

ids = [list(map(int, runner.tokenizer.encode(t))) for t in TEXTS]
import json
with open(os.path.join(OUT_DIR, f"ids_runner_{runner.tokenizer_backend}{TAG}.json"), "w") as f:
    json.dump(ids, f)

save_results(os.path.join(OUT_DIR, f"runner_{TABLE}_{runner.tokenizer_backend}{TAG}.json"), results)
