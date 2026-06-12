# -*- coding: utf-8 -*-
"""Smoke tests. Run with: python -m pytest tests/ (needs ./model downloaded)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from static_embed_runner import StaticEmbedRunner, similarity

MODEL_DIR = os.environ.get(
    "RUNNER_MODEL",
    os.path.join(os.path.dirname(__file__), "..", "model"),
)


def _has_model(model_dir):
    if not os.path.isabs(model_dir) and "/" in model_dir and not os.path.exists(model_dir):
        return True
    return os.path.exists(os.path.join(model_dir, "tokenizer.json"))


needs_model = pytest.mark.skipif(
    not _has_model(MODEL_DIR),
    reason="model files not downloaded; set RUNNER_MODEL=org/repo or create ./model",
)


@needs_model
def test_encode_shapes_and_norms():
    r = StaticEmbedRunner.load(MODEL_DIR)
    e = r.encode(["こんにちは", "Hello", ""])
    assert e.shape == (3, r.dim)
    assert e.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(e[:2], axis=1), 1.0, rtol=1e-5)

    single = r.encode("こんにちは")
    assert single.shape == (r.dim,)
    np.testing.assert_allclose(single, e[0], atol=1e-6)


@needs_model
def test_q4_vs_f32_table_agree():
    rq = StaticEmbedRunner.load(MODEL_DIR, table="q4")
    rf = StaticEmbedRunner.load(MODEL_DIR, table="f32")
    texts = ["静的埋め込みは高速です。", "Static embeddings are fast."]
    np.testing.assert_allclose(rq.encode(texts), rf.encode(texts), atol=1e-6)


@needs_model
def test_truncate_dim():
    r = StaticEmbedRunner.load(MODEL_DIR)
    e = r.encode(["matryoshka"], truncate_dim=64)
    assert e.shape == (1, 64)
    np.testing.assert_allclose(np.linalg.norm(e, axis=1), 1.0, rtol=1e-5)


@needs_model
def test_semantics():
    r = StaticEmbedRunner.load(MODEL_DIR)
    e = r.encode([
        "今日は良い天気です。",
        "It is sunny and nice today.",
        "決算報告書を提出してください。",
    ])
    sim = similarity(e, e)
    assert sim.shape == (3, 3)
    # ja/en paraphrases should be closer than unrelated text
    assert sim[0, 1] > sim[0, 2]


def test_similarity_normalizes_inputs():
    a = np.array([[2.0, 0.0], [0.0, 3.0]])
    sim = similarity(a, a)
    np.testing.assert_allclose(sim, np.eye(2), atol=1e-6)
    assert similarity(np.array([1.0, 0.0]), np.array([0.0, 1.0])).shape == (1, 1)
