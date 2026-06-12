# -*- coding: utf-8 -*-
"""Shared benchmark protocol used by both the baseline and the runner."""
import json
import os
import statistics
import time


def bench(encode_single, encode_batch, texts, query_texts,
          single_rounds=3, batch_rounds=10):
    """encode_single(text)->vec, encode_batch(list)->matrix"""
    # Warmup
    encode_single(query_texts[0])
    encode_batch(texts[:8])

    # Single-text latency (per-call, across all query texts x rounds)
    lat = []
    for _ in range(single_rounds):
        for t in query_texts:
            t0 = time.perf_counter()
            encode_single(t)
            lat.append(time.perf_counter() - t0)
    lat_ms = sorted(x * 1e3 for x in lat)

    # Batch throughput
    batch_times = []
    for _ in range(batch_rounds):
        t0 = time.perf_counter()
        encode_batch(texts)
        batch_times.append(time.perf_counter() - t0)
    bt = statistics.median(batch_times)

    n = len(texts)
    return {
        "single_ms_p50": statistics.median(lat_ms),
        "single_ms_mean": statistics.fmean(lat_ms),
        "single_ms_p95": lat_ms[int(len(lat_ms) * 0.95)],
        "batch_n": n,
        "batch_s_median": bt,
        "batch_ms_per_text": bt / n * 1e3,
        "batch_texts_per_s": n / bt,
    }


def site_packages_size(exclude_prefixes=("pip", "setuptools", "pkg_resources",
                                         "_distutils_hack", "distutils-precedence",
                                         "wheel", "__pycache__")):
    """Total installed dependency size of the current environment (MB)."""
    import sysconfig
    sp = sysconfig.get_paths()["purelib"]
    total = 0
    per_pkg = {}
    for entry in os.listdir(sp):
        if any(entry.lower().startswith(p) for p in exclude_prefixes):
            continue
        path = os.path.join(sp, entry)
        size = 0
        if os.path.isfile(path):
            size = os.path.getsize(path)
        else:
            for root, _, files in os.walk(path):
                for fn in files:
                    try:
                        size += os.path.getsize(os.path.join(root, fn))
                    except OSError:
                        pass
        total += size
        key = entry.split("-")[0] if entry.endswith((".dist-info", ".egg-info")) else entry
        per_pkg[key] = per_pkg.get(key, 0) + size
    top = sorted(per_pkg.items(), key=lambda kv: -kv[1])[:12]
    return {
        "total_mb": total / 1e6,
        "top_packages_mb": {k: round(v / 1e6, 2) for k, v in top},
    }


def save_results(path, results):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(json.dumps(results, indent=2, ensure_ascii=False))
