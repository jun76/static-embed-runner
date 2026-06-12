"""Zero-dependency Hugging Face Hub model download (urllib only).

Only the files a static-embedding runner needs are fetched (tokenizer.json
plus the weight files), flattened into a local cache directory that
StaticEmbedRunner.load() can consume directly.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import urllib.request

_HUB = "https://huggingface.co"
_WANTED = (
    "tokenizer.json",
    "embedding.q4_k_m.bin",
    "model_rest.safetensors",
    "model.safetensors",
)
_REPO_ID_RX = re.compile(r"^[\w.-]+/[\w.-]+$")


def is_repo_id(s: str) -> bool:
    return bool(_REPO_ID_RX.match(s)) and not os.path.exists(s)


def default_cache_dir() -> str:
    base = os.environ.get("STATIC_EMBED_RUNNER_CACHE")
    if base:
        return base
    return os.path.join(os.path.expanduser("~"), ".cache", "static-embed-runner")


def _get(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "static-embed-runner"})
    return urllib.request.urlopen(req)


def snapshot_download(repo_id: str, revision: str = "main",
                      cache_dir: str | None = None) -> str:
    """Download the runner-relevant files of `repo_id`; returns the local dir."""
    cache = os.path.join(cache_dir or default_cache_dir(),
                         repo_id.replace("/", "__"), revision)
    marker = os.path.join(cache, ".complete")
    if os.path.exists(marker):
        return cache
    os.makedirs(cache, exist_ok=True)

    with _get(f"{_HUB}/api/models/{repo_id}/tree/{revision}?recursive=true") as r:
        tree = json.load(r)
    available = [e["path"] for e in tree if e.get("type") == "file"]

    # For each wanted basename, prefer the shallowest path (root over nested).
    plan: dict[str, str] = {}
    for path in sorted(available, key=lambda p: p.count("/")):
        base = path.rsplit("/", 1)[-1]
        if base in _WANTED and base not in plan:
            plan[base] = path

    if "tokenizer.json" not in plan:
        raise FileNotFoundError(f"{repo_id}: no tokenizer.json found")
    if not ({"embedding.q4_k_m.bin", "model.safetensors"} & plan.keys()):
        raise FileNotFoundError(f"{repo_id}: no static embedding weights found")

    for base, path in plan.items():
        dest = os.path.join(cache, base)
        if os.path.exists(dest):
            continue
        url = f"{_HUB}/{repo_id}/resolve/{revision}/{path}"
        fd, tmp = tempfile.mkstemp(dir=cache, suffix=".part")
        try:
            with _get(url) as r, os.fdopen(fd, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            os.replace(tmp, dest)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)

    with open(marker, "w") as f:
        f.write("")
    return cache
