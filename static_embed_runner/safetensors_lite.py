"""Minimal safetensors reader (numpy only).

The safetensors format: 8-byte little-endian header length N, then N bytes of
JSON metadata mapping tensor names to {dtype, shape, data_offsets}, then the
raw tensor buffer. No external dependency needed to read it.
"""
from __future__ import annotations

import json
import struct

import numpy as np

_DTYPES = {
    "F64": np.float64,
    "F32": np.float32,
    "F16": np.float16,
    "I64": np.int64,
    "I32": np.int32,
    "I16": np.int16,
    "I8": np.int8,
    "U8": np.uint8,
    "BOOL": np.bool_,
}


def load_safetensors(path: str) -> dict[str, np.ndarray]:
    with open(path, "rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_len))
        buf = f.read()

    tensors: dict[str, np.ndarray] = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        dtype = _DTYPES[meta["dtype"]]
        begin, end = meta["data_offsets"]
        arr = np.frombuffer(buf[begin:end], dtype=dtype).reshape(meta["shape"])
        tensors[name] = arr
    return tensors
