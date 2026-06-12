"""CLI: embed lines of text with a static-embedding model.

  python -m static_embed_runner MODEL_DIR [--table q4|f32] [--out out.npy]
                                [--truncate-dim N] [--no-normalize] [TEXT ...]

Texts come from positional args, or stdin (one per line) when none are given.
Embeddings are written to --out as .npy, or printed as JSON lines.
"""
import argparse
import json
import sys
import time

import numpy as np

from .runner import StaticEmbedRunner


def main():
    p = argparse.ArgumentParser(prog="static_embed_runner", description=__doc__)
    p.add_argument("model_dir")
    p.add_argument("texts", nargs="*")
    p.add_argument("--table", default="q4", choices=["q4", "f32"])
    p.add_argument("--tokenizer", default="auto", choices=["auto", "lite", "rust"])
    p.add_argument("--truncate-dim", type=int, default=None)
    p.add_argument("--no-normalize", action="store_true")
    p.add_argument("--out", default=None, help="write embeddings to a .npy file")
    p.add_argument("--bench", action="store_true", help="print timing to stderr")
    args = p.parse_args()

    texts = args.texts or [line.rstrip("\n") for line in sys.stdin]
    t0 = time.perf_counter()
    runner = StaticEmbedRunner.load(args.model_dir, table=args.table,
                                    tokenizer_backend=args.tokenizer)
    t1 = time.perf_counter()
    emb = runner.encode(texts, normalize=not args.no_normalize,
                        truncate_dim=args.truncate_dim)
    t2 = time.perf_counter()

    if args.bench:
        print(f"load {t1 - t0:.3f}s  encode {len(texts)} texts "
              f"{(t2 - t1) * 1e3:.2f}ms ({(t2 - t1) / max(len(texts), 1) * 1e3:.3f} ms/text)",
              file=sys.stderr)

    emb = np.atleast_2d(emb)
    if args.out:
        np.save(args.out, emb)
        print(f"saved {emb.shape} to {args.out}")
    else:
        for vec in emb:
            print(json.dumps([round(float(x), 6) for x in vec]))


if __name__ == "__main__":
    main()
