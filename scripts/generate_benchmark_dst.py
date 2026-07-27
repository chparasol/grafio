#!/usr/bin/env python3

import argparse
import os
import random
import struct


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a simple .dst benchmark input file")
    parser.add_argument("--output", required=True, help="Output .dst path")
    parser.add_argument("--n-elems", type=int, required=True, help="Number of uint64 elements")
    parser.add_argument("--seed", type=int, default=1, help="Random seed")
    parser.add_argument(
        "--mode",
        choices=("sequence", "random"),
        default="sequence",
        help="Element generation mode",
    )
    args = parser.parse_args()

    if args.n_elems < 0:
        raise SystemExit("--n-elems must be non-negative")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    rng = random.Random(args.seed)

    with open(args.output, "wb") as f:
        f.write(struct.pack("<QQ", args.n_elems, 0))
        for i in range(args.n_elems):
            value = i if args.mode == "sequence" else rng.getrandbits(64)
            f.write(struct.pack("<Q", value & 0xFFFFFFFFFFFFFFFF))

    print(f"Generated {args.output} with {args.n_elems} uint64 elements")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
