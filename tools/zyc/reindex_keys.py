#!/usr/bin/env python3
"""Re-index per-sample keys from the ORDER_SEED=42 stream to another order seed.

The scan measured keys on the stream produced with pair_order_seed=42; a stream position
is pair_order_seed's randperm of the pinned pair pool. Since the key is a per-sample
property (amax over the sample's own activations, independent of batch mates), it can be
moved to another order seed exactly.

usage: reindex_keys.py --keys keys.npy --n 768000 --from-seed 42 --to-seed 43 --out keys_43.npy
"""
import argparse
import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", required=True)
    ap.add_argument("--n", type=int, default=768000)
    ap.add_argument("--from-seed", type=int, default=42)
    ap.add_argument("--to-seed", type=int, default=43)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    keys = np.load(a.keys)
    if keys.size != a.n:
        raise SystemExit(f"keys size {keys.size} != {a.n}")

    def perm(seed):
        g = torch.Generator().manual_seed(seed)
        return torch.randperm(a.n, generator=g).numpy()

    p_from, p_to = perm(a.from_seed), perm(a.to_seed)
    by_pair = np.empty_like(keys)
    by_pair[p_from] = keys
    moved = by_pair[p_to]
    np.save(a.out, moved)
    print(f"moved {a.n} keys from order seed {a.from_seed} to {a.to_seed}")
    print(f"low share: {100 * (moved < -2.43).mean():.1f} %  "
          f"p50 {np.median(moved):+.2f}")
    print(f"identity check: {np.array_equal(moved, keys)} (False expected)")


if __name__ == "__main__":
    main()
