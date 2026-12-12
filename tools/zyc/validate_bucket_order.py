#!/usr/bin/env python3
"""Validate a bucket order against the keys it was built from.

Checks: it is a permutation of the prefix; per-batch key spread; how many distinct
stream-position bands each batch draws from; low-group share.

usage: validate_bucket_order.py --keys keys.npy --order order.npy [--bs 12] [--bands 12]
"""
import argparse
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", required=True)
    ap.add_argument("--order", required=True)
    ap.add_argument("--bs", type=int, default=12)
    ap.add_argument("--bands", type=int, default=12)
    ap.add_argument("--thr", type=float, default=-2.43)
    a = ap.parse_args()

    K = np.load(a.keys)
    order = np.load(a.order).astype(np.int64)
    n = order.size
    if order.ndim != 1 or n % a.bs:
        raise SystemExit(f"order must be 1-D and a multiple of {a.bs}")
    if not np.array_equal(np.sort(order), np.arange(n)):
        raise SystemExit("order is not a permutation of (0..n-1)")
    K = K[:n]

    kb = K[order].reshape(-1, a.bs)
    rng = kb.max(1) - kb.min(1)
    ref = K[np.random.default_rng(0).permutation(n)].reshape(-1, a.bs)
    ref_rng = ref.max(1) - ref.min(1)

    band = (np.arange(n) * a.bands) // n
    per_batch_bands = np.array(
        [len(set(band[order[i * a.bs:(i + 1) * a.bs]].tolist())) for i in range(n // a.bs)]
    )

    print(f"prefix {n}  batches {n // a.bs}  bs {a.bs}")
    print(f"within-batch key range: order median {np.median(rng):.3f} p90 "
          f"{np.percentile(rng, 90):.3f} | random median {np.median(ref_rng):.3f} "
          f"p90 {np.percentile(ref_rng, 90):.3f}")
    print(f"distinct position bands per batch: median {np.median(per_batch_bands):.0f} "
          f"p10 {np.percentile(per_batch_bands, 10):.0f} max {per_batch_bands.max()} "
          f"| single-band {100 * (per_batch_bands == 1).mean():.1f} %")
    print(f"low-group share: all-low batches {100 * (kb < a.thr).all(1).mean():.1f} % "
          f"| sample share {100 * (K < a.thr).mean():.1f} %")
    print("OK" if np.median(rng) < np.median(ref_rng) / 2 else "WARN: key spread not reduced")


if __name__ == "__main__":
    main()
