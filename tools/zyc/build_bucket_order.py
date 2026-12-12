#!/usr/bin/env python3
"""Build a key-bucketed training order that also spreads each batch across stream positions.

Why: the per-sample amax key correlates with stream position (corr ~ -0.5), so a naive
sort-by-key makes batches position-homogeneous and confounds "same amax" with "same corpus
region". This builder fills every batch of BS with samples from as many distinct position
bands as the local key window allows.

usage: build_bucket_order.py --keys keys.npy --n 384000 --out order.npy [--bs 12] [--bands 12]
"""
import argparse
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", required=True)
    ap.add_argument("--n", type=int, required=True, help="stream prefix length")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=12)
    ap.add_argument("--bands", type=int, default=12)
    ap.add_argument("--window", type=int, default=240,
                    help="how many sorted samples to scan when filling one batch")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    K = np.load(a.keys)[: a.n]
    if K.size != a.n:
        raise SystemExit(f"keys file has {K.size} entries, need {a.n}")
    idx = np.arange(a.n)
    band = (idx * a.bands) // a.n
    order_sorted = idx[np.argsort(K, kind="stable")]

    used = np.zeros(a.n, dtype=bool)
    batches = []
    ptr = 0
    nb = a.n // a.bs
    for _ in range(nb):
        # advance to the next unused sample in key order
        while ptr < a.n and used[order_sorted[ptr]]:
            ptr += 1
        if ptr >= a.n:
            break
        window = order_sorted[ptr: ptr + a.window]
        picked = []
        seen_band = set()
        rest = []
        for j in window:
            if used[j]:
                continue
            b = band[j]
            if b not in seen_band and len(picked) < a.bs:
                picked.append(j)
                seen_band.add(b)
            else:
                rest.append(j)
        if len(picked) < a.bs:
            for j in rest:
                picked.append(j)
                if len(picked) == a.bs:
                    break
        if len(picked) < a.bs:
            extra = order_sorted[ptr: ptr + a.window * 4]
            for j in extra:
                if not used[j] and j not in picked:
                    picked.append(j)
                    if len(picked) == a.bs:
                        break
        used[picked] = True
        batches.append(picked)

    order = np.array(batches, dtype=np.int64).reshape(-1)
    if order.size != nb * a.bs or not np.array_equal(np.sort(order), np.arange(nb * a.bs)):
        raise SystemExit("builder failed to produce a permutation")
    perm = np.random.default_rng(a.seed).permutation(nb)
    order = order.reshape(nb, a.bs)[perm].reshape(-1)
    np.save(a.out, order.astype(np.int32))

    kb = K[order].reshape(-1, a.bs)
    rng = kb.max(1) - kb.min(1)
    nb_per_batch = np.array([len(set(band[order[i * a.bs:(i + 1) * a.bs]])) for i in range(nb)])
    print(f"batches {nb}  within-batch key range: median {np.median(rng):.3f} "
          f"p90 {np.percentile(rng, 90):.3f}")
    print(f"distinct position bands per batch: median {np.median(nb_per_batch):.0f} "
          f"p10 {np.percentile(nb_per_batch, 10):.0f} max {nb_per_batch.max()}")
    print(f"single-band batches: {100 * (nb_per_batch == 1).mean():.1f} %")
    print(f"low-group share in prefix: {100 * (K < -2.43).mean():.1f} %")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
