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
    ap.add_argument("--band", type=float, default=0.0,
                    help="key bandwidth in binades; 0 = contiguous sort-by-key (degenerate batches)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    K = np.load(a.keys)[: a.n]
    if K.size != a.n:
        raise SystemExit(f"keys file has {K.size} entries, need {a.n}")
    idx = np.arange(a.n)
    band = (idx * a.bands) // a.n
    order_sorted = idx[np.argsort(K, kind="stable")]
    key_sorted = K[order_sorted]
    if a.band > 0:
        # restrict each batch to one key band, so within-batch spread <= a.band binades
        bid = np.floor(key_sorted / a.band).astype(np.int64)
        run_end = np.empty(a.n, dtype=np.int64)
        end = a.n
        for i in range(a.n - 1, -1, -1):
            if i == a.n - 1 or bid[i] != bid[i + 1]:
                end = i + 1
            run_end[i] = end
    else:
        run_end = np.full(a.n, a.n, dtype=np.int64)

    used = np.zeros(a.n, dtype=bool)
    batches = []
    ptr = 0
    nb = a.n // a.bs
    if a.band > 0:
        # Interleave across each whole band: with nb_b batches in a band, batch k takes
        # samples k, k+nb_b, ... so its members span the band's key range. A short band
        # remainder is carried into the next band so every batch is exactly bs long.
        start = 0
        carry = np.empty(0, dtype=np.int64)
        while start < a.n:
            end = int(run_end[start])
            grp = np.concatenate([carry, order_sorted[start:end]])
            nb_b = grp.size // a.bs
            for k in range(nb_b):
                batches.append(grp[k::nb_b][: a.bs].tolist())
            carry = grp[nb_b * a.bs:]
            start = end
        if carry.size:
            raise SystemExit(f"{carry.size} samples left over in band mode")
        nb = len(batches)
    else:
        for _ in range(nb):
            # advance to the next unused sample in key order
            while ptr < a.n and used[order_sorted[ptr]]:
                ptr += 1
            if ptr >= a.n:
                break
            stop = min(a.n, ptr + a.window, int(run_end[ptr]))
            window = order_sorted[ptr: max(stop, ptr + a.bs)]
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
