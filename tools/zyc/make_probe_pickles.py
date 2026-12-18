#!/usr/bin/env python3
"""Build the same-segment and same-log probe pickles.

The original pickle has one entry per segment.  For the probe:
  same_segment.pkl : 12 copies of one segment (same scene, different anchors)
  same_log.pkl     : 12 different segments from one log, one entry each

The copies get distinct segment_id suffixes so the dataset's per-scene offset
bookkeeping does not merge them.  The original IDs are written to meta.json.
"""

import argparse
import json
import os
import pickle


def log_id(seg):
    return str(seg["segment_id"]).rsplit("_seg_", 1)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-frames", type=int, default=200)
    args = ap.parse_args()

    with open(args.data, "rb") as f:
        data = pickle.load(f)
    print("loaded", len(data), "segments")

    os.makedirs(args.out, exist_ok=True)

    # same segment: one long segment, 12 independent dataset entries
    base = None
    for seg in data:
        if len(seg.get("action", [])) >= args.min_frames:
            base = seg
            break
    if base is None:
        raise SystemExit("no segment with >= %d frames" % args.min_frames)
    same_seg = []
    n = min(len(base.get("action", [])),
            len(base.get("image", [])),
            len(base.get("text", [])))
    for i in range(12):
        # Different temporal sub-ranges of the same segment.  Twelve identical
        # copies collapse onto the same anchor and make every sample's amax
        # equal; the sliced copies force twelve different windows.
        start = i * 2
        s = {
            "segment_id": "%s_probe%02d" % (base["segment_id"], i),
            "image": base["image"][start:],
            "action": base["action"][start:],
            "text": base["text"][start:],
        }
        same_seg.append(s)
    with open(os.path.join(args.out, "same_segment.pkl"), "wb") as f:
        pickle.dump(same_seg, f, protocol=4)

    # same log: 12 distinct segments from one log
    groups = {}
    for seg in data:
        groups.setdefault(log_id(seg), []).append(seg)
    chosen_log = None
    for lid, segs in groups.items():
        if len(segs) >= 12:
            chosen_log = lid
            break
    if chosen_log is None:
        raise SystemExit("no log with >= 12 segments")
    same_log = groups[chosen_log][:12]
    with open(os.path.join(args.out, "same_log.pkl"), "wb") as f:
        pickle.dump(same_log, f, protocol=4)

    meta = {
        "source": args.data,
        "same_segment": {
            "base_segment_id": base["segment_id"],
            "frames": len(base.get("action", [])),
            "slices": [i * 2 for i in range(12)],
            "copies": [s["segment_id"] for s in same_seg],
        },
        "same_log": {
            "log": chosen_log,
            "segments": [s["segment_id"] for s in same_log],
        },
    }
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
