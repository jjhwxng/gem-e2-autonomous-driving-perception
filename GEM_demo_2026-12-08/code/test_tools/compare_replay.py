#!/usr/bin/env python3
"""Compares the live node (bag replayed in real time) with the offline run of the same bag.

    python3 compare_replay.py --bag <bag folder> --reference <frames.csv of run_on_bag.py> --node <CSV log of lane_follow_node.py>

Images are matched by their camera timestamp. The live node skips an image when
it is still busy with the previous one, so small differences are expected.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rosbag_reader import Bag  # noqa: E402

IMAGE_TOPIC = "/zed/zed_node/rgb/image_rect_color"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bag", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--node", required=True)
    parser.add_argument("--until", type=float, default=1e9, help="only the first so many seconds of the bag")
    args = parser.parse_args()

    bag = Bag(args.bag)
    stamps = bag.header_stamps(IMAGE_TOPIC)
    with open(args.reference, newline="") as f:
        ref = {round(stamps[int(r["frame"])], 3): r for r in csv.DictReader(f)}
    with open(args.node, newline="") as f:
        node = [r for r in csv.DictReader(f) if float(r["image_stamp"]) - stamps[0] <= args.until]

    pairs = [(ref[round(float(r["image_stamp"]), 3)], r) for r in node if round(float(r["image_stamp"]), 3) in ref]
    t = np.array([float(n["image_stamp"]) for _, n in pairs])
    span = t.max() - t.min()
    in_span = sum(1 for s in stamps if t.min() <= s <= t.max())
    print(f"bag images in the replayed stretch: {in_span} over {span:.1f} s; processed live: {len(node)} ({100.0 * len(node) / in_span:.1f}%), matched {len(pairs)}")
    gaps = np.diff(t)
    print(f"time between processed images: median {1000 * np.median(gaps):.0f} ms, 95% below {1000 * np.percentile(gaps, 95):.0f} ms, longest {1000 * gaps.max():.0f} ms")
    ms = np.array([float(n["proc_ms"]) for _, n in pairs])
    print(f"processing per image: mean {ms.mean():.1f} ms, 95% below {np.percentile(ms, 95):.1f} ms, longest {ms.max():.0f} ms")

    ref_usable = np.array([r["steer_command_deg"] != "" and (r["seen"] == "1" or int(r["held_frames"]) > 0) for r, _ in pairs])
    node_usable = np.array([n["lane_seen"] == "1" or n["lane_held"] == "1" for _, n in pairs])
    print(f"lane usable: offline {100.0 * ref_usable.mean():.1f}%, live {100.0 * node_usable.mean():.1f}%, same answer in {100.0 * (ref_usable == node_usable).mean():.1f}% of images")
    both = ref_usable & node_usable
    a = np.array([float(r["steer_command_deg"]) for (r, _), ok in zip(pairs, both) if ok])
    b = np.array([float(n["steer_command_deg"]) for (_, n), ok in zip(pairs, both) if ok])
    d = b - a
    print(f"front-wheel steering command, live minus offline ({len(d)} images): mean {d.mean():+.2f} deg, rms {np.sqrt((d ** 2).mean()):.2f} deg, "
          f"95% within {np.percentile(np.abs(d), 95):.2f} deg, largest {np.abs(d).max():.2f} deg, correlation {np.corrcoef(a, b)[0, 1]:.4f}")
    worst = np.argsort(-np.abs(d))[:5]
    tb = t[both]
    print("largest differences at (seconds into the stretch, offline, live):", ", ".join(f"{tb[i] - t.min():.1f} s {a[i]:+.1f} {b[i]:+.1f}" for i in worst))


if __name__ == "__main__":
    main()
