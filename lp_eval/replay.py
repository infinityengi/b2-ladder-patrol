"""Replay saved B2 snapshots through the observer and score the resulting pins."""
from __future__ import annotations

import argparse
import json
import math
import tempfile
from pathlib import Path

import numpy as np

from lp_eval.score import score_pins
from lp_perception.observer import LadderObserver


def nearest_ground_truth(prediction: dict, ground_truth: dict) -> tuple[float, str]:
    x = float(prediction["pose"]["x"])
    y = float(prediction["pose"]["y"])
    candidates = []
    for index, ladder in enumerate(ground_truth["ladders"]):
        if not ladder.get("is_ladder"):
            continue
        tag = ladder.get("gt_id") or f"GT-{index + 1:03d}"
        error = math.hypot(x - float(ladder["pose"]["x"]), y - float(ladder["pose"]["y"]))
        candidates.append((error, tag))
    if not candidates:
        raise ValueError("ground truth contains no ladders")
    return min(candidates)


def replay(snapshot_dir: Path, prior_path: Path, ground_truth_path: Path) -> dict:
    """Replay saved sensor frames; use ground truth only for offline scoring."""
    prior = json.loads(prior_path.read_text())
    ground_truth = json.loads(ground_truth_path.read_text())
    snapshots = sorted(snapshot_dir.glob("snap_*.npz"))
    if not snapshots:
        raise ValueError(f"no snapshots under {snapshot_dir}")

    with tempfile.TemporaryDirectory(prefix="bp-m3-4-replay-") as temporary:
        output = Path(temporary)
        observer = LadderObserver(
            lambda *_: [],
            output / "memory.sqlite",
            out_path=output / "ladders.json",
        )
        for snapshot_path in snapshots:
            with np.load(snapshot_path, allow_pickle=False) as snapshot:
                observer.process(
                    tuple(int(value) for value in snapshot["rgb_shape"]),
                    snapshot["rgb_K"],
                    snapshot["depth"],
                    snapshot["depth_K"],
                    snapshot["lidar"],
                    tuple(float(value) for value in snapshot["pose"]),
                    tuple(float(value) for value in snapshot["lidar_pose"]),
                    json.loads(str(snapshot["detections"].item())),
                )

        document = observer.document()
        replay_pins = {record["tag"]: record for record in document["ladders"]}
        pin_rows = []
        for tag, prediction in sorted(replay_pins.items()):
            replay_error, nearest_tag = nearest_ground_truth(prediction, ground_truth)
            pin_rows.append(
                {
                    "tag": tag,
                    "nearest_gt": nearest_tag,
                    "replay_error_m": replay_error,
                    "replay_pin": [
                        prediction["pose"]["x"],
                        prediction["pose"]["y"],
                    ],
                }
            )

        tracks = []
        for record in observer.registry.all():
            track = observer.tracks[record.tag]
            tracks.append(
                {
                    "tag": record.tag,
                    "observations": record.observations,
                    "voxel_points": len(track.points()),
                    "published": record.observations >= 2,
                }
            )

        prior_score = score_pins(
            prior["ladders"], ground_truth, sightings=prior["sightings"]
        ).as_dict()
        replay_score = score_pins(
            document["ladders"], ground_truth, sightings=document["sightings"]
        ).as_dict()
        return {
            "schema": "lp.bp-m3-4.snapshot-replay/v2",
            "ground_truth_used_for": "offline scoring only",
            "snapshot_count": len(snapshots),
            "accepted_sighting_count": len(document["sightings"]),
            "registry_count": len(observer.registry.all()),
            "published_count": len(document["ladders"]),
            "pins": pin_rows,
            "prior_score": prior_score,
            "replay_score": replay_score,
            "tracks": tracks,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshots", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    payload = replay(args.snapshots, args.prior, args.ground_truth)
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
