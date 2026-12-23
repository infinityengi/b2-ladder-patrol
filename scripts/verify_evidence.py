"""Re-score the released numerical observations, without a detector or simulator."""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

from lp_eval.score import PinScore, score_pins
from lp_mapping.finalize import REID_FAILURE, gate_failures, ladder_gate_failures

ARCHIVED_REID_FAILURE = "a ground-truth ladder mapped to zero or multiple registry tags"


def _iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    area = sum((x[2] - x[0]) * (x[3] - x[1]) for x in (a, b))
    return intersection / (area - intersection) if intersection else 0.0


def box_hits(predictions, truth, threshold=0.5):
    """Count one-to-one matches, highest intersection over union first."""
    pairs = [(_iou(a, b), i, j)
             for i, a in enumerate(predictions) for j, b in enumerate(truth)]
    used, matched = set(), set()
    for overlap, i, j in sorted(pairs, reverse=True):
        if overlap < threshold:
            break
        if i not in used and j not in matched:
            used.add(i)
            matched.add(j)
    return len(matched)


def _count_boxes(frames):
    counts = {"frames": len(frames), "annotated": sum(len(f["truth"]) for f in frames)}
    for profile in ("baseline", "option_a"):
        counts[profile] = {
            "matched": sum(box_hits(f[profile], f["truth"]) for f in frames),
            "predicted": sum(len(f[profile]) for f in frames),
        }
    return counts


def _check_boxes(root):
    frames = json.loads((root / "public-boxes.json").read_text())
    report = json.loads((root / "real-detection.json").read_text())
    keys = {(frame["bag"], frame["offset_ns"]) for frame in frames}
    selection = {bag: row["frames"] for bag, row in report["recordings"].items()}
    if len(keys) != len(frames) or Counter(f["bag"] for f in frames) != selection:
        raise ValueError("Unexpected public frame selection")
    if report["iou_threshold"] != 0.5:
        raise ValueError("Changed matching threshold")
    for bag, expected in [*report["recordings"].items(), ("total", report["total"])]:
        if _count_boxes([f for f in frames if bag in (f["bag"], "total")]) != expected:
            raise ValueError(f"Public box counts differ for {bag}")
    total = report["total"]
    print(f"{len(frames)} reviewed frames from {len(selection)} recordings")
    for profile in ("baseline", "option_a"):
        hits, predicted = total[profile]["matched"], total[profile]["predicted"]
        print(f"{profile}: {hits}/{total['annotated']} boxes matched, "
              f"{hits}/{predicted} predictions correct")


def _check_outcome(trial, motion, scores):
    seed = trial["seed"]
    for field in ("path_length_m", "detector_calls", "loop_stop_reason", "collisions", "fell"):
        if trial[field] != motion[field]:
            raise ValueError(f"seed{seed}: {field} differs from the recorded motion")
    failures = gate_failures(dict(motion, coverage_pct=trial["coverage_pct"]))
    failures.extend(ladder_gate_failures(scores))
    # The original series used a narrower identity check and diagnostic.
    recorded = [REID_FAILURE if f == ARCHIVED_REID_FAILURE else f for f in trial["gate_failures"]]
    if failures != recorded or trial["exit"] != int(bool(failures)):
        raise ValueError(f"seed{seed}: gates or exit differ from the trial record")
    if (not failures) != (seed == 1):
        raise ValueError(f"seed{seed}: expected only seed 1 to pass the archived series")


def verify(root: Path) -> list[PinScore]:
    trials = json.loads((root / "room-trials.json").read_text())["trials"]
    if [row["seed"] for row in trials] != list(range(5)):
        raise ValueError("Expected five room trials in seed order")
    scores = []
    for trial in trials:
        seed = f"seed{trial['seed']}"
        data = json.loads((root / "room4" / f"{seed}.json").read_text())
        expected = json.loads((root / f"{seed}-scores.json").read_text())
        cells = data["cells"]
        coverage = round(100 * cells["known_cells"] / cells["reachable_cells"], 2)
        camera = 100 * cells["camera_viewed_obstacle_cells"] / cells["camera_obstacle_cells"]
        if (trial["run"] != data["run"] or coverage != trial["coverage_pct"]
                or not math.isclose(camera, trial["camera_view_coverage_pct"])):
            raise ValueError(f"{seed}: run or cell counts differ")
        score = score_pins(data["predictions"], {"ladders": data["reference"]},
                           sightings=data["sightings"])
        gaps = sorted(tag for tag, count in score.revisit_counts.items() if count < 1)
        actual = dict(score.as_dict(), world=trial["world"], seed=trial["seed"], revisit_gaps=gaps)
        for key, value in actual.items():
            other = expected[key]
            if isinstance(value, float) and math.isclose(value, other, abs_tol=1e-12):
                continue
            if value != other:
                raise ValueError(f"{seed}: {key} differs from the archived score")
        _check_outcome(trial, data["motion"], actual)
        scores.append(score)
        print(f"{seed}: {score.matched}/{score.gt_count} references, "
              f"{score.matched}/{score.prediction_count} pins, {coverage:.2f}% mapped, "
              f"{'failed' if trial['exit'] else 'passed'}")
    _check_boxes(root)
    return scores


if __name__ == "__main__":
    verify(Path(__file__).resolve().parents[1] / "evidence")
