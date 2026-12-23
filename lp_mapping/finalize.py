#!/usr/bin/env python3
"""Merge simulation safety fields into dependency-light exploration metrics."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from lp_eval.score import score_pins
from lp_mapping.io import atomic_replace


MIN_PATH_M = 15.0
MIN_COVERAGE_PCT = 80.0
REID_FAILURE = "ladder sightings and exported pins lack consistent, distinct registry tags"


def gate_failures(metrics: dict, min_path_m: float = MIN_PATH_M) -> list[str]:
    failures = []
    stop_reason = metrics.get("loop_stop_reason")
    if stop_reason == "ros_shutdown":
        failures.append("exploration interrupted by ROS shutdown")
    elif stop_reason is not None and stop_reason != "deadline":
        failures.append(f"exploration ended without reaching deadline: {stop_reason}")
    terminal = metrics.get("terminal_frontier_non_success") or {}
    if terminal:
        failures.extend(
            f"terminal frontier non-success: {reason}"
            for reason in sorted(terminal)
            if terminal.get(reason)
        )
    path = metrics.get("path_length_m")
    if path is None or float(path) < min_path_m:
        failures.append(f"path_length_m {path} < {min_path_m}")
    coverage = metrics.get("coverage_pct")
    if coverage is None or float(coverage) < MIN_COVERAGE_PCT:
        failures.append(f"coverage_pct {coverage} < {MIN_COVERAGE_PCT}")
    if metrics.get("collisions"):
        failures.append(f"footprint collisions {metrics['collisions']} != 0")
    if metrics.get("fell"):
        failures.append("fell")
    return failures


def ladder_gate_failures(scores: dict) -> list[str]:
    failures = []
    if not scores["recall_gate"]:
        failures.append(f"recall {scores['recall']} < 0.95")
    if not scores["pin_error_gate"]:
        failures.append(f"mean pin error {scores['pin_error_m']} is not < 0.3 m")
    if not scores["reid_gate"]:
        failures.append(REID_FAILURE)
    if scores["revisit_gaps"]:
        failures.append(
            "ground-truth ladders without a distinct viewpoint revisit: "
            + ", ".join(scores["revisit_gaps"])
        )
    return failures


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    args = parser.parse_args(argv)
    out = Path(args.out)
    explore_path = out / "explore_metrics.json"
    explore = json.loads(explore_path.read_text())
    sim = json.loads((out / "metrics.json").read_text())
    explore.update(
        fell=bool(sim.get("fell")),
        sim_near_misses_disc_0p5=sim.get("collisions"),
        sim_wall_s=sim.get("wall_s"),
        walked_m=sim.get("walked_m"),
    )
    failures = gate_failures(explore, float(os.environ.get("LP_MIN_PATH_M", MIN_PATH_M)))
    ladders_path = out / "ladders.json"
    scores_path = out / "scores.json"
    if ladders_path.is_file():
        ladders = json.loads(ladders_path.read_text())
        gt_path = out / f"world-{explore.get('world')}-seed{explore.get('seed')}" / "gt.json"
        ground_truth = json.loads(gt_path.read_text())
        score = score_pins(
            ladders.get("ladders", []),
            ground_truth,
            sightings=ladders.get("sightings", []),
        )
        scores = score.as_dict()
        scores["world"] = explore.get("world")
        scores["seed"] = explore.get("seed")
        scores["revisit_gaps"] = sorted(
            gt_id for gt_id, count in scores["revisit_counts"].items() if count < 1
        )
        atomic_replace(scores_path, json.dumps(scores, indent=2, sort_keys=True) + "\n")
        failures.extend(ladder_gate_failures(scores))
    elif os.environ.get("LP_REQUIRE_LADDER_GATES") == "1":
        failures.append("ladders.json is missing")
    explore["gate_failures"] = failures
    atomic_replace(explore_path, json.dumps(explore, indent=2, sort_keys=True) + "\n")
    for failure in failures:
        print(f"GATE FAIL: {failure}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
