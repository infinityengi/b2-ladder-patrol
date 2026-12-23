import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lp_eval import replay as replay_observer  # noqa: E402


def test_replay_does_not_assume_identical_tags_indicate_identical_ladders(tmp_path, monkeypatch):
    class Observer:
        def __init__(self, *args, **kwargs):
            self.registry = self
            self.tracks = {}

        def process(self, *args):
            pass

        def document(self):
            return {
                "ladders": [
                    {"tag": "LAD-001", "pose": {"x": 1.0, "y": 0.0}},
                    {"tag": "LAD-009", "pose": {"x": 0.1, "y": 0.0}},
                ],
                "sightings": [],
            }

        def all(self):
            return []

    monkeypatch.setattr(replay_observer, "LadderObserver", Observer)
    snapshots = tmp_path / "snapshots"
    snapshots.mkdir()
    np.savez(
        snapshots / "snap_001.npz",
        rgb_shape=[1, 1, 3],
        rgb_K=np.eye(3),
        depth=np.zeros((1, 1)),
        depth_K=np.eye(3),
        lidar=np.zeros((0, 3)),
        pose=[0, 0, 0],
        lidar_pose=[0, 0, 0],
        detections="[]",
    )
    prior = tmp_path / "prior.json"
    prior.write_text(json.dumps({
        "ladders": [{"tag": "LAD-001", "pose": {"x": 0.0, "y": 0.0}}],
        "sightings": [],
    }))
    ground_truth = tmp_path / "gt.json"
    ground_truth.write_text(json.dumps({
        "ladders": [
            {"gt_id": "GT-001", "is_ladder": True, "pose": {"x": 0.0, "y": 0.0}},
            {"gt_id": "GT-002", "is_ladder": True, "pose": {"x": 1.0, "y": 0.0}},
        ],
    }))

    result = replay_observer.replay(snapshots, prior, ground_truth)

    assert result["prior_score"]["matched"] == 1
    assert result["replay_score"]["matched"] == 2
    assert {row["tag"] for row in result["pins"]} == {"LAD-001", "LAD-009"}
    assert all("improvement_m" not in row for row in result["pins"])
