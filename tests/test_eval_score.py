import copy
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lp_eval.score import score_pins  # noqa: E402
from lp_sim.gt_export import build_gt  # noqa: E402
from lp_sim.worlds import build_world  # noqa: E402


def _pin(gt_ladder, dx=0.0, dy=0.0):
    return {
        "tag": "LAD-test",
        "type": gt_ladder["type"],
        "pose": {
            "x": gt_ladder["pose"]["x"] + dx,
            "y": gt_ladder["pose"]["y"] + dy,
            "z": 0.0,
            "yaw": gt_ladder["pose"]["yaw"],
        },
    }


def test_score_pins_reports_recall_and_mean_match_error():
    gt = build_gt(build_world("room-4", 0), sha="test")
    pins = [_pin(gt["ladders"][0], 0.1, 0.1), _pin(gt["ladders"][1], 0.0, 0.2)]

    score = score_pins(pins, gt, match_radius_m=0.3)

    assert score.recall == 0.5
    assert abs(score.pin_error_m - (0.1414213562 + 0.2) / 2) < 1e-9
    assert score.matched == 2
    assert score.gt_count == 4
    assert math.isclose(score.pin_error_max_m, 0.2)


def test_score_pins_matches_one_to_one_and_does_not_cross_match_types():
    gt = build_gt(build_world("room-4", 0), sha="test")
    wrong_type = copy.deepcopy(_pin(gt["ladders"][0]))
    wrong_type["type"] = "extension" if gt["ladders"][0]["type"] != "extension" else "leaning"
    duplicate = _pin(gt["ladders"][1])

    score = score_pins([duplicate, _pin(gt["ladders"][1])], gt, match_radius_m=0.3)
    score_wrong_type = score_pins([wrong_type], gt, match_radius_m=0.3)

    assert score.matched == 1
    assert score.recall == 0.25
    assert score_wrong_type.matched == 0
    assert score_wrong_type.pin_error_m is None


def test_score_serializes_gate_values():
    gt = build_gt(build_world("room-4", 0), sha="test")
    score = score_pins([_pin(ladder) for ladder in gt["ladders"]], gt)

    report = score.as_dict()

    assert report["recall_gate"] is True
    assert report["pin_error_gate"] is True
    assert report["pin_error_m"] == 0.0


def test_empty_ground_truth_does_not_pass_recall_or_error_gate():
    score = score_pins([], {"ladders": []})

    assert score.recall is None
    assert score.recall_gate is False
    assert score.pin_error_gate is False


def test_score_gates_use_recall_inclusive_and_pin_error_strict_boundaries():
    gt = {
        "ladders": [
            {
                "is_ladder": True,
                "type": "a_frame",
                "pose": {"x": float(index), "y": 0.0},
            }
            for index in range(20)
        ]
    }
    nineteen = [
        {"type": "a_frame", "pose": {"x": float(index), "y": 0.0}}
        for index in range(19)
    ]
    exact_threshold = [*nineteen, {"type": "a_frame", "pose": {"x": 0.299999, "y": 0.0}}]
    below_recall = score_pins(nineteen[:18], gt)
    recall_boundary = score_pins(nineteen, gt)
    pin_error_boundary = score_pins(exact_threshold[:1], gt)

    assert recall_boundary.recall == 0.95 and recall_boundary.recall_gate is True
    assert below_recall.recall == 0.9 and below_recall.recall_gate is False
    assert pin_error_boundary.pin_error_m == 0.0 and pin_error_boundary.pin_error_gate is True

    one_at_error_boundary = score_pins(
        [{"type": "a_frame", "pose": {"x": 0.3, "y": 0.0}}],
        gt,
        match_radius_m=0.3,
    )
    assert one_at_error_boundary.pin_error_m >= 0.3
    assert one_at_error_boundary.pin_error_gate is False


def test_duplicate_pins_cannot_match_same_ground_truth_ladder_twice():
    gt = {
        "ladders": [
            {"is_ladder": True, "type": "leaning", "pose": {"x": 4.0, "y": 5.0}}
        ]
    }
    pins = [
        {"type": "leaning", "pose": {"x": 4.01, "y": 5.0}},
        {"type": "leaning", "pose": {"x": 3.99, "y": 5.0}},
    ]

    score = score_pins(pins, gt)

    assert score.matched == 1
    assert score.unmatched_predictions == 1
    assert score.recall == 1.0


def test_score_pins_checks_reid_consistency_and_distinct_view_revisits():
    gt = {
        "ladders": [
            {
                "is_ladder": True,
                "type": "leaning",
                "pose": {"x": 4.0, "y": 5.0},
            }
        ]
    }
    pins = [{"tag": "LAD-001", "type": "ladder", "pose": {"x": 4.01, "y": 5.0}}]
    sightings = [
        {"tag": "LAD-001", "pose": {"x": 4.01, "y": 5.0}, "viewpoint": [0, 0]},
        {"tag": "LAD-001", "pose": {"x": 4.02, "y": 5.0}, "viewpoint": [2, 0]},
    ]

    score = score_pins(pins, gt, sightings=sightings)

    assert score.recall == 1.0
    assert score.reid_consistent is True
    assert score.revisit_counts == {"GT-001": 1}
    assert score.reid_gate is True


def test_score_pins_rejects_identity_split_between_sightings():
    gt = {
        "ladders": [
            {
                "gt_id": "GT-42",
                "is_ladder": True,
                "type": "a_frame",
                "pose": {"x": 1.0, "y": 1.0},
            }
        ]
    }
    pins = [
        {"tag": "LAD-001", "type": "ladder", "pose": {"x": 1.0, "y": 1.0}},
        {"tag": "LAD-002", "type": "ladder", "pose": {"x": 1.1, "y": 1.0}},
    ]
    sightings = [
        {"tag": "LAD-001", "pose": {"x": 1.0, "y": 1.0}},
        {"tag": "LAD-002", "pose": {"x": 1.05, "y": 1.0}},
    ]

    score = score_pins(pins, gt, sightings=sightings)

    assert score.reid_consistent is False
    assert score.reid_gate is False
    assert score.as_dict()["gt_tag_sets"]["GT-42"] == ["LAD-001", "LAD-002"]


def test_scored_foreground_ladders_do_not_publish_background_duplicates(tmp_path):
    import json

    import numpy as np

    from lp_perception.observer import LadderObserver

    tests = Path(__file__).parent
    gt = json.loads((tests.parent / "docs/worlds/room-4-seed0-gt.json").read_text())
    gt["ladders"] = [ladder for ladder in gt["ladders"] if ladder["gt_id"] in ("GT-001", "GT-002")]
    observer = LadderObserver(lambda *_: [], tmp_path / "memory.sqlite", out_path=tmp_path / "ladders.json")
    for frame in (38, 74):
        with np.load(tests / "fixtures" / f"perception_wall_crop_{frame:06}.npz", allow_pickle=False) as snap:
            detections = json.loads(str(snap["detections"].item()))
            for _ in range(2):
                observer.process(
                    snap["rgb_shape"], snap["rgb_K"], snap["depth"], snap["depth_K"],
                    snap["lidar"], snap["pose"], snap["lidar_pose"], detections,
                )
    # An additional repeatable detector box covers a wall corner, not a ladder.
    corner = np.array([
        (x, y, z)
        for x, y in [(5.0, y) for y in np.linspace(-2.0, 1.8, 24)]
        + [(x, 1.8) for x in np.linspace(4.4, 5.0, 5)]
        for z in np.linspace(0.2, 2.8, 16)
    ])
    intrinsics = np.array([[300., 0., 320.], [0., 300., 240.], [0., 0., 1.]])
    pose = (0., 0., 0.)
    lidar = observer._transform(corner, np.linalg.inv(
        observer._base_to_world(pose, observer.base_z_m) @ observer.lidar_in_base
    ))
    box = {"box_xyxy": [0, 0, 640, 480], "confidence": 0.6}
    for _ in range(2):
        observer.process((480, 640), intrinsics, None, None, lidar, pose, pose, [box])

    document = observer.document()
    score = score_pins(document["ladders"], gt, sightings=document["sightings"])
    assert score.matched == 2
    assert score.unmatched_predictions == 0
    assert score.reid_consistent


def _two_ladder_gt():
    return {
        "ladders": [
            {"is_ladder": True, "type": "a_frame", "pose": {"x": 0.0, "y": 0.0}},
            {"is_ladder": True, "type": "a_frame", "pose": {"x": 5.0, "y": 0.0}},
        ]
    }


def _rpin(tag, x):
    return {"tag": tag, "type": "ladder", "pose": {"x": x, "y": 0.0}}


def _rsight(tag, x):
    return {"tag": tag, "pose": {"x": x, "y": 0.0}}


def test_reid_gate_accepts_distinct_aligned_tags():
    score = score_pins(
        [_rpin("A", 0.0), _rpin("B", 5.0)],
        _two_ladder_gt(),
        sightings=[_rsight("A", 0.0), _rsight("B", 5.0)],
    )
    assert score.reid_gate is True


def test_reid_gate_rejects_merged_identities():
    score = score_pins(
        [_rpin("A", 0.0), _rpin("A", 5.0)],
        _two_ladder_gt(),
        sightings=[_rsight("A", 0.0), _rsight("A", 5.0)],
    )
    assert score.reid_gate is False


def test_extra_pin_needs_its_own_nonblank_registry_identity():
    sightings = [_rsight("A", 0.0), _rsight("B", 5.0)]
    for tag, valid in (("C", True), (" A ", False), (" ", False), (None, False)):
        pins = [_rpin("A", 0.0), _rpin("B", 5.0), _rpin(tag, 10.0)]
        score = score_pins(pins, _two_ladder_gt(), sightings=sightings)
        assert score.matched == 2 and score.unmatched_predictions == 1
        assert score.reid_consistent is valid, tag
        assert score_pins(pins, _two_ladder_gt()).reid_consistent is None


def test_reid_gate_rejects_swapped_ids_between_sightings_and_pins():
    score = score_pins(
        [_rpin("B", 0.0), _rpin("A", 5.0)],
        _two_ladder_gt(),
        sightings=[_rsight("A", 0.0), _rsight("B", 5.0)],
    )
    assert score.reid_gate is False


def test_reid_gate_rejects_missing_tags_or_unmatched_rpin():
    gt = _two_ladder_gt()
    assert score_pins(
        [_rpin("A", 0.0), _rpin("B", 5.0)], gt, sightings=[_rsight("A", 0.0), _rsight(None, 5.0)]
    ).reid_gate is False
    assert score_pins(
        [_rpin("A", 0.0), {"type": "ladder", "pose": {"x": 5.0, "y": 0.0}}],
        gt,
        sightings=[_rsight("A", 0.0), _rsight("B", 5.0)],
    ).reid_gate is False
    assert score_pins([_rpin("A", 0.0)], gt, sightings=[_rsight("A", 0.0), _rsight("B", 5.0)]).reid_gate is False
