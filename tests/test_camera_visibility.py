import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lp_eval.visibility import CameraDiagnosis, visible_world_points  # noqa: E402


GT = {
    "size": [12.0, 9.0],
    "ladders": [
        {
            "gt_id": "GT-001",
            "type": "a_frame",
            "pose": {"x": 0.0, "y": 0.0, "z": 0.0},
            "footprint": [[-0.3, -0.5], [0.3, -0.5], [0.3, 0.5], [-0.3, 0.5]],
            "height_m": 2.0,
        },
        {
            "gt_id": "GT-002",
            "type": "platform",
            "pose": {"x": 0.0, "y": 3.0, "z": 0.0},
            "footprint": [[-0.3, 2.5], [0.3, 2.5], [0.3, 3.5], [-0.3, 3.5]],
            "height_m": 2.0,
        },
    ],
}


def test_visible_world_points_rejects_points_behind_or_outside_frustum():
    points = [(2.0, 0.0, 0.0), (2.0, 100.0, 0.0), (-1.0, 0.0, 0.0)]
    K = (500.0, 500.0, 320.0, 240.0)

    visible = visible_world_points(
        points, (0.0, 0.0, 0.0), camera_z=0.7, camera_forward=0.0,
        camera_K=K, width=640, height=480, max_range_m=6.0,
    )

    assert visible == [(2.0, 0.0, 0.0)]


def test_diagnosis_marks_ladder_visible_when_multiple_vertices_enter_camera():
    diagnosis = CameraDiagnosis(
        GT,
        camera_K=(500.0, 500.0, 320.0, 240.0),
        width=640,
        height=480,
        camera_forward=0.0,
        camera_z=0.7,
        max_range_m=6.0,
        min_visible_points=2,
    )
    diagnosis.observe([(10.0, 0.0, 0.0), ( -2.0, 0.0, 0.0)])

    report = diagnosis.report()

    assert report["GT-001"]["visible"] is True
    assert report["GT-001"]["closest_visible_m"] == 1.772
    assert report["GT-002"]["visible"] is False


def test_report_serializes_only_visibility_diagnosis_not_detector_truth(tmp_path):
    diagnosis = CameraDiagnosis(
        GT, (500.0, 500.0, 320.0, 240.0), 640, 480,
        camera_forward=0.0, camera_z=0.7,
    )
    path = tmp_path / "camera_diagnosis.json"
    path.write_text(json.dumps(diagnosis.report()))

    assert "visible" in path.read_text()
    assert "detected" not in path.read_text()
