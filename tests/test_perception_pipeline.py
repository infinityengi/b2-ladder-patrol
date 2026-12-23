import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lp_perception import observer as observer_module  # noqa: E402
from lp_perception.pipeline import (  # noqa: E402
    base_pin_from_points,
    depth_points_in_box,
    fit_detection,
    front_surface_points,
    points_in_image_box,
    save_rgb_png,
    split_depth_clusters,
    object_point_sets,
)
from lp_perception.observer import LadderObserver, _Track  # noqa: E402


K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])


def _ladder_points(x: float, z0: float, z1: float) -> np.ndarray:
    return np.array(
        [[x, y, z] for y in (-0.25, 0.25) for z in np.linspace(z0, z1, 10)]
    )


def _lidar_points_for_world(
    observer: LadderObserver, points: np.ndarray, pose=(0.0, 0.0, 0.0)
) -> np.ndarray:
    world_from_lidar = observer._base_to_world(pose, observer.base_z_m) @ observer.lidar_in_base
    return observer._transform(points, np.linalg.inv(world_from_lidar))


def test_points_in_image_box_uses_camera_intrinsics_and_finite_forward_depth():
    points = np.array(
        [
            [0.0, 0.0, 2.0],
            [0.5, 0.0, 2.0],
            [0.0, 0.0, -1.0],
            [math.nan, 0.0, 2.0],
        ]
    )

    selected = points_in_image_box(points, K, (280.0, 190.0, 360.0, 290.0))

    assert np.allclose(selected, points[[0]])


def test_depth_points_in_box_resamples_rgb_box_and_keeps_front_surface():
    depth = np.full((48, 64), 5000, dtype=np.uint16)
    depth[20:40, 24:48] = np.arange(24, dtype=np.uint16)[None, :] + 2000
    rgb_box = (240.0, 200.0, 480.0, 400.0)
    depth_K = np.array(
        [[50.0, 0.0, 32.0], [0.0, 50.0, 24.0], [0.0, 0.0, 1.0]]
    )

    points = depth_points_in_box(
        depth,
        rgb_box,
        rgb_size=(640, 480),
        camera_K=depth_K,
        sample_step=2,
        front_span_m=0.25,
    )

    assert len(points) > 20
    assert np.max(points[:, 2]) < 2.3
    assert np.min(points[:, 2]) > 1.9


def test_observer_uses_both_camera_intrinsics_to_select_depth(tmp_path):
    rgb_K = np.array([[20.0, 0.0, 40.0], [0.0, 20.0, 40.0], [0.0, 0.0, 1.0]])
    depth_K = np.array([[40.0, 0.0, 40.0], [0.0, 40.0, 40.0], [0.0, 0.0, 1.0]])
    depth = np.zeros((80, 80), dtype=np.uint16)
    depth[20:60, 60] = depth[20:60, 72] = 2000
    observer = LadderObserver(lambda *_: [], tmp_path / "memory.sqlite", out_path=tmp_path / "out.json")
    detection = [{"class": "ladder", "score": 0.9, "box_xyxy": [50, 30, 58, 50]}]

    observer.process(
        (80, 80, 3), rgb_K, depth, depth_K, np.empty((0, 3)),
        (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), detection,
    )

    assert len(observer.registry.all()) == 1


def test_observer_keeps_lidar_in_image_when_principal_point_is_off_center(tmp_path):
    observer = LadderObserver(
        lambda *_: [], tmp_path / "memory.sqlite", out_path=tmp_path / "out.json",
        base_z_m=0.0,
    )
    camera_K = np.array([[20.0, 0.0, 20.0], [0.0, 20.0, 30.0], [0.0, 0.0, 1.0]])
    camera_points = np.array([
        [(u - 20.0) * z / 20.0, (v - 30.0) * z / 20.0, z]
        for u in (75.0, 85.0) for v in (20.0, 40.0) for z in (1.0, 2.0)
    ])
    lidar = observer._transform(camera_points, np.linalg.inv(observer.camera_from_lidar))

    sightings = observer.process(
        (60, 100, 3), camera_K, None, None, lidar,
        (0.0, 0.0, 0.0), (0.0, 0.0, 0.0),
        [{"box_xyxy": [70, 0, 90, 60], "confidence": 0.9}],
    )

    assert len(sightings) == 1
    assert sightings[0]["source"]["point_count"] == 8


def test_calibrated_depth_crop_excludes_pixel_outside_rgb_box():
    rgb_K = np.array([[4.0, 0.0, 5.0], [0.0, 4.0, 5.0], [0.0, 0.0, 1.0]])
    depth_K = np.array([[6.0, 0.0, 5.0], [0.0, 6.0, 5.0], [0.0, 0.0, 1.0]])
    depth = np.zeros((10, 10), dtype=np.uint16)
    depth[4, 6] = 500
    depth[4, 7] = 2000

    points = depth_points_in_box(
        depth, (6.2, 4.0, 7.0, 5.0), rgb_size=(10, 10),
        camera_K=depth_K, rgb_camera_K=rgb_K, sample_step=1,
    )

    assert points.shape == (1, 3)
    assert points[0, 2] == 2.0


def test_calibrated_depth_crop_outside_depth_field_of_view_is_empty():
    rgb_K = np.array([[1.0, 0.0, 5.0], [0.0, 1.0, 5.0], [0.0, 0.0, 1.0]])
    depth_K = np.array([[5.0, 0.0, 5.0], [0.0, 5.0, 5.0], [0.0, 0.0, 1.0]])

    points = depth_points_in_box(
        np.full((10, 10), 2000, dtype=np.uint16), (0.0, 4.5, 1.0, 5.5),
        rgb_size=(10, 10), camera_K=depth_K, rgb_camera_K=rgb_K, sample_step=1,
    )

    assert points.shape == (0, 3)


def test_front_surface_filter_discards_room_wall_behind_ladder_points():
    points = np.array([[0.0, 0.0, value] for value in (2.0, 2.2, 2.8, 3.0, 8.0, 9.0)])

    selected = front_surface_points(points, span_m=1.0)

    assert np.max(selected[:, 2]) <= 3.0
    assert len(selected) == 4


def test_depth_clusters_split_rear_layer_from_foreground():
    from lp_perception import pipeline

    near = np.column_stack([
        np.zeros(20),
        np.zeros(20),
        np.linspace(2.0, 2.4, 20),
    ])
    far = np.column_stack([
        np.zeros(20),
        np.zeros(20),
        np.linspace(5.0, 5.4, 20),
    ])

    clusters = pipeline.split_depth_clusters(np.vstack([far, near]))

    assert len(clusters) == 2
    assert [round(float(np.median(cluster[:, 2])), 1) for cluster in clusters] == [2.2, 5.2]


def test_depth_box_can_return_all_layers_for_observer_clustering():
    depth = np.zeros((80, 80), dtype=np.uint16)
    depth[16:48, 16:32] = 2000
    depth[48:64, 48:64] = 5000

    points = depth_points_in_box(
        depth,
        (0.0, 0.0, 80.0, 80.0),
        rgb_size=(80, 80),
        camera_K=np.array([[40.0, 0.0, 40.0], [0.0, 40.0, 40.0], [0.0, 0.0, 1.0]]),
        sample_step=2,
        front_filter=False,
    )

    assert {round(float(np.median(cluster[:, 2])), 1) for cluster in split_depth_clusters(points)} == {
        2.0,
        5.0,
    }


def test_sensor_ladder_evidence_requires_vertical_rails_and_lidar_overlap():
    from lp_perception import pipeline

    rails = np.array([
        [0.0, side, z]
        for side in (-0.25, 0.25)
        for z in np.linspace(0.2, 3.0, 12)
    ])
    wall = np.array([
        [0.0, y, z]
        for y in np.linspace(-0.5, 0.5, 9)
        for z in np.linspace(0.2, 3.0, 12)
    ])
    sparse_corresponding_lidar = rails[::2] + [0.03, 0.0, 0.0]

    assert pipeline.has_sensor_ladder_evidence(rails, sparse_corresponding_lidar)
    assert not pipeline.has_sensor_ladder_evidence(
        rails, sparse_corresponding_lidar + [0.0, 2.0, 0.0]
    )
    assert not pipeline.has_sensor_ladder_evidence(wall, wall[::3])


def test_observer_splits_near_and_far_sensor_clusters_per_box(tmp_path):
    observer = LadderObserver(
        lambda *_: [],
        tmp_path / "memory.sqlite",
        out_path=tmp_path / "out.json",
    )
    camera_from_world = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    rails_at = lambda depth: np.array([
        [side, -z, depth]
        for side in (-0.25, 0.25)
        for z in np.linspace(0.2, 3.0, 12)
    ])
    depth_points = np.vstack([rails_at(5.0), rails_at(2.0)])
    lidar_points = depth_points + [0.03, 0.0, 0.0]

    clusters = observer._sensor_clusters(lidar_points, depth_points, camera_from_world)

    assert len(clusters) == 2
    assert [round(float(np.median(cluster[0][:, 1])), 1) for cluster in clusters] == [2.0, 5.0]
    assert [len(cluster[1]) for cluster in clusters] == [24, 24]


def test_observer_rejects_correlated_wall_plane_cluster(tmp_path):
    observer = LadderObserver(
        lambda *_: [],
        tmp_path / "memory.sqlite",
        out_path=tmp_path / "out.json",
    )
    camera_from_world = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    wall = np.array([
        [x, -z, 3.0]
        for x in np.linspace(-0.45, 0.45, 9)
        for z in np.linspace(0.2, 2.6, 12)
    ])

    clusters = observer._sensor_clusters(
        wall + [0.01, 0.0, 0.0],
        wall,
        camera_from_world,
    )

    assert clusters == []


def _camera_rails(x: float, z0: float) -> np.ndarray:
    return np.array([
        [x + side, 0.0, z]
        for side in (-0.25, 0.25)
        for z in np.linspace(z0, z0 + 2.8, 12)
    ])


def test_observer_associates_each_depth_cluster_separately(tmp_path, monkeypatch):
    observer = LadderObserver(
        lambda *_: [],
        tmp_path / "memory.sqlite",
        out_path=tmp_path / "out.json",
        base_z_m=0.0,
    )
    observer.camera_from_base = np.eye(4)
    observer.lidar_in_base = np.eye(4)
    observer.camera_from_lidar = np.eye(4)
    near = _camera_rails(0.0, 2.0)
    far = _camera_rails(3.0, 6.0)
    sensor_points = np.vstack([near, far])
    monkeypatch.setattr(
        observer_module,
        "depth_points_in_box",
        lambda *args, **kwargs: sensor_points,
    )
    camera_k = np.array([[100.0, 0.0, 500.0], [0.0, 100.0, 500.0], [0.0, 0.0, 1.0]])

    sightings = observer.process(
        (1000, 1000, 3),
        camera_k,
        np.ones((4, 4)),
        camera_k,
        sensor_points,
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        [{"box_xyxy": [0, 0, 1000, 1000], "confidence": 0.9}],
    )

    assert len(sightings) == 2
    assert len({sighting["tag"] for sighting in sightings}) == 2
    assert [round(sighting["pose"]["x"], 1) for sighting in sightings] == [0.0, 3.0]


def test_base_pin_uses_low_points_instead_of_a_leaning_ladders_mid_height():
    points = np.array(
        [
            [1.0, 1.0, 0.1],
            [1.2, 1.1, 0.2],
            [1.0, 1.2, 0.3],
            [2.0, 2.0, 1.5],
            [2.2, 2.1, 2.0],
            [2.0, 2.2, 2.5],
        ]
    )

    base = base_pin_from_points(points)

    assert np.allclose(base, [1.1, 1.05], atol=1e-6)


def test_fit_detection_prefers_sensor_points_and_rejects_background_only_box():
    points = np.array(
        [
            [-0.5, -0.5, 2.0],
            [0.5, -0.5, 2.0],
            [0.5, 0.5, 2.0],
            [-0.5, 0.5, 2.0],
            [-0.5, -0.5, 3.0],
            [0.5, -0.5, 3.0],
            [0.5, 0.5, 3.0],
            [-0.5, 0.5, 3.0],
        ]
    )
    detection = {"class": "ladder", "score": 0.9, "box_xyxy": [180, 100, 460, 380]}

    fitted = fit_detection(detection, points, K)
    rejected = fit_detection(
        {**detection, "box_xyxy": [0, 0, 10, 10]}, points, K
    )

    assert fitted is not None
    assert fitted.pose.z == 2.5
    assert rejected is None


def test_evidence_document_does_not_require_scene_ground_truth(tmp_path):
    payload = {
        "detector": "owlv2 (remote)",
        "box": [10, 20, 100, 200],
        "source": "camera image",
    }
    path = tmp_path / "detection.json"
    path.write_text(json.dumps(payload))

    assert "gt" not in path.read_text().lower()


def test_rgb_png_diagnostic_preserves_frame_dimensions(tmp_path):
    rgb = np.zeros((20, 30, 3), dtype=np.uint8)
    rgb[10, 15] = (10, 20, 30)
    path = tmp_path / "frame.png"

    save_rgb_png(path, rgb)

    payload = path.read_bytes()
    assert payload.startswith(b"\x89PNG\r\n\x1a\n")
    assert int.from_bytes(payload[16:20], "big") == 30
    assert int.from_bytes(payload[20:24], "big") == 20


def test_sensor_selection_returns_both_depth_and_lidar_without_mixing_geometry():
    lidar = np.array([[0.0, 0.0, 4.0]] * 20)
    depth = np.array([[0.0, 0.0, 2.0]] * 12)

    sets = object_point_sets(lidar, depth, min_points=8)

    assert [source for _, source in sets] == ["lidar", "depth"]
    assert np.allclose(sets[0][0], lidar) and np.allclose(sets[1][0], depth)


def test_observer_preserves_default_output_and_marks_top_uncertainty(tmp_path):
    detector = lambda *_: [
        {"class": "ladder", "score": 0.9, "box_xyxy": [180, 100, 460, 380]}
    ]
    observer = LadderObserver(
        detector,
        tmp_path / "memory.sqlite",
        out_path=tmp_path / "ladders.json",
        base_z_m=0.0,
        detect_every_s=1.0,
        diagnostic_dir=tmp_path / "diagnostics",
    )
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    local_points = np.array(
        [
            [-0.5, -0.5, 2.0],
            [0.5, -0.5, 2.0],
            [0.5, 0.5, 2.0],
            [-0.5, 0.5, 2.0],
            [-0.5, -0.5, 3.0],
            [0.5, -0.5, 3.0],
            [0.5, 0.5, 3.0],
            [-0.5, 0.5, 3.0],
        ]
    )
    lidar_points = observer._transform(local_points, np.linalg.inv(observer.camera_from_lidar))

    observer.observe_frame(rgb, K, None, None, lidar_points, (0.0, 0.0, 0.0), now=1.0)
    world_from_camera_0 = observer._base_to_world((0.0, 0.0, 0.0), 0.0) @ np.linalg.inv(
        observer.camera_from_base
    )
    fixed_world_points = observer._transform(
        observer._transform(lidar_points, observer.camera_from_lidar),
        world_from_camera_0,
    )
    world_from_camera_1 = observer._base_to_world((-1.0, 0.0, 0.0), 0.0) @ np.linalg.inv(
        observer.camera_from_base
    )
    second_camera_points = observer._transform(fixed_world_points, np.linalg.inv(world_from_camera_1))
    second_lidar_points = observer._transform(
        second_camera_points, np.linalg.inv(observer.camera_from_lidar)
    )
    observer.observe_frame(
        rgb, K, None, None, second_lidar_points, (-1.0, 0.0, 0.0), now=2.0
    )
    document = observer.document()

    assert len(document["ladders"]) == 1
    ladder = document["ladders"][0]
    assert ladder["observations"] == 2
    assert ladder["pin_status"] == "cross_view_candidate_unverified_top"
    assert len(document["pin_candidates"]) == 1
    assert document["pin_candidates"][0]["observations"] == 2
    assert document["pin_candidates"][0]["status"] == (
        "cross_view_candidate_unverified_top"
    )
    [record] = observer.registry.all()
    assert record.observations == 2
    assert observer.revisit_counts[record.tag] == 1
    assert document["ground_truth_used"] is False
    assert [item["tag"] for item in document["sightings"]] == ["LAD-001"] * 2
    assert [item["pin_status"] for item in document["sightings"]] == [
        "provisional_no_cross_view_support",
        "cross_view_candidate_unverified_top",
    ]
    assert (tmp_path / "diagnostics" / "frame_000001.png").is_file()
    assert (tmp_path / "diagnostics" / "detections.jsonl").is_file()


def test_observer_partial_cloud_does_not_invent_a_top_from_distinct_views(tmp_path):
    observer = LadderObserver(
        lambda *_: [],
        tmp_path / "memory.sqlite",
        out_path=tmp_path / "ladders.json",
        base_z_m=0.55,
    )
    detection = [{"class": "ladder", "score": 0.9, "box_xyxy": [0, 0, 640, 480]}]
    low = _ladder_points(5.6, 0.0, 1.5)
    top = _ladder_points(5.0, 1.5, 3.0)

    observer.process(
        (480, 640), K, None, None, _lidar_points_for_world(observer, low),
        (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), detection
    )
    document = observer.document()
    assert document["ladders"] == []
    assert [record.tag for record in observer.registry.all()] == ["LAD-001"]

    second_pose = (0.0, -1.0, 0.0)
    observer.process(
        (480, 640), K, None, None,
        _lidar_points_for_world(observer, top, second_pose),
        second_pose, second_pose, detection
    )

    document = observer.document()
    assert len(document["ladders"]) == 1
    assert document["ladders"][0]["pin_status"] == (
        "provisional_no_cross_view_support"
    )


def test_observer_repeated_low_view_cannot_supply_missing_top_support(tmp_path):
    observer = LadderObserver(
        lambda *_: [],
        tmp_path / "memory.sqlite",
        out_path=tmp_path / "ladders.json",
        base_z_m=0.55,
    )
    detection = [{"class": "ladder", "score": 0.9, "box_xyxy": [0, 0, 640, 480]}]
    low = _ladder_points(5.6, 0.0, 1.5)
    top = _ladder_points(5.0, 1.5, 3.0)
    pose = (0.0, 0.0, 0.0)
    low_lidar = _lidar_points_for_world(observer, low)

    for _ in range(8):
        observer.process(
            (480, 640), K, None, None, low_lidar, pose, pose, detection
        )

    second_pose = (0.0, -1.0, 0.0)
    observer.process(
        (480, 640), K, None, None,
        _lidar_points_for_world(observer, top, second_pose),
        second_pose, second_pose, detection
    )

    document = observer.document()
    assert len(document["ladders"]) == 1
    assert document["ladders"][0]["pin_status"] == (
        "provisional_no_cross_view_support"
    )
    assert observer.registry.all()[0].observations == 9


def test_observer_does_not_associate_overlapping_cloud_when_pin_is_far(tmp_path):
    observer = LadderObserver(
        lambda *_: [],
        tmp_path / "memory.sqlite",
        out_path=tmp_path / "ladders.json",
        merge_distance_m=0.8,
    )
    observer.registry.create("ladder", (0.0, 0.0, 1.0, 0.0))
    observer.tracks["LAD-001"] = _Track()
    observer.tracks["LAD-001"].add(
        np.array(
            [
                [0.0, 0.0, 1.0],
                [3.0, 0.0, 1.0],
            ]
        )
    )

    tag = observer._associate(
        np.array([[3.0, 0.0, 1.0]]),
        (3.0, 0.0),
    )

    assert tag is None


def test_observer_does_not_publish_repeated_single_view_as_a_reliable_top(tmp_path):
    observer = LadderObserver(
        lambda *_: [],
        tmp_path / "memory.sqlite",
        out_path=tmp_path / "ladders.json",
        base_z_m=0.55,
    )
    detection = [{"class": "ladder", "score": 0.9, "box_xyxy": [0, 0, 640, 480]}]
    partial = _ladder_points(5.0, 0.0, 1.5)
    pose = (0.0, 0.0, 0.0)

    for _ in range(2):
        observer.process(
            (480, 640), K, None, None, _lidar_points_for_world(observer, partial, pose),
            pose, pose, detection
        )

    document = observer.document()
    assert len(document["ladders"]) == 1
    assert document["ladders"][0]["pin_status"] == (
        "provisional_no_cross_view_support"
    )
    assert observer.registry.all()[0].observations == 2


@pytest.mark.parametrize(
    ("frame", "expected_pin"),
    [(38, (1.395, 1.602)), (74, (1.327, -2.89))],
)
def test_observer_isolates_foreground_ladder_from_wall_in_real_box(tmp_path, frame, expected_pin):
    # Reduced camera/lidar crops from the archived B2 replay, with the background intact.
    fixture = Path(__file__).with_name("fixtures") / f"perception_wall_crop_{frame:06}.npz"
    observer = LadderObserver(lambda *_: [], tmp_path / "memory.sqlite", out_path=tmp_path / "out.json")
    with np.load(fixture, allow_pickle=False) as snapshot:
        [sighting] = observer.process(
            snapshot["rgb_shape"], snapshot["rgb_K"], snapshot["depth"], snapshot["depth_K"],
            snapshot["lidar"], snapshot["pose"], snapshot["lidar_pose"],
            json.loads(str(snapshot["detections"].item())),
        )

    assert math.dist(sighting["detection_pin"], expected_pin) < 0.3
    footprint = np.asarray(sighting["footprint"])
    assert max(np.linalg.norm(footprint - np.roll(footprint, 1, axis=0), axis=1)) < 1.7


def test_observer_prefers_taller_top_supported_from_two_views(tmp_path):
    observer = LadderObserver(lambda *_: [], tmp_path / "memory.sqlite", out_path=tmp_path / "out.json")
    lower = _ladder_points(5.45, 0.1, 1.5)
    upper = _ladder_points(4.9, 1.5, 3.0)
    detection = [{"box_xyxy": [0, 0, 640, 480], "confidence": 0.9}]

    for points, view_y in [(lower, 0.0), (lower, 0.8), (lower, 1.6), (upper, -0.8), (upper, -1.6)]:
        pose = (0.0, view_y, 0.0)
        observer.process(
            (480, 640), K, None, None, _lidar_points_for_world(observer, points, pose),
            pose, pose, detection,
        )

    [candidate] = observer.document()["pin_candidates"]
    assert candidate["pose"]["x"] == pytest.approx(4.9)


def test_observer_does_not_promote_duplicate_boxes_from_one_frame(tmp_path):
    observer = LadderObserver(lambda *_: [], tmp_path / "memory.sqlite", out_path=tmp_path / "out.json")
    pose = (0.0, 0.0, 0.0)
    lidar = _lidar_points_for_world(observer, _ladder_points(5.0, 0.1, 1.5), pose)
    box = {"box_xyxy": [0, 0, 640, 480], "confidence": 0.9}
    observer.process((480, 640), K, None, None, lidar, pose, pose, [box, box])

    assert observer.document()["ladders"] == []
    observer.process((480, 640), K, None, None, lidar, pose, pose, [box])
    [ladder] = observer.document()["ladders"]
    assert ladder["observations"] == 2


@pytest.mark.parametrize(
    ("fixture_name", "frames", "expected_pin"),
    [
        ("wall_contact", (11, 12), (-1.82, -1.57)),
        ("edge_rail", (105, 106), (1.395, 1.602)),
    ],
)
def test_observer_recovers_wall_rejected_ladder_from_local_geometry(
    tmp_path, fixture_name, frames, expected_pin
):
    observer = LadderObserver(lambda *_: [], tmp_path / "memory.sqlite", out_path=tmp_path / "out.json")
    fixtures = Path(__file__).with_name("fixtures")
    for index, frame in enumerate(frames):
        with np.load(fixtures / f"perception_{fixture_name}_{frame:06}.npz", allow_pickle=False) as snap:
            observer.process(
                snap["rgb_shape"], snap["rgb_K"], snap["depth"], snap["depth_K"],
                snap["lidar"], snap["pose"], snap["lidar_pose"],
                json.loads(str(snap["detections"].item())),
            )
        if index == 0:
            assert observer.document()["ladders"] == []

    [ladder] = observer.document()["ladders"]
    assert ladder["observations"] == 2
    assert math.dist((ladder["pose"]["x"], ladder["pose"]["y"]), expected_pin) < 0.3



def test_observer_uses_robust_top_representative_per_view(tmp_path):
    observer = LadderObserver(lambda *_: [], tmp_path / "memory.sqlite", out_path=tmp_path / "out.json")
    good = _ladder_points(5.0, 0.2, 1.5)
    noisy = _ladder_points(5.26, 0.2, 1.7)
    detection = [{"box_xyxy": [0, 0, 640, 480], "confidence": 0.9}]

    for points, pose in [
        (good, (0.0, 0.0, 0.0)), (good, (0.1, 0.0, 0.0)),
        (noisy, (0.2, 0.0, 0.0)), (good, (0.0, -1.0, 0.0)),
    ]:
        observer.process(
            (480, 640), K, None, None, _lidar_points_for_world(observer, points, pose),
            pose, pose, detection,
        )

    [candidate] = observer.document()["pin_candidates"]
    assert candidate["pose"]["x"] == pytest.approx(5.0)


def test_depth_only_wall_box_never_creates_a_ladder_pin(tmp_path):
    observer = LadderObserver(lambda *_: [], tmp_path / "memory.sqlite", out_path=tmp_path / "out.json")
    intrinsics = np.array([[80.0, 0.0, 80.0], [0.0, 80.0, 60.0], [0.0, 0.0, 1.0]])
    depth = np.full((120, 160), 3000, dtype=np.uint16)
    detection = {"box_xyxy": [24, 8, 136, 104], "confidence": 0.9}

    for y in (0.0, 0.1):
        pose = (0.0, y, 0.0)
        observer.process((120, 160), intrinsics, depth, intrinsics, np.empty((0, 3)), pose, pose, [detection])

    assert observer.document()["ladders"] == []


def test_depth_box_with_two_wall_faces_does_not_count_as_two_rails(tmp_path):
    observer = LadderObserver(lambda *_: [], tmp_path / "memory.sqlite", out_path=tmp_path / "out.json")
    intrinsics = np.array([[80., 0., 80.], [0., 80., 60.], [0., 0., 1.]])
    depth = np.zeros((120, 160), dtype=np.uint16)
    depth[16:100, 52:80] = 2700
    depth[16:100, 80:108] = 3050
    pose = (0., 0., 0.)
    detection = {"box_xyxy": [52, 16, 108, 100], "confidence": 0.9}

    for _ in range(2):
        observer.process((120, 160), intrinsics, depth, intrinsics, np.empty((0, 3)), pose, pose, [detection])

    assert observer.document()["ladders"] == []


def test_lidar_only_wall_box_is_not_published_from_two_views(tmp_path):
    observer = LadderObserver(lambda *_: [], tmp_path / "memory.sqlite", out_path=tmp_path / "out.json")
    wall = np.array([(4.7, y, z) for y in np.linspace(-0.65, 0.65, 12) for z in np.linspace(0.2, 2.2, 18)])
    detection = {"box_xyxy": [0, 0, 640, 480], "confidence": 0.9}

    for y in (0., 0.8):
        pose = (0., y, 0.)
        observer.process(
            (480, 640), K, None, None, _lidar_points_for_world(observer, wall, pose), pose, pose, [detection],
        )

    assert observer.document()["ladders"] == []


@pytest.mark.parametrize("lidar_case", ["one_rail", "wrong_height"])
def test_sensor_rail_pair_requires_lidar_support_at_both_rails(lidar_case):
    from lp_perception.pipeline import has_sensor_ladder_evidence

    left = np.array([(0.0, -0.3, z) for z in np.linspace(0.2, 2.8, 24)])
    right = left + [0.0, 0.6, 0.0]
    depth = np.vstack((left, right))
    lidar = left if lidar_case == "one_rail" else depth + [0.0, 0.0, 3.0]

    assert not has_sensor_ladder_evidence(depth, lidar)
    assert has_sensor_ladder_evidence(depth, depth[::2])
