import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lp_memory.registry import LadderRegistry  # noqa: E402


def test_observation_merges_matching_type_and_nearby_pose(tmp_path):
    registry = LadderRegistry(tmp_path / "memory.sqlite", merge_distance_m=0.3)

    first = registry.observe(
        "a_frame",
        pose=(1.0, 2.0, 0.0, 0.1),
        covariance=[0.04, 0.0, 0.0, 0.0, 0.0, 0.04, 0.0, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.0, 0.01],
        footprint=[(0.5, 1.5), (1.5, 1.5), (1.5, 2.5), (0.5, 2.5)],
    )
    revisit = registry.observe(
        "a_frame",
        pose=(1.1, 2.05, 0.0, 0.12),
        covariance=[0.09] * 16,
    )

    assert first.tag == "LAD-001"
    assert revisit.tag == first.tag
    assert revisit.observations == 2
    assert abs(registry.get(first.tag).pose[0] - 1.0308) < 0.001


def test_distance_and_type_both_guard_identity_merges(tmp_path):
    registry = LadderRegistry(tmp_path / "memory.sqlite")

    first = registry.observe("a_frame", pose=(0.0, 0.0, 0.0, 0.0))
    different_type = registry.observe("leaning", pose=(0.1, 0.0, 0.0, 0.0))
    too_far = registry.observe("a_frame", pose=(0.4, 0.0, 0.0, 0.0))

    assert {first.tag, different_type.tag, too_far.tag} == {
        "LAD-001",
        "LAD-002",
        "LAD-003",
    }


def test_sqlite_registry_survives_reopen_and_keeps_stable_tag(tmp_path):
    path = tmp_path / "memory.sqlite"
    record = LadderRegistry(path).observe("platform", pose=(3.0, -2.0, 0.0, math.pi / 2))

    reopened = LadderRegistry(path)
    loaded = reopened.get(record.tag)
    merged = reopened.observe("platform", pose=(3.08, -2.04, 0.0, math.pi / 2))

    assert loaded == record
    assert merged.tag == record.tag
    assert len(reopened.all()) == 1


def test_missing_covariance_is_rejected(tmp_path):
    registry = LadderRegistry(tmp_path / "memory.sqlite")

    try:
        registry.observe("a_frame", pose=(0.0, 0.0, 0.0, 0.0), covariance=[1.0] * 15)
    except ValueError as error:
        assert "16" in str(error)
    else:
        raise AssertionError("invalid covariance was accepted")


def test_incompatible_yaw_footprint_or_height_creates_new_identity(tmp_path):
    registry = LadderRegistry(
        tmp_path / "memory.sqlite",
        merge_distance_m=0.3,
        merge_yaw_tolerance_rad=0.35,
    )
    first = registry.observe(
        "a_frame",
        pose=(0.0, 0.0, 0.0, 0.0),
        footprint=[(-0.25, -0.5), (0.25, -0.5), (0.25, 0.5), (-0.25, 0.5)],
        height_m=1.8,
    )

    yaw_mismatch = registry.observe(
        "a_frame",
        pose=(0.1, 0.0, 0.0, 1.0),
        footprint=[(-0.25, -0.5), (0.25, -0.5), (0.25, 0.5), (-0.25, 0.5)],
        height_m=1.8,
    )
    footprint_mismatch = registry.observe(
        "a_frame",
        pose=(0.08, 0.0, 0.0, 0.0),
        footprint=[(-1.0, -0.5), (1.0, -0.5), (1.0, 0.5), (-1.0, 0.5)],
        height_m=1.8,
    )
    height_mismatch = registry.observe(
        "a_frame",
        pose=(0.05, 0.0, 0.0, 0.0),
        footprint=[(-0.25, -0.5), (0.25, -0.5), (0.25, 0.5), (-0.25, 0.5)],
        height_m=3.5,
    )

    assert len({first.tag, yaw_mismatch.tag, footprint_mismatch.tag, height_mismatch.tag}) == 4


def test_repeated_sightings_refine_biased_pose_and_wrap_yaw(tmp_path):
    registry = LadderRegistry(tmp_path / "memory.sqlite", merge_distance_m=0.5)
    covariance = [0.16, 0, 0, 0, 0, 0.16, 0, 0, 0, 0, 0.01, 0, 0, 0, 0, 0.01]
    first = registry.observe("platform", pose=(2.0, 3.0, 0.0, 3.13), covariance=covariance)
    precise = [0.01, 0, 0, 0, 0, 0.01, 0, 0, 0, 0, 0.001, 0, 0, 0, 0, 0.001]

    for _ in range(3):
        refined = registry.observe(
            "platform", pose=(2.28, 3.25, 0.0, -3.13), covariance=precise
        )

    assert refined.tag == first.tag
    assert abs(refined.pose[0] - 2.273) < 0.005
    assert abs(refined.pose[1] - 3.244) < 0.005
    assert abs((refined.pose[3] - math.pi + math.pi) % (2 * math.pi) - math.pi) < 0.02
    assert refined.observations == 4
    assert registry.get(first.tag) == refined


def test_registry_database_can_reopen_and_be_deleted_after_use(tmp_path):
    path = tmp_path / "memory.sqlite"
    registry = LadderRegistry(path)
    registry.observe("leaning", pose=(1.0, 1.0, 0.0, 0.0))
    path.rename(tmp_path / "memory-moved.sqlite")

    reopened = LadderRegistry(tmp_path / "memory-moved.sqlite")
    assert reopened.all()[0].tag == "LAD-001"


def test_shared_ladder_body_keeps_one_tag_when_opposite_tips_are_occluded(tmp_path):
    import numpy as np

    from lp_perception.observer import LadderObserver

    observer = LadderObserver(lambda *_: [], tmp_path / "memory.sqlite", out_path=tmp_path / "ladders.json")
    # The lower returns span both rails. Each view has returns from only one tip.
    body = np.array([(4.11, y, z) for y in (-0.51, 0.48) for z in np.linspace(0.13, 1.43, 42)])
    intrinsics = np.array([[300., 0., 320.], [0., 300., 240.], [0., 0., 1.]])
    detection = {"box_xyxy": [0, 0, 640, 480], "confidence": 0.9}
    tags = []
    for side, view in ((-0.51, 0.0), (-0.51, 0.05), (0.48, 0.9), (0.48, 0.95)):
        tip = np.array([(4.11, side, z) for z in np.linspace(1.48, 2.12, 24)])
        pose = (0., view, 0.)
        lidar = observer._transform(np.vstack((body, tip)), np.linalg.inv(
            observer._base_to_world(pose, observer.base_z_m) @ observer.lidar_in_base
        ))
        [sighting] = observer.process((480, 640), intrinsics, None, None, lidar, pose, pose, [detection])
        tags.append(sighting["tag"])

    assert len(set(tags)) == 1
    assert len(observer.document()["ladders"]) == 1
    assert len(LadderRegistry(observer.registry.path).all()) == 1
