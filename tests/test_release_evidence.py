import json
import shutil
from pathlib import Path

import pytest


EVIDENCE = Path(__file__).resolve().parents[1] / "evidence"


def test_release_reproduces_all_pin_and_box_counts():
    from scripts.verify_evidence import verify

    rows = verify(EVIDENCE)
    assert len(rows) == 5
    assert [(s.matched, s.prediction_count) for s in rows] == [(3, 5), (4, 8), (3, 5), (3, 4), (2, 3)]
    assert [i for i, s in enumerate(rows) if s.reid_gate] == [1]


def test_every_reviewed_frame_is_rescored(capsys):
    from scripts.verify_evidence import verify

    verify(EVIDENCE)
    out = capsys.readouterr().out
    assert "150 reviewed frames from 3 recordings" in out
    assert "baseline: 25/271 boxes matched, 25/25 predictions correct" in out
    assert "option_a: 254/271 boxes matched, 254/314 predictions correct" in out


def test_changed_snapshot_cannot_silently_reuse_a_score(tmp_path):
    from scripts.verify_evidence import verify

    root = shutil.copytree(EVIDENCE, tmp_path / "evidence")
    path = root / "room4/seed1.json"
    data = json.loads(path.read_text())
    data["predictions"][0]["pose"]["x"] += 10
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="seed1"):
        verify(root)


@pytest.mark.parametrize("seed, change", [
    (1, {"exit": 1}),
    (1, {"path_length_m": 14.99}),
    (1, {"loop_stop_reason": "ros_shutdown"}),
    (1, {"fell": True}),
    (0, {"collisions": 1}),
    (2, {"gate_failures": []}),
])
def test_rejects_trial_outcomes_that_contradict_the_record(tmp_path, seed, change):
    from scripts.verify_evidence import verify

    root = shutil.copytree(EVIDENCE, tmp_path / "evidence")
    path = root / "room-trials.json"
    series = json.loads(path.read_text())
    series["trials"][seed].update(change)
    path.write_text(json.dumps(series))
    with pytest.raises(ValueError, match=f"seed{seed}"):
        verify(root)


def test_duplicate_boxes_get_one_match_at_exactly_half_overlap():
    from scripts.verify_evidence import box_hits

    assert box_hits([[0, 0, 2, 1]] * 2, [[0, 0, 1, 1]]) == 1
    assert box_hits([[0, 0, 3, 1]], [[0, 0, 1, 1]]) == 0


def test_missing_negative_frame_rejects_changed_sample(tmp_path):
    from scripts.verify_evidence import verify

    root = shutil.copytree(EVIDENCE, tmp_path / "evidence")
    path = root / "public-boxes.json"
    frames = json.loads(path.read_text())
    frames.remove(next(frame for frame in frames if not frame["truth"]))
    path.write_text(json.dumps(frames))
    with pytest.raises(ValueError, match="frame"):
        verify(root)
