import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lp_sim.gt_export import build_gt, validate_gt  # noqa: E402
from lp_sim.worlds import build_world  # noqa: E402


def test_gt_schema_and_rules():
    for name in ("room-4", "site-12"):
        for s in range(10):
            gt = build_gt(build_world(name, s), sha="abc")
            assert validate_gt(gt) == []
            assert [l["gt_id"] for l in gt["ladders"]][:1] == ["GT-001"]
            assert all(l["is_ladder"] is True for l in gt["ladders"])
            assert gt["distractors"] and all(d["is_ladder"] is False for d in gt["distractors"])
            assert any(d["ladder_like"] for d in gt["distractors"]) or name == "site-12"
            for l in gt["ladders"]:
                bad = bool(l["defects"]) or l["label"] is None
                assert l["expected_verdict"] == ("FAIL" if bad else "PASS")
            json.dumps(gt)
    assert gt["config_hash"] and gt["robot_spawn"]["clear_radius_m"] > 0


def test_validator_catches_errors():
    gt = build_gt(build_world("room-4", 0), sha=None)
    assert validate_gt(gt) == []
    g = copy.deepcopy(gt)
    g["distractors"][0]["is_ladder"] = True
    assert validate_gt(g)
    g = copy.deepcopy(gt)
    g["ladders"][0]["defects"] = [{"kind": "bent_rail", "params": {}}]
    g["ladders"][0]["expected_verdict"] = "PASS"
    assert validate_gt(g)
    g = copy.deepcopy(gt)
    del g["ladders"][0]["pose"]
    assert validate_gt(g)


def test_cli_roundtrip(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "gen_world.py"), "room-4", "--seed", "2",
                        "--out", str(tmp_path)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    gt = json.loads((tmp_path / "gt.json").read_text())
    assert validate_gt(gt) == [] and gt["seed"] == 2
    assert (tmp_path / "world.usda").is_file() and (tmp_path / "world.svg").read_text().startswith("<svg")
    labelled = [l["gt_id"] for l in gt["ladders"] if l["label"]]
    assert sorted(p.stem for p in (tmp_path / "labels").glob("*.png")) == sorted(labelled)
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "gen_world.py"), "room-twin", "--out", str(tmp_path)],
                       capture_output=True, text=True, env={**os.environ, "RK_TWIN_MESH": str(tmp_path / "missing.ply")})
    assert r.returncode == 2 and "pending" in r.stderr
