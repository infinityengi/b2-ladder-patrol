import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lp_assets.primitives import corners, polys_overlap  # noqa: E402
from lp_sim.worlds import MIN_CLEARANCE, build_world, validate_world, world_status  # noqa: E402
import dataclasses  # noqa: E402

SEEDS = range(10)


def test_sat_basic():
    a = corners((0, 1, 0, 1), 0, 0, 0)
    assert polys_overlap(a, corners((0, 1, 0, 1), 0.5, 0.5, 0.3))
    assert not polys_overlap(a, corners((0, 1, 0, 1), 1.01, 0, 0))
    assert not polys_overlap(a, corners((0, 1, 0, 1), 1.0, 0, 0))


@pytest.mark.parametrize("name,lo,hi", [("room-4", 4, 4), ("site-12", 12, 14)])
def test_counts_no_overlap_clearance_spawn(name, lo, hi):
    for s in SEEDS:
        w = build_world(name, s)
        assert lo <= len(w.ladders) <= hi
        assert validate_world(w) == []


def test_validate_detects_overlap():
    w = build_world("room-4", 0)
    w.ladders[1].x, w.ladders[1].y = w.ladders[0].x, w.ladders[0].y
    assert any("overlapping" in p or "too close" in p for p in validate_world(w))


@pytest.mark.parametrize("name", ["room-4", "site-12"])
def test_determinism(name):
    a, b = build_world(name, 5), build_world(name, 5)
    assert json.dumps(dataclasses.asdict(a), sort_keys=True, default=str) == json.dumps(
        dataclasses.asdict(b), sort_keys=True, default=str)
    assert build_world(name, 6).spawn != a.spawn


def test_world_content():
    r, s = build_world("room-4", 0), build_world("site-12", 0)
    assert r.size == (12.0, 9.0) and s.size == (30.0, 20.0) and len(r.walls) == 4
    assert any(p.ladder_like for p in r.props) and any(p.cls == "scaffold_frame" for p in s.props)
    assert {l.ltype for seed in SEEDS for l in build_world("site-12", seed).ladders} == {
        "a_frame", "leaning", "extension", "platform"}


def test_defect_coverage_over_seeds():
    seen = set()
    for n in ("room-4", "site-12"):
        for s in SEEDS:
            for lad in build_world(n, s).ladders:
                seen.update(lad.defect_kinds)
    assert len(seen) == 7, seen


def test_room_twin_status_follows_mesh(monkeypatch, tmp_path):
    monkeypatch.setenv("RK_TWIN_MESH", str(tmp_path / "missing.ply"))
    st = world_status("room-twin")
    assert st["status"] == "pending" and "missing.ply" in st["reason"]
    (tmp_path / "m.ply").write_bytes(b"ply")
    monkeypatch.setenv("RK_TWIN_MESH", str(tmp_path / "m.ply"))
    assert world_status("room-twin")["status"] == "ready"
    with pytest.raises(NotImplementedError, match="not a procedural"):
        build_world("room-twin", 0)
    with pytest.raises(KeyError):
        build_world("nope", 0)
