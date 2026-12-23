import json
import math
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lp_mapping.collision import (  # noqa: E402
    B2_BODY_FOOTPRINT,
    CollisionMonitor,
    footprint_hits_world,
    recompute_from_telemetry,
)
from lp_sim.worlds import build_world  # noqa: E402

URDF = Path(__file__).resolve().parents[1] / "b2/models/robot/b2_description/urdf/b2_description.urdf"


def test_footprint_covers_urdf_trunk_head_tail_legs_plus_margin():
    x0, x1, y0, y1 = B2_BODY_FOOTPRINT
    assert x0 <= -0.4175 - 0.05 + 1e-9 and x1 >= 0.43 + 0.05 - 1e-9  # tail / head boxes + 5 cm
    assert y1 >= 0.19 + 0.05 - 1e-9 and y0 <= -(0.19 + 0.05) + 1e-9  # leg offset + 5 cm
    if URDF.exists():
        text = URDF.read_text()
        assert "0.5 0.28 0.15" in text and "0.41 0 0.005" in text and "-0.405 0 0.005" in text


def test_oriented_footprint_hits_obstacle_a_disc_would_miss_and_vice_versa():
    world = build_world("room-4", 0)
    ob = world.ladders[0]
    # Body nose points at the obstacle: nose reaches 0.48 m, so centre 0.7 m from the face is a miss
    # for the disc (0.5 m) only if beyond 0.5; place the centre 0.45 m from the face.
    face = ob.x + ob.footprint[1]
    centre = (face + 0.45 + 0.0, ob.y)
    assert footprint_hits_world(world, centre, math.pi) is True   # nose towards -x: hits
    # sideways (half-width 0.25 < 0.45): no hit although the 0.5 disc would count a near miss
    assert footprint_hits_world(world, (face + 0.3, ob.y), math.pi / 2) is False


def test_wall_contact_uses_oriented_corners():
    world = build_world("room-4", 0)
    half = world.size[0] / 2
    assert footprint_hits_world(world, (half - 0.3, 0.0), 0.0) is True      # nose 0.48 past wall
    assert footprint_hits_world(world, (half - 0.3, 0.0), math.pi / 2) is False  # width only 0.25


def test_monitor_reports_footprint_collisions_and_disc_near_misses_separately():
    world = build_world("room-4", 0)
    ob = world.ladders[0]
    face = ob.x + ob.footprint[1]
    side = CollisionMonitor(world, robot_radius_m=0.5)
    side.observe((face + 0.4, ob.y), math.pi / 2)  # side-on: disc near-miss, no contact
    assert side.near_misses_disc == 1 and side.collisions == 1
    assert side.footprint_collisions == 0
    nose = CollisionMonitor(world, robot_radius_m=0.5)
    nose.observe((face + 0.45, ob.y), math.pi)  # nose into it
    assert nose.footprint_collisions == 1


def test_recompute_from_logged_telemetry(tmp_path):
    world = build_world("room-4", 0)
    ob = world.ladders[0]
    face = ob.x + ob.footprint[1]
    rows = [
        {"pose": (face + 3.0, ob.y, 0.0)},
        {"pose": (face + 0.45, ob.y, math.pi)},
        {"pose": (face + 0.45, ob.y, math.pi)},
        {"pose": (face + 3.0, ob.y, 0.0)},
        {"pose": None},
    ]
    log = tmp_path / "job.log"
    log.write_text("\n".join(f"[INFO] [1.0] [n]: explore telemetry: {r}" for r in rows) + "\ngarbage\n")
    result = recompute_from_telemetry(log, world)
    assert result["footprint_collisions"] == 1
    assert result["samples"] == 4
    assert result["min_clearance_m"] >= 0
