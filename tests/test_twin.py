import json
import re
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lp_sim import twin  # noqa: E402
from lp_sim.gt_export import validate_gt  # noqa: E402
from lp_sim.usd_export import check_usda_structure  # noqa: E402

N = 41  # grid vertices per side, 0.1 m pitch, floor at z = 0.3


def write_ply(path, verts, faces):
    hdr = (f"ply\nformat binary_little_endian 1.0\ncomment synthetic\nelement vertex {len(verts)}\n"
           "property double x\nproperty double y\nproperty double z\nproperty double nx\nproperty double ny\n"
           "property double nz\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n"
           f"element face {len(faces)}\nproperty list uchar uint vertex_indices\nend_header\n")
    vd = np.zeros(len(verts), dtype=[("p", "<f8", 3), ("n", "<f8", 3), ("c", "u1", 3)])
    vd["p"] = verts
    vd["n"] = (0, 0, 1)
    fd = np.zeros(len(faces), dtype=[("k", "u1"), ("i", "<u4", 3)])
    fd["k"], fd["i"] = 3, faces
    with open(path, "wb") as f:
        f.write(hdr.encode() + vd.tobytes() + fd.tobytes())


@pytest.fixture
def ply(tmp_path):
    xs, ys = np.meshgrid(np.arange(N) * 0.1 - 2.0, np.arange(N) * 0.1 - 2.0)
    verts = np.c_[xs.ravel(), ys.ravel(), np.full(N * N, 0.3)]
    idx = np.arange(N * N).reshape(N, N)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    faces = np.r_[np.c_[a, b, d], np.c_[a, d, c], [[0, 0, 1]]]  # last triangle is degenerate
    p = tmp_path / "mesh.ply"
    write_ply(p, verts, faces)
    return p, len(faces)


def test_read_ply(ply):
    p, nf = ply
    v, f = twin.read_ply(p)
    assert v.shape == (N * N, 3) and f.shape == (nf, 3) and np.allclose(v[:, 2], 0.3)


def test_decimate_deterministic_drops_degenerate(ply):
    v, f = twin.read_ply(ply[0])
    v1, f1 = twin.decimate(v, f, 500)
    v2, f2 = twin.decimate(v, f, 500)
    assert np.array_equal(v1, v2) and np.array_equal(f1, f2)
    assert 200 <= len(f1) <= 500 and len(f1) < len(f)
    assert (f1[:, 0] != f1[:, 1]).all() and (f1[:, 1] != f1[:, 2]).all() and (f1[:, 0] != f1[:, 2]).all()
    assert f1.max() == len(v1) - 1


def test_generate_without_ladder(ply, tmp_path):
    out = tmp_path / "o"
    info = twin.generate(ply[0], out, target_tris=500, trajectory=None, world_meta=None)
    text = (out / "world.usda").read_text()
    stats = check_usda_structure(text)
    n = int(re.search(r"int\[\] faceVertexCounts = \[([^\]]*)\]", text).group(1).count("3"))
    assert n == info["tris"] and stats["ladders"] == 0
    assert 'def Mesh "RoomScan"' in text and "PhysicsMeshCollisionAPI" in text and 'def Xform "RobotSpawn"' in text
    gt = json.loads((out / "gt.json").read_text())
    assert validate_gt(gt) == [] and gt["ladders"] == [] and gt["world"] == "room-twin"
    assert len(gt["provenance"]["source_sha256"]) == 64 and "UNVERIFIED" in gt["provenance"]["caveat"]
    assert abs(gt["robot_spawn"]["z"] - 0.85) < 0.03  # floor 0.3 + 0.55


def test_generate_with_ladder_and_trajectory(ply, tmp_path):
    traj = tmp_path / "t.csv"
    traj.write_text("t_ns,x,y,z,qx,qy,qz,qw\n1,0.5,0.5,0,0,0,0,1\n")
    meta = tmp_path / "m.json"
    meta.write_text(json.dumps({"proxies": [
        {"name": "UNVERIFIED_ladder_pin_0", "kind": "a_frame", "centre_map": [1, 1]},
        {"name": "UNVERIFIED_ladder_box_1", "kind": "box", "centre_map": [1.0, -1.0],
         "size_m_w_d_h": [1.2, 0.5, 1.4], "yaw_deg": -90.0}]}))
    out = tmp_path / "o"
    twin.generate(ply[0], out, target_tris=500, trajectory=traj, world_meta=meta)
    text = (out / "world.usda").read_text()
    check_usda_structure(text)
    assert 'custom string lp:gt_id = "TWIN-001"' in text and "custom bool lp:provisional = true" in text
    assert text.count("lp:is_ladder = true") == 1
    gt = json.loads((out / "gt.json").read_text())
    assert validate_gt(gt) == [] and [l["gt_id"] for l in gt["ladders"]] == ["TWIN-001"]
    assert abs(gt["ladders"][0]["pose"]["z"] - (0.3 + 0.7)) < 0.03
    assert abs(gt["robot_spawn"]["x"] - 0.5) < 0.3
