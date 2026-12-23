"""room-twin: decimated bag01 Poisson scan -> world.usda + gt.json (numpy only; no open3d/pxr).

The mesh is a real-world scan (frame 'map', Z up, metres), NOT ground truth. The map frame is kept (no
recentring). The only ladder is the provisional pin from the bag01 ``world_meta.json`` and only when it carries
a full pose (centre, size, yaw); an xy-only pin is ignored. The scan collides as a static triangle mesh
(``physics:approximation = "none"``, valid for static colliders); the ladder box is a visual/GT marker only
because the scan already contains its geometry.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from lp_sim.gt_export import SCHEMA, git_sha, validate_gt
from lp_sim.usd_export import _xform_ops, check_usda_structure
from lp_sim.worlds import twin_mesh_path

DEFAULT_OUT = "b2/runs/lp_sim/m2/room-twin"
CAVEAT = "real scan, ladder pose UNVERIFIED provisional"
SPAWN_Z_ABOVE_FLOOR = 0.55
_PLY_TYPES = {"char": "i1", "uchar": "u1", "short": "<i2", "ushort": "<u2", "int": "<i4", "uint": "<u4",
              "float": "<f4", "double": "<f8", "int8": "i1", "uint8": "u1", "int16": "<i2", "uint16": "<u2",
              "int32": "<i4", "uint32": "<u4", "float32": "<f4", "float64": "<f8"}


def read_ply(path) -> tuple[np.ndarray, np.ndarray]:
    """Binary little-endian PLY -> (vertices (n,3) float64, triangles (m,3) int64)."""
    raw = Path(path).read_bytes()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    lines = raw[:end].decode("ascii").splitlines()
    if "format binary_little_endian 1.0" not in lines:
        raise ValueError("only binary_little_endian PLY is supported")
    elems: list[tuple[str, int, list]] = []
    for ln in lines:
        t = ln.split()
        if t[:1] == ["element"]:
            elems.append((t[1], int(t[2]), []))
        elif t[:1] == ["property"]:
            elems[-1][2].append(t[1:])
    off, verts, faces = end, None, None
    for name, n, props in elems:
        if name == "vertex":
            if any(p[0] == "list" for p in props):
                raise ValueError("list property on vertex element")
            dt = np.dtype([(p[1], _PLY_TYPES[p[0]]) for p in props])
            arr = np.frombuffer(raw, dtype=dt, count=n, offset=off)
            off += dt.itemsize * n
            verts = np.stack([arr[c].astype(np.float64) for c in "xyz"], axis=1)
        elif name == "face":
            lst = [p for p in props if p[0] == "list"]
            if len(props) != 1 or not lst:
                raise ValueError("face element must have exactly one list property")
            ct, it = _PLY_TYPES[lst[0][1]], _PLY_TYPES[lst[0][2]]
            dt = np.dtype([("k", ct), ("i", it, 3)])
            arr = np.frombuffer(raw, dtype=dt, count=n, offset=off)
            if n and (arr["k"] != 3).any():
                raise ValueError("non-triangle faces are not supported")
            off += dt.itemsize * n
            faces = arr["i"].astype(np.int64)
        else:
            raise ValueError(f"unsupported element {name!r}")
    if verts is None or faces is None:
        raise ValueError("PLY needs vertex and face elements")
    return verts, faces


def _cluster(verts, faces, cell):
    key = np.floor((verts - verts.min(axis=0)) / cell).astype(np.int64)
    key = (key[:, 0] * (key[:, 1].max() + 1) + key[:, 1]) * (key[:, 2].max() + 1) + key[:, 2]
    uniq, inv = np.unique(key, return_inverse=True)
    f = inv[faces]
    ok = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
    f = f[ok]
    return uniq, inv, _dedupe(f)


def _dedupe(f):
    srt = np.sort(f, axis=1)
    _, first = np.unique(srt, axis=0, return_index=True)
    return f[np.sort(first)]


def decimate(verts, faces, target_tris: int, iters: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """Vertex clustering (cell centroid); largest triangle count <= target found by bisection on cell size."""
    ok = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    faces = faces[ok]
    if len(faces) <= target_tris:
        return verts.copy(), faces.copy()
    ext = float((verts.max(axis=0) - verts.min(axis=0)).max())
    lo, hi, best = ext / 4000.0, ext, None
    for _ in range(iters):
        mid = math.sqrt(lo * hi)
        _, inv, f = _cluster(verts, faces, mid)
        if len(f) <= target_tris:
            best, hi = (mid, inv, f), mid
        else:
            lo = mid
    if best is None:
        raise ValueError("cannot reach target triangle count")
    _, inv, f = best
    n = int(inv.max()) + 1
    cnt = np.bincount(inv, minlength=n).astype(np.float64)
    nv = np.stack([np.bincount(inv, weights=verts[:, k], minlength=n) / cnt for k in range(3)], axis=1)
    used, remap = np.unique(f, return_inverse=True)
    return nv[used], remap.reshape(-1, 3)


def vertex_normals(verts, faces) -> np.ndarray:
    fn = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    nrm = np.zeros_like(verts)
    for k in range(3):
        np.add.at(nrm, faces[:, k], fn)
    ln = np.linalg.norm(nrm, axis=1, keepdims=True)
    return nrm / np.where(ln > 0, ln, 1.0)


def floor_z(verts, x, y, radius=1.0) -> float:
    """Lowest well-populated 2 cm height bin of the scan within ``radius`` of (x, y)."""
    m = np.hypot(verts[:, 0] - x, verts[:, 1] - y) <= radius
    if not m.any():
        m = np.hypot(verts[:, 0] - x, verts[:, 1] - y) <= 3 * radius
    z = verts[m, 2]
    if not len(z):
        raise ValueError("no scan vertices near the requested point")
    h, edges = np.histogram(z, bins=np.arange(z.min(), z.max() + 0.04, 0.02))
    i = int(np.argmax(h >= 0.3 * h.max()))
    return float(edges[i] + 0.01)


def _yaw_of(q) -> float:
    qx, qy, qz, qw = q
    return math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


def pick_spawn(verts, start_xy, yaw, clear=0.5):
    """Nearest free floor spot to ``start_xy`` (no scan geometry 0.15-1.0 m above the floor within ``clear``)."""
    sx, sy = start_xy
    offs = sorted(((dx, dy) for dx in np.arange(-3, 3.01, 0.25) for dy in np.arange(-3, 3.01, 0.25)),
                  key=lambda o: (math.hypot(*o), o))
    for dx, dy in offs:
        x, y = sx + dx, sy + dy
        near = verts[np.hypot(verts[:, 0] - x, verts[:, 1] - y) <= clear]
        if not len(near):
            continue
        fz = floor_z(verts, x, y)
        if not ((near[:, 2] > fz + 0.15) & (near[:, 2] < fz + 1.0)).any():
            return {"x": round(float(x), 3), "y": round(float(y), 3), "z": round(fz + SPAWN_Z_ABOVE_FLOOR, 3),
                    "yaw": round(float(yaw), 4), "clear_radius_m": clear}, fz
    raise RuntimeError("no free floor spot near the trajectory start")


def _ladder_from_meta(path, verts):
    """Provisional ladder dict from world_meta proxies with a full box pose, else None."""
    if not path or not Path(path).is_file():
        return None
    for p in json.loads(Path(path).read_text()).get("proxies", []):
        if p.get("kind") == "box" and p.get("centre_map") and p.get("size_m_w_d_h") and p.get("yaw_deg") is not None:
            (x, y), (w, d, h) = p["centre_map"][:2], p["size_m_w_d_h"]
            fz = floor_z(verts, x, y)
            return {"source_proxy": p["name"], "x": float(x), "y": float(y), "z": fz + h / 2, "floor_z": fz,
                    "yaw": math.radians(p["yaw_deg"]), "w": float(w), "d": float(d), "h": float(h)}
    return None


def _mesh_usda(verts, faces, nrm) -> str:
    pts = ", ".join(f"({x:.4f}, {y:.4f}, {z:.4f})" for x, y, z in verts)
    nn = ", ".join(f"({x:.3f}, {y:.3f}, {z:.3f})" for x, y, z in nrm)
    idx = ", ".join(map(str, faces.ravel().tolist()))
    return ('    def Mesh "RoomScan" (\n        prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]\n    )\n    {\n'
            f'        int[] faceVertexCounts = [{", ".join(["3"] * len(faces))}]\n'
            f"        int[] faceVertexIndices = [{idx}]\n        point3f[] points = [{pts}]\n"
            f'        normal3f[] normals = [{nn}] (\n            interpolation = "vertex"\n        )\n'
            '        color3f[] primvars:displayColor = [(0.62, 0.6, 0.55)]\n'
            '        uniform token physics:approximation = "none"\n        uniform token subdivisionScheme = "none"\n'
            '        uniform bool doubleSided = 1\n    }\n')


def build_usda(verts, faces, spawn, ladder, floor, bbox, src: Path) -> str:
    lo, hi = bbox
    w, d = hi[0] - lo[0], hi[1] - lo[1]
    cx, cy = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
    out = ['#usda 1.0', '(', '    defaultPrim = "World"', '    metersPerUnit = 1', '    upAxis = "Z"',
           f'    doc = "robokit lp_sim world room-twin from {src.name} ({CAVEAT})"', ')', '',
           'def Xform "World"', '{',
           '    def PhysicsScene "physicsScene"', '    {',
           '        vector3f physics:gravityDirection = (0, 0, -1)', '        float physics:gravityMagnitude = 9.81', '    }',
           '    def Cube "GroundPlane" (', '        prepend apiSchemas = ["PhysicsCollisionAPI"]', '    )', '    {',
           '        double size = 1', '        color3f[] primvars:displayColor = [(0.45, 0.45, 0.42)]',
           _xform_ops((cx, cy, floor - 0.1), None, (w + 4, d + 4, 0.1), "        ").rstrip("\n"), '    }',
           _mesh_usda(verts, faces, vertex_normals(verts, faces)).rstrip("\n"),
           '    def Xform "Ladders"', '    {']
    if ladder:
        i2 = "            "
        out += ['        def Xform "Ladder_TWIN_001"', '        {',
                '            custom string lp:gt_id = "TWIN-001"', '            custom string lp:class = "ladder"',
                '            custom bool lp:is_ladder = true', '            custom bool lp:provisional = true',
                f'            custom string lp:source_proxy = "{ladder["source_proxy"]}"',
                _xform_ops((ladder["x"], ladder["y"], ladder["z"]), (0, 0, math.degrees(ladder["yaw"])), None, i2).rstrip("\n"),
                '            def Cube "Proxy"', '            {', '                double size = 1',
                '                color3f[] primvars:displayColor = [(0.9, 0.5, 0.1)]',
                _xform_ops((0, 0, 0), None, (ladder["w"], ladder["d"], ladder["h"]), i2 + "    ").rstrip("\n"),
                '            }', '        }']
    out += ['    }', '    def Xform "RobotSpawn"', '    {',
            _xform_ops((spawn["x"], spawn["y"], spawn["z"]), (0, 0, math.degrees(spawn["yaw"])), None, "        ").rstrip("\n"),
            '    }', '}', '']
    return "\n".join(out)


def _gt_ladder(L):
    from lp_assets.primitives import corners
    return {"gt_id": "TWIN-001", "is_ladder": True, "type": "unknown_provisional",
            "pose": {"x": L["x"], "y": L["y"], "z": L["z"], "yaw": L["yaw"]},
            "footprint": [[round(px, 4), round(py, 4)] for px, py in
                          corners((-L["w"] / 2, L["w"] / 2, -L["d"] / 2, L["d"] / 2), L["x"], L["y"], L["yaw"])],
            "height_m": L["h"], "width_m": L["w"], "params": {"provisional": True, "source_proxy": L["source_proxy"]},
            "label": None, "defects": [{"kind": "no_label", "params": {"unverified": True}}],
            "expected_verdict": "FAIL", "provisional": True}


def generate(mesh, out, target_tris=60000, trajectory="auto", world_meta="auto") -> dict:
    t0 = time.time()
    mesh, out = Path(mesh), Path(out)
    bag = mesh.parent.name
    r2s = mesh.parents[2] if len(mesh.parents) > 2 else mesh.parent
    if trajectory == "auto":
        trajectory = r2s / f"mapping-{bag}" / "trajectory.csv"
    if world_meta == "auto":
        world_meta = r2s / f"world-{bag}" / "world_meta.json"
    sha = hashlib.sha256(mesh.read_bytes()).hexdigest()
    v, f = read_ply(mesh)
    bbox = (v.min(axis=0), v.max(axis=0))
    dv, df = decimate(v, f, target_tris)
    start, yaw, traj_used = ((bbox[0][0] + bbox[1][0]) / 2, (bbox[0][1] + bbox[1][1]) / 2), 0.0, False
    if trajectory and Path(trajectory).is_file():
        row = np.loadtxt(trajectory, delimiter=",", skiprows=1, max_rows=1)
        start, yaw, traj_used = (float(row[1]), float(row[2])), _yaw_of(row[4:8]), True
    spawn, floor = pick_spawn(dv, start, yaw)
    ladder = _ladder_from_meta(world_meta, dv)
    text = build_usda(dv, df, spawn, ladder, floor, (dv.min(axis=0), dv.max(axis=0)), mesh)
    check_usda_structure(text)
    out.mkdir(parents=True, exist_ok=True)
    (out / "world.usda").write_text(text)
    params = {"method": "vertex_clustering_centroid", "target_tris": target_tris}
    gt = {"schema": SCHEMA, "world": "room-twin", "seed": 0,
          "config_hash": hashlib.sha256((sha + json.dumps(params, sort_keys=True)).encode()).hexdigest()[:16],
          "git_sha": git_sha(), "size": [float(bbox[1][0] - bbox[0][0]), float(bbox[1][1] - bbox[0][1])],
          "robot_spawn": spawn, "zones": [], "ladders": [_gt_ladder(ladder)] if ladder else [], "distractors": [],
          "provenance": {"source_mesh": str(mesh), "source_sha256": sha, "source_verts": len(v),
                         "source_tris": len(f), "decimation": {**params, "out_verts": len(dv), "out_tris": len(df)},
                         "bbox_min": bbox[0].round(3).tolist(), "bbox_max": bbox[1].round(3).tolist(),
                         "floor_z_at_spawn": round(floor, 3), "spawn_from_trajectory": traj_used,
                         "world_meta": str(world_meta) if world_meta else None, "caveat": CAVEAT}}
    errs = validate_gt(gt)
    if errs:
        raise ValueError("; ".join(errs))
    (out / "gt.json").write_text(json.dumps(gt, indent=2, sort_keys=True) + "\n")
    return {"tris": len(df), "verts": len(dv), "spawn": spawn, "ladders": len(gt["ladders"]),
            "usda_bytes": (out / "world.usda").stat().st_size, "elapsed_s": round(time.time() - t0, 1)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mesh", default=None)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--target-tris", type=int, default=60000)
    a = ap.parse_args(argv)
    info = generate(a.mesh or twin_mesh_path(), a.out, a.target_tris)
    print(f"room-twin: {info['tris']} tris, {info['ladders']} ladders, spawn {info['spawn']} -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
