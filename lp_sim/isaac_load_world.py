"""Isaac Sim check: generate world USDA files, open them as USD stages and compare prim counts; room-twin too when RK_TWIN_MESH is set (mesh prim + face count).

Integration reference for the Isaac runtime with pxr installed.
Writes <out>/load_report.json; exit code 1 if any world fails to load or counts differ.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lp_sim.isaac_walk import exit_code  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=2)
    args = ap.parse_args()

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True})
    from pxr import Usd, UsdGeom

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from gen_world import main as gen_world

    out = Path(args.out)
    report = []
    ok = True
    twin_mesh = os.environ.get("RK_TWIN_MESH")
    if twin_mesh and Path(twin_mesh).is_file():
        d = out / "room-twin"
        gen_world(["room-twin", "--out", str(d)])
        stage = Usd.Stage.Open(str(d / "world.usda"))
        gt = json.loads((d / "gt.json").read_text())
        mesh = stage.GetPrimAtPath("/World/RoomScan")
        n_faces = len(UsdGeom.Mesh(mesh).GetFaceVertexCountsAttr().Get() or []) if mesh else 0
        n_ladders = sum(
            1 for p in stage.Traverse()
            if p.GetAttribute("lp:is_ladder").IsValid() and p.GetAttribute("lp:is_ladder").Get())
        want = gt["provenance"]["decimation"]["out_tris"]
        row = {
            "world": "room-twin", "seed": 0, "loaded": stage is not None, "prims": len(list(stage.Traverse())),
            "up_axis": str(UsdGeom.GetStageUpAxis(stage)), "meters_per_unit": UsdGeom.GetStageMetersPerUnit(stage),
            "ladder_roots": n_ladders, "gt_ladders": len(gt["ladders"]),
            "mesh_prim": bool(mesh), "mesh_faces": n_faces, "expected_faces": want,
        }
        row["ok"] = bool(stage) and bool(mesh) and n_faces == want and n_ladders == len(gt["ladders"])
        ok &= row["ok"]
        report.append(row)
    else:
        print("room-twin skipped: RK_TWIN_MESH not set or missing", file=sys.stderr)
    for name in ("room-4", "site-12"):
        for seed in range(args.seeds):
            d = out / f"{name}-seed{seed}"
            gen_world([name, "--seed", str(seed), "--out", str(d)])
            stage = Usd.Stage.Open(str(d / "world.usda"))
            gt = json.loads((d / "gt.json").read_text())
            n_ladders = sum(
                1 for p in stage.Traverse()
                if p.GetAttribute("lp:is_ladder").IsValid() and p.GetAttribute("lp:is_ladder").Get())
            n_gt = len(gt["ladders"])
            row = {
                "world": name, "seed": seed, "loaded": stage is not None,
                "prims": len(list(stage.Traverse())),
                "up_axis": str(UsdGeom.GetStageUpAxis(stage)),
                "meters_per_unit": UsdGeom.GetStageMetersPerUnit(stage),
                "ladder_roots": n_ladders, "gt_ladders": n_gt,
            }
            row["ok"] = bool(stage) and row["prims"] > 10 and n_ladders == n_gt
            ok &= row["ok"]
            report.append(row)
    (out / "load_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    app.close()
    return 0 if ok else 1


def entry() -> int:
    """Exit code of ``main``; errors become 1 and leave via ``os._exit`` because Kit threads hang an unwinding process."""
    result = []
    code = exit_code(lambda: result.append(main()))
    return code or (result[0] if result else 1)


if __name__ == "__main__":
    code = entry()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
