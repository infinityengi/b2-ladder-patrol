"""Ground-truth JSON for a (world, seed).

Schema ``lp.gt/v1`` (all lengths m, yaw rad, z up):
  schema, world, seed, config_hash, git_sha (str|null), size [w, d],
  robot_spawn {x, y, z, yaw, clear_radius_m}
  zones [{name, polygon [[x, y]..]}]
  ladders [{gt_id 'GT-001'.., is_ladder true, type, pose {x, y, z, yaw}, footprint [[x, y] x4 CCW],
            height_m, width_m, params {..}, label {inspection_id, last_check, next_due, max_load_kg,
            standard, qr_payload} | null, defects [{kind, params}], expected_verdict 'PASS'|'FAIL'}]
  distractors [{id 'DS-001'.., is_ladder false, class, ladder_like bool, pose {x, y, z, yaw},
                footprint [[x, y] x4], height_m}]
Verdict rule: FAIL if any defect (incl. no_label, label_expired), else PASS; never PASS with a defect.
``validate_gt`` is a JSON-schema-lite check returning a list of error strings.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from lp_assets.ladders import DefectKind
from lp_assets.primitives import corners
from lp_sim.worlds import World

SCHEMA = "lp.gt/v1"


def git_sha() -> str | None:
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5,
                           cwd=Path(__file__).resolve().parent)
        return r.stdout.strip() or None if r.returncode == 0 else None
    except Exception:
        return None


def _pose(o):
    return {"x": o.x, "y": o.y, "z": o.z, "yaw": o.yaw}


def _fp(o):
    return [[round(px, 4), round(py, 4)] for px, py in corners(o.footprint, o.x, o.y, o.yaw)]


def ladder_gt_ids(world: World) -> list[str]:
    return [f"GT-{i + 1:03d}" for i in range(len(world.ladders))]


def build_gt(world: World, sha: str | None = None) -> dict:
    ladders = []
    for gid, lad in zip(ladder_gt_ids(world), world.ladders):
        ladders.append({"gt_id": gid, "is_ladder": True, "type": lad.ltype, "pose": _pose(lad), "footprint": _fp(lad),
                        "height_m": lad.height_m, "width_m": lad.width_m, "params": dict(lad.params),
                        "label": lad.label.to_dict() if lad.label else None,
                        "defects": [{"kind": d.kind, "params": dict(d.params)} for d in lad.defects],
                        "expected_verdict": lad.expected_verdict})
    dis = [{"id": f"DS-{i + 1:03d}", "is_ladder": False, "class": p.cls, "ladder_like": p.ladder_like,
            "pose": _pose(p), "footprint": _fp(p), "height_m": p.height_m} for i, p in enumerate(world.props)]
    return {"schema": SCHEMA, "world": world.name, "seed": world.seed, "config_hash": world.config_hash,
            "git_sha": sha if sha is not None else git_sha(), "size": list(world.size),
            "robot_spawn": dict(world.spawn), "zones": world.zones, "ladders": ladders, "distractors": dis}


def write_gt(world: World, path, sha: str | None = None) -> dict:
    gt = build_gt(world, sha)
    errs = validate_gt(gt)
    if errs:
        raise ValueError("; ".join(errs))
    Path(path).write_text(json.dumps(gt, indent=2, sort_keys=True) + "\n")
    return gt


def _need(d, key, typ, where, errs):
    if key not in d:
        errs.append(f"{where}: missing {key}")
        return False
    if not isinstance(d[key], typ) or (typ is int and isinstance(d[key], bool)):
        errs.append(f"{where}.{key}: expected {typ}")
        return False
    return True


def validate_gt(gt: dict) -> list[str]:
    errs: list[str] = []
    num = (int, float)
    if gt.get("schema") != SCHEMA:
        errs.append("schema mismatch")
    for k, t in (("world", str), ("seed", int), ("config_hash", str), ("size", list), ("robot_spawn", dict),
                 ("zones", list), ("ladders", list), ("distractors", list)):
        _need(gt, k, t, "gt", errs)
    if "git_sha" not in gt:
        errs.append("gt: missing git_sha")
    kinds = {k.value for k in DefectKind}
    for i, L in enumerate(gt.get("ladders", [])):
        w = f"ladders[{i}]"
        for k, t in (("gt_id", str), ("type", str), ("pose", dict), ("footprint", list), ("height_m", num),
                     ("defects", list), ("expected_verdict", str), ("is_ladder", bool), ("params", dict)):
            _need(L, k, t, w, errs)
        if L.get("is_ladder") is not True:
            errs.append(f"{w}: is_ladder must be true")
        prefix = "TWIN" if gt.get("world") == "room-twin" else "GT"  # twin ladders are provisional pins
        if L.get("gt_id") != f"{prefix}-{i + 1:03d}":
            errs.append(f"{w}: gt_id not sequential")
        if len(L.get("footprint", [])) != 4:
            errs.append(f"{w}: footprint needs 4 corners")
        if "label" not in L:
            errs.append(f"{w}: missing label")
        elif L["label"] is not None:
            for k in ("inspection_id", "last_check", "next_due", "max_load_kg", "standard", "qr_payload"):
                if k not in L["label"]:
                    errs.append(f"{w}.label: missing {k}")
        for d in L.get("defects", []):
            if d.get("kind") not in kinds or not isinstance(d.get("params"), dict):
                errs.append(f"{w}: bad defect {d}")
        ks = [d.get("kind") for d in L.get("defects", [])]
        if (L.get("label") is None) != ("no_label" in ks):
            errs.append(f"{w}: no_label defect inconsistent with label")
        if L.get("expected_verdict") not in ("PASS", "FAIL"):
            errs.append(f"{w}: bad verdict")
        elif L["expected_verdict"] == "PASS" and (ks or L.get("label") is None):
            errs.append(f"{w}: PASS with defects")
    for i, D in enumerate(gt.get("distractors", [])):
        w = f"distractors[{i}]"
        for k, t in (("id", str), ("class", str), ("pose", dict), ("footprint", list), ("is_ladder", bool)):
            _need(D, k, t, w, errs)
        if D.get("is_ladder") is not False:
            errs.append(f"{w}: is_ladder must be false")
    return errs
