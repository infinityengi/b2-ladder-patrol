"""World -> USDA text (pure Python; no pxr). Z-up, metersPerUnit=1, consistent with config/frames.yaml.

Layout: /World (Xform) with PhysicsScene, GroundPlane, Walls/, Ladders/Ladder_GT_001 (Xform with
custom lp:* attributes + child Cube/Cylinder prims), Props/Prop_001_<class>, RobotSpawn (Xform).
All static geometry carries ``PhysicsCollisionAPI``. Shapes are unit Cube/Cylinder scaled by
``xformOp:scale``. Label textures are written next to the file by the CLI; the label prim records the
file name in ``lp:label_texture`` (Cube has no UVs, so no material binding yet).
NOTE: only the text structure is checked here (``check_usda_structure``); loading the file with real
USD (pxr / Isaac Sim) is validated later in the Isaac container.
"""
from __future__ import annotations

import re

from lp_assets.primitives import Prim
from lp_sim.worlds import World

_ID = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _n(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_]", "_", name)
    return s if re.match(r"[A-Za-z_]", s) else "_" + s


def _f(v) -> str:
    return "(" + ", ".join(f"{float(x):.5g}" for x in v) + ")"


def _xform_ops(pos, rot=None, scale=None, ind="    "):
    ops = ['xformOp:translate'] + (['xformOp:rotateXYZ'] if rot is not None else []) + \
          (['xformOp:scale'] if scale is not None else [])
    s = f"{ind}double3 xformOp:translate = {_f(pos)}\n"
    if rot is not None:
        s += f"{ind}float3 xformOp:rotateXYZ = {_f(rot)}\n"
    if scale is not None:
        s += f"{ind}float3 xformOp:scale = {_f(scale)}\n"
    return s + f"{ind}uniform token[] xformOpOrder = [" + ", ".join(f'"{o}"' for o in ops) + "]\n"


def _prim(p: Prim, ind: str, label_tex: str | None = None) -> str:
    kind = "Cube" if p.kind == "box" else "Cylinder"
    i2 = ind + "    "
    s = f'{ind}def {kind} "{_n(p.name)}" (\n{i2}prepend apiSchemas = ["PhysicsCollisionAPI"]\n{ind}) {{\n'
    if kind == "Cube":
        s += f"{i2}double size = 1\n"
    else:
        s += f'{i2}double radius = 0.5\n{i2}double height = 1\n{i2}uniform token axis = "Z"\n'
    s += f"{i2}color3f[] primvars:displayColor = [{_f(p.color)}]\n"
    if p.attrs.get("label") and label_tex:
        s += f'{i2}custom string lp:label_texture = "{label_tex}"\n'
    s += _xform_ops(p.pos, p.rot, p.size, i2)
    return s + f"{ind}}}\n"


def _group(name, pos, yaw_deg, prims, attrs, ind, tex=None):
    i2 = ind + "    "
    s = f'{ind}def Xform "{name}" {{\n'
    for k, v in attrs.items():
        s += f'{i2}custom {"bool" if isinstance(v, bool) else "string"} lp:{k} = ' + \
             (("true" if v else "false") if isinstance(v, bool) else f'"{v}"') + "\n"
    s += _xform_ops(pos, (0, 0, yaw_deg), None, i2)
    for p in prims:
        s += _prim(p, i2, tex)
    return s + f"{ind}}}\n"


def world_to_usda(world: World, gt_ids: list[str] | None = None, label_files: dict | None = None) -> str:
    import math

    gt_ids = gt_ids or [f"GT-{i + 1:03d}" for i in range(len(world.ladders))]
    label_files = label_files or {}
    w, d = world.size
    out = ['#usda 1.0', '(', '    defaultPrim = "World"', '    metersPerUnit = 1', '    upAxis = "Z"',
           f'    doc = "robokit lp_sim world {world.name} seed {world.seed}"', ')', '',
           'def Xform "World"', '{',
           '    def PhysicsScene "physicsScene"', '    {',
           '        vector3f physics:gravityDirection = (0, 0, -1)', '        float physics:gravityMagnitude = 9.81', '    }',
           '    def Cube "GroundPlane" (', '        prepend apiSchemas = ["PhysicsCollisionAPI"]', '    )', '    {',
           '        double size = 1', '        color3f[] primvars:displayColor = [(0.45, 0.45, 0.42)]',
           _xform_ops((0, 0, -0.05), None, (w + 4, d + 4, 0.1), "        ").rstrip("\n"), '    }',
           '    def Xform "Walls"', '    {']
    out += [_prim(p, "        ").rstrip("\n") for p in world.walls]
    out += ['    }', '    def Xform "Ladders"', '    {']
    for gid, lad in zip(gt_ids, world.ladders):
        out.append(_group(f"Ladder_{_n(gid)}", (lad.x, lad.y, lad.z), math.degrees(lad.yaw), lad.prims,
                          {"gt_id": gid, "class": "ladder", "type": lad.ltype, "is_ladder": True}, "        ",
                          label_files.get(gid)).rstrip("\n"))
    out += ['    }', '    def Xform "Props"', '    {']
    for i, p in enumerate(world.props):
        out.append(_group(f"Prop_{i + 1:03d}_{_n(p.cls)}", (p.x, p.y, p.z), math.degrees(p.yaw), p.prims,
                          {"class": p.cls, "is_ladder": False}, "        ").rstrip("\n"))
    s = world.spawn
    out += ['    }', '    def Xform "RobotSpawn"', '    {',
            _xform_ops((s["x"], s["y"], s["z"]), (0, 0, math.degrees(s["yaw"])), None, "        ").rstrip("\n"),
            '    }', '}', '']
    return "\n".join(out)


def write_usda(world: World, path, gt_ids=None, label_files=None) -> None:
    text = world_to_usda(world, gt_ids, label_files)
    check_usda_structure(text)
    with open(path, "w") as f:
        f.write(text)


def check_usda_structure(text: str) -> dict:
    """Light syntax check: header, balanced braces/parens/brackets outside strings, named prims, counts."""
    if not text.startswith("#usda 1.0"):
        raise ValueError("missing #usda header")
    stack, in_str = [], False
    pairs = {")": "(", "}": "{", "]": "["}
    for ch in text:
        if ch == '"':
            in_str = not in_str
        elif not in_str:
            if ch in "({[":
                stack.append(ch)
            elif ch in pairs:
                if not stack or stack.pop() != pairs[ch]:
                    raise ValueError("unbalanced brackets")
    if stack or in_str:
        raise ValueError("unbalanced brackets or string")
    defs = re.findall(r'^\s*def (\w+) "([^"]*)"', text, re.M)
    for typ, name in defs:
        if not _ID.match(name):
            raise ValueError(f"bad prim name {name!r}")
    for need in ('upAxis = "Z"', "metersPerUnit = 1", 'defaultPrim = "World"'):
        if need not in text:
            raise ValueError(f"missing {need}")
    return {"prims": len(defs), "ladders": sum(1 for _, n in defs if n.startswith("Ladder_GT_")),
            "props": sum(1 for _, n in defs if n.startswith("Prop_")),
            "cubes": sum(1 for t, _ in defs if t == "Cube"), "cylinders": sum(1 for t, _ in defs if t == "Cylinder"),
            "collision": text.count("PhysicsCollisionAPI")}
