"""One TF authority per frame (LL-019). Pure Python, no ROS imports."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "config" / "frames.yaml"


def load_frames(path: str | Path | None = None) -> dict:
    with open(path or DEFAULT_PATH, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def check_tf_authority(publishers: list[dict]) -> list[str]:
    """Errors for duplicate parent->child publishers and children with two parents."""
    errs: list[str] = []
    by_edge: dict[tuple[str, str], list[str]] = {}
    parents: dict[str, set[str]] = {}
    for p in publishers:
        edge = (p["parent"], p["child"])
        by_edge.setdefault(edge, []).append(p["node"])
        parents.setdefault(p["child"], set()).add(p["parent"])
    for (parent, child), nodes in by_edge.items():
        if len(nodes) > 1:
            errs.append(f"{parent}->{child} published {len(nodes)} times by {sorted(nodes)}")
    for child, ps in parents.items():
        if len(ps) > 1:
            errs.append(f"{child} has two parents: {sorted(ps)}")
    return errs


_NODE = re.compile(r"Node\((.*?)\n?\s*\)(?=\s*(?:Node\(|\Z|\n\s*\n))", re.S)
_NAME = re.compile(r"name\s*=\s*['\"]([^'\"]+)['\"]")
_ARGS = re.compile(r"arguments\s*=\s*\[(.*?)\]", re.S)


def parse_launch_static_tfs(text: str) -> list[dict]:
    """Extract static_transform_publisher nodes from launch-style Python text.

    Understands the 8-positional form (x y z yaw pitch roll parent child) and the
    --frame-id / --child-frame-id flag form. Not a full launch parser.
    """
    out = []
    for block in _NODE.findall(text):
        if "static_transform_publisher" not in block:
            continue
        name = _NAME.search(block)
        args = _ARGS.search(block)
        if not args:
            continue
        toks = re.findall(r"['\"]([^'\"]*)['\"]", args.group(1))
        parent = child = None
        if "--frame-id" in toks and "--child-frame-id" in toks:
            parent = toks[toks.index("--frame-id") + 1]
            child = toks[toks.index("--child-frame-id") + 1]
        elif len(toks) >= 8:
            parent, child = toks[-2], toks[-1]
        if parent and child:
            out.append({"node": name.group(1) if name else "unnamed", "parent": parent, "child": child})
    return out
