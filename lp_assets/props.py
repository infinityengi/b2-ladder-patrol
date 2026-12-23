"""Site props and distractors as box/cylinder primitives, with class names.

Ground truth: none of these is a ladder (``is_ladder`` False). ``ladder_like`` classes
(scaffold_frame, shelf_rack, leaning_plank) deliberately resemble ladders to test false positives.
Local frame as for ladders: origin on the ground at the footprint reference, +Z up.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .primitives import Prim, Rect, beam, box, cyl

PROP_CLASSES = ("pallet", "crate", "barrel", "cone", "plank_stack",
                "scaffold_frame", "shelf_rack", "leaning_plank")
LADDER_LIKE = ("scaffold_frame", "shelf_rack", "leaning_plank")
WOOD = (0.62, 0.47, 0.3)
STEEL = (0.45, 0.47, 0.5)


@dataclass
class Prop:
    cls: str
    prims: list
    footprint: Rect
    height_m: float
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    yaw: float = 0.0

    @property
    def ladder_like(self) -> bool:
        return self.cls in LADDER_LIKE

    is_ladder = False


def generate_prop(rng, cls: str) -> Prop:
    if cls not in PROP_CLASSES:
        raise ValueError(f"unknown prop class {cls!r}")
    u = lambda a, b: round(float(rng.uniform(a, b)), 2)  # noqa: E731
    if cls == "pallet":
        pr = [box("deck", (0, 0, 0.1), (1.2, 0.8, 0.05), color=WOOD)]
        pr += [box(f"runner_{i}", (x, 0, 0.04), (0.1, 0.8, 0.08), color=WOOD) for i, x in enumerate((-0.5, 0, 0.5))]
        return Prop(cls, pr, (-0.6, 0.6, -0.4, 0.4), 0.15)
    if cls == "crate":
        s, h = u(0.6, 1.0), u(0.5, 0.9)
        return Prop(cls, [box("body", (0, 0, h / 2), (s, s, h), color=(0.5, 0.38, 0.22))],
                    (-s / 2, s / 2, -s / 2, s / 2), h)
    if cls == "barrel":
        return Prop(cls, [cyl("body", (0, 0, 0.45), 0.58, 0.9, color=(0.1, 0.3, 0.6))], (-0.29, 0.29, -0.29, 0.29), 0.9)
    if cls == "cone":
        return Prop(cls, [cyl("body", (0, 0, 0.35), 0.3, 0.7, color=(0.95, 0.4, 0.05))], (-0.15, 0.15, -0.15, 0.15), 0.7)
    if cls == "plank_stack":
        n = int(rng.integers(3, 7))
        pr = [box(f"plank_{i}", (0, 0, 0.025 + 0.05 * i), (2.4, 0.24, 0.045), color=WOOD) for i in range(n)]
        return Prop(cls, pr, (-1.2, 1.2, -0.12, 0.12), 0.05 * n)
    if cls == "scaffold_frame":
        H, W = u(1.8, 2.0), 1.2
        pr = [box(f"post_{i}", (0, y, H / 2), (0.05, 0.05, H), color=STEEL) for i, y in enumerate((-W / 2, W / 2))]
        k = int(H / 0.5)
        pr += [box(f"bar_{i}", (0, 0, 0.3 + 0.5 * i), (0.04, W, 0.04), color=STEEL) for i in range(k)]
        pr += [beam("diag", (0, -W / 2, 0.3), (0, W / 2, H - 0.1), 0.03, 0.03, STEEL)]
        return Prop(cls, pr, (-0.15, 0.15, -W / 2 - 0.05, W / 2 + 0.05), H)
    if cls == "shelf_rack":
        H = 2.0
        pr = [box(f"upright_{i}", (x, y, H / 2), (0.05, 0.05, H), color=(0.1, 0.3, 0.6))
              for i, (x, y) in enumerate(((-0.25, -0.6), (0.25, -0.6), (-0.25, 0.6), (0.25, 0.6)))]
        pr += [box(f"shelf_{i}", (0, 0, 0.2 + 0.45 * i), (0.5, 1.2, 0.03), color=(0.9, 0.5, 0.1)) for i in range(5)]
        return Prop(cls, pr, (-0.28, 0.28, -0.63, 0.63), H)
    th = u(62, 72)  # leaning_plank: a board against nothing, on a small foot block
    h = u(2.0, 2.8)
    xf = h / math.tan(math.radians(th))
    pr = [beam("board", (xf, 0, 0.0), (0, 0, h), 0.25, 0.03, WOOD), box("block", (0.0, 0, 0.1), (0.2, 0.3, 0.2), color=WOOD)]
    return Prop(cls, pr, (-0.15, xf + 0.1, -0.15, 0.15), h)
