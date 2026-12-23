"""Box/cylinder primitives and oriented 2D footprints shared by ladders, props and worlds.

Frames: Z up, metres, angles in degrees for Euler (USD rotateXYZ order: X, then Y, then Z) and
radians for yaw poses. A primitive is a unit shape scaled to ``size`` (full extents; a cylinder's
size is (diameter, diameter, height) along its local Z). Pure Python, no third-party imports.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

Vec3 = tuple[float, float, float]
# local footprint rectangle: (xmin, xmax, ymin, ymax)
Rect = tuple[float, float, float, float]


@dataclass
class Prim:
    name: str
    kind: str  # "box" | "cylinder"
    pos: Vec3
    size: Vec3
    rot: Vec3 = (0.0, 0.0, 0.0)
    color: Vec3 = (0.6, 0.6, 0.6)
    attrs: dict = field(default_factory=dict)


def _r(v, n=4):
    return tuple(round(float(x), n) for x in v)


def box(name, pos, size, rot=(0, 0, 0), color=(0.6, 0.6, 0.6), **attrs) -> Prim:
    return Prim(name, "box", _r(pos), _r(size), _r(rot), _r(color, 3), dict(attrs))


def cyl(name, pos, diameter, height, rot=(0, 0, 0), color=(0.6, 0.6, 0.6), **attrs) -> Prim:
    return Prim(name, "cylinder", _r(pos), _r((diameter, diameter, height)), _r(rot), _r(color, 3), dict(attrs))


def beam_euler(a: Vec3, b: Vec3) -> Vec3:
    """Euler (deg) turning local +Z along a->b."""
    d = [b[i] - a[i] for i in range(3)]
    n = math.sqrt(sum(c * c for c in d)) or 1.0
    ry = math.degrees(math.acos(max(-1.0, min(1.0, d[2] / n))))
    rz = math.degrees(math.atan2(d[1], d[0]))
    return (0.0, ry, rz)


def beam(name, a: Vec3, b: Vec3, w: float, t: float, color=(0.7, 0.7, 0.72), **attrs) -> Prim:
    """Box of cross-section w x t spanning a->b."""
    mid = [(a[i] + b[i]) / 2 for i in range(3)]
    length = math.dist(a, b)
    return box(name, mid, (w, t, length), beam_euler(a, b), color, **attrs)


def rod(name, a: Vec3, b: Vec3, diameter: float, color=(0.7, 0.7, 0.72), **attrs) -> Prim:
    mid = [(a[i] + b[i]) / 2 for i in range(3)]
    return cyl(name, mid, diameter, math.dist(a, b), beam_euler(a, b), color, **attrs)


# ---- 2D footprints -------------------------------------------------------------------------
def corners(rect: Rect, x: float, y: float, yaw: float, grow: float = 0.0):
    """World corners (CCW) of a local rect posed at (x, y, yaw), optionally grown on all sides."""
    x0, x1, y0, y1 = rect[0] - grow, rect[1] + grow, rect[2] - grow, rect[3] + grow
    c, s = math.cos(yaw), math.sin(yaw)
    return [(x + c * px - s * py, y + s * px + c * py) for px, py in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]


def polys_overlap(p, q, eps: float = 1e-9) -> bool:
    """Separating-axis test for two convex polygons (touching counts as no overlap)."""
    for poly in (p, q):
        n = len(poly)
        for i in range(n):
            ex, ey = poly[(i + 1) % n][0] - poly[i][0], poly[(i + 1) % n][1] - poly[i][1]
            ax, ay = -ey, ex
            pa = [ax * v[0] + ay * v[1] for v in p]
            pb = [ax * v[0] + ay * v[1] for v in q]
            if max(pa) <= min(pb) + eps or max(pb) <= min(pa) + eps:
                return False
    return True


def dist_point_rect(px, py, rect: Rect, x: float, y: float, yaw: float) -> float:
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = px - x, py - y
    lx, ly = c * dx + s * dy, -s * dx + c * dy
    ex = max(rect[0] - lx, 0.0, lx - rect[1])
    ey = max(rect[2] - ly, 0.0, ly - rect[3])
    return math.hypot(ex, ey)
