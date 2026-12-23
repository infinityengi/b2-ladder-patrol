"""Seeded procedural ladders with injected defects, labels and ground-truth verdicts.

Local frame of a ladder: origin on the ground, +X is the side the climber stands on (for leaning
and extension ladders the wall/support is at x<=0 and the feet are at +X), +Y across, +Z up.
Placement (x, y, yaw) is set later by the world builder; ``z`` is always 0.

Types: a_frame, leaning, extension, platform. ``height_m`` is the height of the top rail end
(platform: platform height), 1.5-4 m. Defects (``DefectKind``) record exact parameters:
  missing_rung   {rung_index, rung_count}                       (index 0 = lowest)
  bent_rail      {rail, offset_m, at_fraction}                  (lateral kink of one rail)
  spreader_open  {spreader_angle_deg, locked_angle_deg=180}     (a_frame only)
  excessive_lean {lean_angle_deg, limit_deg=75}                 (leaning only; angle from horizontal)
  no_label       {}                                             (label is None, no decal)
  label_expired  {next_due}                                     (due date before REFERENCE_DATE)
  cracked_foot   {foot, crack_mm}
``expected_verdict`` is FAIL whenever any defect is present, else PASS; never PASS with a defect.
Everything is a pure function of the numpy Generator, so equal seeds give identical output.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

from .labels import LABEL_SIZE_M, Label, make_label
from .primitives import Prim, Rect, beam, box, rod

LADDER_TYPES = ("a_frame", "leaning", "extension", "platform")
LEAN_LIMIT_DEG = 75.0
RUNG_PITCH = 0.28
ALU = (0.72, 0.74, 0.78)
RED = (0.8, 0.2, 0.15)


class DefectKind(str, Enum):
    MISSING_RUNG = "missing_rung"
    BENT_RAIL = "bent_rail"
    SPREADER_OPEN = "spreader_open"
    EXCESSIVE_LEAN = "excessive_lean"
    NO_LABEL = "no_label"
    LABEL_EXPIRED = "label_expired"
    CRACKED_FOOT = "cracked_foot"


COMMON = (DefectKind.MISSING_RUNG, DefectKind.BENT_RAIL, DefectKind.NO_LABEL,
          DefectKind.LABEL_EXPIRED, DefectKind.CRACKED_FOOT)


def applicable_defects(ltype: str) -> list[DefectKind]:
    extra = {"a_frame": [DefectKind.SPREADER_OPEN], "leaning": [DefectKind.EXCESSIVE_LEAN]}
    return list(COMMON) + extra.get(ltype, [])


@dataclass
class Defect:
    kind: str
    params: dict = field(default_factory=dict)


@dataclass
class Ladder:
    ltype: str
    height_m: float
    width_m: float
    prims: list
    footprint: Rect  # local rect incl. support
    params: dict
    label: Label | None
    defects: list
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    yaw: float = 0.0

    @property
    def expected_verdict(self) -> str:
        return expected_verdict(self)

    @property
    def defect_kinds(self) -> list[str]:
        return [d.kind for d in self.defects]


def expected_verdict(ladder: Ladder) -> str:
    bad = bool(ladder.defects) or ladder.label is None or ladder.label.expired
    return "FAIL" if bad else "PASS"


def _rung_params(length: float) -> list[float]:
    out, s = [], 0.30
    while s <= length - 0.15:
        out.append(s)
        s += RUNG_PITCH
    return out


def _lerp(a, b, t):
    return tuple(a[i] + (b[i] - a[i]) * t for i in range(3))


def _rail_prims(rails, bent):
    """rails: {name: (A, B)}; bent: None or defect params -> list of Prim."""
    out = []
    for name, (a, b) in rails.items():
        if bent and bent["rail"] == name:
            f, o = bent["at_fraction"], bent["offset_m"]
            m = _lerp(a, b, f)
            m = (m[0], m[1] + o, m[2])
            out.append(beam(f"rail_{name}_lo", a, m, 0.07, 0.04, ALU, rail=name, bent=True))
            out.append(beam(f"rail_{name}_hi", m, b, 0.07, 0.04, ALU, rail=name, bent=True))
        else:
            out.append(beam(f"rail_{name}", a, b, 0.07, 0.04, ALU, rail=name))
    return out


def _tilt_deg(a, b):
    """Y-rotation turning a +X face normal to the up-front normal of a rail running a->b."""
    th = math.degrees(math.atan2(abs(b[2] - a[2]), abs(b[0] - a[0])))
    return -(90.0 - th)


def _feet(points: dict, cracked):
    out = []
    for name, (x, y) in points.items():
        c = bool(cracked and cracked["foot"] == name)
        out.append(box(f"foot_{name}", (x, y, 0.02), (0.09, 0.06, 0.04),
                       color=(0.15, 0.15, 0.15) if not c else (0.35, 0.1, 0.1), foot=name, cracked=c))
    return out


def _straight(rng, ltype, H, theta, w, defs):
    """Leaning / extension ladder against a free-standing support at x in [-0.15, 0]."""
    xf = H / math.tan(math.radians(theta))
    L = math.hypot(xf, H)
    yl, yr = -w / 2, w / 2
    rails = {"left": ((xf, yl, 0.0), (0.0, yl, H)), "right": ((xf, yr, 0.0), (0.0, yr, H))}
    prims = [box("lean_support", (-0.075, 0, (H + 0.3) / 2), (0.15, 1.4, H + 0.3), color=(0.55, 0.5, 0.45),
                 support=True)]
    extra = []
    if ltype == "extension":
        wu = w - 0.07
        # upper section slightly inside; lower section ends at 55% length
        rails = {"left": ((xf, yl, 0.0), _lerp((xf, yl, 0), (0, yl, H), 0.55)),
                 "right": ((xf, yr, 0.0), _lerp((xf, yr, 0), (0, yr, H), 0.55)),
                 "upper_left": (_lerp((xf, -wu / 2, 0), (0, -wu / 2, H), 0.40), (-0.0, -wu / 2, H)),
                 "upper_right": (_lerp((xf, wu / 2, 0), (0, wu / 2, H), 0.40), (-0.0, wu / 2, H))}
        for sgn, n in ((-1, "l"), (1, "r")):
            p = _lerp((xf, sgn * w / 2, 0), (0, sgn * w / 2, H), 0.47)
            extra.append(box(f"clamp_{n}", p, (0.1, 0.12, 0.12), color=(0.2, 0.2, 0.2)))
    rungs = _rung_params(L)
    rung_pts = []
    for s in rungs:
        t = s / L
        rung_pts.append((_lerp((xf, yl, 0), (0, yl, H), t), _lerp((xf, yr, 0), (0, yr, H), t)))
    feet = {"left": (xf, yl), "right": (xf, yr)}
    fp = (-0.15, xf + 0.1, -max(0.7, w / 2 + 0.05), max(0.7, w / 2 + 0.05))
    return rails, rung_pts, prims + extra, feet, fp, {"lean_angle_deg": theta, "length_m": round(L, 3),
                                                     "foot_offset_m": round(xf, 3)}


def _frame(rng, ltype, H, w, defs):
    d = H * math.tan(math.radians(14.0))
    rails = {"front_left": ((d, -w / 2, 0), (0, -w / 2, H)), "front_right": ((d, w / 2, 0), (0, w / 2, H)),
             "rear_left": ((-d, -w / 2, 0), (0, -w / 2, H)), "rear_right": ((-d, w / 2, 0), (0, w / 2, H))}
    L = math.hypot(d, H)
    rung_pts = [(_lerp((d, -w / 2, 0), (0, -w / 2, H), s / L), _lerp((d, w / 2, 0), (0, w / 2, H), s / L))
                for s in _rung_params(L)]
    extra = []
    for sgn, n in ((-1, "l"), (1, "r")):
        y = sgn * (w / 2 + 0.03)
        a, b = (d * 0.5, y, H * 0.5), (-d * 0.5, y, H * 0.5)
        sp = defs.get("spreader_open")
        if sp:
            half = math.hypot(a[0] - b[0], 0) / 2
            lift = half * math.sin(math.radians((180.0 - sp["spreader_angle_deg"]) / 2))
            m = (0.0, y, H * 0.5 + lift)
            extra += [rod(f"spreader_{n}_a", a, m, 0.025, RED, open=True),
                      rod(f"spreader_{n}_b", m, b, 0.025, RED, open=True)]
        else:
            extra.append(rod(f"spreader_{n}", a, b, 0.025, RED))
    extra.append(beam("rear_brace_low", (-d * 0.7, -w / 2, H * 0.3), (-d * 0.7, w / 2, H * 0.3), 0.03, 0.03, ALU))
    extra.append(beam("rear_brace_high", (-d * 0.3, -w / 2, H * 0.7), (-d * 0.3, w / 2, H * 0.7), 0.03, 0.03, ALU))
    if ltype == "platform":
        extra.append(box("platform", (0.0, 0.0, H), (0.45, w, 0.03), color=(0.5, 0.55, 0.6)))
    else:
        extra.append(box("top_cap", (0.0, 0.0, H + 0.01), (0.2, w, 0.03), color=(0.2, 0.2, 0.2)))
    feet = {"front_left": (d, -w / 2), "front_right": (d, w / 2), "rear_left": (-d, -w / 2),
            "rear_right": (-d, w / 2)}
    fp = (-d - 0.08, d + 0.08, -(w / 2 + 0.08), w / 2 + 0.08)
    return rails, rung_pts, extra, feet, fp, {"foot_spread_m": round(2 * d, 3)}


def sample_defects(rng, ltype: str) -> list[DefectKind]:
    if rng.random() >= 0.55:
        return []
    pool = applicable_defects(ltype)
    n = 1 if rng.random() < 0.8 else 2
    idx = rng.choice(len(pool), size=n, replace=False)
    return [pool[int(i)] for i in sorted(idx)]


def generate_ladder(rng, ltype: str | None = None, defects=None) -> Ladder:
    """defects: None = sample; [] = clean; list of DefectKind/str = forced."""
    if ltype is None:
        ltype = LADDER_TYPES[int(rng.integers(len(LADDER_TYPES)))]
    if ltype not in LADDER_TYPES:
        raise ValueError(f"unknown ladder type {ltype!r}")
    kinds = sample_defects(rng, ltype) if defects is None else [DefectKind(k) for k in defects]
    for k in kinds:
        if k not in applicable_defects(ltype):
            raise ValueError(f"defect {k.value} not applicable to {ltype}")
    # geometry draws first (fixed order keeps determinism independent of defects chosen)
    H = {"a_frame": (1.5, 3.0), "leaning": (2.0, 4.0), "extension": (3.0, 4.0), "platform": (1.5, 2.4)}[ltype]
    H = round(float(rng.uniform(*H)), 2)
    w = round(float(rng.uniform(0.45, 0.6)), 3)
    theta = round(float(rng.uniform(66.0, 74.0)), 1)
    d_lean = round(float(rng.uniform(76.0, 85.0)), 1)
    r_a, r_b, r_c, r_d, r_e = (float(rng.random()) for _ in range(5))
    label = make_label(rng, expired=DefectKind.LABEL_EXPIRED in kinds)

    dp: dict[str, dict] = {}
    if DefectKind.EXCESSIVE_LEAN in kinds:
        theta = d_lean
        dp["excessive_lean"] = {"lean_angle_deg": theta, "limit_deg": LEAN_LIMIT_DEG}
    if DefectKind.SPREADER_OPEN in kinds:
        dp["spreader_open"] = {"spreader_angle_deg": round(100 + 65 * r_a, 1), "locked_angle_deg": 180.0}

    if ltype in ("leaning", "extension"):
        rails, rung_pts, extra, feet, fp, params = _straight(rng, ltype, H, theta, w, dp)
    else:
        rails, rung_pts, extra, feet, fp, params = _frame(rng, ltype, H, w, dp)

    n = len(rung_pts)
    if DefectKind.MISSING_RUNG in kinds:
        dp["missing_rung"] = {"rung_index": 1 + int(r_b * (n - 2)) if n > 2 else 0, "rung_count": n}
    if DefectKind.BENT_RAIL in kinds:
        names = list(rails)
        dp["bent_rail"] = {"rail": names[int(r_c * len(names)) % len(names)],
                           "offset_m": round(0.03 + 0.05 * r_d, 3), "at_fraction": round(0.3 + 0.4 * r_e, 2)}
    if DefectKind.CRACKED_FOOT in kinds:
        fn = list(feet)
        dp["cracked_foot"] = {"foot": fn[int(r_c * len(fn)) % len(fn)], "crack_mm": round(2 + 6 * r_b, 1)}
    if DefectKind.LABEL_EXPIRED in kinds:
        dp["label_expired"] = {"next_due": label.next_due}
    if DefectKind.NO_LABEL in kinds:
        label = None
        dp["no_label"] = {}

    prims = _rail_prims(rails, dp.get("bent_rail"))
    miss = dp.get("missing_rung", {}).get("rung_index")
    step = ltype == "platform"
    for i, (a, b) in enumerate(rung_pts):
        if i == miss:
            continue
        if step:
            prims.append(box(f"step_{i}", _lerp(a, b, 0.5), (0.1, math.dist(a, b), 0.03), color=ALU, rung=i))
        else:
            prims.append(rod(f"rung_{i}", a, b, 0.028, ALU, rung=i))
    prims += extra + _feet(feet, dp.get("cracked_foot"))
    if label is not None:
        rn = "left" if "left" in rails else next(iter(rails))
        a, b = rails[rn]
        p = _lerp(a, b, 0.62)
        tilt = _tilt_deg(a, b)
        prims.append(box("label", (p[0] + 0.04, p[1], p[2]), (0.004, LABEL_SIZE_M[0], LABEL_SIZE_M[1]),
                         (0, tilt, 0), (1, 1, 1), label=True))
    params = dict(params)
    params["rung_count"] = n
    return Ladder(ltype, H, w, prims, fp, params, label,
                  [Defect(k.value, dp.get(k.value, {})) for k in kinds])
