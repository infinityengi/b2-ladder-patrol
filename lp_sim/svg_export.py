"""Top-down SVG of a World (stdlib only) for eyeballing layouts: ladders red (orange if defective),
props grey (dashed if ladder-like), dotted clearance outlines, spawn marker."""
from __future__ import annotations

from lp_assets.primitives import corners
from lp_sim.worlds import MIN_CLEARANCE, World

S = 30  # px per metre


def world_to_svg(world: World, gt_ids=None) -> str:
    w, d = world.size
    gt_ids = gt_ids or [f"GT-{i + 1:03d}" for i in range(len(world.ladders))]

    def pt(p):
        return f"{(p[0] + w / 2) * S:.1f},{(d / 2 - p[1]) * S:.1f}"

    def poly(c, **a):
        at = " ".join(f'{k.replace("_", "-")}="{v}"' for k, v in a.items())
        return f'<polygon points="{" ".join(pt(p) for p in c)}" {at}/>'

    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w * S:.0f}" height="{d * S + 24:.0f}" '
         f'viewBox="0 -24 {w * S:.0f} {d * S + 24:.0f}">',
         f'<text x="4" y="-8" font-size="14" font-family="monospace">{world.name} seed {world.seed}: '
         f'{len(world.ladders)} ladders, {len(world.props)} props</text>',
         f'<rect x="0" y="0" width="{w * S:.0f}" height="{d * S:.0f}" fill="#f4f1ea" stroke="#333" stroke-width="3"/>']
    for lad in world.ladders:
        o.append(poly(corners(lad.footprint, lad.x, lad.y, lad.yaw, MIN_CLEARANCE), fill="none", stroke="#c33",
                      stroke_dasharray="2,3", stroke_width="1"))
    for p in world.props:
        o.append(poly(corners(p.footprint, p.x, p.y, p.yaw), fill="#bbb", stroke="#555",
                      **({"stroke_dasharray": "4,2"} if p.ladder_like else {})))
        o.append(f'<text x="{pt((p.x, p.y)).split(",")[0]}" y="{pt((p.x, p.y)).split(",")[1]}" font-size="8" '
                 f'fill="#444">{p.cls}</text>')
    for gid, lad in zip(gt_ids, world.ladders):
        col = "#f90" if lad.defects else "#4a4"
        o.append(poly(corners(lad.footprint, lad.x, lad.y, lad.yaw), fill=col, fill_opacity="0.6", stroke="#222"))
        x, y = pt((lad.x, lad.y)).split(",")
        o.append(f'<text x="{x}" y="{y}" font-size="10" font-weight="bold">{gid[3:]} {lad.ltype}</text>')
    sx, sy = pt((world.spawn["x"], world.spawn["y"])).split(",")
    o.append(f'<circle cx="{sx}" cy="{sy}" r="{0.7 * S:.0f}" fill="#39f" fill-opacity="0.3" stroke="#039"/>'
             f'<text x="{sx}" y="{sy}" font-size="9">robot</text></svg>')
    return "\n".join(o)
