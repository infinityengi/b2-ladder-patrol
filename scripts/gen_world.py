#!/usr/bin/env python3
"""Generate a world: ``python scripts/gen_world.py <room-4|site-12|room-twin> --seed N --out DIR``.

Writes world.usda, gt.json, world.svg and labels/GT-xxx.png (CPU only, stdlib + numpy)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lp_assets.labels import render_label, write_png  # noqa: E402
from lp_sim.gt_export import ladder_gt_ids, write_gt  # noqa: E402
from lp_sim.svg_export import world_to_svg  # noqa: E402
from lp_sim.usd_export import write_usda  # noqa: E402
from lp_sim.worlds import build_world, twin_mesh_path, world_status  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("world")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    st = world_status(a.world)
    if st["status"] != "ready":
        print(f"{a.world}: {st['status']} - {st.get('reason')}", file=sys.stderr)
        return 2
    if a.world == "room-twin":
        from lp_sim import twin
        info = twin.generate(twin_mesh_path(), a.out)
        print(f"room-twin: {info['tris']} tris, {info['ladders']} ladders (provisional) -> {a.out}")
        return 0
    world = build_world(a.world, a.seed)
    out = Path(a.out)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    ids = ladder_gt_ids(world)
    files = {}
    for gid, lad in zip(ids, world.ladders):
        if lad.label is not None:
            write_png(out / "labels" / f"{gid}.png", render_label(lad.label))
            files[gid] = f"labels/{gid}.png"
    write_usda(world, out / "world.usda", ids, files)
    write_gt(world, out / "gt.json")
    (out / "world.svg").write_text(world_to_svg(world, ids))
    print(f"{a.world} seed {a.seed}: {len(world.ladders)} ladders, {len(world.props)} props -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
