import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lp_sim.usd_export import check_usda_structure, world_to_usda  # noqa: E402
from lp_sim.worlds import build_world  # noqa: E402


@pytest.mark.parametrize("name", ["room-4", "site-12"])
def test_usda_structure(name):
    w = build_world(name, 1)
    text = world_to_usda(w)
    st = check_usda_structure(text)
    assert st["ladders"] == len(w.ladders) and st["props"] == len(w.props)
    n_prims = sum(len(l.prims) for l in w.ladders) + sum(len(p.prims) for p in w.props) + len(w.walls) + 1
    assert st["cubes"] + st["cylinders"] == n_prims
    assert st["collision"] == n_prims
    assert 'upAxis = "Z"' in text and "metersPerUnit = 1" in text
    assert text.count("xformOp:translate =") >= n_prims
    assert text == world_to_usda(build_world(name, 1))


def test_checker_rejects_bad():
    good = world_to_usda(build_world("room-4", 0))
    for bad in (good + "}", good.replace('upAxis = "Z"', ""), good.replace('"GroundPlane"', '"Ground Plane"'),
                good.replace("#usda 1.0", "x")):
        with pytest.raises(ValueError):
            check_usda_structure(bad)
