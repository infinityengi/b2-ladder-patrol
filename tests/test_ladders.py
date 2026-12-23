import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lp_assets.labels import REFERENCE_DATE, render_label, png_bytes  # noqa: E402
from lp_assets.ladders import LADDER_TYPES, DefectKind, applicable_defects, generate_ladder  # noqa: E402
from lp_assets.props import LADDER_LIKE, PROP_CLASSES, generate_prop  # noqa: E402


def gen(seed, t=None, d=None):
    return generate_ladder(np.random.default_rng(seed), t, d)


@pytest.mark.parametrize("t", LADDER_TYPES)
def test_determinism_and_geometry(t):
    a, b = gen(3, t), gen(3, t)
    assert json.dumps(dataclasses.asdict(a), sort_keys=True, default=str) == json.dumps(
        dataclasses.asdict(b), sort_keys=True, default=str)
    assert gen(4, t) != gen(3, t)
    assert 1.5 <= a.height_m <= 4.0
    names = [p.name for p in a.prims]
    assert len(names) == len(set(names))
    assert any(n.startswith("foot_") for n in names)


@pytest.mark.parametrize("t", LADDER_TYPES)
def test_each_applicable_defect_records_params(t):
    for k in applicable_defects(t):
        for s in range(5):
            lad = gen(s, t, [k])
            assert lad.defect_kinds == [k.value]
            p = lad.defects[0].params
            if k == DefectKind.MISSING_RUNG:
                assert 1 <= p["rung_index"] < p["rung_count"] - 1
                assert not any(q.attrs.get("rung") == p["rung_index"] for q in lad.prims)
            if k == DefectKind.EXCESSIVE_LEAN:
                assert p["lean_angle_deg"] > 75 and lad.params["lean_angle_deg"] == p["lean_angle_deg"]
            if k == DefectKind.SPREADER_OPEN:
                assert p["spreader_angle_deg"] < 180
                assert any(q.attrs.get("open") for q in lad.prims)
            if k == DefectKind.BENT_RAIL:
                assert any(q.attrs.get("bent") for q in lad.prims) and p["offset_m"] > 0
            if k == DefectKind.CRACKED_FOOT:
                assert any(q.attrs.get("cracked") for q in lad.prims)
            if k == DefectKind.NO_LABEL:
                assert lad.label is None and not any(q.attrs.get("label") for q in lad.prims)
            if k == DefectKind.LABEL_EXPIRED:
                assert lad.label.expired and lad.label.next_due < REFERENCE_DATE.isoformat()
            assert lad.expected_verdict == "FAIL"


def test_not_applicable_defect_rejected():
    with pytest.raises(ValueError):
        gen(0, "leaning", ["spreader_open"])


def test_clean_ladder_passes_and_label_fields():
    lad = gen(1, "a_frame", [])
    assert lad.expected_verdict == "PASS" and not lad.defects
    lb = lad.label
    assert lb.standard == "DIN EN 131" and not lb.expired and lb.max_load_kg in (100, 150)
    assert not lb.inspection_id.startswith("LAD-")
    for v in (lb.inspection_id, lb.last_check, lb.next_due, str(lb.max_load_kg), lb.standard):
        assert v in lb.qr_payload


def test_defects_sampled_cover_all_kinds_and_never_pass():
    seen = set()
    for s in range(300):
        lad = gen(s)
        seen.update(lad.defect_kinds)
        if lad.defects:
            assert lad.expected_verdict == "FAIL"
    assert seen == {k.value for k in DefectKind}


def test_label_raster_and_png():
    lad = gen(2, "leaning", [])
    img = render_label(lad.label)
    assert img.dtype == np.uint8 and img.shape == (360, 240, 3)
    assert (img == render_label(lad.label)).all() and img.min() == 0
    png = png_bytes(img)
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and png.endswith(b"IEND\xaeB`\x82")


def test_props():
    rng = np.random.default_rng(0)
    for c in PROP_CLASSES:
        p = generate_prop(rng, c)
        assert p.cls == c and p.prims and p.is_ladder is False
        assert p.ladder_like == (c in LADDER_LIKE)
    assert {"scaffold_frame", "shelf_rack", "leaning_plank"} == set(LADDER_LIKE)
