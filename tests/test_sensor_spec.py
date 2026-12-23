import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lp_core.sensor_spec import load_sensor_spec, validate_sensor_spec  # noqa: E402


def test_shipped_spec_validates():
    assert validate_sensor_spec(load_sensor_spec()) == []


def test_expected_resolutions_and_rates():
    s = load_sensor_spec()
    assert (s["rgb"]["width"]["value"], s["rgb"]["height"]["value"]) == (1280, 720)
    assert (s["depth"]["width"]["value"], s["depth"]["height"]["value"]) == (848, 480)
    assert round(s["lidar_3d"]["rate_hz"]["value"]) == 10
    assert s["rgb"]["frame"] == "camera_color_optical_frame"
    assert s["depth"]["registered_to_rgb"] is False
    assert s["mounts"]["base_link_to_camera"]["forward_m"]["value"] == 0.39079
    assert s["mounts"]["base_link_to_camera"]["forward_m"]["provenance"] == "cad"


def _entry(**kw):
    e = {"value": 1, "provenance": "measured", "uncertainty": 0.1, "source": "x"}
    e.update(kw)
    return e


def test_missing_provenance_fails():
    s = copy.deepcopy(load_sensor_spec())
    del s["rgb"]["width"]["provenance"]
    assert any("provenance" in e for e in validate_sensor_spec(s))


def test_unknown_provenance_fails():
    s = copy.deepcopy(load_sensor_spec())
    s["rgb"]["width"]["provenance"] = "guessed"
    assert any("provenance" in e for e in validate_sensor_spec(s))


def test_missing_uncertainty_fails():
    s = copy.deepcopy(load_sensor_spec())
    del s["lidar_3d"]["rate_hz"]["uncertainty"]
    assert any("uncertainty" in e for e in validate_sensor_spec(s))


def test_missing_source_fails():
    assert validate_sensor_spec({"a": _entry(source="")}) != []


def test_null_uncertainty_only_for_unverified():
    assert validate_sensor_spec({"a": _entry(uncertainty=None)}) != []
    assert validate_sensor_spec({"a": _entry(provenance="unverified", uncertainty=None)}) == []
    assert validate_sensor_spec({"a": _entry(provenance="cad", uncertainty=None)}) != []


def test_bad_uncertainty_type_fails():
    assert validate_sensor_spec({"a": _entry(uncertainty="small")}) != []
    assert validate_sensor_spec({"a": _entry(uncertainty=-1)}) != []
