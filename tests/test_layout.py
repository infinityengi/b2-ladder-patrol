"""Layout gate: packages from plan section 3, CPU-only imports, no private paths."""
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PURPOSE = {
    "lp_core": "core",
    "lp_sim": "isaac",
    "lp_assets": "ladder",
    "lp_locomotion": "policy",
    "lp_mapping": "slam",
    "lp_perception": "detect",
    "lp_memory": "registry",
    "lp_inspection": "viewpoint",
    "lp_labels": "ocr",
    "lp_safety": "geometry",
    "lp_forms": "form",
    "lp_mission": "behavio",
    "lp_ui": "operator",
    "lp_bagreplay": "bag",
    "lp_hw": "dry-run",
    "lp_eval": "benchmark",
}
STATES = {"planned", "skeleton", "implemented"}
FORBIDDEN = ("/home/", "/media/")


def test_every_package_present_and_documented():
    for name, word in PURPOSE.items():
        assert (ROOT / name / "__init__.py").is_file(), name
        mod = importlib.import_module(name)
        assert mod.__doc__ and word in mod.__doc__.lower(), name
        assert mod.STATE in STATES, name
    assert importlib.import_module("lp_core").STATE == "skeleton"


def test_cpu_import_has_no_heavy_deps():
    for name in PURPOSE:
        importlib.import_module(name)
    for heavy in ("torch", "rclpy", "omni", "isaacsim"):
        assert heavy not in sys.modules, heavy


def test_hw_is_dry_run_only():
    import lp_hw

    assert lp_hw.DRY_RUN_ONLY is True
    assert "dry-run" in lp_hw.__doc__.lower()


def test_no_private_paths():
    me = Path(__file__).resolve()
    bad = []
    for ext in ("py", "md", "yaml", "toml"):
        for p in ROOT.rglob(f"*.{ext}"):
            if p == me or p.name == "test_legal_files.py" or "__pycache__" in p.parts:
                continue
            text = p.read_text(errors="ignore")
            if any(f in text for f in FORBIDDEN):
                bad.append(str(p.relative_to(ROOT)))
    assert not bad, bad
