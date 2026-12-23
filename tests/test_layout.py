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
    "lp_bagreplay": "bag",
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
    assert importlib.import_module("lp_core").STATE == "implemented"


def test_cpu_import_has_no_heavy_deps():
    for name in PURPOSE:
        importlib.import_module(name)
    for heavy in ("torch", "rclpy", "omni", "isaacsim"):
        assert heavy not in sys.modules, heavy


def test_no_module_imports_from_robokit_tree():
    import ast

    bad = []
    for p in ROOT.rglob("*.py"):
        if any(part.startswith(".") or part == "__pycache__" for part in p.relative_to(ROOT).parts):
            continue
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [node.module or ""]
            else:
                continue
            if any(n.split(".")[0] == "modules" for n in names):
                bad.append(f"{p.relative_to(ROOT)}:{node.lineno}")
    assert not bad, bad


def test_no_private_paths():
    me = Path(__file__).resolve()
    bad = []
    for ext in ("py", "md", "yaml", "toml"):
        for p in ROOT.rglob(f"*.{ext}"):
            if p == me or p.name == "test_legal_files.py" or "__pycache__" in p.parts:
                continue
            text = p.read_text(errors="ignore").replace("../media/", "")
            if any(f in text for f in FORBIDDEN):
                bad.append(str(p.relative_to(ROOT)))
    assert not bad, bad
