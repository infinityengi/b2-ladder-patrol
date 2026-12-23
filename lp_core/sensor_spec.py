"""Sensor spec loader and validator (LL-006): every value carries provenance and uncertainty."""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

PROVENANCE = ("measured", "cad", "estimated", "unverified")
DEFAULT_PATH = Path(__file__).resolve().parents[1] / "config" / "sensor_spec.yaml"
REQUIRED_SECTIONS = ("rgb", "depth", "lidar_3d", "imu", "mounts")


def load_sensor_spec(path: str | Path | None = None) -> dict:
    with open(path or DEFAULT_PATH, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _check_entry(entry: dict, where: str) -> list[str]:
    errs = []
    prov = entry.get("provenance")
    if "provenance" not in entry:
        errs.append(f"{where}: missing provenance")
    elif prov not in PROVENANCE:
        errs.append(f"{where}: unknown provenance {prov!r}")
    if "uncertainty" not in entry:
        errs.append(f"{where}: missing uncertainty")
    else:
        u = entry["uncertainty"]
        if u is None:
            if prov != "unverified":
                errs.append(f"{where}: null uncertainty allowed only for unverified")
        elif isinstance(u, bool) or not isinstance(u, (int, float)) or u < 0:
            errs.append(f"{where}: uncertainty must be a number >= 0 or null")
    src = entry.get("source")
    if not isinstance(src, str) or not src.strip():
        errs.append(f"{where}: missing source")
    return errs


def _walk(node, where: str) -> list[str]:
    errs: list[str] = []
    if isinstance(node, dict):
        if "value" in node:
            return _check_entry(node, where)
        for k, v in node.items():
            errs += _walk(v, f"{where}.{k}" if where else str(k))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            errs += _walk(v, f"{where}[{i}]")
    return errs


def validate_sensor_spec(spec: dict) -> list[str]:
    """Return a list of error strings; empty means valid."""
    errs = _walk(spec, "")
    if "schema" in spec:  # full spec, not a bare fragment: require sections
        errs += [f"missing section {s}" for s in REQUIRED_SECTIONS if s not in spec]
    return errs


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    path = next((a for a in argv if not a.startswith("--")), None)
    errs = validate_sensor_spec(load_sensor_spec(path))
    for e in errs:
        print(f"ERROR {e}")
    print("sensor spec OK" if not errs else f"{len(errs)} error(s)")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
