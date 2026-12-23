import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("complete", [True, False])
def test_demo_distinguishes_gate_failure_from_incomplete_rehearsal(tmp_path, complete):
    shutil.copyfile(PROJECT / "Makefile", tmp_path / "Makefile")
    shutil.copytree(PROJECT / "scripts", tmp_path / "scripts")
    package = tmp_path / "lp_mapping"
    package.mkdir()
    (package / "__init__.py").touch()
    rows = [
        {
            "seed": seed,
            "passes": seed == 1,
            "elapsed_s": 600.0,
            "path_m": 30.0 if seed == 1 else 3.0,
            "coverage_pct": 85.0 if seed == 1 else 35.0,
            "footprint_contacts": 0,
            "longest_veto_stall_s": 0.0,
            "terminal_source": None,
        }
        for seed in range(5 if complete else 3)
    ]
    lines = "\n".join(json.dumps(row) for row in rows)
    (package / "room4_rehearsal.py").write_text(
        "import sys\n"
        "assert sys.argv[1:] == ['--check']\n"
        f"print({lines!r})\n"
        "raise SystemExit(1)\n"
    )

    result = subprocess.run(
        ["make", "demo", f"PY={sys.executable}"],
        cwd=tmp_path,
        capture_output=True,
        check=False,
        text=True,
        timeout=30,
    )
    if complete:
        assert result.returncode == 0, result.stdout + result.stderr
        assert "1/5 seeds passed" in result.stdout
        labels = [
            line.split()[:2] for line in result.stdout.splitlines()
            if line.split() and line.split()[0].isdigit()
        ]
        assert labels == [["0", "FAIL"], ["1", "PASS"], ["2", "FAIL"], ["3", "FAIL"], ["4", "FAIL"]]
    else:
        assert result.returncode != 0
        assert "did not report all five seeds" in result.stderr
