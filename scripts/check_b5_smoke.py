"""Validate same-run B5 evidence without starting Isaac or ROS."""

import json
import math
import re
import sys
from pathlib import Path

run = Path(sys.argv[1])

def need(ok, label):
    if not ok:
        raise SystemExit(f"NOT CONFIRMED: {label}")

try:
    need((run / "exit").read_text().strip() == "0", "guarded launch did not exit 0")
    start = (run / "started").stat().st_mtime_ns
    root = run / "runs/lp_sim/m1"
    ros, metrics = root / "ros_check.txt", root / "metrics.json"
    need(all(p.stat().st_mtime_ns >= start for p in (ros, metrics)), "artifacts predate run")
    text = ros.read_text()
    need("## INVALID" not in text and re.search(r"^## ready after \d+ s$", text, re.M),
         "live ROS sidecar did not become ready and complete")
    need("## cmd_vel 0.3 m/s for 12 s" in text, "command marker is missing")
    rates = {}
    for name in ("/clock", "/joint_states", "/odom", "/tf", "/imu/data"):
        match = re.search(rf"^## hz {re.escape(name)}\n[^\n]*average rate:\s*(\S+)", text, re.M)
        need(match is not None, f"missing live rate: {name}")
        rate = float(match[1])
        need(math.isfinite(rate) and rate > 0, f"invalid rate: {name}")
        rates[name] = rate
    values = []
    for when in ("before", "during", "after"):
        match = re.search(rf"^## odom x {when} cmd_vel:\s*([^\s]+)", text, re.M)
        need(match is not None, f"missing odometry: {when}")
        values.append(float(match[1]))
    need(all(map(math.isfinite, values)) and values[1] > values[0],
         "odometry x did not increase during the command")
    m = json.loads(metrics.read_text())
    need(m.get("fell") is False and m.get("flags", {}).get("ros") is True
         and m.get("error") == "", "same-run ROS metrics do not show a clean, fall-free run")
except (OSError, ValueError, TypeError) as error:
    raise SystemExit(f"NOT CONFIRMED: {error}") from error
print(f"Bridge evidence present: rates={rates}, odom_x={values}, fell=false")
