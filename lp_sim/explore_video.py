"""Opt-in telemetry adapter for the explorer's existing after_tick hook."""

from __future__ import annotations

import json
from pathlib import Path


class MapTelemetry:
    def __init__(self, node, directory: Path, stream):
        self.node = node
        self.directory = directory
        self.stream = stream
        self.last_stamp = float("-inf")
        self.map_version = None
        self.step_count = 0

    def record(self) -> None:
        node = self.node
        stamp = node.pose_history.latest_stamp
        if stamp is None or stamp - self.last_stamp < 0.25:
            return
        grid = node.grid
        map_name = f"map_{node.grid_version:06d}.png"
        if node.grid_version != self.map_version:
            grid.save_png(self.directory / map_name)
            self.map_version = node.grid_version
        ladders = node.observer.registry.all() if node.observer is not None else []
        pins = [{"x": pin.pose[0], "y": pin.pose[1], "tag": pin.tag}
                for pin in ladders if pin.observations >= 2]
        step = dict(t_s=stamp, map=map_name, resolution=grid.resolution, origin=grid.origin,
                    north_up=True, pose=node.pose_history.at(stamp), pins=pins)
        self.stream.write(json.dumps(step) + "\n")
        self.last_stamp = stamp
        self.step_count += 1


def main(argv=None) -> int:
    from lp_mapping import explore

    directory = Path(explore.parse(argv).out) / "video_telemetry"
    run = explore.run_exploration_loop
    completed_steps = 0

    def record_loop(node, *, after_tick=None, **options):
        nonlocal completed_steps
        with (directory / "steps.jsonl").open("x", buffering=1) as stream:
            writer = MapTelemetry(node, directory, stream)
            enabled = True

            def tick():
                nonlocal enabled
                if after_tick is not None:
                    after_tick()
                if enabled:
                    try:
                        writer.record()
                    except OSError as error:
                        node.get_logger().error(f"video telemetry stopped: {error}")
                        enabled = False

            reason = run(node, after_tick=tick, **options)
        if enabled and reason == "deadline":
            completed_steps = writer.step_count
        return reason

    explore.run_exploration_loop = record_loop
    try:
        status = explore.main(argv)
        if status == 0 and completed_steps:
            pending = directory / ".complete.json.part"
            pending.write_text(json.dumps({"steps": completed_steps}) + "\n")
            pending.replace(directory / "complete.json")
        return status
    finally:
        explore.run_exploration_loop = run


if __name__ == "__main__":
    raise SystemExit(main())
