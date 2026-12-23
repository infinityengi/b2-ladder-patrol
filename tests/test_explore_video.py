import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lp_mapping.grid import OccupancyGrid2D
from lp_mapping.pose_history import PoseHistory
from lp_sim.explore_video import MapTelemetry


def test_telemetry_uses_stamped_pose_and_does_not_duplicate_unchanged_map(tmp_path):
    records = [SimpleNamespace(tag="LAD-001", pose=(1., 2., 0., 0.), observations=2),
               SimpleNamespace(tag="LAD-002", pose=(2., 2., 0., 0.), observations=1)]
    node = SimpleNamespace(grid=OccupancyGrid2D((4, 4), 0.1, (-2, -2)), grid_version=0,
                           pose_history=PoseHistory(),
                           observer=SimpleNamespace(registry=SimpleNamespace(all=lambda: records)))
    stream = io.StringIO()
    writer = MapTelemetry(node, tmp_path, stream)
    writer.record()
    node.pose_history.add(1.0, (0.0, 0.0, 0.0))
    writer.record()
    node.pose_history.add(1.1, (0.2, 0.0, 0.0))
    writer.record()
    node.pose_history.add(1.3, (0.4, 0.0, 0.0))
    writer.record()
    node.grid_version += 1
    node.pose_history.add(1.6, (0.6, 0.0, 0.0))
    writer.record()

    rows = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert [row["t_s"] for row in rows] == [1.0, 1.3, 1.6]
    assert rows[0]["map"] == rows[1]["map"] != rows[2]["map"]
    assert rows[1]["pose"] == [0.4, 0.0, 0.0]
    assert rows[1]["pins"] == [{"x": 1.0, "y": 2.0, "tag": "LAD-001"}]
    assert len(list(tmp_path.glob("map_*.png"))) == 2


@pytest.mark.parametrize("write_failure", [False, True])
def test_telemetry_attestation_requires_successful_writes(tmp_path, monkeypatch, write_failure):
    from lp_mapping import explore
    from lp_sim import explore_video

    directory = tmp_path / "video_telemetry"
    directory.mkdir()
    node = SimpleNamespace(grid=OccupancyGrid2D((4, 4), 0.1, (-2, -2)), grid_version=0,
                           pose_history=PoseHistory(), observer=None,
                           get_logger=lambda: SimpleNamespace(error=lambda _: None))
    failure = OSError("simulated disk failure")

    def loop(_node, *, after_tick):
        node.pose_history.add(1.0, (0.0, 0.0, 0.0))
        after_tick()
        if write_failure:
            def fail(_path):
                raise failure
            monkeypatch.setattr(node.grid, "save_png", fail)
        node.grid_version += 1
        node.pose_history.add(1.3, (0.0, 0.0, 0.0))
        after_tick()
        return "deadline"

    monkeypatch.setattr(explore, "parse", lambda _: SimpleNamespace(out=tmp_path))
    def run_main(_):
        assert explore.run_exploration_loop(node) == "deadline"
        return 0

    monkeypatch.setattr(explore, "main", run_main)
    monkeypatch.setattr(explore, "run_exploration_loop", loop)
    assert explore_video.main([]) == 0
    steps = (directory / "steps.jsonl").read_text().splitlines()
    assert len(steps) == (1 if write_failure else 2)
    complete = directory / "complete.json"
    if write_failure:
        assert not complete.exists()
    else:
        assert json.loads(complete.read_text())["steps"] == len(steps)
