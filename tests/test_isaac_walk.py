import io
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lp_sim import isaac_walk  # noqa: E402
from lp_sim.b2 import quat_matrix  # noqa: E402


def test_standalone_config_resolves_sensor_spec():
    from pathlib import Path

    import yaml

    root = Path(__file__).resolve().parents[1]
    cfg = Path(isaac_walk.parse([]).config)
    assert cfg == root / "config/sim.yaml"
    assert (root / yaml.safe_load(cfg.read_text())["sensor_spec"]).is_file()


def test_chase_capture_pairs_only_rendered_frames_with_sim_time(tmp_path):
    from PIL import Image

    stamps = io.StringIO()
    index = 0
    rgba = np.array([[[11, 22, 33, 255]]], dtype=np.uint8)
    for stamp, pixels in [(0.1, np.array([])), (0.2, rgba), (0.3, rgba[..., :3])]:
        index = isaac_walk.save_chase_frame(tmp_path, stamps, index, stamp, pixels)
    paths = sorted(tmp_path.glob("rgb_*.png"))
    assert [p.name for p in paths] == ["rgb_0000.png", "rgb_0001.png"]
    assert [json.loads(line)["t_s"] for line in stamps.getvalue().splitlines()] == [0.2, 0.3]
    for path in paths:
        with Image.open(path) as frame:
            assert frame.getpixel((0, 0)) == (11, 22, 33)


def test_quat_matrix_yaw_90():
    q = np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)])
    assert np.allclose(quat_matrix(q) @ [1, 0, 0], [0, 1, 0], atol=1e-9)


def test_demo_timeline_is_ordered_and_uses_known_requests():
    times = [t for t, _, _ in isaac_walk.TIMELINE]
    assert times == sorted(times) and times[-1] < isaac_walk.END_S
    assert {n for _, n, _ in isaac_walk.TIMELINE} <= {"stand_up", "balance", "pitch", "move"}
    assert any(n == "pitch" and p["y"] > 0 for _, n, p in isaac_walk.TIMELINE)
    assert any(n == "pitch" and p["y"] < 0 for _, n, p in isaac_walk.TIMELINE)


def test_bridge_check_stands_at_spawn_until_external_command():
    timeline = isaac_walk.motion_timeline(teleop=False, ros_check=True)
    state = {"next": 0}
    actions = [name for t in range(45) for name, _ in isaac_walk.due(t, state, timeline)]
    assert actions == ["stand_up", "balance"]
    demo = isaac_walk.motion_timeline(teleop=False, ros_check=False)
    assert any(name == "move" and params["z"] for name, params in
               isaac_walk.due(20., {"next": 0}, demo))


def test_container_paths_follow_lp_b2_dir(monkeypatch):
    monkeypatch.setenv("LP_B2_DIR", "/b2")
    cfg = {"robot": {"urdf": "b2/models/x.urdf", "usd_cache": "b2/runs/c"},
           "policy": {"model": "b2/models/p.pt"}}
    isaac_walk.resolve(cfg)
    assert cfg["robot"]["urdf"] == "/b2/models/x.urdf" and cfg["policy"]["model"] == "/b2/models/p.pt"


def test_exceptions_give_non_zero_exit_code_instead_of_raising():
    def boom():
        raise PermissionError("cannot write /b2/runs/lp_sim/usd")

    assert isaac_walk.exit_code(boom) == 1
    assert isaac_walk.exit_code(lambda: None) == 0
    assert isaac_walk.exit_code(lambda: sys.exit(0)) == 0


def _fake_isaac_51(monkeypatch, dof_names):
    """Install omni.physics.tensors / omni.usd stand-ins with Isaac Sim 5.1's signatures."""
    import types

    calls = {}

    class View:
        shared_metatype = types.SimpleNamespace(dof_names=dof_names)

        def get_root_transforms(self):
            return np.zeros((1, 7), dtype=np.float32)

        def __getattr__(self, name):  # set_root_transforms, set_dof_positions, ...
            return lambda *a, **k: None

    class SimView:
        def set_subspace_roots(self, pattern):
            calls["roots"] = pattern

        def create_articulation_view(self, pattern):
            calls["root"] = pattern
            return View()

    def create_simulation_view(frontend_name, stage_id=-1):  # exact 5.1 signature
        calls["frontend"], calls["stage_id"] = frontend_name, stage_id
        return SimView()

    tensors = types.ModuleType("omni.physics.tensors")
    tensors.create_simulation_view = create_simulation_view
    usd = types.ModuleType("omni.usd")
    usd.get_context = lambda: types.SimpleNamespace(get_stage_id=lambda: 7)
    omni, physics = types.ModuleType("omni"), types.ModuleType("omni.physics")
    omni.physics, omni.usd, physics.tensors = physics, usd, tensors
    for name, mod in {"omni": omni, "omni.physics": physics, "omni.physics.tensors": tensors,
                      "omni.usd": usd}.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return calls


def test_ensure_uses_the_isaac_51_tensor_api(monkeypatch):
    import yaml

    from lp_locomotion import legs
    from lp_sim.b2 import B2Sim

    calls = _fake_isaac_51(monkeypatch, list(reversed(legs.JOINT_NAMES)))
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "config/sim.yaml").read_text())
    b2 = B2Sim(cfg, "/World/B2/base_link", policy=object())
    b2.ensure()
    assert calls == {"frontend": "numpy", "stage_id": 7, "roots": "/", "root": "/World/B2/base_link"}
    assert b2.num_dofs == 12 and list(b2.index) == list(range(11, -1, -1))


class _Attr:
    def __init__(self, value):
        self.value = value

    def IsValid(self):
        return self.value is not None

    def Set(self, value):
        self.value = value


class _Prim:
    def __init__(self, path, drive):
        self.path, self.attr = path, _Attr(drive)

    def GetPath(self):
        return self.path

    def GetName(self):
        return self.path.rsplit("/", 1)[-1]

    def GetAttribute(self, name):
        return self.attr if name == "drive:angular:physics:type" else _Attr(None)


def test_imported_drives_become_force_drives_so_gains_are_newton_metres():
    from lp_sim.robot import use_force_drives

    prims = [_Prim("/World/B2/joints/FL_hip_joint", "acceleration"),
             _Prim("/World/B2/joints/FL_foot_joint", None),
             _Prim("/World/B2x/joints/other_joint", "acceleration")]
    stage = type("Stage", (), {"Traverse": lambda self: iter(prims)})()
    assert use_force_drives(stage, "/World/B2") == ["FL_hip_joint"]
    assert [p.attr.value for p in prims] == ["force", None, "acceleration"]


def test_move_is_resent_like_a_teleop_client_until_stopped():
    timeline = [(0.0, "stand_up", {}), (1.0, "move", {"x": 0.4, "y": 0.0, "z": 0.0}),
                (3.0, "move", {"x": 0.0, "y": 0.0, "z": 0.0})]
    state = {"next": 0}
    sent = []
    for i in range(0, 400):  # 4 s at 100 Hz
        sent += [(round(i * 0.01, 2), n, p) for n, p in isaac_walk.due(i * 0.01, state, timeline)]
    moves = [t for t, n, p in sent if n == "move" and p["x"] > 0]
    assert moves[0] == 1.0 and moves[-1] < 3.0
    assert max(b - a for a, b in zip(moves, moves[1:])) <= isaac_walk.MOVE_RESEND_S + 0.011
    assert [n for t, n, p in sent if t >= 3.0] == ["move"]  # the stop is sent once, then silence


def test_load_world_entry_reports_errors_as_exit_code(monkeypatch):
    from lp_sim import isaac_load_world as ilw

    monkeypatch.setattr(ilw, "main", lambda: 0)
    assert ilw.entry() == 0
    monkeypatch.setattr(ilw, "main", lambda: 1)
    assert ilw.entry() == 1

    def boom():
        raise PermissionError("x")

    monkeypatch.setattr(ilw, "main", boom)
    assert ilw.entry() == 1


def test_parse_accepts_procedural_world_and_spawn_asset():
    args = isaac_walk.parse([
        "--world", "room-4", "--seed", "7",
        "--world-usd", "/b2/run/world.usda",
        "--ros", "--teleop",
    ])

    assert args.world == "room-4"
    assert args.seed == 7
    assert args.world_usd == "/b2/run/world.usda"
