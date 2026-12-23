# B2 Ladder Patrol

**Can a quadruped recognize the same ladder when it comes back?** I built a
perception and mapping prototype for the Unitree B2 that finds ladders in
camera images, places them on a map with depth, lidar and odometry, and gives
each one a persistent tag.

| | Result | Caveat |
|---|---|---|
| **Real robot recordings** | **254/271** reviewed ladder boxes matched across 150 frames (93.7% recall, 80.9% precision) | The detector [proposed the initial labels](docs/real-data.md), so this is agreement after review, not blind accuracy. Image detection only. |
| **Simulated patrol** | All **4** ladders found and mapped to **17.7 cm** mean error in the passing layout | **One of five** Isaac Sim layouts passed, and that run also left four extra pins. |

[**Watch the 59 s replay**](media/B2-room4.mp4) · [2:03 walkthrough](media/B2-walkthrough.mp4) · [Trial results](docs/submission/b5-results-20261222.md) · [Public ROS bags (51 GB)](https://huggingface.co/datasets/infinity12443/b2-ladder-patrol-rosbags)

[![OWLv2 ladder boxes on one frame from each of three real B2 recordings](media/real-detections.jpg)](docs/real-data.md)

*Real B2 camera frames, one per recording, with raw detector output.
Some ladders get a second, overlapping box: 56 of the 60 unmatched boxes lie
at least 80% inside a ladder that was already reviewed.*

[![Replay: two RGB detections and the final map of eight predicted pins](media/room4.jpg)](media/B2-room4.mp4)

*Isaac Sim, room-4, seed 1. All 198 detector images play at four samples per
second. The arrow moves over the **final** map, not a live reconstruction.*
Open [index.html](index.html) in a local checkout to jump between three views
of the same ladder. The [29 s cut](media/B2-short.mp4) and walkthrough open with a **different,
failed** chase-camera trial. [Video descriptions and timestamps](docs/index.md).

## What I built

- **From pixels to tags.** I project OWLv2 detections into 3D, reject implausible
  surfaces and associate repeated observations with a [SQLite registry](lp_memory/registry.py).
- **From raw bags to boxes.** [`lp_bagreplay`](lp_bagreplay) reads the ROS 2
  recordings without a ROS installation and runs the detector on their frames.
- **Planning around ladder legs.** A lidar ray can pass through a gap the robot
  cannot turn in. I combined low depth returns and stored ladder footprints
  with [turn checks](lp_mapping/turn_feasible.py) and bounded recovery.
- **Evaluation.** I separated navigation, map accuracy and real-image detection,
  and compared recorded scans with a reconstructed world. The [scorer](lp_eval/score.py)
  checks that observations and final pins agree on distinct identities.

The robot model, walking policy and detector are upstream work. Apache-2.0
covers original contributions, not the adapted SightHound simulator code or
recordings. See [credits and permission scope](NOTICE).

## Architecture

![Isaac sensor fusion, persistent tags, sensor-based planning, simulator veto and a separate recorded-data study](docs/patrol.svg)

[Architecture and code map](docs/architecture.md) · [Sensor assumptions](docs/sensor-spec.md) · [What remains](docs/limitations.md)

## What worked

| Experiment | Result | Interpretation |
|---|---|---|
| Isaac Sim 5.1 + ROS 2 | **1/5** layouts passed | Two ran out of recovery options; two stopped at the simulator veto. |
| Passing layout | **94.14%** mapped in **24.942 m** | 4,690/4,982 reachable cells known. Camera coverage of obstacle cells was only 56.82%. |
| Landmark quality, same run | **4/4** references found, **4/8** pins matched | 100% recall, 50% precision. Mean XY error **17.71 cm** on matches only. |
| Modeled CPU navigation | **1/5 → 4/5** layouts passed | Zero modeled footprint contacts in both series. Seed 3 still missed coverage. |
| Real-image boxes, 150 frames | **254/271** reviewed boxes matched | 93.73% recall, 80.89% precision, no box on any of 26 ladder-free frames. An earlier configuration matched 25/271. [Study design and label bias](docs/real-data.md). |

[![The same tag in three viewpoints, including a second ladder in the foreground](media/ladder-001.png)](evidence/ladder-001.json)

`LAD-001` had 23 observations and four qualifying revisits. Its final pin was
5.8 cm from reference `GT-004`. [Trace the samples](evidence/ladder-001.json)
or [inspect the full run](evidence/room4/seed1.json).

## Try it on a CPU

From a checkout with Python 3.10 or 3.12, venv support, pip and Make:

```sh
python3 -m venv ../b2-env
. ../b2-env/bin/activate
python -m pip install -e '.[dev]'
make verify
make demo
```

**`make verify`** re-scores the five layouts and all 150 reviewed
camera frames. **`make demo`** runs five modeled 600-second navigation trials; it exits
successfully when the table is complete, not when every seed passes. The strict
`python -m lp_mapping.room4_rehearsal --check` exits nonzero on this baseline
because seed 3 reaches 67.06% instead of 80%. Neither command needs raw bags,
weights, ROS, a GPU or a robot.

### From a raw robot recording to ladder boxes

No ROS installation is needed. The smallest public recording is a 4.3 GB
download:

```sh
python -m pip install -e '.[bags,detect]' huggingface_hub
hf download infinity12443/b2-ladder-patrol-rosbags --repo-type dataset \
  --include 'bags/b2-short-20261128-004842/*' --local-dir ../b2-data
BAG=../b2-data/bags/b2-short-20261128-004842
python -m lp_bagreplay info "$BAG"
python -m lp_bagreplay extract "$BAG" --out runs/short --every-s 1
python -m lp_bagreplay detect runs/short
```

`detect` downloads OWLv2 on first use, runs on the CPU by default and writes
`runs/short/detections.json`. [Details and disk needs](docs/real-data.md#run-the-detector-on-a-recording).

For the test suite run `make lint` and `make test`. For a standalone world
export run `python scripts/gen_world.py room-4 --seed 1 --out runs/room4`.
[Reproduction boundaries and source revisions](docs/architecture.md#reproduction-boundaries).

## From recordings to simulation

I used a separate `bag01` reconstruction to test how well a simulated lidar
sees the recorded space. The heightfield closed openings: simulated ranges
were about **1 m too short** at the median. This is a kinematic replay, not
the procedural room in the patrol video.

[![Recorded room converted to a heightfield and loaded in Isaac Sim](docs/bag01-heightfield.png)](docs/real-to-sim.md)

[Real-to-sim study](docs/real-to-sim.md) · [Detector comparison and data manifest](docs/real-data.md) · [Numerical evidence](evidence/README.md)

**Scope:** simulation and offline recordings only. No hardware actuation,
label reading, inspection verdict or ladder safety certification.

**Om Prakash Sahu** · [@infinityengi](https://github.com/infinityengi) · [Contributing and Pages](CONTRIBUTING.md) · [License](LICENSE) · [Notice](NOTICE) · [Data rights](DATA_RIGHTS.md)
