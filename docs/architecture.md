# From a camera box to a map pin

![Mapping and evaluation paths](patrol.svg)

## The simulated patrol

1. **Observe.** The Isaac Sim 5.1 bridge publishes simulated camera, lidar,
   pose and timing data. [The observer](../lp_perception/observer.py) takes
   RGB boxes, separate camera intrinsics, depth, lidar and pose. It projects
   points into the detection frustum and rejects wall-like or room-sized
   fits. A box alone cannot place a ladder on a map.
2. **Associate.** The [pin estimator](../lp_perception/pin.py) combines
   viewpoints. The [registry](../lp_memory/registry.py) stores tags, poses and
   footprints in SQLite. Nearby positions and overlapping bodies help associate
   partially occluded observations. A unique shared body can retain a tag
   when a tip estimate moves. Two observations suffice for export, **not**
   for verified identity. The numerical fixtures retain provisional pins.
3. **Choose a route.** The [grid](../lp_mapping/grid.py) distinguishes
   unknown, free and occupied cells. Lidar and odometry feed occupancy;
   low depth returns and registry footprints add obstacles. The
   [explorer](../lp_mapping/explore.py) selects reachable frontiers, checks
   turns and tries bounded straight recovery. It uses neither Nav2 nor
   FAST-LIO2 for these patrol trials.
4. **Constrain motion.** Simulator geometry may veto a proposed movement;
   it cannot choose a route or create a tag. ROS 2 `/cmd_vel` requests
   reach the [simulated sport interface](../lp_locomotion/sport_mode.py)
   and [external policy adapter](../lp_locomotion/policy.py). This safety
   backstop is not available from recorded images.
5. **Score separately.** [Coverage](../lp_mapping/collision.py) counts
   observed cells in the reference zone reachable from spawn at the
   specified robot clearance. The [camera metric](../lp_mapping/camera_coverage.py)
   instead counts obstacle cells seen by the camera model. Neither counts
   completed inspections.

## What constitutes a match

The [scorer](../lp_eval/score.py) greedily assigns eligible prediction/reference
pairs by increasing XY distance within **0.30 m**, using each once. Generic
ladder predictions can match any ladder type. Recall divides matches by
references, precision by predictions. The mean error excludes all unmatched
pins and is therefore bounded by the match radius.

Each sighting is grouped by its nearest reference within the same radius.
Distinct viewpoints are at least **0.75 m** apart. The historical check
required one tag per reference group. This edition requires a distinct,
nonblank tag for every exported pin, including unmatched candidates, and
checks that each reference group agrees with its matched pin.
Re-scoring the five bundled runs under that stronger rule leaves the archived
results unchanged. The [finalizer](../lp_mapping/finalize.py) separately
requires a revisit for each reference when evaluating the benchmark.
Precision was not a pass criterion. [Full thresholds and exits](submission/b5-results-20261222.md).

## Reproduction boundaries

| Available here | External or historical |
|---|---|
| [Bag reader and OWLv2 adapter](real-data.md#run-the-detector-on-a-recording) for recorded images | Recordings and model weights are downloaded separately. |
| Procedural scenes, sensor contracts, CPU navigation, XY and box scoring | The measured Isaac run needed external robot assets, the walking policy, detector service, isolated ROS graph and simulator runtime. |
| `python -m lp_eval.replay --help` describes the saved-snapshot interface | This expects `snap_*.npz`, prior results and a reference. It is not a raw ROS bag reader; `lp_bagreplay` is. Those snapshots are not required by `make verify`. |
| Numerical observations, result JSON, clips and [reconstruction study](real-to-sim.md) | Original imagery, full meshes, SLAM and reconstruction toolchains are not installed with this package. |

The original Isaac series used source revision
`244cb7b7cf7b9321a6932fee49d7e34265cd67cb`. The CPU export came from
`8b8234f2bff5627f6ea7665f5e4ecd8a8804317b` with the same planner and
observer. The [archive](submission/b5-results-20261222.md) uses historical
source identifiers, not hashes in this independent repository. This release
adds the bag reader, detector adapter, standalone path fixes, verification, stricter identity scoring and presentation.

`config/sim.yaml` describes the integration. `LP_ROOT` overrides the source
root, `LP_B2_DIR` the external robot data directory and `RK_TWIN_MESH` the
optional Poisson mesh. Presence of a mesh does not imply a validated patrol.
See [asset credits](../NOTICE) and [sensor assumptions](sensor-spec.md).
