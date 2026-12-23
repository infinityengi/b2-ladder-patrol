# Real recordings: detection is not localization

The [public dataset](https://huggingface.co/datasets/infinity12443/b2-ladder-patrol-rosbags/tree/a02a06e5b6bf7bd4ef4bad91abd7cb9eb8a80c28)
contains two ROS 2 SQLite recordings with file-level Zstandard compression.
Each `bags/` directory below contains `metadata.yaml` and its `.db3.zstd`
file. Keep these files together. Check the file digest before using a local
copy. The project does not require downloading either recording.

| Folder inside `bags/` | Recording | Duration | Compressed bytes | Reviewed frames |
|---|---|---:|---:|---:|
| `b2-rgbd-lidar-20261128-214907` | `all_20261128_214907` | 270.8 s | 12,737,300,758 | 44 |
| `b2-rgbd-lidar-mapping-20261129-0440` | `bag01` | 540.9 s | 24,239,910,502 | 35 |

```text
a49c47c1e1dae92c0d6b63db1738ffde4fd538259b87194dc6b8393c7a70b274  all_20261128_214907_0.db3.zstd
a79665ba4c5cdd566c18006e983518964059c045a8b288b89af53af970c33b17  bag01_0.db3.zstd
```

The first recording has 345,293 messages and the second has 678,056.
Both include `/camera_depth/head/color/image_raw`,
`/camera_depth/head/depth/image_rect_raw`, camera information, `/scan_cloud`,
`/imu/data`, `/tf` and `/tf_static`. Only `bag01` also lists `/odom` with
messages. Topic presence does not guarantee continuous pose coverage.
RGB (1280×720) and depth (848×480) are not registered.
Extrinsics and clock alignment remain uncertain. Treat recordings as offline
inputs only; isolate replay from any live robot or command transport.

## Comparing predictions with reviewed proposals

**The annotations were model-assisted.** The `b2-ladder-pilot` CVAT task
started with OWLv2 proposals at the Option A settings. The review instructions
were to delete false boxes, resize loose ones and add misses. The accepted
export (version 1) is not a blind annotation set. In the public subset, 115
of 146 reviewed boxes exactly match an Option A proposal after rounding each
coordinate to the nearest pixel. This overlap can favor Option A. The numbers
describe agreement with the reviewed export, not an independent accuracy gain.

I compared saved OWLv2 predictions with owner-reviewed CVAT boxes. A match
needs at least 50% intersection over union. Greedy matching uses the highest
overlap first and gives each prediction and annotation at most one match.
These are **instance** metrics, not the fraction of frames containing a box.

| Sample and profile | Matches | Annotations | Predictions | Recall | Precision |
|---|---:|---:|---:|---:|---:|
| Published bags, baseline | 15 | 146 | 15 | 10.27% | 100% |
| Published bags, Option A | 135 | 146 | 177 | 92.47% | 76.27% |
| Full study, baseline | 25 | 271 | 25 | 9.23% | 100% |
| Full study, Option A | 254 | 271 | 314 | 93.73% | 80.89% |

The earlier two-prompt baseline kept the best box above a 0.74 threshold.
Option A used seven prompts, a 0.30 threshold, non-maximum suppression at
0.50 overlap and up to five boxes. On the 79-frame subset Option A had
120 additional matches but left 42 predictions unmatched. Several settings
changed together; this does not isolate the effect of any single parameter.

Run `make verify` to re-score the [79-frame subset](../evidence/public-boxes.json)
including 11 negative frames. The [full study](../evidence/real-detection.json)
also included 71 frames from `patrol_20261129_051438`, which is not in this
dataset revision. The full 150-frame sample has 124 positive and 26 negative
frames, includes 60 deliberately difficult examples and labels reflections
as ladders. The subset is not an independent holdout, and frames
from a recording are correlated. Do not extrapolate these rates to a site.

## Why no real map pins?

In a **different** [no-motion replay](../evidence/recordings.json), the detector
returned boxes in 14/30 samples from the first 120 seconds of `bag01`, 41/66
patrol samples and 10/17 `ladderWithSticker` samples. None had a validated base
pose in that replay. This does not rule out mapping other intervals with
different inputs. The [reconstruction study](real-to-sim.md) did exactly that.
Neither the patrol nor sticker recording is bundled with the two public bags.

The public bags are credited to the B2 hackathon recording contributors.
The linked dataset revision specifies no data licence. Check with the owner
before reuse; public access does not extend the software licence to the data.
See [sensor metadata](sensor-spec.md), [credits](../NOTICE) and [data rights](../DATA_RIGHTS.md).
