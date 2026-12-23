# Real recordings: detection is not localization

The [public dataset](https://huggingface.co/datasets/infinity12443/b2-ladder-patrol-rosbags/tree/82fd3b6d25b21d2432f8bbb425814e1118077985)
contains four ROS 2 SQLite recordings from the robot. Each folder below holds
`metadata.yaml` and one database file; keep them together. Check the digest
before using a copy. `make verify` and `make demo` do not need any of them.

| Folder inside `bags/` | Recording | Duration | Messages | Bytes | Reviewed frames |
|---|---|---:|---:|---:|---:|
| `b2-rgbd-lidar-20261128-214907` | `all_20261128_214907` | 270.8 s | 345,293 | 12,737,300,758 | 44 |
| `b2-rgbd-lidar-mapping-20261129-0440` | `bag01` | 540.9 s | 678,056 | 24,239,910,502 | 35 |
| `b2-rgb-lidar-patrol-20261129-051438` | `patrol_20261129_051438` | 262.6 s | 44,238 | 9,810,137,610 | 71 |
| `b2-short-20261128-004842` | `rosbag2_2026_11_28-00_48_42` | 36.6 s | 71,375 | 4,324,941,824 | 0 |

```text
a49c47c1e1dae92c0d6b63db1738ffde4fd538259b87194dc6b8393c7a70b274  all_20261128_214907_0.db3.zstd
a79665ba4c5cdd566c18006e983518964059c045a8b288b89af53af970c33b17  bag01_0.db3.zstd
e1c74ae6a4424b2e803ffe7e7e3bc98fb921ec0fc18f8f6e0c9c3b68ab258c8b  patrol_20261129_051438 (.db3.zstd)
c362aed428581927ac53b440a15c2853ce2f7972ac25f5d45d5134e48a04ceba  rosbag2_2026_11_28-00_48_42 (.db3, uncompressed)
```

The first two recordings include `/camera_depth/head/color/image_raw`,
`/camera_depth/head/depth/image_rect_raw`, camera information, `/scan_cloud`,
`/imu/data`, `/tf` and `/tf_static`. Only `bag01` also lists `/odom` with
messages. The patrol recording has RGB, camera information, IMU, lidar and
velocity commands, but **no depth and no transforms**, so it can be used for
image detection and not for placing ladders on a map.
Topic presence does not guarantee continuous pose coverage.
RGB (1280×720) and depth (848×480) are not registered.
Extrinsics and clock alignment remain uncertain. Treat recordings as offline
inputs only; isolate replay from any live robot or command transport.

## Run the detector on a recording

[`lp_bagreplay`](../lp_bagreplay/bag.py) opens a recording read-only, saves
RGB frames with their time offsets, and runs [OWLv2](../lp_perception/owlv2.py)
on them. [The README](../README.md#from-a-raw-robot-recording-to-ladder-boxes)
has the commands. The `real-recording` profile in
[detector.yaml](../config/detector.yaml) holds the Option A settings below.

Compressed recordings are unpacked to a temporary folder first and removed
afterwards. Allow well over the compressed size in free space and choose the
location with `--work-dir`. The output is image boxes only, not map positions.

I re-ran this code on the CPU over all 150 reviewed frames with the pinned
model revision, PyTorch 2.10.0 and Transformers 4.57.3. It gave the same 254
matches from 314 predictions, with every coordinate within 0.003 pixels of the
[saved boxes](../evidence/public-boxes.json). That run read saved JPEG frames;
bag reading was checked separately on `ladderWithSticker`, a real uncompressed
recording, and on small compressed test bags. Inference took about five
seconds per frame on 16 CPU cores.

## Comparing predictions with reviewed proposals

**The annotations were model-assisted.** The `b2-ladder-pilot` CVAT task
started with OWLv2 proposals at the Option A settings. The review instructions
were to delete false boxes, resize loose ones and add misses. The accepted
export (version 1) is not a blind annotation set. Of the 271 reviewed boxes,
222 exactly match an Option A proposal after rounding each coordinate to the
nearest pixel. This overlap can favor Option A. The numbers
describe agreement with the reviewed export, not an independent accuracy gain.

I compared saved OWLv2 predictions with owner-reviewed CVAT boxes. A match
needs at least 50% intersection over union. Greedy matching uses the highest
overlap first and gives each prediction and annotation at most one match.
These are **instance** metrics, not the fraction of frames containing a box.

| Recording and profile | Matches | Annotations | Predictions | Recall | Precision |
|---|---:|---:|---:|---:|---:|
| `all_20261128_214907`, Option A | 78 | 87 | 101 | 89.66% | 77.23% |
| `bag01`, Option A | 57 | 59 | 76 | 96.61% | 75.00% |
| `patrol_20261129_051438`, Option A | 119 | 125 | 137 | 95.20% | 86.86% |
| **All 150 frames, Option A** | **254** | **271** | **314** | **93.73%** | **80.89%** |
| All 150 frames, baseline | 25 | 271 | 25 | 9.23% | 100% |

![Option A boxes on one frame from each recording](../media/real-detections.jpg)

*One frame per recording, chosen because it shows no people. Orange boxes are
raw Option A output, including overlapping duplicates of one stepladder.*

The earlier two-prompt baseline kept the best box above a 0.74 threshold.
Option A used seven prompts, a 0.30 threshold, non-maximum suppression at
0.50 overlap and up to five boxes. It had 229 additional matches and left 60
predictions unmatched. Of those 60, 56 lie at least 80% inside a reviewed
ladder box: mostly a second box on a ladder part. None of the 26 ladder-free
frames got a box. Several settings
changed together; this does not isolate the effect of any single parameter.

Run `make verify` to re-score [all 150 frames](../evidence/public-boxes.json)
against the [per-recording counts](../evidence/real-detection.json). The sample
has 124 positive and 26 negative frames, includes 60 deliberately difficult
examples and labels reflections as ladders. It is not an independent holdout,
and frames from a recording are correlated. Do not extrapolate these rates to
a site.

## Why no real map pins?

In a **different** [no-motion replay](../evidence/recordings.json), the detector
returned boxes in 14/30 samples from the first 120 seconds of `bag01`, 41/66
patrol samples and 10/17 `ladderWithSticker` samples. None had a validated base
pose in that replay. This does not rule out mapping other intervals with
different inputs. The [reconstruction study](real-to-sim.md) did exactly that.
The sticker recording is not part of the public dataset.

The recordings are credited to the B2 hackathon recording contributors.
The linked dataset revision specifies no data licence. Check with the owner
before reuse; public access does not extend the software licence to the data.
See [sensor metadata](sensor-spec.md), [credits](../NOTICE) and [data rights](../DATA_RIGHTS.md).
