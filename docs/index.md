# B2 Ladder Patrol: video guide

All three videos are silent. The [project README](../README.md) links to
each file. Open `index.html` locally to pause at the examples below.

## Watch the passing trial

In `media/B2-room4.mp4` (59 s), the 198
detector images play in order at four samples per second for 49.5 s,
followed by a 9.5 s results card. Playback is not real time.
Each pose and box comes from the same detector call. A numbered box
means the registry assigned a tag; a candidate box did not receive one.
The map, path and eight pin positions show the **final** state throughout.
They do not show when each pin first appeared.

| Replay time | What to look for |
|---|---|
| 0:00 | Sample 1: the ladder in the background gets provisional tag `LAD-001`. |
| 0:17 | Sample 69: the camera is closer. The registry links a second viewpoint to the same tag. |
| 0:29.5 | Sample 119: a different ladder is in the foreground. The original tag now has four qualifying revisits. |
| 0:49.5 | Results card: compare the four matched references with the eight predicted pins. |

Seed 1 (`room1-20261222T020435Z-2815118`, revision `244cb7b`) passed:
94.14% mapped, 24.942 m traveled, four of four ladders matched, consistent
re-identification and 0.1771 m mean error across the four matches. Four
additional predictions were unmatched. **Recall was 100%; only half of the
predicted pins matched.** Coverage of the map is not camera coverage.

Only one of five seeds passed. Two ran out of sensor-based recovery options;
two stopped at footprint or turn vetoes. The [full results](submission/b5-results-20261222.md)
include both unsuccessful camera trials. Neither is footage of the pass.

## Walkthrough and short edit

Both open with ten seconds of a **different, failed** chase-camera trial
(69.95% mapped, 12.198 m). The 29-second cut follows it with seven seconds
of detector playback and the tag example. The 2:03 walkthrough continues:

| Time | Scene |
|---|---|
| 0:10 | Architecture: sensor observations feed the registry and planner; simulator truth is for vetoes and scoring. |
| 0:19 | Passing trial: detector images beside the final map, as described above. |
| 1:18 | [Three views](../evidence/ladder-001.json), one identity: 23 observations and four revisits. |
| 1:30 | [Modeled CPU navigation](../evidence/cpu-navigation.json) improves from one pass to four. |
| 1:41 | [Offline OWLv2](../evidence/recordings.json): boxes on two public hackathon patrol images at about 24 and 96 seconds. Neither has a verified map pose. |
| 1:53 | [Five Isaac trials](../evidence/room-trials.json): one pass, two recovery failures and two motion vetoes. |

![Sensor, registry, navigation and evaluation paths](patrol.svg)

## What changed

The original room explorer could turn toward a gap that lidar saw between ladder legs, only to stop at the simulator's final footprint veto. The updated explorer combines registered ladder footprints and low-depth returns with a turn-feasible planner and bounded recovery. It does not relax clearance margins or use ground truth to choose a route. The CPU rehearsal models the camera; it does not validate the live camera, gait or timing.

## CPU rehearsal before the Isaac series

| CPU seed | Baseline distance / coverage | Updated distance / coverage | Updated gate |
| --- | ---: | ---: | --- |
| 0 | 19.14 m / 87.61% | 68.97 m / 100.00% | Pass |
| 1 | 34.36 m / 84.08% | 33.46 m / 87.03% | Pass |
| 2 | 37.63 m / 95.78% | 67.61 m / 98.84% | Pass |
| 3 | 3.90 m / 48.69% | 18.95 m / 67.06% | Fail: low coverage |
| 4 | 5.35 m / 80.88% | 49.04 m / 99.37% | Pass |

Both series logged zero modeled footprint contacts. The strict `--check`
requires all five seeds to complete 600 s without a terminal stop or contact,
travel at least 15 m, map at least 80% and avoid veto stalls longer than 10 s.

## Earlier experiments, not the five-seed benchmark

| Historical experiment | Outcome |
| --- | --- |
| Archived Isaac seed 1 (`bp-m3-4-20261220T002345`) | 8.779 m, 64.69% coverage, no fall or collision. Stopped at the footprint turn guard. No `scores.json`; not accepted. This predates the five trials above. |
| Archived 96-frame detection baseline | 4/4 matches and 8 unmatched pins. One match came from a room-scale background cluster. |
| Updated detection on the same frames | **Experimental:** 3/4 matches, 1 unmatched pin, 0.087 m mean error for matched pins. GT-003 missed. CPU SAM 2 fallback scored 2/4 and was not adopted. |

The patrol stills are from `patrol_20261129_051438`, not one of the two
[published recordings](real-data.md). See [reconstruction](real-to-sim.md),
[architecture](architecture.md) and [attribution](../NOTICE).
