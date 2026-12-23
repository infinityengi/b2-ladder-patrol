# Turning a recording into a simulated room

**Question:** if a simulated lidar follows the recorded trajectory, does it
see the same free space? I used `bag01` to build a scene, replayed the recorded
poses and compared simulated and recorded ranges. This study is separate from
the five procedural navigation trials.

![The bag01 heightfield opened as a USD stage in Isaac Sim](bag01-heightfield.png)

## Reconstruct and replay

I used the **424 to 540 second** window of `bag01` with map-frame poses.
I accumulated lidar returns in that frame, removed ceiling points
and discretized the surface into **219 × 170** cells at **10 cm** resolution.
A maximum-height grid represents obstacles as columns. A 0.5 m corridor
around the recorded path was cleared. The USD export opened in Isaac Sim 5.1
with 37,230 vertices and 73,684 triangles. The ladder proxies are unverified.

In MuJoCo a kinematic base followed **560 poses over 116 seconds**. It cast
480 beams per pose. The pose sequence came from the recording, not a learned
walking policy. For the range comparison I instead sampled 40 recorded scans
and cast 24,000 rays from their recorded origins in the same directions.

| Comparison | Measured result | Interpretation |
|---|---|---|
| Simulated minus recorded lidar range, 23,990 hits | −1.015 m signed median, 1.087 m median absolute error, 3.770 m absolute 95th percentile | The simulated sensor often saw a wall too soon. |
| Recorded points to heightfield surface | 0.279 m median one-way distance | Nearby surfaces do not guarantee matching free space. |
| Virtual vs recorded occupancy, 0.1 m cells | 0.103 intersection over union | The sparse virtual scan covered little of the denser physical map. |

The visible spikes are a consequence of the heightfield representation.
Filling every cell beneath its highest return closes gaps between surfaces.
A useful follow-up is to evaluate a representation that preserves openings,
using held-out rays rather than visual similarity alone.

## Alternative mapping paths

![KISS-ICP and FAST-LIO trajectories before and after rigid alignment](bag01-trajectories.png)

- **Odometry:** KISS-ICP used lidar alone without deskew. FAST-LIO2 combined
  lidar and inertial data. Over a shared 174.5 s window, 1,540 paired poses
  disagreed by 2.59 cm RMS after rigid alignment. Neither trajectory is ground
  truth. Per-point times were synthesized for FAST-LIO2.
- **Surfaces:** using the KISS-ICP trajectory, nvblox placed 72% of its sampled
  mesh points within 5 cm of the map versus 64% for Open3D Poisson. In the
  reverse direction, only 39% of map points were within 10 cm of the nvblox
  mesh versus 83% for Poisson. Neither mesh was watertight.
- **Appearance:** the earlier Gaussian splatting study reported 39.46 and
  35.52 dB PSNR on two nearby-view splits. Every eighth registered frame
  was held out, so these measure interpolation, not generalization to new
  routes. Splats are not collision geometry.

These are reports from the reconstruction experiments, not outputs of
`make demo`. This repository includes the figures and measured comparisons,
not the mapping containers, source scans or trained splats.
[Data manifest](real-data.md) · [Patrol architecture](architecture.md)
