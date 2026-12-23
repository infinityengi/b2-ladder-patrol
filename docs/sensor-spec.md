# B2 ladder patrol sensor spec

Source of truth: [sensor spec](../config/sensor_spec.yaml) (checked by `python3 -m lp_core.sensor_spec --check`).
Every number has `value`, `provenance` (measured / cad / estimated / unverified), `uncertainty` (null only for unverified) and `source`.
TF publishers: [frames](../config/frames.yaml) (one authority per transform).

The reference recording was `ladderWithSticker` (18.36 s), not one of the
[four public bags](real-data.md). Paths in the YAML `source` fields identify
historical calibration inputs, not files needed to run the CPU examples.

| Item | Value | Provenance |
|---|---|---|
| RGB size | 1280x720, plumb_bob | measured |
| RGB K | fx 645.57, fy 644.83, cx 643.50, cy 361.96 | unverified (driver-reported, no uncertainty) |
| RGB rate | 30.0 Hz | measured (±0.06) |
| Depth size | 848x480 | measured |
| Depth K | f 431.05, cx 425.93, cy 241.04, no distortion | unverified |
| Depth rate | 30.0 Hz, registered_to_rgb = false | measured |
| depth_to_color translation | [-0.0591, 0.0001, 0.0005] m | estimated (registers on held-out bags) |
| 3D lidar | 10 Hz, frame `lidar_link`, ~37k points/cloud, fields x y z intensity ring timestamp | measured |
| IMU | 100 Hz, frame `imu_link` | measured |
| base_link→camera forward | 0.39079 m | cad (not physically measured) |
| base_link→lidar z | 0.1785 m | cad |
| real.yaml assumed (0.45/0.13 m, pitch -0.2219 rad; lidar z 0.10) | | unverified |
| camera→lidar rotation | pitch -3.7…-1.4°, yaw 0.9…2.1°, roll ≤0.7° | estimated |
| camera→lidar translation, base→imu translation | unobservable / no source | unverified |

## Calibration limits
- No tape measurement of the camera mount exists. The data cannot confirm or replace the CAD 0.39079 m.
- Intrinsics are the camera driver's factory values; they were not re-calibrated and no uncertainty is published, so they are marked unverified rather than given an invented error.
- Uncertainties on cad/estimated entries are stated planning bounds, not measurements.
- Rate uncertainty (±0.06 Hz) is one message over the 18.4 s bag.
- Bag frame ids are `head_color_optical_frame` / `head_depth_optical_frame`; the spec uses the stack names `camera_color_optical_frame` / `camera_depth_optical_frame` (recorded in `bag_frame_id`).
- Values were read from the SQLite recording in immutable mode and deserialized with `rosbags.typesys`. The reader did not recognize the RealSense `Extrinsics` type, so the depth-to-color estimate came from the historical calibration file.
