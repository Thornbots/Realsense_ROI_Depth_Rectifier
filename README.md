# Realsense ROI Depth Rectifier

Turns YOLO detections into 3D armor panels with an Intel RealSense, without running `rs2::align` on the
full frame. With armor keypoints it also solves each plate's pose and normal. ROS package:
`roi_depth_query`. Detection belongs to
[realsense-yolov8-nitros-bridge](../realsense-yolov8-nitros-bridge/README.md), selection and tracking to
[thornbots_pkg](../thornbots_pkg/README.md#nodes).

## Launch

On the robot, use the
[two-terminal recipe](../realsense-yolov8-nitros-bridge/README.md#full-robot-pipeline). Never run it beside
the standalone launch below: both open the camera.

```bash
colcon build --packages-select roi_depth_query && source install/setup.bash
colcon test --packages-select roi_depth_query

# Standalone: camera + roi_depth_node, feed /detections_output yourself
ros2 launch roi_depth_query roi_depth_launch.py

# Bench overlay on /yolov8_processed_image, from /color/image_raw and /detections_output
ros2 run roi_depth_query detection_picker_visualizer
```

The overlay scores boxes in pixels, so it only approximates the live selector, which groups panels in 3D.

## Nodes

- `roi_depth_node`: `/detections_output` (`input_mode: detections`, default) or `/cv/armor_keypoints`
  (`armor_keypoints`), in network pixels, to `/cv/panel_detections`
  ([`PanelDetection.msg`](../ros2_dji_serial_bridge/msg/PanelDetection.msg)). Each input triggers a
  publish; depth is cached and matched by stamp.
- `extrinsics_relay_node`: copies `/extrinsics/depth_to_color` into `roi_depth_node`'s parameters once,
  retrying until accepted, then exits 0. A rejection or no answer within `forward_timeout_s` exits 1.
- `detection_picker_visualizer`: the bench overlay above.

## Output

- One array per input, empty when nothing survives or calibration or depth is missing, stale, or sized
  unlike `camera_info`.
- `header.stamp` is the input's, not the depth image's. `header.frame_id` is `output_frame_id`, the URDF
  `camera` link, not an optical frame.
- Box path (`has_normal` false): box corners and centre at one sampled depth, fronto-parallel; box rotation
  ignored.
- Pose path (`has_normal` true): corners are the light-bar ends of the [solved plate](#keypoint-plate-pose).
- `exact_stamp_sync` (sim) makes keypoint inputs wait, in order, for calibration and identical-stamp depth;
  it needs reliable depth and camera-info publishers. An input gets an empty array once later depth arrives
  or its eight-entry queue overflows.

### Coordinate convention

Points and normals use [REP 103](https://github.com/ros-infrastructure/rep/blob/master/rep-0103.rst) body
axes (X forward, Y left, Z up), not optical: body = (opt.z, −opt.x, −opt.y), `opticalToBody` in
[`plate_pose.hpp`](src/plate_pose.hpp). A plate facing the camera has normal ≈ (−1, 0, 0).

### Keypoint plate pose

In `armor_keypoints` mode, a detection whose four keypoint confidences reach `keypoint_min_confidence` is
solved with `SOLVEPNP_IPPE` (the bar rectangle isn't square) against the colour `camera_info`, using
[`config/armor_geometry.yaml`](config/armor_geometry.yaml). The lower-error IPPE solution wins. Range fuses
the box depth sample and the PnP range by inverse variance, with the tracker's depth noise model; depth
more than 3σ from PnP is dropped.

**Edge-on plates.** Past about 75°, when the bars' spacing looks under `edge_on_ratio` (0.25; 0 turns this
off) of its head-on size against their length, the depth sample is often the background, and noise can make
the solve fail. The range then comes from the bars' length, and depth joins it only up to 1σ beyond, since
background reads too far. A failed solve still publishes the position, without a normal. The cost is some
accuracy where the camera does see the plate.

PnP also reads short, and its modelled noise counts only scatter. With 1 px of corner noise on the 0.131 × 0.055 m
panel, head-on range is 0.27 m short at 4 m and 0.65 m at 6 m (Monte Carlo), so total error is up to 1.3× the
model's.

That's the cautious case: v5's mean corner error on rendered test images, 0.81 px, is about 0.65 px per axis. PnP
alone is then 0.14 m short at 4 m and 0.36 m at 6 m. Where the depth camera sees the panel, fusing removes over
half of that from 3 m out, leaving 0.05 m and 0.13 m.

Any other solve that throws, lands behind the camera, faces away or exceeds `max_reproj_err_px` falls back to
the box path, as do low-confidence keypoints at any angle. A bad solve alone never drops a detection, but the
box path still needs valid depth.

**Flip ambiguity.** A small plane has two near-equal poses mirrored about the line of sight; at 1 px noise
the lower-error pick is wrong 40–50% of the time. The node publishes that pick anyway; `target_tracker`
uses a normal only when its mirror doesn't fit the track. Resolving it here needs a prior this node lacks,
such as the 15° cant against gravity.

**Yaw std.** `normal_yaw_std` is the model std at the plate angle nearest head-on that the reading allows
within 2σ, not at the measured angle: near head-on the measured angle is mostly noise, and its own std
would trust the noisiest readings most ([#37](https://github.com/Thornbots/Realsense_ROI_Depth_Rectifier/issues/37)).
The model assumes `normal_yaw_px_std` of corner noise (3 px in `armor_geometry.yaml`), apart from
`keypoint_px_std`, which weights the range fusion. It counts the bar length's noise too, since the bar
spacing over the bar length gives cos(yaw). At 3 m with 1 px of real noise, the median σ is π up to 45°
from head-on, so those plates carry no yaw; it is about 0.35 rad at 60° and 0.2 at 70°. Single readings
scatter around those medians, more with more noise. If the real noise is above what the model assumes, σ
is too small and the tracker trusts noisy normals; PLATE-yaw says when to turn them off in `target_tracker`. The
0.131 × 0.055 m panel is short, so its cos(yaw) is noisy: in sim, 2 px assumed only holds up to 1.5 px of
real noise, and 3 px holds up to 2 px ([PLATE-yaw](../docs/ROBOT_TESTS.md#lidar-and-camera)).
`ros2 param set /roi_depth_node normal_yaw_px_std 2.0` changes it at once; write `2.0`, as `2` is an integer
and is rejected.

### Depth-to-colour match

The cameras are about 15 mm apart, so the colour/depth pixel offset depends on range. A fixed lookup is
right at one range and can read the background behind a small, distant plate. So
[`DepthMatcher`](src/depth_match.hpp) projects each depth pixel into colour at its own range, drops pixels
hidden behind a surface over 10% nearer, and averages the rest. If the plate returned no depth, background
past its edge can still be sampled; in keypoint mode the 3σ gate then usually keeps the PnP range.

## Parameters

Declared in [`roi_depth_node.cpp`](src/roi_depth_node.cpp); the YOLO launch overrides namespaces and image
sizes. `extrinsics.rotation` is 9 values column-major, `extrinsics.translation` 3 in metres, depth → colour.

## Constraints

- `config/armor_geometry.yaml` must be the rectangle through the deployed model's four keypoints, so change
  it only together with the model. It is 0.131 × 0.055 m: the old sticker panel's lit strips, measured from
  the AM02 / sentry CAD and not yet checked on a robot
  ([context](../docs/ARCC_2026_SENTRY_CONTEXT.md#armor-geometry-and-building-limits)).
  `yolo26s_26_midseason` v6 is trained to put its keypoints there on LED panels too, so one size covers both
  ([corners](https://github.com/Thornbots/model-training/blob/main/docs/armor-v6.md)). v5 marks an LED panel's
  outer LEDs instead, 0.10931 × 0.08359 m; with this file its range reads a third short. Any launch running
  keypoint mode must load this file.
- A wrong size looks like a turn or a range error, and nothing reports it
  ([#42](https://github.com/Thornbots/Realsense_ROI_Depth_Rectifier/issues/42)). The 3 px `max_reproj_err_px`
  check rejects even v5's corners only closer than about 0.8 m; past that the 3σ gate drops the correct depth
  sample, not the PnP range. Smaller errors stay under 0.05 px: at 3 m, 0.135 m set against 0.1315 m strips reads 23°
  at 20° and PnP range up to 3% long, and 0.135 × 0.055 against 0.1309 × 0.0596 reads 22° head-on and range
  4-8% short ([PLATE-yaw](../docs/ROBOT_TESTS.md#lidar-and-camera)).
- Keypoints must be in the panel's own order, TL, TR, BR, BL as seen from the front. Sorting them by image
  position is wrong once the panel rolls past about 37°.
- `roi_depth_node.cpp` letterbox inverse must match `DnnImageEncoderNode` (one scale, padding split evenly,
  truncated resize). An error here or in the [axis conversion](#coordinate-convention) gives plausible but
  misaimed points.
- `network_width`/`height` and `color_width`/`height` must match the real streams, for the same reason.
- `stamp_diff.hpp`: diff received stamps with `absStampDiffS`. `rclcpp::Time(msg)` throws on a negative
  stamp, which a wall-clock step can produce, killing the whole camera container.
- `depthFor` picks the depth frame nearest the input's stamp; the newest frame shows a scene where panel
  and head have moved.
- Publish empty arrays too: downstream target-loss timeouts rely on one array per input.
- `extrinsics_relay_node` must run and subscribe transient-local: realsense-ros publishes the extrinsics
  once. Without them every array is empty.
- `depth_noise_base_m` and `depth_noise_range_coeff` must match `target_tracker`'s.
