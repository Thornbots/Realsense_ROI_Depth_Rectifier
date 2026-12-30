# Realsense ROI Depth Rectifier

Turns YOLO detections into 3D armor panels with an Intel RealSense, without running
`rs2::align` on the full frame. With armor keypoints it also solves each plate's pose
and normal. The ROS package is `roi_depth_query`. Detection belongs to
[realsense-yolov8-nitros-bridge](../realsense-yolov8-nitros-bridge/README.md),
selection and tracking to [thornbots_pkg](../thornbots_pkg/README.md#nodes).

## Launch

On the robot, use the
[two-terminal recipe](../realsense-yolov8-nitros-bridge/README.md#full-robot-pipeline).
Never run it beside the standalone launch below: both open the camera.

```bash
colcon build --packages-select roi_depth_query && source install/setup.bash
colcon test --packages-select roi_depth_query

# Standalone: camera + roi_depth_node, feed /detections_output yourself
ros2 launch roi_depth_query roi_depth_launch.py

# Bench overlay on /yolov8_processed_image, from /color/image_raw and /detections_output
ros2 run roi_depth_query detection_picker_visualizer
```

The overlay scores boxes in pixel space, so it only approximates the live selector,
which groups panels in 3D.

## Architecture

```
/detections_output (Detection2DArray)           input_mode: detections (default)
/cv/armor_keypoints (ArmorKeypointsArray)       input_mode: armor_keypoints
        │   network pixels, every detection
        ▼
  roi_depth_node  ──▶  /cv/panel_detections  (dji_serial_bridge/msg/PanelDetectionArray)
        ▲
  extrinsics_relay_node: one-shot, /extrinsics/depth_to_color → parameters
```

The detector input triggers each publish; depth is only cached and matched by stamp.
`extrinsics_relay_node` retries until `roi_depth_node` accepts both values, then exits
0. A rejection, or no answer within `forward_timeout_s`, logs an error and exits 1.

## Published topic

`/cv/panel_detections` has one entry per detection with valid depth or a solved plate
pose. Fields: [`PanelDetection.msg`](../ros2_dji_serial_bridge/msg/PanelDetection.msg).

- Every input publishes exactly one array. It is empty when nothing survives, or when
  calibration or depth is missing, stale or of another size than `camera_info`.
- `header.stamp` is the driving input's, not the depth image's. `header.frame_id` is
  `output_frame_id`, the URDF's `camera` link and not a realsense-ros optical frame.
- Box path (`has_normal` false): box corners and centre at one sampled depth, as a
  fronto-parallel panel. Box rotation is ignored.
- Pose path (`has_normal` true): corners are the light-bar ends of the
  [solved plate](#keypoint-plate-pose).
- `exact_stamp_sync` (used by sim) makes keypoint inputs wait, in order, for
  calibration and identical-stamp depth. It needs reliable depth and camera-info
  publishers. An input is answered with an empty array once later depth arrives or
  its eight-entry queue overflows.

### Coordinate convention

Points and normals use [REP 103](https://github.com/ros-infrastructure/rep/blob/master/rep-0103.rst)
body axes (X forward, Y left, Z up), not its optical axes (X right, Y down,
Z forward): body = (opt.z, −opt.x, −opt.y), `opticalToBody` in
[`plate_pose.hpp`](src/plate_pose.hpp). Both paths deproject or solve in
optical with the live colour `camera_info`, then convert. A plate facing
the camera has normal ≈ (−1, 0, 0).

### Keypoint plate pose

With `input_mode: armor_keypoints`, a detection whose four keypoint
confidences all reach `keypoint_min_confidence` is solved as a plate:

1. Keypoints (TL, TR, BR, BL light-bar ends) go network->colour with the
   [letterbox inverse](#network-space-to-colour-space).
2. `cv::solvePnP`-family `SOLVEPNP_IPPE` (planar; the bar rectangle is not
   square, so not `IPPE_SQUARE`) against the colour `camera_info` K and D.
   Model points are ±spacing/2 × ±length/2 from
   [`config/armor_geometry.yaml`](config/armor_geometry.yaml). Of the two
   IPPE solutions the lower reprojection error wins.
3. Range: the bbox depth sample (as the box path) and the PnP range are
   fused by inverse variance. Depth σ = `depth_noise_base_m` +
   `depth_noise_range_coeff`·z², the tracker's model; PnP σ =
   √2·z²·σpx / (f·spacing·cos view), σpx = `keypoint_px_std`. The PnP
   bearing is kept and the whole pose is scaled to the fused range. No
   valid depth, or depth more than 3σ from the PnP range (a sample past a
   narrow or oblique plate): PnP range alone.
4. `normal` = outward plate normal (toward the camera), converted to the
   [body frame](#coordinate-convention); `corners` = the model points under
   the fused pose; `center` = the fused plate centre.
5. `normal_yaw_std` is a pixel-noise model (bar-length perspective plus
   width foreshortening, floored at `normal_yaw_std_floor_rad`). When the
   other IPPE solution also reprojects within `max_reproj_err_px` and its
   yaw differs by more than 2σ, the flip is unresolved: position is kept
   and `has_normal` is false.

A solve that throws, lands behind the camera, has its normal facing away
or exceeds `max_reproj_err_px` falls back to the box path with
`has_normal` false; so do low-confidence keypoints and `has_keypoints`
false. A bad solve alone never drops the detection; the
box path still needs valid depth.

**Flip ambiguity.** A small plane under perspective has two poses that reproject
almost equally, mirrored about the line of sight. With 1 px keypoint noise the
lower-error pick is wrong 40–50% of the time at every range, so an unresolved flip is
withheld. Don't widen σ instead: a flipped yaw would then pass the tracker's gate.
Resolving it needs a prior this node lacks, such as the 15° cant against gravity.
`test_plate_pose` prints the error table.

### Network space to colour space

The DNN image encoder letterboxes the colour image into the network input: one scale
for both axes, then zero padding split evenly. `roi_depth_node` undoes it:

```
color_x = (net_x - pad_x) * color_w / resized_w
color_y = (net_y - pad_y) * color_h / resized_h
```

### Depth-to-colour match

The two cameras sit about 15 mm apart, so the pixel offset between them
depends on range: f·B/z. A fixed colour→depth lookup is right at one range
only and can read the background behind a small, distant plate. For each box,
[`DepthMatcher`](src/depth_match.hpp) instead:

1. Bounds the depth-image region the box's inner fraction can see between
   `min_depth_m` and `max_depth_m`.
2. Moves every valid depth pixel there into the colour camera at its own
   measured range (rays precomputed per profile) and keeps those landing in
   the box.
3. Drops points hidden behind a nearer surface, over 10% closer, at the same
   colour pixel: the depth camera can see past a close plate's edge.
4. Averages the rest, as optical depth in the colour frame.

Cost per box is bounded: at most 256×64 depth candidates and a 64×64
colour grid; larger regions are subsampled evenly. If the plate itself returned
no depth, a background seen past its edge can still be sampled; in keypoint
mode the 3σ gate then usually keeps the PnP range.

## Parameters

Names and defaults are declared in [`roi_depth_node.cpp`](src/roi_depth_node.cpp). The
YOLO launch overrides the topic namespaces and image sizes. `extrinsics.rotation` is
9 values, column-major, and `extrinsics.translation` 3 in metres, depth → colour.
`center_sample_fraction` applies to each box side.

## Constraints

- `config/armor_geometry.yaml` holds **placeholder** plate dimensions (the old small
  armor) until the new dot-matrix panel's CAD exists
  ([context](../docs/ARCC_2026_SENTRY_CONTEXT.md#armor-geometry-and-building-limits)).
  Don't trust PnP range or normals before then. Any launch that runs keypoint mode must
  load this file.
- `roi_depth_node.cpp` letterbox: it must match `DnnImageEncoderNode`'s arithmetic,
  including the truncated resize. An error here, or in the
  [axis conversion](#coordinate-convention), gives plausible but misaimed points.
- `network_width`/`height` and `color_width`/`height` must match the real streams, for
  the same reason.
- `stamp_diff.hpp`: diff received stamps with `absStampDiffS`. `rclcpp::Time(msg)`
  throws on a negative stamp, which a wall-clock step can produce, and that kills the
  whole camera container.
- `depthFor` picks the depth frame nearest the detection's stamp. Pairing the newest
  frame reads a scene where the panel and head have already moved.
- Publish empty arrays too: downstream target-loss timeouts rely on one array per input.
- `extrinsics_relay_node` must run, and must subscribe transient-local, because
  realsense-ros publishes the extrinsics once. Without them every array is empty.
- The depth noise model (`depth_noise_base_m`, `depth_noise_range_coeff`) must match
  `target_tracker`'s.
