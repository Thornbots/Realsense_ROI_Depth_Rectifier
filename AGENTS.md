# ROI depth query

Follow [workspace rules](../AGENTS.md). ROS package: `roi_depth_query`.

- Read [Constraints](README.md#constraints) before changing behavior. A wrong axis,
  letterbox or image size gives plausible, misaimed points, not an error.
- Points and normals use REP 103 body axes, not optical. Input boxes and keypoints are
  in letterboxed network pixels.
- This package owns depth and plate pose only. Detection belongs to
  `realsense-yolov8-nitros-bridge`, selection and tracking to `thornbots_pkg`.
