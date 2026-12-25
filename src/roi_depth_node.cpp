// Copyright 2026 Thornbots
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// roi_depth_node.cpp
//
// Efficiently computes the 3-D position of every YOLOv8 detection in the
// camera body frame WITHOUT running rs2::align on the full frame.
//
// Driving callback is /detections_output (network image space, ALL
// detections) -- depth is a cached resource, not the trigger. This fixes
// three bugs the old /roi + onDepth design had: a stale cached ROI that
// was never cleared, output stamped with the depth frame's time instead
// of the detection's, and per-frame re-deprojection against whatever ROI
// happened to be cached. See README.md for the full rationale.
//
// Parameters:
//   center_sample_fraction (double, default 0.25):
//     Only the inner (fraction) of each bbox dimension is sampled for depth.
//   output_frame_id (string, default "camera"):
//     frame_id written into the published PanelDetectionArray. Matches
//     thornbots_pkg/urdf/sentry.urdf.xacro's "camera" link, whose local +X/+Y/+Z
//     (forward/left/up) match the REP-103 conversion below -- NOT
//     realsense-ros's own "camera_color_frame"/"camera_color_optical_frame",
//     which exist outside the URDF's TF tree entirely.
//   depth_max_age_s (double, default 0.05):
//     Max |detection_stamp - depth_stamp| before a detection is dropped
//     rather than paired with stale/future depth.
//   max_detections (int, default 16):
//     Cap on detections processed per callback (bounds worst-case CPU).
//   network_width/height, color_width/height (int):
//     Undo the DNN encoder's letterbox (uniform scale, centred zero
//     padding; Isaac ROS 3.2 and 4.6 both do this) to map bboxes from
//     network (TensorRT input) space to color image space.
//   input_mode ("detections" | "armor_keypoints") and the keypoint pose
//   parameters: README.md#parameters-roi_depth_node.
//
// Topics consumed:
//   /camera/depth/image_rect_raw   (sensor_msgs/Image, 16UC1, cached only)
//   /camera/depth/camera_info      (sensor_msgs/CameraInfo)
//   /camera/color/camera_info      (sensor_msgs/CameraInfo)
//   /detections_output             (vision_msgs/Detection2DArray, network space)
//   or /cv/armor_keypoints         (ArmorKeypointsArray) when input_mode=armor_keypoints
//   extrinsics arrive via parameter push from extrinsics_relay_node
//
// Topic published:
//   /cv/panel_detections  (dji_serial_bridge/msg/PanelDetectionArray)
//     One entry per input detection that had valid depth, in the same
//     order. Corner order per entry: TL,TR,BR,BL. Units: metres.
//
// Method (per detection):
//   1. Map bbox from network space to color space: subtract the letterbox
//      padding, then divide by the uniform resize scale.
//   2. Mean depth is sampled over the inner center_sample_fraction of the
//      bbox from the depth pixels that reproject into it at their own range
//      (depth_match.hpp; no full-frame align).
//   3. The bbox centre and its 4 corners are deprojected at that same depth
//      (planar-panel assumption) via rs2_deproject_pixel_to_point, which
//      applies the full Brown-Conrady distortion model. bbox.center.theta
//      rotation is not applied -- the upstream YOLOv8 boxes are axis-aligned.
//   4. Each resulting point is converted from the librealsense optical frame
//      (X right, Y down, Z forward) to the ROS REP-103 sensor body frame:
//        ros.x =  rs.z   (forward)
//        ros.y = -rs.x   (left)
//        ros.z = -rs.y   (up)
//   Keypoint mode replaces 3-4 with a plate pose solve: README.md#keypoint-plate-pose.

#include <librealsense2/rsutil.h>

#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <cv_bridge/cv_bridge.hpp>
#include <dji_serial_bridge/msg/armor_keypoints_array.hpp>
#include <dji_serial_bridge/msg/panel_detection.hpp>
#include <dji_serial_bridge/msg/panel_detection_array.hpp>
#include <geometry_msgs/msg/point32.hpp>
#include <librealsense2/rs.hpp>
#include <opencv2/opencv.hpp>
#include <rcl_interfaces/msg/set_parameters_result.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <realsense2_camera_msgs/msg/extrinsics.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <vision_msgs/msg/detection2_d.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>
#include "depth_match.hpp"
#include "detection_label.hpp"
#include "plate_pose.hpp"
#include "roi_depth_node.hpp"
#include "stamp_diff.hpp"

namespace roi_depth_query
{
class RoiDepthNode : public rclcpp::Node
{
public:
  explicit RoiDepthNode(const rclcpp::NodeOptions & opts = rclcpp::NodeOptions())
  : Node("roi_depth_node", opts)
  {
    // ── parameters ──────────────────────────────────────────────────────
    depth_ns_ = declare_parameter<std::string>("depth_ns", "/camera/depth");
    color_ns_ = declare_parameter<std::string>("color_ns", "/camera/color");
    output_frame_id_ = declare_parameter<std::string>(
      "output_frame_id", "camera");
    depth_scale_ = declare_parameter<double>("depth_scale", 0.001);
    min_depth_m_ = declare_parameter<double>("min_depth_m", 0.1);
    max_depth_m_ = declare_parameter<double>("max_depth_m", 10.0);
    center_sample_fraction_ = declare_parameter<double>("center_sample_fraction", 0.25);
    depth_max_age_s_ = declare_parameter<double>("depth_max_age_s", 0.05);
    max_detections_ = declare_parameter<int>("max_detections", 16);

    detections_topic_ = declare_parameter<std::string>(
      "detections_topic", "/detections_output");
    network_w_ = declare_parameter<int>("network_width", 640);
    network_h_ = declare_parameter<int>("network_height", 640);
    color_w_ = declare_parameter<int>("color_width", 640);
    color_h_ = declare_parameter<int>("color_height", 480);
    // Same arithmetic as DnnImageEncoderNode: one scale for both axes,
    // truncated resize size, padding split evenly (640x480 -> 640x640 puts
    // 80 rows above and below).
    const double s = std::min(
      static_cast<double>(network_w_) / color_w_, static_cast<double>(network_h_) / color_h_);
    const int resized_w = static_cast<int>(color_w_ * s);
    const int resized_h = static_cast<int>(color_h_ * s);
    pad_x_ = (network_w_ - resized_w) / 2;
    pad_y_ = (network_h_ - resized_h) / 2;
    scale_x_ = static_cast<double>(color_w_) / resized_w;
    scale_y_ = static_cast<double>(color_h_) / resized_h;

    input_mode_ = declare_parameter<std::string>("input_mode", "detections");
    if (input_mode_ != "detections" && input_mode_ != "armor_keypoints") {
      throw std::invalid_argument("input_mode must be 'detections' or 'armor_keypoints'");
    }
    keypoints_topic_ = declare_parameter<std::string>("keypoints_topic", "/cv/armor_keypoints");
    exact_stamp_sync_ = declare_parameter<bool>("exact_stamp_sync", false);
    // Defaults mirror config/armor_geometry.yaml; PLACEHOLDER small-armor
    // values until the new dot-matrix panel CAD exists.
    geom_.bar_spacing_m = declare_parameter<double>("plate.light_bar_spacing_m", 0.135);
    geom_.bar_length_m = declare_parameter<double>("plate.light_bar_length_m", 0.055);
    min_kp_conf_ = declare_parameter<double>("keypoint_min_confidence", 0.5);
    kp_px_std_ = declare_parameter<double>("keypoint_px_std", 1.0);
    max_reproj_px_ = declare_parameter<double>("max_reproj_err_px", 3.0);
    yaw_std_floor_ = declare_parameter<double>("normal_yaw_std_floor_rad", 0.03);
    depth_noise_base_m_ = declare_parameter<double>("depth_noise_base_m", 0.03);
    depth_noise_coeff_ = declare_parameter<double>("depth_noise_range_coeff", 0.01);
    if (!rangeNoiseUsable(
        kp_px_std_, depth_noise_base_m_, depth_noise_coeff_, min_depth_m_, max_depth_m_))
    {
      throw std::invalid_argument(
              "keypoint_px_std must be positive, and depth_noise_base_m + "
              "depth_noise_range_coeff * z^2 positive over [min_depth_m, max_depth_m]; all finite");
    }
    if (!(yaw_std_floor_ >= 0.0 && yaw_std_floor_ <= M_PI)) {
      throw std::invalid_argument("normal_yaw_std_floor_rad must be in [0, pi]");
    }

    rclcpp::QoS sensor_qos = rclcpp::SensorDataQoS();
    if (exact_stamp_sync_) {sensor_qos.reliable();}

    // ── subscriptions ────────────────────────────────────────────────────
    depth_info_sub_ = create_subscription<sensor_msgs::msg::CameraInfo>(
      depth_ns_ + "/camera_info", sensor_qos,
      [this](sensor_msgs::msg::CameraInfo::ConstSharedPtr m) {
        {std::lock_guard lk(lut_mutex_);
          depth_intr_ = cameraInfoToIntrinsics(*m);
          depth_intr_ready_ = true;
          tryBuildLut();}
        drainExact();
      });

    color_info_sub_ = create_subscription<sensor_msgs::msg::CameraInfo>(
      color_ns_ + "/camera_info", sensor_qos,
      [this](sensor_msgs::msg::CameraInfo::ConstSharedPtr m) {
        {std::lock_guard lk(lut_mutex_);
          color_intr_ = cameraInfoToIntrinsics(*m);
          color_K_ = cv::Matx33d(m->k.data());
          color_dist_ = m->d.empty() ?
          cv::Mat::zeros(1, 5, CV_64F) : cv::Mat(m->d, true).reshape(1, 1);
          color_intr_ready_ = true;
          tryBuildLut();}
        drainExact();
      });

    // Extrinsics arrive via parameter push from extrinsics_relay_node. Empty
    // means not supplied yet; malformed overrides and updates are rejected.
    extr_param_check_ = add_on_set_parameters_callback(&RoiDepthNode::checkExtrinsics);
    declare_parameter("extrinsics.rotation", std::vector<double>{});
    declare_parameter("extrinsics.translation", std::vector<double>{});

    extr_param_timer_ = create_wall_timer(
      std::chrono::milliseconds(100),
      [this]() {
        if (extr_ready_) {extr_param_timer_->cancel(); return;}
        auto rot = get_parameter("extrinsics.rotation").as_double_array();
        auto trans = get_parameter("extrinsics.translation").as_double_array();
        if (rot.size() == 9 && trans.size() == 3) {
          {std::lock_guard lk(lut_mutex_);
            rs2_extrinsics d2c{};
            for (int i = 0; i < 9; ++i) {d2c.rotation[i] = static_cast<float>(rot[i]);}
            for (int i = 0; i < 3; ++i) {d2c.translation[i] = static_cast<float>(trans[i]);}
            depth_to_color_ = d2c;
            extr_ready_ = true;
            extr_param_timer_->cancel();
            tryBuildLut();
            RCLCPP_INFO(get_logger(), "Extrinsics received via parameter.");}
          drainExact();
        }
      });

    // Depth is a cached resource only -- detections drive output. The last
    // few frames are kept, since a detection arrives after later frames have.
    depth_sub_ = create_subscription<sensor_msgs::msg::Image>(
      depth_ns_ + "/image_rect_raw", sensor_qos,
      [this](sensor_msgs::msg::Image::ConstSharedPtr m) {
        {std::lock_guard lk(depth_mutex_);
          recent_depth_.push_back(m);
          latest_depth_stamp_ = m->header.stamp;
          evictDepth();}
        drainExact();
      });

    if (input_mode_ == "armor_keypoints") {
      keypoints_sub_ = create_subscription<dji_serial_bridge::msg::ArmorKeypointsArray>(
        keypoints_topic_, 10,
        std::bind(&RoiDepthNode::onKeypoints, this, std::placeholders::_1));
    } else {
      detections_sub_ = create_subscription<vision_msgs::msg::Detection2DArray>(
        detections_topic_, 10,
        std::bind(&RoiDepthNode::onDetections, this, std::placeholders::_1));
    }

    // ── publisher ────────────────────────────────────────────────────────
    panel_array_pub_ = create_publisher<dji_serial_bridge::msg::PanelDetectionArray>(
      "/cv/panel_detections", 10);

    RCLCPP_INFO(
      get_logger(),
      "roi_depth_node ready | depth_ns=%s color_ns=%s | input=%s (%s)\n"
      "  output_frame_id=%s | center_sample_fraction=%.2f | depth_max_age_s=%.3f\n"
      "  network %dx%d -> color %dx%d (pad x=%d y=%d, scale x=%.4f y=%.4f) | max_detections=%d\n"
      "  publishes: /cv/panel_detections (dji_serial_bridge/msg/PanelDetectionArray, ROS REP-103)",
      depth_ns_.c_str(), color_ns_.c_str(), input_mode_.c_str(),
      (input_mode_ == "armor_keypoints" ? keypoints_topic_ : detections_topic_).c_str(),
      output_frame_id_.c_str(), center_sample_fraction_, depth_max_age_s_,
      network_w_, network_h_, color_w_, color_h_, pad_x_, pad_y_, scale_x_, scale_y_,
      max_detections_);
    if (input_mode_ == "armor_keypoints") {
      RCLCPP_INFO(
        get_logger(), "  plate light bars: spacing %.3f m, length %.3f m (PLACEHOLDER until new "
        "panel CAD)", geom_.bar_spacing_m, geom_.bar_length_m);
    }
  }

private:
  static rcl_interfaces::msg::SetParametersResult checkExtrinsics(
    const std::vector<rclcpp::Parameter> & params)
  {
    rcl_interfaces::msg::SetParametersResult result;
    result.successful = true;
    for (const auto & p : params) {
      const bool rotation = p.get_name() == "extrinsics.rotation";
      if (!rotation && p.get_name() != "extrinsics.translation") {continue;}
      const auto values = p.as_double_array();
      const bool finite = std::all_of(
        values.begin(), values.end(),
        [](double v) {return std::isfinite(static_cast<float>(v));});
      const bool zero = std::all_of(
        values.begin(), values.end(), [](double v) {return v == 0.0;});
      if (!values.empty() &&
        (values.size() != (rotation ? 9u : 3u) || !finite || (rotation && zero)))
      {
        result.successful = false;
        result.reason = rotation ?
          "extrinsics.rotation needs exactly 9 finite values, not all zero" :
          "extrinsics.translation needs exactly 3 finite values";
      }
    }
    return result;
  }

  static bool isFinite(const dji_serial_bridge::msg::PanelDetection & p)
  {
    const auto finite = [](const auto & v) {
        return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
      };
    return std::isfinite(p.depth_m) && finite(p.center) &&
           std::all_of(p.corners.begin(), p.corners.end(), finite) &&
           (!p.has_normal || (finite(p.normal) && std::isfinite(p.normal_yaw_std)));
  }

  rs2_intrinsics cameraInfoToIntrinsics(const sensor_msgs::msg::CameraInfo & ci)
  {
    rs2_intrinsics intr{};
    intr.width = static_cast<int>(ci.width);
    intr.height = static_cast<int>(ci.height);
    intr.ppx = static_cast<float>(ci.k[2]);
    intr.ppy = static_cast<float>(ci.k[5]);
    intr.fx = static_cast<float>(ci.k[0]);
    intr.fy = static_cast<float>(ci.k[4]);
    intr.model = RS2_DISTORTION_BROWN_CONRADY;
    for (int i = 0; i < 5 && i < static_cast<int>(ci.d.size()); ++i) {
      intr.coeffs[i] = static_cast<float>(ci.d[i]);
    }
    return intr;
  }

  rclcpp::TimerBase::SharedPtr extr_param_timer_;
  rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr extr_param_check_;

  DepthMatcher matcher_;  // guarded by lut_mutex_, as is everything it is built from
  std::mutex lut_mutex_;
  bool lut_ready_{false};

  rs2_intrinsics depth_intr_{}, color_intr_{};
  rs2_extrinsics depth_to_color_{};
  bool depth_intr_ready_{false}, color_intr_ready_{false}, extr_ready_{false};

  // Snapshot of intrinsics used for the current LUT — compared against
  // incoming camera_info to detect profile changes without full equality checks
  // on the message itself.
  rs2_intrinsics lut_depth_intr_{}, lut_color_intr_{};

  static constexpr size_t kDepthHistory = 8;  // ~130 ms at 60 Hz
  std::mutex depth_mutex_;
  std::deque<sensor_msgs::msg::Image::ConstSharedPtr> recent_depth_;
  std::optional<builtin_interfaces::msg::Time> latest_depth_stamp_;  // last received

  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr depth_info_sub_, color_info_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr depth_sub_;
  rclcpp::Subscription<vision_msgs::msg::Detection2DArray>::SharedPtr detections_sub_;
  rclcpp::Subscription<dji_serial_bridge::msg::ArmorKeypointsArray>::SharedPtr keypoints_sub_;

  rclcpp::Publisher<dji_serial_bridge::msg::PanelDetectionArray>::SharedPtr panel_array_pub_;

  std::string depth_ns_, color_ns_, output_frame_id_, detections_topic_;
  double depth_scale_, min_depth_m_, max_depth_m_, center_sample_fraction_;
  double depth_max_age_s_;
  int max_detections_;
  int network_w_, network_h_, color_w_, color_h_;
  int pad_x_, pad_y_;          // letterbox padding, network px
  double scale_x_, scale_y_;   // color px per network px

  std::string input_mode_, keypoints_topic_;
  bool exact_stamp_sync_;
  std::deque<dji_serial_bridge::msg::ArmorKeypointsArray::ConstSharedPtr> pending_keypoints_;
  PlateGeometry geom_{};
  double min_kp_conf_, kp_px_std_, max_reproj_px_, yaw_std_floor_;
  double depth_noise_base_m_, depth_noise_coeff_;
  cv::Matx33d color_K_;   // colour camera_info K/D, for solvePnP (guarded by lut_mutex_)
  cv::Mat color_dist_;

  // Returns true if two rs2_intrinsics represent the same camera model
  // (same resolution, focal length, principal point, and distortion).
  // Used to detect actual profile changes vs. repeated identical publishes.
  static bool intrinsicsEqual(const rs2_intrinsics & a, const rs2_intrinsics & b)
  {
    if (a.width != b.width || a.height != b.height) {return false;}
    if (a.fx != b.fx || a.fy != b.fy) {return false;}
    if (a.ppx != b.ppx || a.ppy != b.ppy) {return false;}
    for (int i = 0; i < 5; ++i) {
      if (a.coeffs[i] != b.coeffs[i]) {return false;}}
    return true;
  }

  // Rebuild the LUT if any of the three inputs (depth intrinsics, color
  // intrinsics, extrinsics) have changed since the last build.
  // Called from every camera_info callback and from the extrinsics timer.
  // Safe to call repeatedly — only does work when something actually changed.
  void tryBuildLut()
  {
    if (!depth_intr_ready_ || !color_intr_ready_) {return;}

    if (!extr_ready_) {
      RCLCPP_WARN_ONCE(
        get_logger(),
        "Waiting for extrinsics (extrinsics_relay_node) before building LUT.");
      return;
    }

    // Skip rebuild if nothing has changed since the last build.
    if (lut_ready_ &&
      intrinsicsEqual(depth_intr_, lut_depth_intr_) &&
      intrinsicsEqual(color_intr_, lut_color_intr_))
    {
      return;
    }

    const int cw = color_intr_.width;
    const int ch = color_intr_.height;
    const int dw = depth_intr_.width;
    const int dh = depth_intr_.height;

    if (lut_ready_) {
      RCLCPP_INFO(
        get_logger(),
        "Camera profile changed — rebuilding LUT: color %dx%d → depth %dx%d",
        cw, ch, dw, dh);
    } else {
      RCLCPP_INFO(
        get_logger(),
        "Building LUT: color %dx%d → depth %dx%d …", cw, ch, dw, dh);
    }

    // Mark LUT invalid during rebuild so frames cannot use incomplete data
    lut_ready_ = false;
    matcher_.configure(depth_intr_, color_intr_, depth_to_color_);

    // Snapshot the intrinsics used for this build so we can detect future changes
    lut_depth_intr_ = depth_intr_;
    lut_color_intr_ = color_intr_;
    lut_ready_ = true;
    RCLCPP_INFO(get_logger(), "LUT built: %dx%d entries.", dw, dh);
  }

  // Mean depth over the inner center_sample_fraction of a colour-space box;
  // nullopt for a nonfinite box, an empty clamped ROI or no valid samples.
  std::optional<float> sampleDepth(
    float cx, float cy, double half_w, double half_h, const cv::Mat & D)
  {
    if (!std::isfinite(cx + cy + half_w + half_h)) {return std::nullopt;}
    double frac = std::clamp(center_sample_fraction_, 0.05, 1.0);
    // Clamped before the cast: an int cannot hold every finite box edge.
    const auto edge = [](double v, int size) {
        return static_cast<int>(std::clamp(std::round(v), -1.0, static_cast<double>(size)));
      };
    int x0 = edge(cx - half_w * frac, color_intr_.width);
    int y0 = edge(cy - half_h * frac, color_intr_.height);
    int x1 = edge(cx + half_w * frac, color_intr_.width);
    int y1 = edge(cy + half_h * frac, color_intr_.height);

    x0 = std::max(0, x0);
    y0 = std::max(0, y0);
    x1 = std::min(static_cast<int>(color_intr_.width) - 1, x1);
    y1 = std::min(static_cast<int>(color_intr_.height) - 1, y1);

    if (x0 > x1 || y0 > y1) {
      return std::nullopt;
    }

    std::lock_guard lk(lut_mutex_);
    return matcher_.mean(
      cv::Rect(x0, y0, x1 - x0 + 1, y1 - y0 + 1), D, static_cast<float>(depth_scale_),
      static_cast<float>(min_depth_m_), static_cast<float>(max_depth_m_));
  }

  static geometry_msgs::msg::Point32 toPoint(const cv::Vec3d & body)
  {
    geometry_msgs::msg::Point32 p;
    p.x = static_cast<float>(body[0]);
    p.y = static_cast<float>(body[1]);
    p.z = static_cast<float>(body[2]);
    return p;
  }

  // Today's box path: centre + bbox corners deprojected at the sampled depth
  // (planar, fronto-parallel). Colour-space box; has_normal stays false.
  std::optional<dji_serial_bridge::msg::PanelDetection>
  deprojectBox(float cx, float cy, double half_w, double half_h, const cv::Mat & D)
  {
    const auto depth = sampleDepth(cx, cy, half_w, half_h, D);
    if (!depth) {return std::nullopt;}
    const float mean_depth_m = *depth;

    // See file header: optical (X right, Y down, Z forward) -> REP-103
    // camera body frame (X forward, Y left, Z up).
    auto deprojectToRos = [&](float u, float v) {
        float px[2] = {u, v};
        float rs_pt[3];
        rs2_deproject_pixel_to_point(rs_pt, &color_intr_, px, mean_depth_m);
        return toPoint(opticalToBody({rs_pt[0], rs_pt[1], rs_pt[2]}));
      };

    dji_serial_bridge::msg::PanelDetection msg;
    msg.corners[0] = deprojectToRos(cx - half_w, cy - half_h);
    msg.corners[1] = deprojectToRos(cx + half_w, cy - half_h);
    msg.corners[2] = deprojectToRos(cx + half_w, cy + half_h);
    msg.corners[3] = deprojectToRos(cx - half_w, cy + half_h);
    msg.center = deprojectToRos(cx, cy);
    msg.depth_m = mean_depth_m;
    msg.robot_track_id = 0;          // ungrouped -- set later by target_selector.py
    msg.has_normal = false;
    return msg;
  }

  std::optional<dji_serial_bridge::msg::PanelDetection>
  deprojectDetection(const vision_msgs::msg::Detection2D & det, const cv::Mat & D)
  {
    const vision_msgs::msg::ObjectHypothesis * best = nullptr;
    for (const auto & result : det.results) {
      const auto & hypothesis = result.hypothesis;
      if (hypothesis.score > (best ? best->score : 0.0)) {
        best = &hypothesis;
      }
    }
    const auto class_id = best ? parseDetectionLabel(best->class_id) : std::nullopt;
    if (!class_id) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000, "Dropping detection with invalid class label: '%s'",
        best ? best->class_id.c_str() : "<missing>");
      return std::nullopt;
    }
    const auto & bbox = det.bbox;
    auto msg = deprojectBox(
      static_cast<float>((bbox.center.position.x - pad_x_) * scale_x_),
      static_cast<float>((bbox.center.position.y - pad_y_) * scale_y_),
      (bbox.size_x * scale_x_) / 2.0, (bbox.size_y * scale_y_) / 2.0, D);
    if (msg) {
      msg->confidence = static_cast<float>(best->score);
      msg->class_id = *class_id;
    }
    return msg;
  }

  // Keypoint path (README.md#keypoint-plate-pose): IPPE plate pose, range
  // fused with sampled depth, PnP bearing kept. Any failed check falls back
  // to deprojectBox with has_normal=false; a pose with no depth goes PnP-only.
  std::optional<dji_serial_bridge::msg::PanelDetection>
  deprojectKeypoints(const dji_serial_bridge::msg::ArmorKeypoints & det, const cv::Mat & D)
  {
    const float cx = static_cast<float>((det.center_x - pad_x_) * scale_x_);
    const float cy = static_cast<float>((det.center_y - pad_y_) * scale_y_);
    const double half_w = (det.size_x * scale_x_) / 2.0;
    const double half_h = (det.size_y * scale_y_) / 2.0;

    PlatePose pose;
    cv::Matx33d K;
    bool kp_ok = det.has_keypoints;
    for (const auto & k : det.keypoints) {kp_ok = kp_ok && k.z >= min_kp_conf_;}
    if (kp_ok) {
      std::array<cv::Point2d, 4> px;
      for (int i = 0; i < 4; ++i) {
        px[i] = {
          (det.keypoints[i].x - pad_x_) * scale_x_, (det.keypoints[i].y - pad_y_) * scale_y_};
      }
      cv::Mat dist;
      {std::lock_guard lk(lut_mutex_); K = color_K_; dist = color_dist_.clone();}
      pose = solvePlatePose(px, geom_, K, dist, max_reproj_px_);
      if (!pose.ok) {
        RCLCPP_DEBUG(get_logger(), "plate pose rejected: %s", pose.reject.c_str());
      }
    }

    std::optional<dji_serial_bridge::msg::PanelDetection> msg;
    if (!pose.ok) {
      msg = deprojectBox(cx, cy, half_w, half_h, D);
    } else {
      const double z_pnp = pose.t[2];
      const double f = 0.5 * (K(0, 0) + K(1, 1));
      const double px_std = kp_px_std_ * 0.5 * (scale_x_ + scale_y_);
      double z = z_pnp;
      const auto depth = sampleDepth(cx, cy, half_w, half_h, D);
      if (depth) {
        const double sd = depthRangeStd(*depth, depth_noise_base_m_, depth_noise_coeff_);
        const double sp = pnpRangeStd(
          z_pnp, f, geom_.bar_spacing_m, px_std,
          std::abs(pose.outwardNormalOptical().dot(cv::normalize(pose.t))));
        // A sample off the plate (background past a narrow or oblique plate)
        // disagrees beyond 3 sigma: keep the PnP range alone.
        if (std::abs(*depth - z_pnp) <= 3.0 * std::hypot(sd, sp)) {
          z = fuseRange(*depth, sd, z_pnp, sp).z;
        }
      }
      const cv::Vec3d t = pose.t * (z / z_pnp);  // PnP bearing, fused range
      const auto model = plateModelPoints(geom_);
      msg.emplace();
      for (int i = 0; i < 4; ++i) {
        const cv::Vec3d m(model[i].x, model[i].y, model[i].z);
        msg->corners[i] = toPoint(opticalToBody(pose.R * m + t));
      }
      msg->center = toPoint(opticalToBody(t));
      msg->depth_m = static_cast<float>(z);
      // Position is kept either way; an unresolved flip withholds the normal.
      if (!plateYawAmbiguous(pose, geom_, f, px_std, yaw_std_floor_, max_reproj_px_)) {
        const cv::Vec3d nb = opticalToBody(pose.outwardNormalOptical());
        msg->normal.x = nb[0];
        msg->normal.y = nb[1];
        msg->normal.z = nb[2];
        msg->has_normal = true;
        msg->normal_yaw_std = static_cast<float>(
          plateYawStd(pose, geom_, f, px_std, yaw_std_floor_));
      }
      msg->robot_track_id = 0;
    }
    if (!msg) {return msg;}
    msg->confidence = det.confidence;
    msg->class_id = det.class_id;
    return msg;
  }

  // Nearest cached depth frame of the calibrated size within depth_max_age_s,
  // as 16UC1; nullptr when none (logged). The caller publishes an empty frame.
  cv_bridge::CvImageConstPtr depthFor(const builtin_interfaces::msg::Time & stamp)
  {
    // The depth frame nearest the detection's stamp: pairing with the newest
    // read a later frame, after the panel and the head had moved (sim aim test,
    // 2026-09-29). depth_max_age_s_ still gates a stalled depth stream.
    // Stamps are diffed as int64 ns, never via rclcpp::Time: it throws on a
    // negative stamp and a wall-clock step can produce one (stamp_diff.hpp).
    // Frames from another camera profile stay cached (their CameraInfo may
    // still be on its way) but are never paired.
    uint32_t width, height;
    {std::lock_guard lk(lut_mutex_);
      width = lut_depth_intr_.width; height = lut_depth_intr_.height;}
    sensor_msgs::msg::Image::ConstSharedPtr depth_msg;
    double age = std::numeric_limits<double>::infinity();
    {
      std::lock_guard lk(depth_mutex_);
      for (const auto & m : recent_depth_) {
        if (m->width != width || m->height != height) {
          RCLCPP_WARN_THROTTLE(
            get_logger(), *get_clock(), 2000,
            "Ignoring %ux%u depth: calibration is for %ux%u.", m->width, m->height, width, height);
          continue;
        }
        const double d = absStampDiffS(stamp, m->header.stamp);
        if (d < age) {age = d; depth_msg = m;}
      }
    }
    if (!depth_msg) {return nullptr;}
    if (age > depth_max_age_s_) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000,
        "Depth too stale for detections (|Δt|=%.3fs > %.3fs) — publishing an empty array.",
        age, depth_max_age_s_);
      return nullptr;
    }
    try {
      return cv_bridge::toCvShare(depth_msg, "16UC1");
    } catch (const cv_bridge::Exception & e) {
      RCLCPP_ERROR_ONCE(get_logger(), "cv_bridge: %s", e.what());
      return nullptr;
    }
  }

  // Shared driving path for both input modes: one array per input frame.
  template<typename Dets, typename Fn>
  void publishFrame(const std_msgs::msg::Header & in, const Dets & dets, Fn deproject)
  {
    dji_serial_bridge::msg::PanelDetectionArray out;
    out.header.stamp = in.stamp;
    out.header.frame_id = output_frame_id_;
    bool ready;
    {std::lock_guard lk(lut_mutex_); ready = lut_ready_;}
    const auto cv_depth = ready ? depthFor(in.stamp) : nullptr;
    if (!cv_depth) {
      panel_array_pub_->publish(out);
      return;
    }
    const cv::Mat & D = cv_depth->image;

    const std::size_t n = std::min(dets.size(), static_cast<std::size_t>(max_detections_));
    for (std::size_t i = 0; i < n; ++i) {
      auto pd = deproject(dets[i], D);
      if (!pd || !isFinite(*pd)) {
        continue;                   // one bad bbox doesn't drop the whole batch
      }
      pd->header.stamp = out.header.stamp;
      pd->header.frame_id = out.header.frame_id;
      out.detections.push_back(std::move(*pd));
    }

    // Published every driving frame, including empty, so rate stays
    // 1:1 with the input and downstream target-loss timeouts
    // still fire on true detection loss.
    panel_array_pub_->publish(out);
  }

  // Keep the newest kDepthHistory frames, plus those queued keypoints still
  // wait for (at most another kDepthHistory). Caller holds depth_mutex_.
  void evictDepth()
  {
    const auto unclaimed = [this](const auto & depth) {
        return std::none_of(
          pending_keypoints_.begin(), pending_keypoints_.end(),
          [&depth](const auto & k) {return k->header.stamp == depth->header.stamp;});
      };
    if (static_cast<size_t>(std::count_if(recent_depth_.begin(), recent_depth_.end(), unclaimed)) <=
      kDepthHistory)
    {
      return;
    }
    if (exact_stamp_sync_ && input_mode_ == "armor_keypoints") {
      RCLCPP_WARN(get_logger(), "Exact sync depth buffer full; dropping oldest depth.");
    }
    recent_depth_.erase(std::find_if(recent_depth_.begin(), recent_depth_.end(), unclaimed));
  }

  // Answer the oldest queued keypoints without depth, keeping output in order.
  void dropOldestKeypoints()
  {
    dji_serial_bridge::msg::PanelDetectionArray out;
    out.header = pending_keypoints_.front()->header;
    out.header.frame_id = output_frame_id_;
    panel_array_pub_->publish(out);
    pending_keypoints_.pop_front();
  }

  static int64_t stampNs(const builtin_interfaces::msg::Time & t)
  {
    return static_cast<int64_t>(t.sec) * 1000000000LL + t.nanosec;
  }

  void drainExact()
  {
    if (!exact_stamp_sync_ || input_mode_ != "armor_keypoints") {return;}
    bool ready;
    {std::lock_guard lk(lut_mutex_); ready = lut_ready_;}
    if (!ready) {return;}
    while (!pending_keypoints_.empty()) {
      const auto & stamp = pending_keypoints_.front()->header.stamp;
      bool found = false, passed = false;
      {std::lock_guard lk(depth_mutex_);
        for (const auto & depth : recent_depth_) {
          if (depth->header.stamp == stamp) {found = true; break;}
        }
        // Reliable depth arrives in order, so a later frame means this one never will.
        passed = latest_depth_stamp_ && stampNs(*latest_depth_stamp_) > stampNs(stamp);}
      if (!found) {
        if (!passed) {break;}
        RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 2000,
          "Exact sync: no depth for a keypoint input; publishing an empty array.");
        dropOldestKeypoints();
        continue;
      }
      auto msg = pending_keypoints_.front();
      pending_keypoints_.pop_front();
      publishFrame(msg->header, msg->detections,
        [this](const auto & d, const cv::Mat & D) {return deprojectKeypoints(d, D);});
      {std::lock_guard lk(depth_mutex_);
        auto it = std::find_if(recent_depth_.begin(), recent_depth_.end(),
            [&msg](const auto & depth) {return depth->header.stamp == msg->header.stamp;});
        if (it != recent_depth_.end()) {recent_depth_.erase(it);}}
    }
  }

  void onKeypoints(const dji_serial_bridge::msg::ArmorKeypointsArray::ConstSharedPtr & msg)
  {
    if (exact_stamp_sync_) {
      if (pending_keypoints_.size() == kDepthHistory) {
        RCLCPP_WARN(get_logger(), "Exact sync keypoint buffer full; dropping oldest input.");
        dropOldestKeypoints();
      }
      pending_keypoints_.push_back(msg);
      drainExact();
      return;
    }
    publishFrame(
      msg->header, msg->detections,
      [this](const auto & d, const cv::Mat & D) {return deprojectKeypoints(d, D);});
  }

  void onDetections(const vision_msgs::msg::Detection2DArray::ConstSharedPtr & msg)
  {
    publishFrame(
      msg->header, msg->detections,
      [this](const auto & d, const cv::Mat & D) {return deprojectDetection(d, D);});
  }
};

rclcpp::Node::SharedPtr make_roi_depth_node(const rclcpp::NodeOptions & options)
{
  return std::make_shared<RoiDepthNode>(options);
}

}  // namespace roi_depth_query

RCLCPP_COMPONENTS_REGISTER_NODE(roi_depth_query::RoiDepthNode)
