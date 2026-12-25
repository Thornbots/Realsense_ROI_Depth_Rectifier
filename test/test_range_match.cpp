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

// Both input modes against a rendered plate in front of a wall, for several
// camera extrinsics: the published range must be the plate's.

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <dji_serial_bridge/msg/armor_keypoints_array.hpp>
#include <dji_serial_bridge/msg/panel_detection_array.hpp>
#include <opencv2/core.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>

#include "roi_depth_node.hpp"

using namespace std::chrono_literals;
using Panels = dji_serial_bridge::msg::PanelDetectionArray;

namespace
{
constexpr double kF = 600.0, kCx = 320.0, kCy = 240.0;
constexpr double kU = 400.0, kV = 200.0;  // plate centre, colour px
constexpr double kPlate = 0.135, kBar = 0.055;

struct Scene
{
  std::string mode;
  double plate_m, wall_m;
  std::vector<double> rotation;     // depth -> colour, column-major
  std::vector<double> translation;
};
const std::vector<double> kIdentity = {1, 0, 0, 0, 1, 0, 0, 0, 1};
const std::vector<double> kQuarterTurn = {0, 1, 0, -1, 0, 0, 0, 0, 1};

// Depth image of a square plate at colour pixel (kU, kV) before a wall, both
// planes of constant colour-frame depth.
sensor_msgs::msg::Image render(const Scene & s)
{
  sensor_msgs::msg::Image msg;
  msg.header.stamp.sec = 1;
  msg.width = 640; msg.height = 480;
  msg.encoding = "16UC1"; msg.step = 1280;
  msg.data.resize(msg.step * msg.height);
  const cv::Matx33d R = cv::Matx33d(s.rotation.data()).t();
  const cv::Vec3d t(s.translation.data());
  auto * out = reinterpret_cast<uint16_t *>(msg.data.data());
  for (int v = 0; v < 480; ++v) {
    for (int u = 0; u < 640; ++u) {
      const cv::Vec3d ray = R * cv::Vec3d((u - kCx) / kF, (v - kCy) / kF, 1.0);
      const double z = (s.plate_m - t[2]) / ray[2];
      const cv::Vec3d p = ray * z + t;
      const bool hit =
        std::abs(p[0] - (kU - kCx) / kF * s.plate_m) <= kPlate / 2 &&
        std::abs(p[1] - (kV - kCy) / kF * s.plate_m) <= kPlate / 2;
      out[v * 640 + u] = static_cast<uint16_t>(
        std::lround(1000.0 * (hit ? z : (s.wall_m - t[2]) / ray[2])));
    }
  }
  return msg;
}

class RangeMatch : public ::testing::TestWithParam<Scene> {};
}  // namespace

TEST_P(RangeMatch, PublishesPlateRange)
{
  const Scene & s = GetParam();
  rclcpp::NodeOptions options;
  options.parameter_overrides({
    rclcpp::Parameter("input_mode", s.mode),
    rclcpp::Parameter("extrinsics.rotation", s.rotation),
    rclcpp::Parameter("extrinsics.translation", s.translation)});
  const auto subject = roi_depth_query::make_roi_depth_node(options);
  const auto peer = std::make_shared<rclcpp::Node>("range_match_test");
  std::vector<Panels> received;
  const auto output = peer->create_subscription<Panels>(
    "/cv/panel_detections", 10, [&](Panels::ConstSharedPtr m) {received.push_back(*m);});
  const auto boxes =
    peer->create_publisher<vision_msgs::msg::Detection2DArray>("/detections_output", 10);
  const auto keypoints =
    peer->create_publisher<dji_serial_bridge::msg::ArmorKeypointsArray>("/cv/armor_keypoints", 10);
  const auto depth =
    peer->create_publisher<sensor_msgs::msg::Image>("/camera/depth/image_rect_raw", 10);
  const auto depth_info =
    peer->create_publisher<sensor_msgs::msg::CameraInfo>("/camera/depth/camera_info", 10);
  const auto color_info =
    peer->create_publisher<sensor_msgs::msg::CameraInfo>("/camera/color/camera_info", 10);
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(subject);
  executor.add_node(peer);
  const auto spin = [&](std::chrono::milliseconds duration) {
      const auto end = std::chrono::steady_clock::now() + duration;
      while (std::chrono::steady_clock::now() < end) {
        executor.spin_some();
        std::this_thread::sleep_for(2ms);
      }
    };
  spin(500ms);
  sensor_msgs::msg::CameraInfo info;
  info.width = 640; info.height = 480;
  info.k = {kF, 0, kCx, 0, kF, kCy, 0, 0, 1};
  info.distortion_model = "plumb_bob";
  depth_info->publish(info);
  color_info->publish(info);
  depth->publish(render(s));
  spin(400ms);

  const double w = kF * kPlate / s.plate_m, h = kF * kBar / s.plate_m;
  const double net_v = kV + 80.0;  // 640x480 letterboxed into 640x640
  if (s.mode == "detections") {
    vision_msgs::msg::Detection2DArray msg;
    msg.header.stamp.sec = 1;
    msg.detections.resize(1);
    auto & d = msg.detections[0];
    d.bbox.center.position.x = kU;
    d.bbox.center.position.y = net_v;
    d.bbox.size_x = d.bbox.size_y = w;
    d.results.resize(1);
    d.results[0].hypothesis.class_id = "5";
    d.results[0].hypothesis.score = 0.9;
    boxes->publish(msg);
  } else {
    dji_serial_bridge::msg::ArmorKeypointsArray msg;
    msg.header.stamp.sec = 1;
    msg.detections.resize(1);
    auto & d = msg.detections[0];
    d.center_x = kU;
    d.center_y = net_v;
    d.size_x = w;
    d.size_y = h;
    d.has_keypoints = true;
    const double sx[] = {-0.5, 0.5, 0.5, -0.5}, sy[] = {-0.5, -0.5, 0.5, 0.5};
    for (int i = 0; i < 4; ++i) {
      d.keypoints[i].x = kU + sx[i] * w;
      d.keypoints[i].y = net_v + sy[i] * h;
      d.keypoints[i].z = 1.0;
    }
    keypoints->publish(msg);
  }
  spin(200ms);
  ASSERT_EQ(received.size(), 1u);
  ASSERT_EQ(received[0].detections.size(), 1u);
  const auto & panel = received[0].detections[0];
  EXPECT_NEAR(panel.depth_m, s.plate_m, 0.01);
  EXPECT_NEAR(panel.center.x, s.plate_m, 0.01);
  EXPECT_NEAR(panel.center.y, -(kU - kCx) / kF * s.plate_m, 0.01);
  EXPECT_NEAR(panel.center.z, -(kV - kCy) / kF * s.plate_m, 0.01);
}

const std::vector<double> kZero = {0, 0, 0}, kBaseline = {0.03, 0, 0};
INSTANTIATE_TEST_SUITE_P(Box, RangeMatch, ::testing::Values(
    Scene{"detections", 1.0, 8.0, kIdentity, kBaseline},
    Scene{"detections", 5.0, 8.0, kIdentity, kBaseline},
    Scene{"detections", 5.0, 8.0, kIdentity, kZero},
    Scene{"detections", 1.0, 8.0, kQuarterTurn, kBaseline},
    Scene{"detections", 5.0, 8.0, kQuarterTurn, kBaseline}));
// The 6.5 m wall is inside the 3 sigma gate at 5 m, so sampling it would pull
// the fused range; the 8 m wall is outside it.
INSTANTIATE_TEST_SUITE_P(Keypoints, RangeMatch, ::testing::Values(
    Scene{"armor_keypoints", 1.0, 8.0, kIdentity, kBaseline},
    Scene{"armor_keypoints", 5.0, 6.5, kIdentity, kBaseline},
    Scene{"armor_keypoints", 5.0, 8.0, kIdentity, kBaseline},
    Scene{"armor_keypoints", 5.0, 6.5, kIdentity, kZero},
    Scene{"armor_keypoints", 5.0, 6.5, kQuarterTurn, kBaseline}));

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  ::testing::InitGoogleTest(&argc, argv);
  const int result = RUN_ALL_TESTS();
  rclcpp::shutdown();
  return result;
}
