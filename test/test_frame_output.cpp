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

#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <dji_serial_bridge/msg/armor_keypoints_array.hpp>
#include <dji_serial_bridge/msg/panel_detection_array.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>

#include "armor_geometry_yaml.hpp"
#include "plate_pose.hpp"
#include "roi_depth_node.hpp"

using namespace std::chrono_literals;
using Panels = dji_serial_bridge::msg::PanelDetectionArray;

class FrameOutput : public ::testing::TestWithParam<std::string>
{
protected:
  void SetUp() override
  {
    rclcpp::NodeOptions options;
    options.parameter_overrides({
      rclcpp::Parameter("input_mode", GetParam() == "exact" ? "armor_keypoints" : GetParam()),
      rclcpp::Parameter("exact_stamp_sync", GetParam() == "exact"),
      rclcpp::Parameter("extrinsics.rotation", std::vector<double>{1, 0, 0, 0, 1, 0, 0, 0, 1}),
      rclcpp::Parameter("extrinsics.translation", std::vector<double>{0, 0, 0})});
    subject = roi_depth_query::make_roi_depth_node(options);
    peer = std::make_shared<rclcpp::Node>("frame_output_test");
    output = peer->create_subscription<Panels>(
      "/cv/panel_detections", 10, [this](Panels::ConstSharedPtr m) {received.push_back(*m);});
    boxes = peer->create_publisher<vision_msgs::msg::Detection2DArray>("/detections_output", 10);
    keypoints = peer->create_publisher<dji_serial_bridge::msg::ArmorKeypointsArray>(
      "/cv/armor_keypoints", 10);
    depth = peer->create_publisher<sensor_msgs::msg::Image>(
      "/camera/depth/image_rect_raw", rclcpp::QoS(10).reliable());
    depth_info = peer->create_publisher<sensor_msgs::msg::CameraInfo>(
      "/camera/depth/camera_info", rclcpp::QoS(10).reliable());
    color_info = peer->create_publisher<sensor_msgs::msg::CameraInfo>(
      "/camera/color/camera_info", rclcpp::QoS(10).reliable());
    executor.add_node(subject);
    executor.add_node(peer);
    spin(500ms);
  }

  void spin(std::chrono::milliseconds duration)
  {
    auto end = std::chrono::steady_clock::now() + duration;
    while (std::chrono::steady_clock::now() < end) {
      executor.spin_some();
      std::this_thread::sleep_for(2ms);
    }
  }

  void send(int sec, bool detection, bool valid_box = true)
  {
    if (GetParam() == "detections") {
      vision_msgs::msg::Detection2DArray msg;
      msg.header.stamp.sec = sec;
      if (detection) {
        vision_msgs::msg::Detection2D d;
        d.bbox.center.position.x = valid_box ? box_x : -1000;
        d.bbox.center.position.y = box_y;
        d.bbox.size_x = d.bbox.size_y = 40;
        vision_msgs::msg::ObjectHypothesisWithPose hypothesis;
        hypothesis.hypothesis.class_id = "3";
        hypothesis.hypothesis.score = 0.9;
        d.results.push_back(hypothesis);
        msg.detections.push_back(d);
      }
      boxes->publish(msg);
    } else {
      dji_serial_bridge::msg::ArmorKeypointsArray msg;
      msg.header.stamp.sec = sec;
      if (detection) {
        dji_serial_bridge::msg::ArmorKeypoints d;
        d.center_x = valid_box ? box_x : -1000;
        d.center_y = box_y;
        d.size_x = d.size_y = 40;
        msg.detections.push_back(d);
      }
      keypoints->publish(msg);
    }
    spin(150ms);
  }

  void calibrate()
  {
    sensor_msgs::msg::CameraInfo info;
    info.width = 640; info.height = 480;
    info.k = {600, 0, 320, 0, 600, 240, 0, 0, 1};
    info.distortion_model = "plumb_bob";
    depth_info->publish(info);
    color_info->publish(info);
    spin(400ms);
  }

  void send_depth(int sec, int width = 640, int height = 480, int depth_mm = 1000)
  {
    sensor_msgs::msg::Image msg;
    msg.header.stamp.sec = sec;
    msg.width = width; msg.height = height;
    msg.encoding = "16UC1"; msg.step = 2 * width;
    msg.data.resize(msg.step * msg.height);
    for (size_t i = 0; i < msg.data.size(); i += 2) {
      msg.data[i] = depth_mm & 0xff; msg.data[i + 1] = depth_mm >> 8;
    }
    depth->publish(msg);
    spin(100ms);
  }

  // A plate 3 m ahead, turned by yaw_deg, as noise-free keypoints; returns them in colour px.
  std::array<cv::Point2d, 4> send_turned_plate(int sec, double yaw_deg = 70.0)
  {
    const double yaw = yaw_deg * M_PI / 180.0, c = std::cos(yaw), s = std::sin(yaw);
    const cv::Matx33d R(c, 0, s, 0, 1, 0, -s, 0, c);
    const auto model = roi_depth_query::plateModelPoints(geometry());
    dji_serial_bridge::msg::ArmorKeypointsArray msg;
    msg.header.stamp.sec = sec;
    dji_serial_bridge::msg::ArmorKeypoints d;
    d.center_x = 320; d.center_y = 320; d.size_x = d.size_y = 40;
    d.confidence = 0.9F; d.has_keypoints = true;
    std::array<cv::Point2d, 4> px;
    for (int i = 0; i < 4; ++i) {
      const cv::Vec3d p = R * cv::Vec3d(model[i].x, model[i].y, model[i].z) + cv::Vec3d(0, 0, 3);
      px[i] = {600.0 * p[0] / p[2] + 320.0, 600.0 * p[1] / p[2] + 240.0};
      d.keypoints[i].x = px[i].x;
      d.keypoints[i].y = px[i].y + 80.0;  // 640x480 letterboxed into 640x640
      d.keypoints[i].z = 1.0F;
    }
    msg.detections.push_back(d);
    keypoints->publish(msg);
    spin(150ms);
    return px;
  }

  roi_depth_query::PlateGeometry geometry() const
  {
    return {subject->get_parameter("plate.light_bar_spacing_m").as_double(),
      subject->get_parameter("plate.light_bar_length_m").as_double()};
  }

  double box_x{320}, box_y{320};  // network px
  rclcpp::executors::SingleThreadedExecutor executor;
  rclcpp::Node::SharedPtr subject;
  rclcpp::Node::SharedPtr peer;
  rclcpp::Subscription<Panels>::SharedPtr output;
  rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr boxes;
  rclcpp::Publisher<dji_serial_bridge::msg::ArmorKeypointsArray>::SharedPtr keypoints;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr depth;
  rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr depth_info, color_info;
  std::vector<Panels> received;
};

TEST_P(FrameOutput, PublishesOncePerInput)
{
  if (GetParam() == "exact") {GTEST_SKIP();}
  send(1, true);
  calibrate();
  send(2, true);
  send_depth(3);
  send(4, true);
  send(3, false);
  send(3, true, false);
  send(3, true);
  ASSERT_EQ(received.size(), 6u);
  const int stamps[] = {1, 2, 4, 3, 3, 3};
  for (size_t i = 0; i < received.size(); ++i) {
    EXPECT_EQ(received[i].header.stamp.sec, stamps[i]);
    EXPECT_EQ(received[i].header.frame_id, "camera");
    EXPECT_EQ(received[i].detections.size(), i == 5 ? 1u : 0u);
  }
}

TEST_P(FrameOutput, EdgeOnPlateIgnoresTheWallBehind)
{
  if (GetParam() != "armor_keypoints") {GTEST_SKIP();}
  calibrate();
  send_depth(1, 640, 480, 4500);
  for (double yaw_deg : {80.0, 85.0, 87.0, 93.0}) {  // past 90 the solve fails, as with noise
    received.clear();
    send_turned_plate(1, yaw_deg);
    ASSERT_EQ(received.size(), 1u) << yaw_deg;
    ASSERT_EQ(received[0].detections.size(), 1u) << yaw_deg;
    const auto & panel = received[0].detections[0];
    EXPECT_EQ(panel.has_normal, yaw_deg < 90.0) << yaw_deg;
    EXPECT_NEAR(panel.depth_m, 3.0, 0.05) << yaw_deg;
    EXPECT_NEAR(panel.center.x, 3.0, 0.05) << yaw_deg;
    EXPECT_NEAR(panel.center.y, 0.0, 0.01) << yaw_deg;
    for (const auto & corner : panel.corners) {
      EXPECT_NEAR(corner.x, 3.0, 0.1) << yaw_deg;
    }
  }
}

TEST_P(FrameOutput, EdgeOnPlateStillUsesDepthOnIt)
{
  if (GetParam() != "armor_keypoints") {GTEST_SKIP();}
  calibrate();
  int sec = 0;
  for (int depth_mm : {2850, 3150}) {
    received.clear();
    send_depth(++sec, 640, 480, depth_mm);
    send_turned_plate(sec, 85.0);
    ASSERT_EQ(received.size(), 1u);
    ASSERT_EQ(received[0].detections.size(), 1u);
    const double pulled = (received[0].detections[0].depth_m - 3.0) / (depth_mm / 1000.0 - 3.0);
    EXPECT_GT(pulled, 0.3) << depth_mm;
    EXPECT_LT(pulled, 0.9) << depth_mm;
  }
}

TEST_P(FrameOutput, ExactSyncWaitsAndPreservesOrder)
{
  if (GetParam() != "exact") {GTEST_SKIP();}
  send(1, true);
  send_depth(2);
  send(2, true);
  send_depth(1);
  EXPECT_TRUE(received.empty());
  calibrate();
  ASSERT_EQ(received.size(), 2u);
  EXPECT_EQ(received[0].header.stamp.sec, 1);
  EXPECT_EQ(received[1].header.stamp.sec, 2);
  EXPECT_EQ(received[0].detections.size(), 1u);
  EXPECT_EQ(received[1].detections.size(), 1u);
  send_depth(3);
  send(3, true);
  ASSERT_EQ(received.size(), 3u);
  EXPECT_EQ(received[2].header.stamp.sec, 3);
  EXPECT_EQ(received[2].detections.size(), 1u);
}

TEST_P(FrameOutput, ExactSyncRecoversFromOneMissingDepth)
{
  if (GetParam() != "exact") {GTEST_SKIP();}
  calibrate();
  constexpr int kLost = 5, kLast = 25, kDelay = 3;
  for (int sec = 1; sec <= kLast + kDelay; ++sec) {
    if (sec != kLost) {send_depth(sec);}
    if (sec > kDelay) {send(sec - kDelay, true);}
  }
  ASSERT_EQ(received.size(), static_cast<size_t>(kLast));
  for (int i = 0; i < kLast; ++i) {
    EXPECT_EQ(received[i].header.stamp.sec, i + 1);
    EXPECT_EQ(received[i].detections.size(), i + 1 == kLost ? 0u : 1u) << "stamp " << i + 1;
  }
}

TEST_P(FrameOutput, ExactSyncRecoversFromLateCalibration)
{
  if (GetParam() != "exact") {GTEST_SKIP();}
  constexpr int kCalibrated = 20, kLast = 30, kDelay = 3;
  for (int sec = 1; sec <= kLast + kDelay; ++sec) {
    send_depth(sec);
    if (sec > kDelay) {send(sec - kDelay, true);}
    if (sec == kCalibrated) {calibrate();}
  }
  ASSERT_EQ(received.size(), static_cast<size_t>(kLast));
  for (int i = 0; i < kLast; ++i) {
    const bool overflowed = i + 1 <= kCalibrated - kDelay - 8;
    EXPECT_EQ(received[i].header.stamp.sec, i + 1);
    EXPECT_EQ(received[i].detections.size(), overflowed ? 0u : 1u) << "stamp " << i + 1;
  }
}

TEST_P(FrameOutput, IgnoresDepthOfAnotherSize)
{
  box_x = 500; box_y = 480;
  send_depth(1, 320, 240);
  calibrate();
  send(1, true);
  ASSERT_EQ(received.size(), 1u);
  EXPECT_EQ(received[0].header.stamp.sec, 1);
  EXPECT_TRUE(received[0].detections.empty());
  send_depth(2);
  send(2, true);
  ASSERT_EQ(received.size(), 2u);
  EXPECT_EQ(received[1].header.stamp.sec, 2);
  ASSERT_EQ(received[1].detections.size(), 1u);
  EXPECT_NEAR(received[1].detections[0].depth_m, 1.0, 1e-3);
}

TEST_P(FrameOutput, DropsNonfiniteBoxes)
{
  calibrate();
  send_depth(1);
  box_x = std::numeric_limits<double>::quiet_NaN();
  send(1, true);
  ASSERT_EQ(received.size(), 1u);
  EXPECT_TRUE(received[0].detections.empty());
}

namespace
{
using Doubles = std::vector<double>;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
const Doubles kIdentity = {1, 0, 0, 0, 1, 0, 0, 0, 1};

rclcpp::Node::SharedPtr makeNode(const std::vector<rclcpp::Parameter> & overrides)
{
  rclcpp::NodeOptions options;
  options.parameter_overrides(overrides);
  return roi_depth_query::make_roi_depth_node(options);
}
}  // namespace

TEST(Extrinsics, MalformedStartupValuesThrow)
{
  for (const Doubles & bad : {Doubles{0, 0}, Doubles{0, 0, kNaN}, Doubles(4, 0.0)}) {
    EXPECT_ANY_THROW(
      makeNode({{"extrinsics.rotation", kIdentity}, {"extrinsics.translation", bad}}));
  }
  auto nonfinite = kIdentity;
  nonfinite[4] = kNaN;
  for (const Doubles & bad : {Doubles(8, 1.0), Doubles(9, 0.0), nonfinite}) {
    EXPECT_ANY_THROW(
      makeNode({{"extrinsics.rotation", bad}, {"extrinsics.translation", Doubles{0, 0, 0}}}));
  }
  EXPECT_NO_THROW(
    makeNode({{"extrinsics.rotation", kIdentity}, {"extrinsics.translation", Doubles{0, 0, 0}}}));
}

TEST(Extrinsics, MalformedUpdateKeepsBothUnset)
{
  const auto node = makeNode({});
  const auto result = node->set_parameters_atomically(
    {{"extrinsics.rotation", kIdentity}, {"extrinsics.translation", Doubles{0, 0}}});
  EXPECT_FALSE(result.successful);
  EXPECT_NE(result.reason.find("exactly 3"), std::string::npos);
  EXPECT_TRUE(node->get_parameter("extrinsics.rotation").as_double_array().empty());
  EXPECT_TRUE(
    node->set_parameters_atomically(
      {{"extrinsics.rotation", kIdentity},
        {"extrinsics.translation", Doubles{0.015, 0, 0}}}).successful);
}

TEST_P(FrameOutput, NormalYawStdFollowsNormalYawPxStdWhileRunning)
{
  if (GetParam() != "armor_keypoints") {GTEST_SKIP();}
  calibrate();
  send_depth(1);
  const cv::Matx33d K(600, 0, 320, 0, 600, 240, 0, 0, 1);
  for (const double px_std : {3.0, 1.5}) {
    ASSERT_TRUE(subject->set_parameter({"normal_yaw_px_std", px_std}).successful);
    const auto px = send_turned_plate(1);
    ASSERT_FALSE(received.empty());
    ASSERT_EQ(received.back().detections.size(), 1u);
    const auto & d = received.back().detections[0];
    ASSERT_TRUE(d.has_normal);
    const auto pose = roi_depth_query::solvePlatePose(
      px, geometry(), K, cv::Mat::zeros(1, 5, CV_64F), 3.0);
    ASSERT_TRUE(pose.ok);
    const double expected = roi_depth_query::plateYawStd(pose, geometry(), 600.0, px_std, 0.03);
    EXPECT_LT(expected, 1.0) << px_std;
    EXPECT_NEAR(d.normal_yaw_std, expected, 1e-4) << px_std;
  }
}

TEST(NoiseSettings, DefaultsMatchTheConfigRobotsLoad)
{
  const auto node = makeNode({});
  for (const char * key : {"plate.light_bar_spacing_m", "plate.light_bar_length_m",
      "normal_yaw_px_std"})
  {
    EXPECT_DOUBLE_EQ(node->get_parameter(key).as_double(), armorGeometryValue(key)) << key;
  }
}

TEST(NoiseSettings, UnusableValuesThrowAtStartup)
{
  for (const double bad : {0.0, -1.0, kNaN, std::numeric_limits<double>::infinity()}) {
    EXPECT_THROW(makeNode({{"keypoint_px_std", bad}}), std::invalid_argument) << bad;
    EXPECT_THROW(
      makeNode({{"depth_noise_base_m", bad}, {"depth_noise_range_coeff", 0.0}}),
      std::invalid_argument) << bad;
  }
  EXPECT_THROW(makeNode({{"depth_noise_range_coeff", kNaN}}), std::invalid_argument);
  EXPECT_THROW(makeNode({{"normal_yaw_std_floor_rad", kNaN}}), std::invalid_argument);
  for (const double bad : {0.0, -1.0, kNaN, std::numeric_limits<double>::infinity()}) {
    EXPECT_THROW(makeNode({{"normal_yaw_px_std", bad}}), std::invalid_argument) << bad;
  }
  const auto node = makeNode({});
  EXPECT_DOUBLE_EQ(node->get_parameter("normal_yaw_px_std").as_double(), 3.0);
  EXPECT_TRUE(node->set_parameter({"normal_yaw_px_std", 2.0}).successful);
  EXPECT_FALSE(node->set_parameter({"normal_yaw_px_std", 0.0}).successful);
  EXPECT_DOUBLE_EQ(node->get_parameter("normal_yaw_px_std").as_double(), 2.0);
  EXPECT_NO_THROW(makeNode({{"depth_noise_base_m", 0.0}}));
  EXPECT_NO_THROW(makeNode({{"depth_noise_range_coeff", 0.0}}));
}

INSTANTIATE_TEST_SUITE_P(Modes, FrameOutput,
  ::testing::Values("detections", "armor_keypoints", "exact"));

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  ::testing::InitGoogleTest(&argc, argv);
  int result = RUN_ALL_TESTS();
  rclcpp::shutdown();
  return result;
}
