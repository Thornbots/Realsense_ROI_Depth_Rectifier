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

// Drives the built overlay and reads the box colours it draws.

#include <gtest/gtest.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <dji_serial_bridge/msg/ref_sys_status.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>

extern char ** environ;

using namespace std::chrono_literals;
using dji_serial_bridge::msg::RefSysStatus;
using sensor_msgs::msg::Image;
using vision_msgs::msg::Detection2DArray;
using Color = std::array<int, 3>;

const Color kPick = {0, 255, 0}, kAlly = {255, 60, 60}, kIneligible = {160, 160, 160};
// Small frames: a full-size one can lose fragments on its way to a best-effort reader.
constexpr int kSize = 160, kBoxY = 120, kBox = 20;
constexpr int kCentre = 80, kSide = 25;  // box centre x

struct Box
{
  int x;
  std::string label;  // "none": no hypotheses
  double score;
};

class Overlay : public ::testing::Test
{
protected:
  void SetUp() override
  {
    peer = std::make_shared<rclcpp::Node>("overlay_test");
    detections = peer->create_publisher<Detection2DArray>("/overlay_test/detections", 10);
    images = peer->create_publisher<Image>("/overlay_test/image", 10);
    referee = peer->create_publisher<RefSysStatus>("/overlay_test/ref_sys", 10);
    output = peer->create_subscription<Image>(
      "/overlay_test/output", 10, [this](Image::ConstSharedPtr m) {drawn = m;});
    executor.add_node(peer);
    std::vector<std::string> args = {
      VISUALIZER_EXECUTABLE, "--ros-args",
      "-p", "detections_topic:=/overlay_test/detections",
      "-p", "image_topic:=/overlay_test/image",
      "-p", "ref_sys_topic:=/overlay_test/ref_sys",
      "-p", "output_topic:=/overlay_test/output", "-p", "is_blue_fallback:=true",
      "-p", "network_width:=" + std::to_string(kSize),
      "-p", "network_height:=" + std::to_string(kSize)};
    std::vector<char *> argv;
    for (auto & arg : args) {argv.push_back(arg.data());}
    argv.push_back(nullptr);
    ASSERT_EQ(posix_spawn(&pid, argv[0], nullptr, nullptr, argv.data(), environ), 0);
    ASSERT_TRUE(
      spinUntil(
        [this] {
          return detections->get_subscription_count() && images->get_subscription_count() &&
                 referee->get_subscription_count() && output->get_publisher_count();
        }));
    // The overlay's best-effort readers drop frames until they too have matched.
    ASSERT_TRUE(spinUntil([this] {publish({}); spinFor(100ms); return drawn != nullptr;}));
    spinFor(300ms);
  }

  void TearDown() override
  {
    if (pid > 0) {
      kill(pid, SIGKILL);
      waitpid(pid, nullptr, 0);
    }
  }

  template<typename Done>
  bool spinUntil(Done done)
  {
    const auto end = std::chrono::steady_clock::now() + 10s;
    while (std::chrono::steady_clock::now() < end) {
      executor.spin_some();
      if (done()) {return true;}
      std::this_thread::sleep_for(5ms);
    }
    return false;
  }

  void spinFor(std::chrono::milliseconds duration)
  {
    const auto end = std::chrono::steady_clock::now() + duration;
    while (std::chrono::steady_clock::now() < end) {
      executor.spin_some();
      std::this_thread::sleep_for(2ms);
    }
  }

  void sendReferee(int robot_id, bool blue)
  {
    RefSysStatus msg;
    msg.robot_id = robot_id;
    msg.is_on_blue_team = blue;
    for (int i = 0; i < 5; ++i) {  // Resent, as the MCB does at 10 Hz.
      referee->publish(msg);
      spinFor(20ms);
    }
    spinFor(100ms);
  }

  void draw(const std::vector<Box> & boxes)
  {
    publish(boxes);
    EXPECT_TRUE(spinUntil([this] {return drawn && drawn->header.stamp.sec == frame;}));
  }

  void publish(const std::vector<Box> & boxes)
  {
    Detection2DArray msg;
    msg.header.stamp.sec = ++frame;
    for (const auto & box : boxes) {
      vision_msgs::msg::Detection2D d;
      d.bbox.center.position.x = box.x;
      d.bbox.center.position.y = kBoxY;
      d.bbox.size_x = d.bbox.size_y = kBox;
      if (box.label != "none") {
        d.results.resize(1);
        d.results[0].hypothesis.class_id = box.label;
        d.results[0].hypothesis.score = box.score;
      }
      msg.detections.push_back(d);
    }
    Image image;
    image.header = msg.header;
    image.width = image.height = kSize;
    image.encoding = "rgb8";
    image.step = 3 * kSize;
    image.data.assign(image.step * kSize, 0);
    drawn.reset();
    detections->publish(msg);
    images->publish(image);
  }

  // Colour of the bottom edge of the box centred at x.
  Color edge(int x) const
  {
    if (!drawn) {return {};}
    const auto * p = &drawn->data[(kBoxY + kBox / 2) * drawn->step + 3 * x];
    return {p[0], p[1], p[2]};
  }

  rclcpp::executors::SingleThreadedExecutor executor;
  rclcpp::Node::SharedPtr peer;
  rclcpp::Publisher<Detection2DArray>::SharedPtr detections;
  rclcpp::Publisher<Image>::SharedPtr images;
  rclcpp::Publisher<RefSysStatus>::SharedPtr referee;
  rclcpp::Subscription<Image>::SharedPtr output;
  Image::ConstSharedPtr drawn;
  int frame{0};
  pid_t pid{-1};
};

TEST_F(Overlay, InvalidLabelsAreDrawnButNeverPicked)
{
  for (const std::string label : {"bad", "8", "none"}) {
    draw({{kCentre, label, 0.99}, {kSide, "6", 0.5}});
    EXPECT_EQ(edge(kCentre), kIneligible) << label;
    EXPECT_EQ(edge(kSide), kPick) << label;
    draw({{kCentre, label, 0.99}});
    EXPECT_EQ(edge(kCentre), kIneligible) << label;
  }
}

TEST_F(Overlay, UnassignedRefereeKeepsFallbackTeam)
{
  const std::vector<Box> red = {{kCentre, "6", 0.9}}, blue = {{kCentre, "2", 0.9}};
  sendReferee(0, false);
  draw(red);
  EXPECT_EQ(edge(kCentre), kPick);
  sendReferee(3, false);  // Confirmed red.
  draw(red);
  EXPECT_EQ(edge(kCentre), kAlly);
  draw(blue);
  EXPECT_EQ(edge(kCentre), kPick);
  sendReferee(0, false);  // Unassigned again: back to the fallback.
  draw(red);
  EXPECT_EQ(edge(kCentre), kPick);
  sendReferee(3, true);  // Confirmed blue.
  draw(blue);
  EXPECT_EQ(edge(kCentre), kAlly);
}

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  ::testing::InitGoogleTest(&argc, argv);
  const int result = RUN_ALL_TESTS();
  rclcpp::shutdown();
  return result;
}
