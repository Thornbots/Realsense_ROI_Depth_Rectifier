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

// Runs the installed relay executable against stub parameter servers, since
// its exit code is part of the contract.

#include <gtest/gtest.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>

#include <chrono>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <realsense2_camera_msgs/msg/extrinsics.hpp>

extern char ** environ;

using namespace std::chrono_literals;
using Doubles = std::vector<double>;
using Extrinsics = realsense2_camera_msgs::msg::Extrinsics;

class Relay : public ::testing::Test
{
protected:
  void SetUp() override
  {
    peer = std::make_shared<rclcpp::Node>("relay_test");
    camera = peer->create_publisher<Extrinsics>(
      "/relay_test/extrinsics", rclcpp::QoS(1).reliable().transient_local());
    Extrinsics msg;
    msg.rotation = {0, 1, 0, -1, 0, 0, 0, 0, 1};
    msg.translation = {0.5, 0.25, 0.125};
    camera->publish(msg);
    executor.add_node(peer);
  }

  void TearDown() override
  {
    if (pid > 0) {
      kill(pid, SIGKILL);
      waitpid(pid, nullptr, 0);
    }
  }

  void start(double timeout_s)
  {
    std::vector<std::string> args = {
      RELAY_EXECUTABLE, "--ros-args", "-p", "extrinsics_topic:=/relay_test/extrinsics",
      "-p", "target_node:=/relay_target",
      "-p", "forward_timeout_s:=" + std::to_string(timeout_s)};
    std::vector<char *> argv;
    for (auto & arg : args) {argv.push_back(arg.data());}
    argv.push_back(nullptr);
    ASSERT_EQ(posix_spawn(&pid, argv[0], nullptr, nullptr, argv.data(), environ), 0);
  }

  void makeTarget()
  {
    target = std::make_shared<rclcpp::Node>("relay_target");
    target->declare_parameter("extrinsics.rotation", Doubles(9, 0.0));
    target->declare_parameter("extrinsics.translation", Doubles(3, 0.0));
  }

  // Spins the stubs until the relay exits; its exit code, or -1 if it does not.
  int exitCode(std::chrono::seconds limit)
  {
    const auto end = std::chrono::steady_clock::now() + limit;
    int status = 0;
    while (std::chrono::steady_clock::now() < end) {
      executor.spin_some();
      if (waitpid(pid, &status, WNOHANG) == pid) {
        pid = -1;
        return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
      }
      std::this_thread::sleep_for(5ms);
    }
    return -1;
  }

  Doubles param(const std::string & name) {return target->get_parameter(name).as_double_array();}

  rclcpp::executors::SingleThreadedExecutor executor;
  rclcpp::Node::SharedPtr peer, target;
  rclcpp::Publisher<Extrinsics>::SharedPtr camera;
  pid_t pid{-1};
};

TEST_F(Relay, ForwardsToTargetStartedAfterSixSeconds)
{
  start(30.0);
  EXPECT_EQ(exitCode(6s), -1);  // Still trying.
  makeTarget();
  executor.add_node(target);
  EXPECT_EQ(exitCode(20s), 0);
  EXPECT_EQ(param("extrinsics.rotation"), (Doubles{0, 1, 0, -1, 0, 0, 0, 0, 1}));
  EXPECT_EQ(param("extrinsics.translation"), (Doubles{0.5, 0.25, 0.125}));
}

// Service discovered but not served: the container is still loading nodes.
TEST_F(Relay, RetriesTargetThatDoesNotAnswerYet)
{
  makeTarget();
  start(30.0);
  EXPECT_EQ(exitCode(3s), -1);
  executor.add_node(target);
  EXPECT_EQ(exitCode(20s), 0);
  EXPECT_EQ(param("extrinsics.translation"), (Doubles{0.5, 0.25, 0.125}));
}

TEST_F(Relay, RejectionFailsAndSetsNeither)
{
  makeTarget();
  const auto handle = target->add_on_set_parameters_callback(
    [](const std::vector<rclcpp::Parameter> & params) {
      rcl_interfaces::msg::SetParametersResult result;
      result.successful = true;
      for (const auto & p : params) {
        if (p.get_name() == "extrinsics.translation") {
          result.successful = false;
          result.reason = "translation refused";
        }
      }
      return result;
    });
  executor.add_node(target);
  start(30.0);
  EXPECT_EQ(exitCode(20s), 1);
  EXPECT_EQ(param("extrinsics.rotation"), Doubles(9, 0.0));
  EXPECT_EQ(param("extrinsics.translation"), Doubles(3, 0.0));
}

TEST_F(Relay, MissingTargetTimesOutWithFailure)
{
  start(2.0);
  EXPECT_EQ(exitCode(15s), 1);
}

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  ::testing::InitGoogleTest(&argc, argv);
  const int result = RUN_ALL_TESTS();
  rclcpp::shutdown();
  return result;
}
