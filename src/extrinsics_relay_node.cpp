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

// extrinsics_relay_node.cpp
//
// One-shot node: keeps the first realsense extrinsics sample and sets
// extrinsics.rotation / extrinsics.translation together on roi_depth_node
// (set_parameters_atomically), retrying until it answers. Exits 0 once both
// are accepted, 1 if they are rejected or forward_timeout_s runs out.
//
// QoS: realsense-ros 4.56 publishes the extrinsics once, latched
// (reliable, TRANSIENT_LOCAL), so this node subscribes TRANSIENT_LOCAL to
// get the sample whenever it starts. realsense-ros 4.51.1-isaac (Humble)
// republished it VOLATILE under IPC, which this subscriber would not match.
//
// Topic: default /extrinsics/depth_to_color, where
// isaac_ros_yolov8_realsense.launch.py remaps it. realsense-ros itself
// publishes ~/extrinsics/depth_to_color (/<ns>/<camera_name>/...).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include <rcl_interfaces/srv/set_parameters_atomically.hpp>
#include <rclcpp/rclcpp.hpp>
#include <realsense2_camera_msgs/msg/extrinsics.hpp>

using Extrinsics = realsense2_camera_msgs::msg::Extrinsics;
using SetAtomically = rcl_interfaces::srv::SetParametersAtomically;
using std::chrono::steady_clock;

namespace
{
constexpr std::chrono::milliseconds kFirstWait{1000}, kMaxWait{8000};

SetAtomically::Request::SharedPtr makeRequest(const Extrinsics & msg)
{
  const std::vector<double> rotation(msg.rotation.begin(), msg.rotation.end());
  const std::vector<double> translation(msg.translation.begin(), msg.translation.end());
  auto request = std::make_shared<SetAtomically::Request>();
  request->parameters = {
    rclcpp::Parameter("extrinsics.rotation", rotation).to_parameter_msg(),
    rclcpp::Parameter("extrinsics.translation", translation).to_parameter_msg()};
  return request;
}

// Each attempt waits for the service, then for its answer: 1 s, doubling to
// 8 s. The target may be visible but silent while its container is still
// loading other nodes. An interrupt (launch shutting down) is not a failure.
int forward(
  const rclcpp::Node::SharedPtr & node, rclcpp::Executor & executor,
  const std::string & target, const Extrinsics & msg, double timeout_s)
{
  const auto client = node->create_client<SetAtomically>(target + "/set_parameters_atomically");
  const auto deadline = steady_clock::now() + std::chrono::duration<double>(timeout_s);
  auto wait = kFirstWait;
  while (rclcpp::ok()) {
    const auto left =
      std::chrono::duration_cast<std::chrono::milliseconds>(deadline - steady_clock::now());
    if (left.count() <= 0) {
      RCLCPP_ERROR(
        node->get_logger(),
        "Extrinsics NOT forwarded: no answer from %s in %.1f s. There will be no panel "
        "detections; check that roi_depth_node is running, then rerun this node.",
        target.c_str(), timeout_s);
      return EXIT_FAILURE;
    }
    const auto attempt = std::min(wait, left);
    wait = std::min(wait * 2, kMaxWait);
    if (!client->wait_for_service(attempt)) {
      RCLCPP_WARN(
        node->get_logger(), "Parameter service on %s not available yet; retrying.",
        target.c_str());
      continue;
    }
    auto pending = client->async_send_request(makeRequest(msg));
    if (executor.spin_until_future_complete(pending, attempt) !=
      rclcpp::FutureReturnCode::SUCCESS)
    {
      client->remove_pending_request(pending);
      RCLCPP_WARN(node->get_logger(), "No answer from %s yet; retrying.", target.c_str());
      continue;
    }
    const auto result = pending.get()->result;
    if (!result.successful) {
      RCLCPP_ERROR(
        node->get_logger(),
        "Extrinsics REJECTED by %s: %s. There will be no panel detections.",
        target.c_str(), result.reason.c_str());
      return EXIT_FAILURE;
    }
    RCLCPP_INFO(node->get_logger(), "Extrinsics accepted by %s.", target.c_str());
    return EXIT_SUCCESS;
  }
  return EXIT_SUCCESS;
}
}  // namespace

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  int code = EXIT_SUCCESS;
  {
    auto node = rclcpp::Node::make_shared("extrinsics_relay");
    const auto topic = node->declare_parameter<std::string>(
      "extrinsics_topic", "/extrinsics/depth_to_color");
    const auto target = node->declare_parameter<std::string>("target_node", "/roi_depth_node");
    // Long by default: a first run builds the TensorRT engine in the same container.
    const double timeout_s = node->declare_parameter<double>("forward_timeout_s", 300.0);

    Extrinsics::ConstSharedPtr sample;
    // Latched publisher: see the QoS note at the top of this file.
    const auto sub = node->create_subscription<Extrinsics>(
      topic, rclcpp::QoS(1).reliable().transient_local(),
      [&sample](Extrinsics::ConstSharedPtr msg) {if (!sample) {sample = msg;}});
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(node);

    if (!std::isfinite(timeout_s) || timeout_s <= 0.0 || timeout_s > 86400.0) {
      RCLCPP_ERROR(node->get_logger(), "forward_timeout_s must be in (0, 86400]");
      code = EXIT_FAILURE;
    } else {
      RCLCPP_INFO(
        node->get_logger(), "Waiting for extrinsics on '%s' (transient_local QoS)", topic.c_str());
      while (rclcpp::ok() && !sample) {
        executor.spin_once();
      }
      if (sample) {
        code = forward(node, executor, target, *sample, timeout_s);
      }
    }
  }
  rclcpp::shutdown();
  return code;
}
