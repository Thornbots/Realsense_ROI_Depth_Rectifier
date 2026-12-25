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
#include <librealsense2/rsutil.h>

#include <cmath>

#include "depth_match.hpp"

using roi_depth_query::DepthMatcher;
using roi_depth_query::invertExtrinsics;

namespace
{
rs2_intrinsics camera(int width, int height, float f)
{
  rs2_intrinsics k{};
  k.width = width;
  k.height = height;
  k.fx = k.fy = f;
  k.ppx = width / 2.0f;
  k.ppy = height / 2.0f;
  k.model = RS2_DISTORTION_BROWN_CONRADY;
  return k;
}

void expectRoundTrip(const rs2_extrinsics & e)
{
  const auto inverse = invertExtrinsics(e);
  const float point[3] = {0.3f, -0.2f, 4.0f};
  float there[3], back[3];
  rs2_transform_point_to_point(there, &e, point);
  rs2_transform_point_to_point(back, &inverse, there);
  for (int i = 0; i < 3; ++i) {
    EXPECT_NEAR(back[i], point[i], 1e-5);
  }
}
}  // namespace

TEST(InvertExtrinsics, QuarterTurnAboutZ)
{
  const rs2_extrinsics e{{0, 1, 0, -1, 0, 0, 0, 0, 1}, {0.03f, 0, 0}};
  const auto inverse = invertExtrinsics(e);
  EXPECT_NEAR(inverse.translation[0], 0.0, 1e-7);
  EXPECT_NEAR(inverse.translation[1], 0.03, 1e-7);
  EXPECT_NEAR(inverse.translation[2], 0.0, 1e-7);
  expectRoundTrip(e);
}

TEST(InvertExtrinsics, GeneralRotationAndIdentityControl)
{
  const float c = std::cos(0.3f), s = std::sin(0.3f);
  expectRoundTrip({{c, s, 0, -s, c, 0, 0, 0, 1}, {0.015f, -0.002f, 0.004f}});
  expectRoundTrip({{c, 0, -s, 0, 1, 0, s, 0, c}, {0.015f, -0.002f, 0.004f}});
  expectRoundTrip({{1, 0, 0, 0, 1, 0, 0, 0, 1}, {0.015f, -0.002f, 0.004f}});
}

// A near plate hides background that only the depth camera sees. The coarser
// depth image must not leave gaps for that background to show through.
TEST(DepthMatcher, DropsBackgroundHiddenByNearPlate)
{
  const auto depth_k = camera(640, 480, 380.0f), color_k = camera(960, 540, 700.0f);
  const float baseline = 0.03f, plate = 0.6f, wall = 6.0f;
  DepthMatcher matcher;
  matcher.configure(depth_k, color_k, {{1, 0, 0, 0, 1, 0, 0, 0, 1}, {baseline, 0, 0}});
  cv::Mat depth(480, 640, CV_16UC1, cv::Scalar(6000));
  for (int v = 0; v < 480; ++v) {
    for (int u = 0; u < 640; ++u) {
      const float x = 700.0f * ((u - 320) / 380.0f + baseline / plate);
      if (std::abs(x) <= 10.0f) {depth.at<uint16_t>(v, u) = 600;}
    }
  }
  const auto z = matcher.mean({476, 262, 9, 17}, depth, 0.001f, 0.1f, 10.0f);
  ASSERT_TRUE(z);
  EXPECT_NEAR(*z, plate, 1e-4);
  // Beside the plate the wall itself is visible.
  EXPECT_NEAR(*matcher.mean({600, 262, 9, 17}, depth, 0.001f, 0.1f, 10.0f), wall, 1e-3);
}

TEST(DepthMatcher, SubsampledFullImageAndNoDepth)
{
  const auto k = camera(640, 480, 600.0f);
  DepthMatcher matcher;
  matcher.configure(k, k, {{1, 0, 0, 0, 1, 0, 0, 0, 1}, {0, 0, 0}});
  // Left half 2 m, right half 4 m: even subsampling keeps the mean near 3 m.
  cv::Mat depth(480, 640, CV_16UC1, cv::Scalar(2000));
  depth.colRange(320, 640).setTo(4000);
  const auto z = matcher.mean({0, 0, 640, 480}, depth, 0.001f, 0.1f, 10.0f);
  ASSERT_TRUE(z);
  EXPECT_NEAR(*z, 3.0, 0.05);
  depth.setTo(0);
  EXPECT_FALSE(matcher.mean({300, 200, 20, 20}, depth, 0.001f, 0.1f, 10.0f));
  // An image of another size is refused, not read out of bounds.
  const cv::Mat small(240, 320, CV_16UC1, cv::Scalar(2000));
  EXPECT_FALSE(matcher.mean({490, 390, 20, 20}, small, 0.001f, 0.1f, 10.0f));
}
