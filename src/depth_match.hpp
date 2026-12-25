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

#ifndef DEPTH_MATCH_HPP_
#define DEPTH_MATCH_HPP_

#include <optional>
#include <vector>

#include <librealsense2/rs.hpp>
#include <opencv2/core.hpp>

namespace roi_depth_query
{

// R^T, -R^T t. rs2_extrinsics is column-major: R(i, j) = rotation[j * 3 + i].
rs2_extrinsics invertExtrinsics(const rs2_extrinsics & e);

// Finds the depth pixels a colour box sees by reprojecting each candidate at
// its own measured range. Design and cost: README.md#depth-to-colour-match.
class DepthMatcher
{
public:
  // Precomputes one ray per depth pixel; call when a calibration input changes.
  void configure(
    const rs2_intrinsics & depth, const rs2_intrinsics & color,
    const rs2_extrinsics & depth_to_color);

  // Mean optical depth (colour frame, metres) of the surface visible in roi
  // (colour px, inside the image); nullopt when no valid depth lands there.
  // Any depth image but 16UC1 at the configured size is refused (nullopt).
  std::optional<float> mean(
    const cv::Rect & roi, const cv::Mat & depth, float scale, float min_m, float max_m);

private:
  struct Hit
  {
    float z;
    int x0, x1, y0, y1;  // covered grid cells, inclusive
  };

  cv::Rect searchRegion(const cv::Rect & roi, float min_m, float max_m) const;

  rs2_intrinsics depth_{}, color_{};
  rs2_extrinsics depth_to_color_{}, color_to_depth_{};
  std::vector<cv::Vec3f> rays_;  // depth pixel ray at z = 1, colour axes
  std::vector<float> front_;     // nearest surface per grid cell
  std::vector<Hit> hits_;
};

}  // namespace roi_depth_query

#endif  // DEPTH_MATCH_HPP_
