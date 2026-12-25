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

#include "depth_match.hpp"

#include <librealsense2/rsutil.h>

#include <algorithm>
#include <cmath>
#include <limits>

namespace roi_depth_query
{
namespace
{
// Work bounds per box: larger regions are subsampled, never truncated.
constexpr int kMaxCandidateCols = 256, kMaxCandidateRows = 64, kMaxCells = 64;
// A point this much farther than the nearest one in its cell is hidden from
// the colour camera. Must exceed stereo noise (about 2% at 5 m).
constexpr float kOcclusionRatio = 1.1f;

int strideFor(int size, int limit) {return (size + limit - 1) / limit;}
}  // namespace

rs2_extrinsics invertExtrinsics(const rs2_extrinsics & e)
{
  rs2_extrinsics inv{};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      inv.rotation[j * 3 + i] = e.rotation[i * 3 + j];
      inv.translation[i] -= e.rotation[i * 3 + j] * e.translation[j];
    }
  }
  return inv;
}

void DepthMatcher::configure(
  const rs2_intrinsics & depth, const rs2_intrinsics & color,
  const rs2_extrinsics & depth_to_color)
{
  depth_ = depth;
  color_ = color;
  depth_to_color_ = depth_to_color;
  color_to_depth_ = invertExtrinsics(depth_to_color);
  rs2_extrinsics rotation = depth_to_color;
  std::fill_n(rotation.translation, 3, 0.0f);
  rays_.resize(static_cast<std::size_t>(depth.width) * depth.height);
  auto ray = rays_.begin();
  for (int v = 0; v < depth.height; ++v) {
    for (int u = 0; u < depth.width; ++u, ++ray) {
      const float px[2] = {static_cast<float>(u), static_cast<float>(v)};
      float p[3];
      rs2_deproject_pixel_to_point(p, &depth_, px, 1.0f);
      rs2_transform_point_to_point(ray->val, &rotation, p);
    }
  }
}

// Depth-image bounds of the roi's view frustum between min_m and max_m.
cv::Rect DepthMatcher::searchRegion(const cv::Rect & roi, float min_m, float max_m) const
{
  constexpr float kMargin = 2.0f;  // depth px: footprint and lens curvature
  float lo[2] = {std::numeric_limits<float>::max(), std::numeric_limits<float>::max()};
  float hi[2] = {std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest()};
  const float * origin = color_to_depth_.translation;
  for (int corner = 0; corner < 4; ++corner) {
    const float px[2] = {
      (corner & 1) ? roi.x + roi.width - 0.5f : roi.x - 0.5f,
      (corner & 2) ? roi.y + roi.height - 0.5f : roi.y - 0.5f};
    float ray[3], far_end[3];
    rs2_deproject_pixel_to_point(ray, &color_, px, 1.0f);
    rs2_transform_point_to_point(far_end, &color_to_depth_, ray);
    const float dz = far_end[2] - origin[2];
    if (dz <= 0.0f) {return {};}  // The cameras do not face the same way.
    for (const float z : {min_m, max_m}) {
      const float s = std::max((z - origin[2]) / dz, 1e-3f);
      float p[3], uv[2];
      for (int i = 0; i < 3; ++i) {
        p[i] = origin[i] + s * (far_end[i] - origin[i]);
      }
      if (p[2] <= 0.0f) {return {};}
      rs2_project_point_to_pixel(uv, &depth_, p);
      for (int i = 0; i < 2; ++i) {
        lo[i] = std::min(lo[i], uv[i] - kMargin);
        hi[i] = std::max(hi[i], uv[i] + kMargin);
      }
    }
  }
  const auto clip = [](float value, int size) {
      return static_cast<int>(std::clamp(value, 0.0f, static_cast<float>(size)));
    };
  return {
    cv::Point(clip(lo[0], depth_.width), clip(lo[1], depth_.height)),
    cv::Point(clip(hi[0] + 1.0f, depth_.width), clip(hi[1] + 1.0f, depth_.height))};
}

std::optional<float> DepthMatcher::mean(
  const cv::Rect & roi, const cv::Mat & depth, float scale, float min_m, float max_m)
{
  if (depth.type() != CV_16UC1 || depth.cols != depth_.width || depth.rows != depth_.height) {
    return std::nullopt;
  }
  const cv::Rect region = searchRegion(roi, std::max(min_m, scale), max_m);
  if (roi.empty() || region.empty()) {return std::nullopt;}

  const int step_x = strideFor(region.width, kMaxCandidateCols);
  const int step_y = strideFor(region.height, kMaxCandidateRows);
  const int cell_x = strideFor(roi.width, kMaxCells), cell_y = strideFor(roi.height, kMaxCells);
  const int cols = roi.width / cell_x, rows = roi.height / cell_y;
  const float x0 = roi.x + 0.5f * (cell_x - 1), y0 = roi.y + 0.5f * (cell_y - 1);
  // Half the colour-pixel footprint of one candidate; the slack closes seams.
  const float half = 0.05f + 0.5f * std::max(step_x, step_y) *
    std::max(color_.fx, color_.fy) / std::min(depth_.fx, depth_.fy);

  front_.assign(static_cast<std::size_t>(cols) * rows, std::numeric_limits<float>::max());
  hits_.clear();
  const float * t = depth_to_color_.translation;
  for (int v = region.y; v < region.br().y; v += step_y) {
    const auto * raw = depth.ptr<uint16_t>(v);
    const cv::Vec3f * ray = rays_.data() + static_cast<std::size_t>(v) * depth_.width;
    for (int u = region.x; u < region.br().x; u += step_x) {
      const float z = raw[u] * scale;
      if (raw[u] == 0 || !(min_m <= z && z <= max_m)) {continue;}
      const float p[3] = {
        ray[u][0] * z + t[0], ray[u][1] * z + t[1], ray[u][2] * z + t[2]};
      if (p[2] <= 0.0f) {continue;}
      float px[2];
      rs2_project_point_to_pixel(px, &color_, p);
      const float left = std::max(std::ceil((px[0] - half - x0) / cell_x), 0.0f);
      const float right = std::min(std::floor((px[0] + half - x0) / cell_x), cols - 1.0f);
      const float top = std::max(std::ceil((px[1] - half - y0) / cell_y), 0.0f);
      const float bottom = std::min(std::floor((px[1] + half - y0) / cell_y), rows - 1.0f);
      if (!(left <= right && top <= bottom)) {continue;}
      const Hit hit{
        p[2], static_cast<int>(left), static_cast<int>(right),
        static_cast<int>(top), static_cast<int>(bottom)};
      hits_.push_back(hit);
      for (int y = hit.y0; y <= hit.y1; ++y) {
        for (int x = hit.x0; x <= hit.x1; ++x) {
          float & front = front_[y * cols + x];
          front = std::min(front, hit.z);
        }
      }
    }
  }

  double sum = 0.0;
  int count = 0;
  for (const Hit & hit : hits_) {
    for (int y = hit.y0; y <= hit.y1; ++y) {
      for (int x = hit.x0; x <= hit.x1; ++x) {
        if (hit.z <= front_[y * cols + x] * kOcclusionRatio) {
          sum += hit.z;
          ++count;
        }
      }
    }
  }
  if (count == 0) {return std::nullopt;}
  return static_cast<float>(sum / count);
}

}  // namespace roi_depth_query
