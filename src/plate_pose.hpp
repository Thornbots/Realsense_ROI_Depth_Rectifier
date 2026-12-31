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

#ifndef PLATE_POSE_HPP_
#define PLATE_POSE_HPP_

#include <algorithm>
#include <array>
#include <cmath>
#include <string>

#include <opencv2/core.hpp>

namespace roi_depth_query
{

// Metres. Plate frame: x right, y down, z into the plate, origin at the centre.
struct PlateGeometry
{
  double bar_spacing_m;  // centre to centre
  double bar_length_m;
};

// TL, TR, BR, BL.
std::array<cv::Point3d, 4> plateModelPoints(const PlateGeometry & g);

struct PlatePose
{
  bool ok{false};
  std::string reject;
  cv::Matx33d R;               // plate -> optical
  cv::Vec3d t;                 // plate centre, optical frame, m
  double reproj_err_px{0.0};
  double alt_reproj_err_px{0.0};  // the other IPPE solution (flip ambiguity)
  cv::Vec3d alt_normal_optical;
  cv::Vec3d outwardNormalOptical() const {return {-R(0, 2), -R(1, 2), -R(2, 2)};}
};

PlatePose solvePlatePose(
  const std::array<cv::Point2d, 4> & px, const PlateGeometry & g,
  const cv::Matx33d & K, const cv::Mat & dist, double max_reproj_err_px);

inline cv::Vec3d opticalToBody(const cv::Vec3d & o) {return {o[2], -o[0], -o[1]};}

// Keep equal to thornbots_pkg target_tracker's model.
inline double depthRangeStd(double z, double base_m, double coeff)
{
  return base_m + coeff * z * z;
}

// sqrt(2) z^2 sigma_px / (f L cos(view)); sqrt(2) covers PnP's short bias as well as its scatter
// (test_plate_pose's Monte Carlo).
inline double pnpRangeStd(
  double z, double f_px, double bar_spacing_m, double px_std, double cos_view = 1.0)
{
  return std::sqrt(2.0) * z * z * px_std / (f_px * bar_spacing_m * std::max(cos_view, 0.2));
}

bool rangeNoiseUsable(double px_std, double base_m, double coeff, double min_m, double max_m);

struct FusedRange
{
  double z;         // optical depth, m
  double std;       // 1-sigma, m
  double w_depth;   // weight given to the depth camera, 0..1
};

FusedRange fuseRange(double z_depth, double std_depth, double z_pnp, double std_pnp);

// 1-sigma, rad, about the camera's up axis.
double normalYawStd(
  const cv::Vec3d & t_optical, const cv::Vec3d & n_optical, const PlateGeometry & g,
  double f_px, double px_std, double floor_rad);

double plateYawStd(
  const PlatePose & pose, const PlateGeometry & g, double f_px, double px_std,
  double floor_rad);

// Withhold the normal when true: widening sigma would let a flipped yaw pass the tracker's gate.
bool plateYawAmbiguous(
  const PlatePose & pose, const PlateGeometry & g, double f_px, double px_std,
  double floor_rad, double max_reproj_err_px);

}  // namespace roi_depth_query

#endif  // PLATE_POSE_HPP_
