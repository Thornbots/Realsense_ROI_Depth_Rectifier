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

#include "plate_pose.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include <opencv2/calib3d.hpp>

namespace roi_depth_query
{

std::array<cv::Point3d, 4> plateModelPoints(const PlateGeometry & g)
{
  const double hw = g.bar_spacing_m / 2.0;
  const double hh = g.bar_length_m / 2.0;
  return {cv::Point3d(-hw, -hh, 0), cv::Point3d(hw, -hh, 0),
    cv::Point3d(hw, hh, 0), cv::Point3d(-hw, hh, 0)};
}

PlatePose solvePlatePose(
  const std::array<cv::Point2d, 4> & px, const PlateGeometry & g,
  const cv::Matx33d & K, const cv::Mat & dist, double max_reproj_err_px)
{
  PlatePose out;
  const auto model = plateModelPoints(g);
  const std::vector<cv::Point3d> obj(model.begin(), model.end());
  const std::vector<cv::Point2d> img(px.begin(), px.end());

  std::vector<cv::Mat> rvecs, tvecs;
  std::vector<double> errs;
  try {
    cv::solvePnPGeneric(
      obj, img, K, dist, rvecs, tvecs, false, cv::SOLVEPNP_IPPE,
      cv::noArray(), cv::noArray(), errs);
  } catch (const cv::Exception &) {
    out.reject = "solvePnP threw";
    return out;
  }
  if (rvecs.empty() || errs.size() != rvecs.size()) {
    out.reject = "no IPPE solution";
    return out;
  }
  std::size_t best = 0;
  for (std::size_t i = 1; i < errs.size(); ++i) {
    if (errs[i] < errs[best]) {best = i;}
  }
  cv::Mat R;
  cv::Rodrigues(rvecs[best], R);
  out.R = cv::Matx33d(R);
  out.t = cv::Vec3d(tvecs[best].reshape(1, 3));
  out.reproj_err_px = errs[best];
  const std::size_t alt = errs.size() > 1 ? 1 - best : best;
  out.alt_reproj_err_px = errs[alt];
  cv::Mat R_alt;
  cv::Rodrigues(rvecs[alt], R_alt);
  out.alt_normal_optical = -cv::Vec3d(R_alt.col(2));

  if (!std::isfinite(out.t[2]) || out.t[2] <= 0.0) {
    out.reject = "plate behind camera";
  } else if (out.outwardNormalOptical().dot(out.t) >= 0.0) {
    out.reject = "normal faces away from camera";
  } else if (!(out.reproj_err_px <= max_reproj_err_px)) {
    out.reject = "reprojection error too large";
  } else {
    out.ok = true;
  }
  return out;
}

BarView viewBars(
  const std::array<cv::Point2d, 4> & px, const PlateGeometry & g,
  const cv::Matx33d & K, const cv::Mat & dist)
{
  const std::vector<cv::Point2d> img(px.begin(), px.end());
  std::vector<cv::Point2d> n;
  cv::undistortPoints(img, n, K, dist);
  const double length = 0.5 * (cv::norm(n[3] - n[0]) + cv::norm(n[2] - n[1]));
  const double spacing = 0.5 * cv::norm(n[1] + n[2] - n[0] - n[3]);
  const double z = g.bar_length_m / length;
  BarView out{(spacing / g.bar_spacing_m) / (length / g.bar_length_m), {}, {}};
  for (int i = 0; i < 4; ++i) {
    out.corners[i] = {n[i].x * z, n[i].y * z, z};
    out.t += 0.25 * out.corners[i];
  }
  return out;
}

bool rangeNoiseUsable(double px_std, double base_m, double coeff, double min_m, double max_m)
{
  const auto usable = [](double sigma) {return sigma >= 1e-6 && sigma <= 1e6;};
  return usable(px_std) && base_m >= 0.0 && coeff >= 0.0 &&
         usable(depthRangeStd(min_m, base_m, coeff)) &&
         usable(depthRangeStd(max_m, base_m, coeff));
}

FusedRange fuseRange(double z_depth, double std_depth, double z_pnp, double std_pnp)
{
  const double wd = 1.0 / (std_depth * std_depth);
  const double wp = 1.0 / (std_pnp * std_pnp);
  return {(wd * z_depth + wp * z_pnp) / (wd + wp), std::sqrt(1.0 / (wd + wp)), wd / (wd + wp)};
}

namespace
{

// Relative to the line of sight, in the body horizontal plane.
double lineOfSightYaw(const cv::Vec3d & t_optical, const cv::Vec3d & n_optical)
{
  const cv::Vec3d ray = opticalToBody(t_optical);
  const cv::Vec3d n = opticalToBody(n_optical);
  return std::atan2(n[1], n[0]) - std::atan2(-ray[1], -ray[0]);
}

// cos(theta) is the bar spacing over the bar length; both carry px_std.
double cosYawStd(double theta, double z, const PlateGeometry & g, double f_px, double px_std)
{
  return std::hypot(
    px_std * z / (f_px * g.bar_spacing_m),
    std::cos(theta) * px_std * z / (f_px * g.bar_length_m));
}

double yawStdAt(
  double theta, double z, const PlateGeometry & g, double f_px, double px_std, double floor_rad)
{
  const double d_persp = f_px * g.bar_length_m * g.bar_spacing_m * std::cos(theta) / (z * z);
  const double s = std::sin(theta) / cosYawStd(theta, z, g, f_px, px_std);
  const double info = s * s + d_persp * d_persp / (4.0 * px_std * px_std);
  const double sd = info > 0.0 ? 1.0 / std::sqrt(info) : M_PI;
  return std::clamp(sd, floor_rad, M_PI);
}

}  // namespace

double normalYawStd(
  const cv::Vec3d & t_optical, const cv::Vec3d & n_optical, const PlateGeometry & g,
  double f_px, double px_std, double floor_rad)
{
  return yawStdAt(
    lineOfSightYaw(t_optical, n_optical), cv::norm(t_optical), g, f_px, px_std, floor_rad);
}

double plateYawStd(
  const PlatePose & pose, const PlateGeometry & g, double f_px, double px_std,
  double floor_rad)
{
  const double theta = lineOfSightYaw(pose.t, pose.outwardNormalOptical());
  const double z = cv::norm(pose.t);
  const double cos_near = std::min(
    1.0, std::abs(std::cos(theta)) + 2.0 * cosYawStd(theta, z, g, f_px, px_std));
  return yawStdAt(std::acos(cos_near), z, g, f_px, px_std, floor_rad);
}

}  // namespace roi_depth_query
