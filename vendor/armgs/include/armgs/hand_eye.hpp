#pragma once
#include <Eigen/Geometry>
#include <vector>

namespace armgs::hand_eye {
using Pose = Eigen::Isometry3d;
using Cloud = std::vector<Eigen::Vector3d>;
struct Observation {
    Pose base_from_ee;
    Cloud points; // camera coordinates in metres
};
enum class Mount { wrist, fixed };
struct CalibrationOptions {
    Mount mount = Mount::wrist;
    Pose initial = Pose::Identity();
    int max_iterations = 100;
    double trim = 0.9;
    double max_distance_m = 0.1;
    double tolerance_rad = 1e-6;
    double tolerance_m = 1e-6;
    // ch6：Huber 鲁棒核与自适应 LM
    double huber_delta_m = 0.01;  // >0 启用；<=0 退化为平方损失
    double lm_lambda = 1e-3;      // >0 启用自适应 LM；<=0 用旧的 GN + 回溯
};
struct Calibration {
    Pose camera_to_parent; // parent = end effector (wrist) or base (fixed)
    double rmse_m;
    double condition;
    int iterations;
    std::size_t matches;
};
// Local trimmed point-to-point ICP. Throws on invalid data, degeneracy or nonconvergence.
Calibration calibrate(const std::vector<Observation> &views,
                      const CalibrationOptions &options = {});
} // namespace armgs::hand_eye
