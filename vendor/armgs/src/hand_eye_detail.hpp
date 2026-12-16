#pragma once

#include "armgs/hand_eye.hpp"
#include <Eigen/Core>

namespace armgs::hand_eye::detail {

using Jacobian = Eigen::Matrix<double, 3, 6>;
using Step = Eigen::Matrix<double, 6, 1>;

struct Linearization {
    Eigen::Vector3d residual;
    Jacobian jacobian;
};

Pose apply_increment(const Pose &x, const Step &step);

Linearization linearize(const Pose &base_from_ee_a,
                        const Pose &base_from_ee_b,
                        const Pose &ee_from_camera,
                        const Eigen::Vector3d &point_a,
                        const Eigen::Vector3d &point_b);

} // namespace armgs::hand_eye::detail
