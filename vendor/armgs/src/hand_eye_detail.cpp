#include "hand_eye_detail.hpp"

#include <Eigen/Geometry>

namespace armgs::hand_eye::detail {
namespace {

Eigen::Matrix3d skew(const Eigen::Vector3d &v) {
    Eigen::Matrix3d S;
    S << 0.0, -v.z(), v.y(),
         v.z(), 0.0, -v.x(),
         -v.y(), v.x(), 0.0;
    return S;
}

} // namespace

Pose apply_increment(const Pose &x, const Step &step) {
    Pose result = x;

    const Eigen::Vector3d omega = step.head<3>();
    const double angle = omega.norm();
    if (angle > 0.0) {
        result.linear() =
            Eigen::AngleAxisd(angle, omega / angle).toRotationMatrix() * result.linear();
    }

    result.translation() += step.tail<3>();
    return result;
}

Linearization linearize(const Pose &A, const Pose &B, const Pose &X,
                        const Eigen::Vector3d &p, const Eigen::Vector3d &q) {
    Linearization out;

    out.residual = A * (X * p) - B * (X * q);

    out.jacobian.leftCols<3>() =
        -A.linear() * skew(X.linear() * p) + B.linear() * skew(X.linear() * q);
    out.jacobian.rightCols<3>() = A.linear() - B.linear();

    return out;
}

} // namespace armgs::hand_eye::detail
