// 数值雅可比测试：验证 detail::linearize 与 detail::apply_increment 一致。
#include "armgs/hand_eye.hpp"
#include "hand_eye_detail.hpp"
#include "support.hpp"

#include <Eigen/Geometry>
#include <random>

using namespace armgs::hand_eye;
using namespace armgs::hand_eye::detail;
using namespace armgs::test;
using Eigen::AngleAxisd;
using Eigen::Vector3d;

namespace {

Pose make_pose(double a, double b, double c, const Vector3d &t) {
    Pose pose = Pose::Identity();
    pose.linear() = (AngleAxisd(a, Vector3d::UnitX()) * AngleAxisd(b, Vector3d::UnitY()) *
                     AngleAxisd(c, Vector3d::UnitZ()))
                        .matrix();
    pose.translation() = t;
    return pose;
}

Vector3d direct_residual(const Pose &A, const Pose &B, const Pose &X,
                         const Vector3d &p, const Vector3d &q) {
    return A * (X * p) - B * (X * q);
}

void check_case(const Pose &A, const Pose &B, const Pose &X,
                const Vector3d &p, const Vector3d &q) {
    const auto analytic = linearize(A, B, X, p, q);
    // 残差公式独立验证（不复用 linearize 的结果）
    REQUIRE((analytic.residual - direct_residual(A, B, X, p, q)).norm() < 1e-12);

    constexpr double eps = 1e-7;
    Jacobian numeric;
    for (int k = 0; k < 6; ++k) {
        Step plus = Step::Zero();
        Step minus = Step::Zero();
        plus[k] = eps;
        minus[k] = -eps;

        const Pose X_plus = apply_increment(X, plus);
        const Pose X_minus = apply_increment(X, minus);
        numeric.col(k) =
            (direct_residual(A, B, X_plus, p, q) - direct_residual(A, B, X_minus, p, q)) /
            (2.0 * eps);
    }
    const double error = (analytic.jacobian - numeric).cwiseAbs().maxCoeff();
    REQUIRE(error < 1e-6);
}

} // namespace

int main() {
    // 非单位旋转 + 平移
    const Pose A = make_pose(0.31, -0.47, 0.23, Vector3d(0.3, -0.1, 0.5));
    const Pose B = make_pose(-0.22, 0.35, -0.41, Vector3d(0.25, 0.12, 0.45));
    const Pose X = make_pose(0.4, -0.15, 0.6, Vector3d(-0.065, 0.007, 0.058));
    check_case(A, B, X, Vector3d(0.1, -0.2, 0.6), Vector3d(0.12, -0.18, 0.61));

    // 多组随机姿态
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> angle(-1.0, 1.0);
    std::uniform_real_distribution<double> dist(-0.3, 0.8);
    auto rp = [&]() {
        return make_pose(angle(rng), angle(rng), angle(rng),
                         Vector3d(dist(rng), dist(rng), 0.4 + 0.1 * dist(rng)));
    };
    for (int i = 0; i < 20; ++i) {
        check_case(rp(), rp(), rp(),
                   Vector3d(0.1, -0.2, 0.55 + 0.05 * angle(rng)),
                   Vector3d(0.01, 0.02, 0.56 + 0.05 * angle(rng)));
    }

    // apply_increment：保持刚体，旋转左乘、平移直加
    Step step;
    step << 0.05, -0.03, 0.02, 0.01, -0.02, 0.03;
    const Pose moved = apply_increment(X, step);
    REQUIRE((moved.linear().transpose() * moved.linear() - Eigen::Matrix3d::Identity()).norm() < 1e-12);
    REQUIRE(std::abs(moved.linear().determinant() - 1.0) < 1e-12);
    REQUIRE((moved.translation() - (X.translation() + step.tail<3>())).norm() < 1e-12);
    return 0;
}
