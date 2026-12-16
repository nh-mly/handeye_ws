#include "armgs/hand_eye.hpp"
#include "support.hpp"
#include <Eigen/Geometry>
#include <cmath>
#include <cstdio>
#include <random>

using namespace armgs::hand_eye;
using Eigen::AngleAxisd;
using Eigen::Vector3d;

static Pose make_pose(double a, double b, double c, const Vector3d &t) {
    Pose p = Pose::Identity();
    p.linear() = (AngleAxisd(a, Vector3d::UnitX()) * AngleAxisd(b, Vector3d::UnitY()) *
                  AngleAxisd(c, Vector3d::UnitZ())).matrix();
    p.translation() = t;
    return p;
}

int main() {
    using namespace armgs::test;
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> noise(-0.1, 0.1);

    Cloud scene;
    for (int i = 0; i < 300; ++i)
        scene.emplace_back(noise(rng), noise(rng), 0.6 + noise(rng));

    Pose truth = make_pose(0.21, -0.16, 0.03, Vector3d(0.05, -0.02, 0.40));
    std::vector<Observation> views;
    for (int k = 0; k < 8; ++k) {
        Pose arm = make_pose(0.5 * std::sin(k * 0.8), 0.45 * std::cos(k * 0.7), 0.04 * k,
                             Vector3d(0.03 * k, -0.02 * k, 0.15));
        Pose camera = arm * truth;
        Observation v{arm, {}};
        for (const auto &p : scene) v.points.push_back(camera.inverse() * p);
        for (int q = 0; q < 150; ++q)  // 约 33% 的离群点
            v.points.emplace_back(0.5 + 0.4 * noise(rng), 0.5 + 0.4 * noise(rng),
                                  0.3 + 0.3 * noise(rng));
        views.push_back(std::move(v));
    }

    CalibrationOptions o;
    o.trim = 0.85;
    o.max_distance_m = 1.5;
    o.initial = make_pose(0.20, -0.15, 0.02, Vector3d(0.06, -0.01, 0.41));

    o.huber_delta_m = 0.0;
    o.lm_lambda = 0.0;
    auto plain = calibrate(views, o);

    o.huber_delta_m = 0.01;
    o.lm_lambda = 1e-3;
    auto robust = calibrate(views, o);

    o.huber_delta_m = 0.01;
    o.lm_lambda = 0.0;
    auto huber = calibrate(views, o);

    o.huber_delta_m = 0.0;
    o.lm_lambda = 1e-3;
    auto lm = calibrate(views, o);

    auto err = [&](const Calibration &c) {
        return (c.camera_to_parent.matrix() - truth.matrix()).norm();
    };
    std::printf("plain  err=%.6g rmse=%.6g it=%d\n", err(plain), plain.rmse_m, plain.iterations);
    std::printf("huber  err=%.6g rmse=%.6g it=%d\n", err(huber), huber.rmse_m, huber.iterations);
    std::printf("lm     err=%.6g rmse=%.6g it=%d\n", err(lm), lm.rmse_m, lm.iterations);
    std::printf("robust err=%.6g rmse=%.6g it=%d\n", err(robust), robust.rmse_m, robust.iterations);
    REQUIRE(err(plain) > 0.1);                 // 离群点把非鲁棒解带偏
    REQUIRE(err(huber) < 0.5 * err(plain));    // Huber 单独就足以抵抗
    REQUIRE(err(robust) < 0.5 * err(plain));
    return 0;
}
