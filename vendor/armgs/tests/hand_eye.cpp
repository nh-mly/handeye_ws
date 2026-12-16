#include "armgs/hand_eye.hpp"
#include "support.hpp"
#include <cmath>
#include <random>

namespace {
using namespace armgs::hand_eye;
using Eigen::AngleAxisd;
using Eigen::Vector3d;

Pose pose(double a, double b, double c) {
    Pose t = Pose::Identity();
    t.linear() =
        (AngleAxisd(a, Vector3d::UnitX()) * AngleAxisd(b, Vector3d::UnitY())).matrix();
    t.translation() << c, 0.02 * a, 0.03 * b;
    return t;
}

double deviation(const Calibration &r, const Pose &truth) {
    return (r.camera_to_parent.matrix() - truth.matrix()).norm();
}

// Synthetic scene observed from `count` poses; camera pose is built from truth.
struct Scene {
    Cloud points;
    Pose truth = pose(0.21, -0.16, 0.03);
};

std::vector<Observation> views(const Scene &scene, Mount mount, int count) {
    std::vector<Observation> out;
    for (int i = 0; i < count; ++i) {
        Pose arm = pose(0.5 * std::sin(i), 0.45 * std::cos(i), 0.01 * i);
        Pose camera = (mount == Mount::wrist ? arm : arm.inverse()) * scene.truth;
        Observation view{arm, {}};
        for (const auto &p : scene.points)
            view.points.push_back(camera.inverse() * p);
        out.push_back(std::move(view));
    }
    return out;
}

} // namespace

int main() {
    using namespace armgs::test;

    constexpr int scene_points = 150;
    constexpr int view_count = 12;
    constexpr double exact = 1e-5;

    std::mt19937 rng(123);
    std::uniform_real_distribution<double> noise(-0.2, 0.2);
    Scene scene;
    for (int i = 0; i < scene_points; ++i)
        scene.points.emplace_back(noise(rng), noise(rng), 0.6 + noise(rng));

    for (auto mount : {Mount::wrist, Mount::fixed}) {
        CalibrationOptions options;
        options.mount = mount;
        options.initial = pose(0.218, -0.164, 0.035);
        auto all = views(scene, mount, view_count);

        // A solve needs at least three views.
        for (int n = 1; n < 3; ++n) {
            std::vector<Observation> partial(all.begin(), all.begin() + n);
            require_throws([&] { calibrate(partial, options); }, "fewer than three views");
        }

        // Every additional view must keep recovering the same transform.
        for (int n = 3; n <= view_count; ++n) {
            std::vector<Observation> partial(all.begin(), all.begin() + n);
            auto r = calibrate(partial, options);
            REQUIRE(deviation(r, scene.truth) < exact);
            // Default trim keeps 90% of each pair's points: ceil(0.9 * 150) = 135.
            const auto retained = static_cast<std::size_t>(std::ceil(0.9 * scene_points));
            REQUIRE(retained == 135);
            REQUIRE(r.matches == retained * (n - 1));
            REQUIRE(r.rmse_m < 1e-6);
        }

        // Options that cannot converge must raise instead of returning garbage.
        auto limited = options;
        limited.max_iterations = 1;
        require_throws([&] { calibrate(all, limited); }, "a single iteration");

        auto empty = options;
        empty.max_distance_m = 1e-8;
        require_throws([&] { calibrate(all, empty); }, "a sub-micron match radius");

        auto trimmed = options;
        trimmed.trim = 1;
        trimmed.initial = scene.truth;
        REQUIRE(calibrate(all, trimmed).iterations == 1);

        // A change confined to the last view must still reach the solve.
        auto perturbed = all;
        for (auto &p : perturbed.back().points)
            p.x() += 0.002;
        REQUIRE(deviation(calibrate(perturbed, options), scene.truth) > exact);

        // Invalid data is rejected rather than silently skipped.
        auto invalid = all;
        invalid.back().points.front().x() = std::numeric_limits<double>::quiet_NaN();
        require_throws([&] { calibrate(invalid, options); }, "a non-finite point");

        invalid = all;
        invalid.back().points.clear();
        require_throws([&] { calibrate(invalid, options); }, "a view without points");

        invalid = all;
        invalid.back().points.resize(5);
        require_throws([&] { calibrate(invalid, options); }, "fewer than six points");

        // A single rotation axis leaves the normal equations rank deficient.
        auto collinear = all;
        for (std::size_t i = 0; i < collinear.size(); ++i)
            collinear[i].base_from_ee = pose(0.1 * i, 0, 0);
        require_throws([&] { calibrate(collinear, options); }, "collinear motion");

        auto non_rigid = options;
        non_rigid.initial = Pose::Identity();
        non_rigid.initial.linear() *= 2;
        require_throws([&] { calibrate(all, non_rigid); }, "a non-rigid initial pose");
    }
}
