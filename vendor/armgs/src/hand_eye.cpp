#include "armgs/hand_eye.hpp"
#include "hand_eye_detail.hpp"
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <memory>
#include <nanoflann/nanoflann.hpp>
#include <stdexcept>

namespace armgs::hand_eye {
namespace {
using namespace Eigen;
using Step = Matrix<double, 6, 1>;
using Hessian = Matrix<double, 6, 6>;
struct Index {
    const Cloud &cloud;
    size_t kdtree_get_point_count() const { return cloud.size(); }
    double kdtree_get_pt(size_t i, size_t d) const { return cloud[i][d]; }
    template <class Box> bool kdtree_get_bbox(Box &) const { return false; }
    using Tree = nanoflann::KDTreeSingleIndexAdaptor<nanoflann::L2_Simple_Adaptor<double, Index>,
                                                     Index, 3, size_t>;
    Tree tree;
    explicit Index(const Cloud &c) : cloud(c), tree(3, *this) {}
};

void check_pose(const Pose &pose) {
    if (!pose.matrix().allFinite() || !pose.linear().isUnitary(1e-7) ||
        pose.linear().determinant() < 0 || !pose.matrix().row(3).isApprox(RowVector4d(0, 0, 0, 1)))
        throw std::invalid_argument("invalid rigid transform");
}
Pose update(Pose x, const Step &step) {
    x = detail::apply_increment(x, step);
    check_pose(x);
    return x;
}
struct Match {
    size_t i, j;
    double squared;
};
struct System {
    Hessian h = Hessian::Zero();
    Step rhs = Step::Zero();
    double cost = 0;       // LM/回溯用的目标（Huber 启用时是鲁棒代价）
    double squared = 0;    // 纯平方残差，用来报 rmse
    size_t count = 0;
    bool overlap = true;
};
} // namespace
Calibration calibrate(const std::vector<Observation> &views, const CalibrationOptions &o) {
    if (views.size() < 3 || !(o.trim > 0 && o.trim <= 1) || o.max_iterations < 1 ||
        !(o.max_distance_m > 0 && o.tolerance_m > 0 && o.tolerance_rad > 0) ||
        !std::isfinite(o.max_distance_m + o.tolerance_m + o.tolerance_rad +
                       o.huber_delta_m + o.lm_lambda))
        throw std::invalid_argument("need >=3 views and valid calibration options");
    Pose x = o.initial;
    check_pose(x);
    std::vector<Pose> poses;
    std::vector<std::unique_ptr<Index>> indices;
    Matrix3d motion = Matrix3d::Zero();
    for (const auto &v : views) {
        check_pose(v.base_from_ee);
        if (v.points.size() < 6 || !std::all_of(v.points.begin(), v.points.end(),
                                                [](const auto &p) { return p.allFinite(); }))
            throw std::invalid_argument("need >=6 finite points per view");
        poses.push_back(o.mount == Mount::wrist ? v.base_from_ee : v.base_from_ee.inverse());
        if (poses.size() > 1) {
            Matrix3d diff = poses.back().linear() - poses[poses.size() - 2].linear();
            motion += diff.transpose() * diff;
        }
        indices.push_back(std::make_unique<Index>(v.points));
    }
    if (motion.selfadjointView<Lower>().eigenvalues().minCoeff() < 1e-8)
        throw std::runtime_error("degenerate motion: rotate about multiple axes");

    // Search in the target camera frame so the trees stay valid across iterations.
    auto evaluate = [&](const Pose &estimate) {
        System s;
        for (size_t k = 0; k + 1 < views.size(); ++k) {
            size_t a = k, b = k + 1;
            if (views[a].points.size() > views[b].points.size())
                std::swap(a, b);
            const auto &p = views[a].points;
            const auto &q = views[b].points;
            const Pose left = poses[a] * estimate, right = poses[b] * estimate;
            const Pose relative = right.inverse() * left;
            std::vector<Match> matches;
            matches.reserve(p.size());
            for (size_t i = 0; i < p.size(); ++i) {
                Vector3d query = relative * p[i];
                size_t j;
                double d;
                if (indices[b]->tree.knnSearch(query.data(), 1, &j, &d) != 1 || !std::isfinite(d))
                    throw std::runtime_error("invalid nearest neighbor");
                matches.push_back({i, j, d});
            }
            // Fixed retained count prevents accepting steps that simply lose overlap.
            size_t n = std::max<size_t>(6, std::ceil(o.trim * matches.size()));
            std::nth_element(matches.begin(), matches.begin() + n - 1, matches.end(),
                             [](const Match &l, const Match &r) { return l.squared < r.squared; });
            if (matches[n - 1].squared > o.max_distance_m * o.max_distance_m) {
                s.overlap = false;
                return s;
            }
            for (size_t m = 0; m < n; ++m) {
                auto [i, j, d] = matches[m];
                const auto linearized =
                    detail::linearize(poses[a], poses[b], estimate, p[i], q[j]);
                const Vector3d &residual = linearized.residual;
                const auto &J = linearized.jacobian;
                const double distance = std::sqrt(d);
                const bool robust = o.huber_delta_m > 0 && distance > o.huber_delta_m;
                const double weight = robust ? o.huber_delta_m / distance : 1.0;
                s.h.noalias() += weight * (J.transpose() * J);
                s.rhs.noalias() -= weight * (J.transpose() * residual);
                if (o.huber_delta_m > 0)
                    s.cost += robust ? o.huber_delta_m * (distance - 0.5 * o.huber_delta_m)
                                     : 0.5 * d;
                else
                    s.cost += d;
                s.squared += d;
            }
            s.count += n;
        }
        return s;
    };
    auto s = evaluate(x);
    if (!s.overlap)
        throw std::runtime_error("insufficient overlap: check initial pose, units and trim");
    if (o.lm_lambda > 0) {
        double lambda = o.lm_lambda;
        Pose previous_map = Pose::Identity();
        Step previous_step = Step::Zero();
        bool history = false;
        for (int iter = 1; iter <= o.max_iterations; ++iter) {
            SelfAdjointEigenSolver<Hessian> eig(s.h, EigenvaluesOnly);
            if (eig.info() != Success || !eig.eigenvalues().allFinite() ||
                eig.eigenvalues()[0] <= 1e-9 * eig.eigenvalues()[5])
                throw std::runtime_error("rank deficient normal equations");
            const double base = eig.eigenvalues()[5];
            bool accepted = false;
            for (int attempt = 0; attempt < 10; ++attempt) {
                Hessian damped = s.h;
                damped.diagonal().array() += lambda * base;
                Step step = damped.ldlt().solve(s.rhs);
                if (!step.allFinite())
                    throw std::runtime_error("nonfinite update");
                if (step.head<3>().norm() < o.tolerance_rad &&
                    step.tail<3>().norm() < o.tolerance_m)
                    return {x, std::sqrt(s.squared / s.count),
                            eig.eigenvalues()[5] / eig.eigenvalues()[0], iter, s.count};

                Pose mapped = update(x, step);
                if (history) {
                    Step diff = step - previous_step;
                    if (diff.squaredNorm() > 1e-24) {
                        double beta = std::clamp(step.dot(diff) / diff.squaredNorm(), -3., 1.);
                        AngleAxisd rotation(previous_map.linear() * mapped.linear().transpose());
                        Step displacement;
                        displacement << rotation.axis() * rotation.angle(),
                            previous_map.translation() - mapped.translation();
                        Pose accelerated = update(mapped, beta * displacement);
                        auto trial = evaluate(accelerated);
                        if (trial.overlap && trial.cost < s.cost) {
                            previous_map = mapped;
                            previous_step = step;
                            x = accelerated;
                            s = trial;
                            lambda = std::max(lambda * 0.3, 1e-9);
                            accepted = true;
                            break;
                        }
                    }
                    history = false;
                }
                auto trial = evaluate(mapped);
                if (trial.overlap && trial.cost < s.cost) {
                    history = attempt == 0;
                    previous_map = mapped;
                    previous_step = step;
                    x = mapped;
                    s = trial;
                    lambda = std::max(lambda * 0.3, 1e-9);
                    accepted = true;
                    break;
                }
                lambda *= 5.0;
            }
            if (!accepted)
                throw std::runtime_error("ICP stalled");
        }
        throw std::runtime_error("ICP iteration limit");
    }

    Pose previous_map = Pose::Identity();
    Step previous_step = Step::Zero();
    bool history = false;
    for (int iter = 1; iter <= o.max_iterations; ++iter) {
        SelfAdjointEigenSolver<Hessian> eig(s.h, EigenvaluesOnly);
        if (eig.info() != Success || !eig.eigenvalues().allFinite() ||
            eig.eigenvalues()[0] <= 1e-9 * eig.eigenvalues()[5])
            throw std::runtime_error("rank deficient normal equations");
        Hessian damped = s.h;
        damped.diagonal().array() += 1e-8 * eig.eigenvalues()[5];
        Step step = damped.ldlt().solve(s.rhs);
        if (!step.allFinite())
            throw std::runtime_error("nonfinite update");
        if (step.head<3>().norm() < o.tolerance_rad && step.tail<3>().norm() < o.tolerance_m)
            return {x, std::sqrt(s.squared / s.count), eig.eigenvalues()[5] / eig.eigenvalues()[0],
                    iter, s.count};
        // Depth-one Anderson mixing of consecutive GN maps in local rotation coordinates.
        // Discard history when extrapolation fails or a step needs backtracking.
        Pose mapped = update(x, step);
        if (history) {
            Step diff = step - previous_step;
            if (diff.squaredNorm() > 1e-24) {
                double beta = std::clamp(step.dot(diff) / diff.squaredNorm(), -3., 1.);
                AngleAxisd rotation(previous_map.linear() * mapped.linear().transpose());
                Step displacement;
                displacement << rotation.axis() * rotation.angle(),
                    previous_map.translation() - mapped.translation();
                Pose accelerated = update(mapped, beta * displacement);
                auto trial = evaluate(accelerated);
                if (trial.overlap && trial.cost < s.cost) {
                    previous_map = mapped;
                    previous_step = step;
                    x = accelerated;
                    s = trial;
                    continue;
                }
            }
            history = false;
        }
        bool accepted = false;
        for (int backtrack = 0; backtrack < 10; ++backtrack) {
            Pose next = update(x, step);
            auto trial = evaluate(next);
            if (trial.overlap && trial.cost < s.cost) {
                history = backtrack == 0;
                previous_map = mapped;
                previous_step = step;
                x = next;
                s = trial;
                accepted = true;
                break;
            }
            step *= 0.5;
        }
        if (!accepted)
            throw std::runtime_error("ICP stalled");
    }
    throw std::runtime_error("ICP iteration limit");
}
} // namespace armgs::hand_eye
