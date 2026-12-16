#include "armgs/calibration_io.hpp"
#include <algorithm>
#include <bit>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <regex>
#include <sstream>

namespace armgs::hand_eye {
namespace {

using namespace Eigen;
namespace fs = std::filesystem;

void check(bool ok, const std::string &msg) {
    if (!ok)
        throw std::runtime_error(msg);
}
std::ifstream open_file(const fs::path &path) {
    std::ifstream f(path, std::ios::binary);
    check(f.good(), "cannot open " + path.string());
    return f;
}
std::string line(std::istream &f) {
    std::string s;
    check(bool(std::getline(f, s)), "unexpected end of file");
    if (s.ends_with('\r'))
        s.pop_back();
    return s;
}
std::vector<double> numbers(std::string s, size_t n) {
    if (s.ends_with(','))
        s.pop_back();
    if (s.find(',') != std::string::npos) {
        check(std::count(s.begin(), s.end(), ',') == static_cast<std::ptrdiff_t>(n - 1),
              "wrong CSV field count");
        std::replace(s.begin(), s.end(), ',', ' ');
    }
    std::istringstream in(s);
    std::vector<double> v(n);
    for (auto &x : v)
        check(bool(in >> x) && std::isfinite(x), "expected finite numbers");
    check((in >> std::ws).eof(), "extra field");
    return v;
}
Pose pose(const std::vector<double> &v, bool legacy = false) {
    Pose t = Pose::Identity();
    auto r = v.data() + (legacy ? 0 : 3);
    t.linear() = (AngleAxisd(r[2], Vector3d::UnitZ()) * AngleAxisd(r[1], Vector3d::UnitY()) *
                  AngleAxisd(r[0], Vector3d::UnitX()))
                     .matrix();
    t.translation() = Map<const Vector3d>(v.data() + (legacy ? 3 : 0)) * (legacy ? 0.001 : 1.);
    return t;
}
Observation frame(const fs::path &dir) {
    auto p = open_file(dir / "pose.csv");
    check(line(p) == "x_m,y_m,z_m,rx_rad,ry_rad,rz_rad,can_us,host_us",
          "expected PiPER pose header");
    Observation view{pose(numbers(line(p), 8)), {}};
    check((p >> std::ws).eof(), "expected one pose");
    auto f = open_file(dir / "camera.csv");
    check(line(f) == "width,height,fx,fy,cx,cy,mm_per_unit,color_us,depth_us",
          "invalid camera header");
    auto c = numbers(line(f), 9);
    auto depth = open_file(dir / "depth.pgm");
    int w, h;
    check(line(depth) == "P5" && (depth >> w >> h) && w == c[0] && h == c[1] && w > 0 && h > 0 &&
              w <= 16384 && h <= 16384 && c[2] > 0 && c[3] > 0 && c[6] > 0 && line(depth).empty() &&
              line(depth) == "65535",
          "invalid G305 depth metadata");
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            int hi = depth.get(), lo = depth.get();
            if (lo < 0)
                throw std::runtime_error("truncated depth image");
            double z = (hi * 256 + lo) * c[6] * 0.001;
            if (z > 0)
                view.points.emplace_back((x - c[4]) * z / c[2], (y - c[5]) * z / c[3], z);
        }
    return view;
}

// Restrict the binary layout to float32 XYZ, optionally with PCL alignment padding.
Cloud pcd(const fs::path &path) {
    auto f = open_file(path);
    std::map<std::string, std::string> fields;
    while (!fields.contains("DATA")) {
        std::istringstream row(line(f));
        std::string key, value, token;
        if (!(row >> key) || key.starts_with('#'))
            continue;
        while (row >> token)
            value += (value.empty() ? "" : " ") + token;
        fields[key] = value;
    }
    bool pad = fields["FIELDS"] == "x y z _";
    check((pad || fields["FIELDS"] == "x y z") && fields["SIZE"] == (pad ? "4 4 4 1" : "4 4 4") &&
              fields["TYPE"] == (pad ? "F F F U" : "F F F") &&
              (!fields.contains("COUNT") || fields["COUNT"] == (pad ? "1 1 1 4" : "1 1 1")),
          "unsupported PCD layout");
    bool binary = fields["DATA"] == "binary";
    check((binary && std::endian::native == std::endian::little) ||
              (!pad && fields["DATA"] == "ascii"),
          "unsupported PCD encoding");
    double count = numbers(fields["POINTS"], 1)[0];
    check(count >= 6 && count <= 50000000 && count == std::floor(count), "invalid PCD size");
    Cloud points;
    for (size_t i = 0; i < count; ++i) {
        float v[4];
        if (binary)
            f.read(reinterpret_cast<char *>(v), pad ? 16 : 12);
        else
            f >> v[0] >> v[1] >> v[2];
        if (!f)
            throw std::runtime_error("invalid PCD payload");
        Vector3d xyz(v[0], v[1], v[2]);
        if (xyz.allFinite())
            points.push_back(xyz);
    }
    check(binary ? f.peek() == EOF : (f >> std::ws).eof(), "extra PCD data");
    return points;
}
} // namespace
std::vector<Observation> dataset(const fs::path &dir) {
    bool legacy = fs::exists(dir / "RobotPoses.dat");
    std::regex pattern(legacy ? R"(view([0-9]+)d?\.pcd)" : R"(([0-9]+))");
    std::map<unsigned long, fs::path> files;
    for (auto &file : fs::directory_iterator(dir)) {
        auto name = file.path().filename().string();
        std::smatch m;
        if (std::regex_match(name, m, pattern))
            check(files.emplace(std::stoul(m[1]), file.path()).second, "duplicate view index");
    }
    std::vector<Observation> views;
    std::ifstream poses;
    if (legacy)
        poses = open_file(dir / "RobotPoses.dat");
    for (auto &[id, path] : files) {
        try {
            if (legacy) {
                check(id == views.size() + 1, "expected consecutive PCD indices from 1");
                views.push_back({pose(numbers(line(poses), 6), true), pcd(path)});
            } else
                views.push_back(frame(path));
        } catch (const std::exception &e) {
            throw std::runtime_error(path.string() + ": " + e.what());
        }
    }
    if (legacy)
        check((poses >> std::ws).eof(), "extra robot poses");
    return views;
}

Pose parse_initial(const std::string &value) { return pose(numbers(value, 6)); }
double parse_number(const std::string &value) { return numbers(value, 1)[0]; }
void write_matrix(std::ostream &out, const Calibration &r) {
    out << std::setprecision(16)
        << r.camera_to_parent.matrix().format(IOFormat(StreamPrecision, DontAlignCols, ","))
        << std::endl;
}
} // namespace armgs::hand_eye
