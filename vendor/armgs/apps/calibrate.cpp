#include "armgs/calibration_io.hpp"
#include <iostream>
using namespace armgs::hand_eye;
int main(int argc, char **argv) try {
    if (argc < 3 || argc > 8) {
        std::cerr << "Usage: calibrate DIR wrist|fixed [x,y,z,rx,ry,rz [trim [max_distance_m [huber_delta_m [lm_lambda]]]]]\n";
        return argc == 2 && std::string(argv[1]) == "--help" ? 0 : 2;
    }
    CalibrationOptions o;
    std::string mode = argv[2];
    if (mode != "wrist" && mode != "fixed")
        throw std::invalid_argument("expected wrist or fixed");
    if (mode == "fixed")
        o.mount = Mount::fixed;
    if (argc >= 4)
        o.initial = parse_initial(argv[3]);
    if (argc >= 5)
        o.trim = parse_number(argv[4]);
    if (argc >= 6)
        o.max_distance_m = parse_number(argv[5]);
    if (argc >= 7)
        o.huber_delta_m = parse_number(argv[6]);
    if (argc >= 8)
        o.lm_lambda = parse_number(argv[7]);
    auto r = calibrate(dataset(argv[1]), o);
    std::cerr << (mode == "wrist" ? "ee_from_camera" : "base_from_camera") << " rmse_m=" << r.rmse_m
              << " matches=" << r.matches << " condition=" << r.condition
              << " iterations=" << r.iterations << '\n';
    write_matrix(std::cout, r);
    return std::cout ? 0 : 1;
} catch (const std::exception &e) {
    std::cerr << "calibrate: " << e.what() << '\n';
    return 1;
}
