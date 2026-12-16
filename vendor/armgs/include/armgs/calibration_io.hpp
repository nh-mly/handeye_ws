#pragma once
#include "armgs/hand_eye.hpp"
#include <filesystem>
#include <ostream>
namespace armgs::hand_eye {
std::vector<Observation> dataset(const std::filesystem::path &dir);
Pose parse_initial(const std::string &value);
double parse_number(const std::string &value);
void write_matrix(std::ostream &out, const Calibration &r);
} // namespace armgs::hand_eye
