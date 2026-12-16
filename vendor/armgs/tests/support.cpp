#include "support.hpp"
#include <chrono>
#include <cstdlib>

namespace armgs::test {
namespace fs = std::filesystem;

void require(bool ok, std::string_view condition, const char *file, int line) {
    if (ok)
        return;
    throw std::runtime_error(std::string(file) + ":" + std::to_string(line) +
                             ": requirement failed: " + std::string(condition));
}

TempDir::TempDir(std::string_view prefix) {
    // Bazel exports TEST_TMPDIR; fall back to the system temporary directory.
    const char *base = std::getenv("TEST_TMPDIR");
    auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    dir = fs::path(base ? base : fs::temp_directory_path()) /
          (std::string(prefix) + "-" + std::to_string(stamp));
    if (!fs::create_directories(dir))
        throw std::runtime_error("cannot create " + dir.string());
}

TempDir::~TempDir() {
    std::error_code ignored;
    fs::remove_all(dir, ignored);
}

} // namespace armgs::test
