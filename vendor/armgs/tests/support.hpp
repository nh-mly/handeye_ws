#pragma once
#include <filesystem>
#include <functional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace armgs::test {

// Abort the current test with a message that names the failing condition.
#define REQUIRE(condition)                                                         \
    ::armgs::test::require(static_cast<bool>(condition), #condition, __FILE__,      \
                           __LINE__)

// Require that `call` throws. `expected` narrows the accepted exception type.
template <class Exception = std::exception, class Call>
void require_throws(Call &&call, std::string_view what) {
    try {
        call();
    } catch (const Exception &) {
        return;
    }
    throw std::runtime_error("expected " + std::string(what) + " to be rejected");
}

void require(bool ok, std::string_view condition, const char *file, int line);

// Scratch directory removed recursively at scope exit.
class TempDir {
  public:
    explicit TempDir(std::string_view prefix);
    ~TempDir();
    TempDir(const TempDir &) = delete;
    TempDir &operator=(const TempDir &) = delete;

    const std::filesystem::path &path() const { return dir; }
    std::filesystem::path operator/(std::string_view name) const { return dir / name; }

  private:
    std::filesystem::path dir;
};

} // namespace armgs::test
