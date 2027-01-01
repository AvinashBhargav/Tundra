// SPDX-License-Identifier: MIT
#include "strata/platform/direct_file.hpp"
#include "../../src/platform/direct_file_exact.hpp"
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <stdexcept>
#include <unistd.h>

using strata::platform::DirectFile;
using strata::platform::detail::read_exact;

static void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

int main() {
    constexpr size_t page = DirectFile::alignment();
    std::unique_ptr<FILE, decltype(&fclose)> file(tmpfile(), fclose);
    check(bool(file), "tmpfile");
    const int fd = fileno(file.get());
    std::unique_ptr<void, decltype(&DirectFile::free_aligned)> buf(
        DirectFile::alloc_aligned(page * 2), DirectFile::free_aligned);
    check(bool(buf), "allocation");
    auto* dst = static_cast<char*>(buf.get());
    std::memset(dst, 'x', page + 17);
    check(write(fd, dst, page + 17) == page + 17, "write");
    std::memset(dst, 0, page * 2);
    std::atomic<bool> direct{true};
    int direct_calls = 0;
    auto read = [&](bool use_direct, size_t done, size_t n) {
        if (use_direct) ++direct_calls;
        return pread(fd, dst + done, n, done);
    };
    // The file shrank since sizing. A partial slab is still an error.
    check(read_exact(2 * page, 2 * page, direct, read) == -1, "accepted a partial slab");
    check(direct && direct_calls == 1 && dst[page + 16] == 'x', "short tail disabled direct reads");
    check(read_exact(page, page, direct, read) == page && direct_calls == 2, "direct read after EOF");
    check(read_exact(page, page, direct, [](bool, size_t, size_t) { return ssize_t(0); }) == -1 &&
          direct, "zero-byte EOF disabled direct reads");

    for (int error : {EINVAL, EOPNOTSUPP}) {
        direct = true;
        int attempts = 0;
        auto unsupported = [&](bool use_direct, size_t done, size_t n) -> ssize_t {
            if (!use_direct) return read(false, done, n);
            ++attempts;
            errno = error;
            return -1;
        };
        check(read_exact(page, page, direct, unsupported) == page && !direct, "buffered retry");
        check(read_exact(page, page, direct, unsupported) == page && attempts == 1, "persistent fallback");
    }
#if defined(__linux__)
    // Use a real O_DIRECT descriptor where available, including kernel EINVAL.
    const std::string path = "/proc/self/fd/" + std::to_string(fd);
    int raw = open(path.c_str(), O_RDONLY | O_DIRECT);
    if (raw >= 0) {
        direct = true;
        auto io = [&](bool use_direct, size_t done, size_t n) {
            return pread(use_direct ? raw : fd, dst + done, n, done);
        };
        check(read_exact(2 * page, 2 * page, direct, io) == -1 && direct, "O_DIRECT short tail");
        check(read_exact(page, page, direct, io) == page && direct, "O_DIRECT after EOF");
        if (pread(raw, dst + 1, page, 0) < 0 && errno == EINVAL) {
            ++dst;
            check(read_exact(page, page, direct, io) == page && !direct, "O_DIRECT EINVAL");
            std::puts("kernel EINVAL retried with buffered I/O");
        }
        close(raw);
    }
#endif
    std::puts("direct_file_exact: passed");
}
