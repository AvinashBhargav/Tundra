// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <sys/types.h>

namespace strata::platform::detail {

// A slab must be complete. A short direct read can leave an unaligned
// remainder, so finish just this request on the verified buffered handle.
template<class Read>
ssize_t read_exact(size_t length, size_t chunk, std::atomic<bool>& direct, Read read) {
    bool use_direct = direct.load(std::memory_order_relaxed);
    size_t done = 0;
    while (done < length) {
        const size_t n = std::min(chunk, length - done);
        const ssize_t got = read(use_direct, done, n);
        if (got < 0 && errno == EINTR) continue;
        if (got < 0 && use_direct && (errno == EINVAL || errno == EOPNOTSUPP)) {
            direct.store(false, std::memory_order_relaxed);
            use_direct = false;
            continue;
        }
        if (got <= 0) return -1;
        done += size_t(got);
        if (size_t(got) < n) use_direct = false;
    }
    return ssize_t(done);
}

}  // namespace strata::platform::detail
