// Single-device serving. The socket is inherited from the local serving process.
// Control records remain ordered on stdio. Payload words are little-endian.
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#ifndef _WIN32
#include <sys/socket.h>
#endif

namespace strata::program::pcb {
constexpr int max_slots = 32;
constexpr int queue_size = 64;
constexpr int min_chunk = 64;

// A short tail is legal only when it completes the scheduled prompt.
inline int64_t prefill_rows(int64_t remaining, int64_t capacity, int budget, int decode) {
    const auto limit = decode ? std::min<int64_t>(capacity, budget) : capacity;
    const auto n = std::min(remaining, limit - decode);
    if (n <= 0 || (n < remaining && n < min_chunk)) return 0;
    // A checkpoint can cut a prompt at exactly the iteration budget. Leave
    // room for the next slice instead of creating a one-row read there.
    if (decode && n < remaining && remaining - n < min_chunk && remaining >= 2 * min_chunk)
        return remaining - min_chunk;
    return n;
}

// One scheduler owns all launches. The input thread can only return consumed
// credits or close a generation. Put the epoch in the CAS to avoid ABA.
class Credits {
    static constexpr uint64_t closed = 256;
    std::atomic<uint64_t> state{0};
    std::atomic<uint32_t> pending_cancel{0};
    std::atomic<int64_t> cancelled_at{0};
    static int64_t now_us() {
        return std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }
public:
    void open(uint32_t gen) {
        state.store((uint64_t(gen) << 32) | queue_size);
        if (pending_cancel.load() == gen) update(gen, 0);
    }
    void cancel(uint32_t gen) {
        // The input thread can observe a cancellation before the main
        // loop has consumed the corresponding binary prompt.
        if (!gen || pending_cancel.load() == gen) return;
        cancelled_at.store(now_us());
        pending_cancel.store(gen);
        update(gen, 0);
    }
    double retire_ms() const { return (now_us() - cancelled_at.load()) / 1e3; }
    uint32_t generation() const { return uint32_t(state.load() >> 32); }
    int available() const { return int(state.load() & 255); }
    bool cancelled() const { return (state.load() & closed) != 0; }
    bool update(uint32_t gen, int delta) {
        uint64_t old = state.load();
        do {
            if (gen == 0 || (old >> 32) != gen || (old & closed)) return false;
            const auto n = int(old & 255) + delta;
            if (n < 0 || n > queue_size) return false;
        } while (!state.compare_exchange_weak(old, delta ? old + delta : old | closed));
        return true;
    }
};

struct Reservation {
    Credits* slot = nullptr;
    uint32_t gen = 0;
    int held = 0;
    Reservation() = default;
    Reservation(const Reservation&) = delete;
    bool take(Credits& q, int width) {
        if (slot || width < 1 || width > queue_size) return false;
        gen = q.generation();
        if (!q.update(gen, -width)) return false;
        slot = &q;
        held = width;
        return true;
    }
    void commit(int actual) {
        if (slot && held > actual) slot->update(gen, held - actual);
        slot = nullptr;
    }
    ~Reservation() { commit(0); }
};

struct Event { uint32_t slot, generation; int32_t token; };
static_assert(sizeof(Event) == 12 && sizeof(int32_t) == 4);

inline bool transfer(int fd, void* data, size_t len, bool send_data) {
#ifndef _WIN32
    auto* p = static_cast<char*>(data);
    int flags = 0;
#ifdef MSG_NOSIGNAL
    flags = MSG_NOSIGNAL;
#endif
    while (len) {
        const auto n = send_data ? ::send(fd, p, len, flags) : ::recv(fd, p, len, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        len -= size_t(n);
        p += n;
    }
    return true;
#else
    (void)fd; (void)data; (void)len; (void)send_data;
    return false;
#endif
}

inline bool prompt(int fd, int64_t limit, uint32_t& gen, std::vector<int64_t>& ids) {
    uint32_t h[2];
    if (!transfer(fd, h, sizeof h, false) || h[0] < 8 || h[0] % 4 || h[0]/4 - 1 > limit || !h[1]) return false;
    std::vector<int32_t> raw(h[0]/4 - 1);
    if (!transfer(fd, raw.data(), raw.size()*4, false)) return false;
    if (std::any_of(raw.begin(), raw.end(), [](int32_t t) { return t < 0; })) return false;
    ids.assign(raw.begin(), raw.end());
    gen = h[1];
    return true;
}

template<size_t N>
struct Events {
    uint32_t bytes = 0;
    Event rows[N];
    void push(int b, uint32_t gen, int32_t token) {
        rows[bytes / sizeof(Event)] = {uint32_t(b), gen, token};
        bytes += sizeof(Event);
    }
    bool send_to(int fd) {
        return transfer(fd, this, sizeof(bytes) + bytes, true);
    }
};

struct Channels {
    std::array<Credits, max_slots> slots{};
    bool control(const std::string& line) {
        if (line.compare(0, 4, "PCA ") != 0) return false;
        unsigned b, gen, n;
        if (std::sscanf(line.c_str()+4, "%u %u %u", &b, &gen, &n) == 3 && b < max_slots && n <= queue_size) {
            if (n) slots[b].update(gen, int(n));
            else slots[b].cancel(gen);
        }
        return true;
    }
};
} // namespace strata::program::pcb
