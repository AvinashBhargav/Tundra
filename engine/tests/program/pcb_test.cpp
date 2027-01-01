#include "strata/program/pcb.hpp"
#include "strata/core/shared_kv_plan.hpp"
#include "strata/core/shared_kv_budget.hpp"
#include <thread>
#include <cstdlib>

using namespace strata::program::pcb;
static void require(bool ok) { if (!ok) std::abort(); }

int main() {
    Channels ch;
    auto& slow = ch.slots[1];
    slow.open(1);
    require(slow.update(1, -63));
    Reservation one;
    require(!one.take(slow, 5));
    auto& peer = ch.slots[0];
    peer.open(3);
    require(one.take(peer, 5));
    one.commit(2);
    require(peer.available() == 62 && slow.available() == 1);
    require(ch.control("PCA 1 1 8"));
    {
        Reservation launch;
        require(launch.take(slow, 5));
        std::thread cancel([&] { ch.control("PCA 1 1 0"); });
        cancel.join();
        require(slow.cancelled());
        slow.open(2);
    }
    ch.control("PCA 1 1 0");
    require(!slow.cancelled() && slow.available() == queue_size);
    strata::core::SharedKvPageCore arena;
    arena.init(100, 4);
    int32_t pages[100];
    std::fill_n(pages, 100, -1);
    int64_t active = 0;
    std::string err;
    for (int i = 0; i < 100; ++i) {
        require(arena.prepare_write(pages, 100, active, i*4, 4, err).ok);
        if (i == 95) require(strata::core::SharedKvPressure::defer_kv_admission(100, 4, 1, 1, [](int64_t) { return false; }));
    }
    require(arena.free_pages() == 0);
#ifndef _WIN32
    int fd[2];
    require(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
    std::vector<uint32_t> frame(32770);
    frame[0] = 32769*4;
    frame[1] = 9;
    for (int i = 0; i < 32768; ++i) frame[i+2] = i;
    std::thread sender([&] { require(transfer(fd[0], frame.data(), frame.size()*4, true)); });
    uint32_t gen;
    std::vector<int64_t> ids;
    require(prompt(fd[1], 32768, gen, ids));
    sender.join();
    require(gen == 9 && ids.size() == 32768);
    for (int i = 0; i < 32768; ++i) require(ids[i] == i);
    Events<8> events;
    events.push(0, 3, 70000);
    events.push(1, 2, 19);
    require(events.send_to(fd[1]));
    uint32_t wire[7] = {};
    require(transfer(fd[0], wire, sizeof wire, false));
    require(wire[0] == 24 && wire[3] == 70000 && wire[6] == 19);
#endif
    std::puts("PASS");
}
