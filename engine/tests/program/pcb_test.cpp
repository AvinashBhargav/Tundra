#include "strata/program/pcb.hpp"
#include "strata/program/batch_window_planner.hpp"
#include "strata/core/shared_kv_plan.hpp"
#include "strata/core/shared_kv_budget.hpp"
#include <thread>
#include <cstdlib>

using namespace strata::program::pcb;
static void require(bool ok) { if (!ok) std::abort(); }

int main() {
    require(prefill_rows(8192, 2048, 64, 8) == 56);
    CurveK curve;
    curve.observe(3, 1);
    curve.observe(1, 1);
    curve.observe(3, 3);
    curve.observe(2, 0);
    require(curve.offered[1] == 3 && curve.accepted[1] == 1 && curve.at_risk[1] == 2);
    require(curve.survival(0) == .75 && curve.survival(1) == .375 && curve.survival(2) == .375);
    require(curve.survival(3) == 0 && curve.useful(7) == 2.5 && curve.useful(0) == 1);
    CurveK warm;
    for (int i = 0; i < 100; ++i) warm.observe(7, 7);
    DraftCost pair;
    pair.observe(false, 5);
    pair.observe(true, 20);
    require(warm.useful(7) == 8 && warm.useful(3) == 4);
    require(pair.gain(warm.useful(3)) == 1 && pair.gain(warm.useful(7)) == 2);
    DraftCost cost;
    for (int i = 0; i < DraftCost::calibrate + DraftCost::plain_probe; ++i) {
        const bool draft = cost.choose(1);
        require(draft == (i < DraftCost::calibrate));
        cost.observe(draft, draft ? 20 : 10);
    }
    require(!cost.choose(2.1) && cost.choose(2.2));
    require(cost.gain(2.2) == 1.1);
    require(prefill_rows(8192, 2048, 256, 8) == 248);
    require(prefill_rows(8192, 2048, 256, 0) == 2048);
    require(prefill_rows(63, 256, 128, 8) == 63);
    require(prefill_rows(65, 70, 128, 8) == 0);
    require(prefill_rows(256, 256, 256, 1) == 192);
    require(prefill_rows(64, 256, 256, 1) == 64);
    for (int budget : {128, 256, 512}) {
        for (int b = 1; b <= 32; ++b) {
            int64_t left = 32768;
            while (left) {
                const auto take = prefill_rows(left, 2048, budget, b);
                require(take + b <= budget && take <= left && (take >= 64 || take == left));
                left -= take;
            }
        }
    }
    Channels ch;
    require(ch.control("PCA 7 4 0"));
    ch.slots[7].open(4);
    require(ch.slots[7].cancelled());
    ch.slots[7].open(5);
    require(!ch.slots[7].cancelled());
    auto& slow = ch.slots[1];
    slow.open(1);
    require(slow.update(1, -63));
    require(slow.extra_rows(4) == 0);
    require(slow.update(1, -1) && slow.extra_rows(4) < 0);
    require(slow.update(1, 3) && slow.extra_rows(4) == 2);
    require(slow.update(1, -2));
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
    // A stalled high-index client must not strand writers in later windows.
    for (int slots : {16, 32}) {
        Channels group;
        const int full = slots - 3;
        bool ready[max_slots]{};
        int widths[max_slots]{}, served[max_slots]{};
        for (int b = 0; b < slots; ++b) {
            group.slots[b].open(7);
            widths[b] = b == full ? 5 : 1;
        }
        require(group.slots[full].update(7, -63));
        for (int epoch = 0; epoch < 2; ++epoch) {
            if (epoch) require(group.slots[full].update(7, 4));
            for (int b = 0; b < slots; ++b)
                ready[b] = group.slots[b].available() >= widths[b];
            size_t cursor = 0;
            do {
                const auto w = strata::program::batch_window_planner::plan_epoch_window(
                    ready, widths, slots, 8, cursor);
                require(w.count && w.total_rows <= 8 && (w.epoch_done || w.next_cursor > cursor));
                for (int i = 0; i < w.count; ++i) {
                    const int b = w.slots[i];
                    Reservation launch;
                    require(launch.take(group.slots[b], w.rows[i]));
                    launch.commit(b == full ? 2 : 1);
                    ++served[b];
                }
                cursor = w.next_cursor;
            } while (cursor);
            for (int b = 0; b < slots; ++b) require(served[b] == epoch + (b != full));
            require(group.slots[full].available() == (epoch ? 3 : 1));
        }
    }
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
    arena.release_from(pages, active, 0);
    require(arena.free_pages() == 100);
    // Cancel a shared prompt after its speculative tail became private.
    int32_t sibling[100];
    std::fill_n(sibling, 100, -1);
    int64_t sibling_active = 0, shared = 0;
    require(arena.prepare_write(pages, 100, active, 0, 259, err).ok);
    require(arena.share_prefix(pages, 100, sibling, 100, sibling_active, 259, shared, err));
    require(arena.estimate_write_pages(sibling, 100, 259, 5) == 2);
    require(arena.prepare_write(sibling, 100, sibling_active, 259, 5, err).ok);
    require(arena.free_pages() == 33);
    arena.release_from(sibling, sibling_active, 0);
    require(arena.exclusive_pages(pages, active) == active && arena.free_pages() == 35);
    arena.release_from(pages, active, 0);
    require(arena.free_pages() == 100);
    for (auto r : arena.refcount) require(r == 0);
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
    require(prompt(fd[1], gen, ids));
    sender.join();
    require(gen == 9 && ids.size() == 32768);
    for (int i = 0; i < 32768; ++i) require(ids[i] == i);
    // Refusing the 32K request in a smaller context leaves the peer aligned.
    uint32_t next[] = {8, 10, 42};
    require(transfer(fd[0], next, sizeof next, true));
    require(prompt(fd[1], gen, ids) && gen == 10 && ids == std::vector<int64_t>{42});
    Events<2> events;
    require(events.push(0, 3, 70000));
    require(events.push(1, 2, 19));
    require(!events.push(1, 2, 20));
    require(events.send_to(fd[1]));
    uint32_t wire[7] = {};
    require(transfer(fd[0], wire, sizeof wire, false));
    require(wire[0] == 24 && wire[3] == 70000 && wire[6] == 19);

    // Supply an untrimmed accepted window even though the current verifier
    // also clamps acceptance. Check the wire length and credit refund together.
    auto window = [&](int eos, int hold_id, bool stop, int context, int expected) {
        peer.open(8);
        Reservation credit;
        require(credit.take(peer, 4));
        int32_t tokens[] = {11, 12, 13, 14};
        Events<4> out;
        auto hold = strata::core::slot_hold_from(7, hold_id, true);
        require(out.window(0, credit, tokens, 4, hold, stop, 5, 20, 100, context,
                           [=](int32_t token) { return token == eos; }));
        require(peer.available() == queue_size - expected);
        require(out.send_to(fd[1]));
        uint32_t size;
        Event result[4];
        require(transfer(fd[0], &size, sizeof size, false) && size == expected * sizeof(Event));
        require(transfer(fd[0], result, size, false));
        for (int i = 0; i < expected; ++i)
            require(result[i].token == tokens[i] && result[i].generation == 8);
    };
    window(12, -1, false, 200, 2); // EOS
    window(-1, 99, false, 200, 2); // hold
    window(-1, 12, false, 200, 4); // hold released
    window(-1, -1, true, 200, 1);  // BSTOP
    window(-1, -1, false, 102, 2); // context
#endif
    std::puts("PASS");
}
