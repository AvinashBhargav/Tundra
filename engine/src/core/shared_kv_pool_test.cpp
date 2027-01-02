// src/core/shared_kv_pool_test.cpp - SharedKvPageCore refcounting, CoW boundary split & atomic OOM rollback (CPU).
#include "strata/core/shared_kv_plan.hpp"
#include "strata/core/shared_kv_budget.hpp"
#include "strata/core/batch_rows.hpp"
#include "strata/core/co_read.hpp"
#include "strata/core/conversation_cache.hpp"
#include "strata/core/prefix_checkpoint.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace strata::core;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-74s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
}  // namespace

int main() {
    std::printf("shared_kv_pool_test\n");
    {
        using namespace strata::memory;
        static_assert(static_cast<uint32_t>(host_id(0)) == 0x80000000u);
        static_assert(host_index(host_id(0)) == 0 && !device_page(host_id(0)));
        static_assert(!host_page(kUnmappedId) && !host_page(kPageLoading));
        static_assert(host_index(host_id(0x3fffffffu)) == 0x3fffffff && host_id(0x40000000u) == kUnmappedId);
        static_assert(host_id(0x7fffffffu) == kUnmappedId && host_id(0x7ffffffeu) == kUnmappedId);
        static_assert(has_backing(0, 1) && has_backing(host_id(0), 0) && !has_backing(kUnmappedId, 0));
        SharedKvPageCore core;
        core.init(3, 16);
        int64_t active = 0;
        std::string error;
        int32_t table[] = {kUnmappedId, host_id(0)};
        check(core.estimate_write_pages(table, 2, 0, 17) == -1 &&
              !core.prepare_write(table, 2, active, 0, 17, error).ok &&
              active == 0 && core.free_pages() == 3 && table[1] == host_id(0),
              "pending page-in prevents a partial allocation or dirty append");
        check(quartet_row(table, 0, 2) == kUnmappedId && quartet_row(table, 7, 2) == kUnmappedId,
              "neither sentinel nor host block zero addresses a device row");
        table[1] = kUnmappedId;
        check(core.prepare_write(table, 2, active, 0, 17, error).ok && active == 2,
              "unmapped pages can be allocated from the device pool");
        core.release_from(table, active, 0);
        check(core.free_pages() == 3 && table[0] == kUnmappedId, "release clears the tag");
    }
    {
        constexpr auto muse = family_cache_layout(CacheFamily::MuseGlimmer, 16);
        constexpr auto ds = family_cache_layout(CacheFamily::DeepSeekV41, 16);
        static_assert(muse.page_cells == 512 && muse.planes[1].ring_cells == 2048 &&
                      muse.planes[1].fork == ForkPolicy::Snapshot);
        static_assert(ds.planes[0].ring_cells == 128 && ds.planes[2].row_alignment == 16);
        static_assert(CacheStateKey{9, 8} != CacheStateKey{9, 40});
        static_assert(family_cache_layout(CacheFamily::Qwen4, 16).page_cells == 16);
        static_assert(family_cache_layout(CacheFamily::Mistral5Nano, 0).planes[0].fork == ForkPolicy::Snapshot);
    }
    // A declined co-read may leave pinned page-table uploads on multiple stages.
    for (int fault : {-1, 0, 1, 2}) {
        std::string reason = "shared_kv_pool: out of physical pages";
        bool pending = fault == 0;
        std::vector<int> events;
        const bool safe = co_read_fence(3, [&](std::size_t stage) {
            events.push_back((int) stage);
            if (fault == 2 && stage == 2) pending = true;
            return !(fault == 1 && stage == 0);
        }, [&] { events.push_back(-1); return !pending; }, reason);
        if (safe && shared_kv_is_pool_oom_error(reason)) events.push_back(3);  // release, retry lead
        if (fault == -1) {
            check(events == std::vector<int>({-1, 0, 1, 2, -1, 3}), "fence every upload before release or fallback");
        } else {
            check(!safe && !shared_kv_is_pool_oom_error(reason) && events == std::vector<int>({-1, 0, 1, 2, -1}),
                  "pending, sync or late GPU error overrides OOM without skipping any stage or retrying");
        }
    }
    {
        std::vector<int64_t> ids(272, 42);
        for (int r = 0; r < 4; ++r) {
            auto sibling = ids;
            sibling[256 + r] = 1;
            check(prefix_cut(ids, sibling, 4, 272) == 256, "cold siblings round down to the last complete page");
        }
        check(prefix_cut(ids, ids, 4, 272) == 268, "no final logits stored: leave one token to evaluate");
        check(prefix_cut(ids, ids, 4, 255) == 0, "do not coalesce short prefixes");
        auto chat = std::vector<int64_t>(2284, 42);
        chat[2232] = 99;
        check(greedy_junctions(chat, 4, 99) == std::vector<int64_t>({256, 512, 1024, 2048, 2224}),
              "greedy boundaries are stable before the first user turn diverges");
        check(greedy_junctions(ids, 4, -1) == std::vector<int64_t>({256}),
              "unstructured greedy prompts have a stable first junction");
        check(greedy_junctions(chat, 4, 99) == greedy_junctions(chat, 16, 99), "greedy cuts match across layouts");
        PrefixNode turn;
        turn.tokens.assign(chat.begin(), chat.begin() + 2224);
        turn.profile = {&chat, 0, 0, 128, 2, true, greedy_turn_boundary(chat, 99)};
        turn.epoch.ready = true;
        auto other_turn = turn.profile;
        other_turn.turn_boundary = 2240;
        check(turn.matches(turn.profile, chat, 2224) && !turn.matches(other_turn, chat, 2224),
              "an identical page cannot substitute a different deterministic turn cut");
        PrefixNode node;
        node.tokens.assign(256, 42);
        node.profile = {&ids, 0, 0, 128};
        const auto stale = node.epoch.invalidate();
        const auto saved = node.epoch.invalidate();
        auto frozen = ids;
        ids[33] = 99; // the mutable slot was recycled after the staging copy
        check(!node.epoch.publish(saved, false) && !node.epoch.publish(stale, true) &&
              !node.matches(node.profile, frozen, 256), "unfinished DMA and stale completion cannot publish");
        check(node.epoch.publish(saved, true) && node.matches(node.profile, frozen, 256) &&
              !node.matches(node.profile, node.tokens, 256), "fenced snapshot survives mutable slot reuse");
        const auto fingerprint = [](const std::vector<int64_t>& x) {
            return conversation_detail::token_prefix_hash(std::vector<int32_t>(x.begin(), x.end()), 256, {});
        };
        check(fingerprint(ids) == fingerprint(frozen) && !node.matches(node.profile, ids, 256),
              "exact tokens reject an interior collision in the eviction fingerprint");
        check(!node.matches({&ids, 1, 0, 128}, frozen, 256) && !node.matches({&ids, 0, 1, 128}, frozen, 256) &&
              !node.matches({&ids, 0, 0, 256}, frozen, 256) && !node.matches({&frozen, 0, 0, 128}, frozen, 256) &&
              !node.matches({&ids, 0, 0, 128, 1, true}, frozen, 256) && !node.matches(node.profile, frozen, 255), "adapter, steering, chunk, model and page limits are binding");
    }
    {
        SharedKvPageCore core;
        core.init(8, 4);
        int32_t source[4]{-1,-1,-1,-1}, target[4]{-1,-1,-1,-1};
        int64_t pages = 0, active = 0;
        std::string error;
        check(core.prepare_write(source, 4, pages, 0, 16, error).ok, "allocate a leader path");
        for (int cells : {16, 8, 0}) {
            auto cached = std::make_shared<PrefixPath>(core);
            check(cached->retain(source, pages, 16, error), "freeze four complete pages");
            auto pin = cached;
            cached.reset();
            check(!pin->adopt(target, 1, active, 16, error) && !active, "short destination rolls back the lookup");
            if (cells) check(pin->adopt(target, 4, active, cells, error), "adopt the chosen path once");
            pin.reset();
            bool exact = active == cells / 4;
            for (int j = 0; j < 4; ++j) exact &= core.refcount[source[j]] == 1 + (j < active);
            check(exact, "full, truncated or cancelled lookup releases every unused page pin");
            core.release_from(target, active, 0);
        }
        core.release_from(source, pages, 0);
        check(core.free_pages() == 8, "all refcounts balance after cancellation and eviction");
    }
    const SharedKvBudget budget{100, 47360, 4};
    check(budget.cells(8192, 8, 1ull << 30, 0) == 65536, "budget fits eight independent 8K contexts");
    check(budget.cells(8192, 8, 100 + 47360 * 4100, 0) == 16400, "physical pool honors free bytes");
    check(budget.cells(8192, 8, 10, 0) == 8192, "low VRAM does not wrap");
    check(budget.cells(8192, 8, 10, 16384) == 16384, "manual cell count wins");
    using Pressure = SharedKvPressure;
    auto pinned = [](int64_t) { return false; };
    check(Pressure::defer_kv_admission(100, 8, 1, 1, pinned), "stop new requests at 92 percent");
    check(Pressure::defer_kv_admission(100, 4, 1, 5, pinned), "protect already admitted growth");
    check(!Pressure::defer_kv_admission(100, 4, 0, 100, pinned), "idle cache cannot block the only writer");
    {
        int64_t free = 6, idle = 94;
        int admitted = 0;
        auto reclaim = [&](int64_t target) {
            if (idle >= 20) { idle -= 20; free += 20; }
            return free >= target;
        };
        for (; admitted < 4; ++admitted) {
            if (Pressure::defer_kv_admission(100, free, admitted, 5, reclaim)) break;
            free -= 4;
        }
        check(admitted == 4 && idle == 74, "reclaim a warm idle slot above the watermark for four concurrent prompts");
    }
    for (auto page : {4, 16}) for (auto ctx : {32768, 262144}) for (auto batch : {4, 8}) {
        const Pressure live{ctx, page, false}, strict{ctx, page, true};
        const int64_t total = ctx / page, n = 2048;
        int admitted = 0;
        for (; admitted < batch; ++admitted) {
            auto free = total - admitted * live.pages(n);
            auto need = admitted * live.growth(n, ctx - n) + live.incoming(n, ctx - n, 0, false);
            if (live.defer_kv_admission(total, free, admitted, need, pinned)) break;
        }
        check(admitted == batch && strict.incoming(n, ctx - n, 0, false) == total,
              "omitted output limit admits a full batch unless strict reservation is selected");
        const auto held = live.pages(n);
        const auto need = live.incoming(n + 1, ctx - n - 1, held, false);
        check(need == live.pages(17) && live.incoming(n + 1, 1, held, false) == 1,
              "a prepared follower pays only for the uncached tail and bounded growth");
    }
    {
        SharedKvPageCore arena;
        arena.init(100);
        std::vector<int32_t> pt(100, -1);
        int64_t count = 0;
        std::string why;
        bool ok = !Pressure::defer_kv_admission(100, 100, 0, 100, pinned);
        for (int t = 0; t < 400 && ok; ++t)
            ok = arena.prepare_write(pt.data(), 100, count, t, 1, why).ok;
        check(ok && count == 100, "writer at 96/100 reaches 100/100 without readmission");
        arena.release_from(pt.data(), count, 0);
        check(arena.free_pages() == 100, "retirement restores all free pages");
    }
    SharedKvPageCore pool;
    pool.init(32, 4);  // 32 pages = 128 cells
    check(pool.total_pages == 32 && pool.used_pages == 0 && pool.free_list.size() == 32,
          "init creates 32 free pages with 0 used");

    std::vector<int32_t> ptA(32, -1), ptB(32, -1);
    int64_t actA = 0, actB = 0;
    std::string err;

    // BGEN reads into main first. A continuing non-CoW request also needs
    // a disjoint slot copy. Check the preflight against the real allocator.
    for (int tokens : {128, 129, 192}) {
        for (bool cow : {false, true}) {
            SharedKvPageCore arena;
            arena.init(64, 4);
            std::vector<int32_t> main(64, -1), slot(64, -1), src, dst;
            int64_t m = 0, s = 0, shared = 0;
            std::string why;
            check(arena.prepare_write(main.data(), 64, m, 0, tokens, why).ok, "prompt alone fits 256 cells");
            const auto need = SharedKvAdmission(8, cow).pages(tokens, 4);
            const bool copied = cow
                ? arena.share_prefix(main.data(), 64, slot.data(), 64, s, tokens, shared, why)
                : arena.clone_prefix(main.data(), 64, slot.data(), 64, s, tokens, src, dst, why);
            check(copied == (cow || tokens == 128) && (need <= 64) == copied,
                  "admission matches actual clone or share at 128, 129 and 192 tokens");
            check(SharedKvAdmission(1, cow).pages(tokens, 4) == m, "one-token request needs no copy");
        }
    }
    {
        SharedKvPageCore arena;
        arena.init(64, 4);
        std::vector<int32_t> main(64, -1), slot(64, -1), active(64, -1), src, dst;
        int64_t m = 0, s = 0, a = 0;
        std::string why;
        const auto need = SharedKvAdmission(8, false).pages(124, 4);
        check(arena.prepare_write(main.data(), 64, m, 0, 124, why).ok &&
              arena.prepare_write(slot.data(), 64, s, 0, 40, why).ok &&
              arena.prepare_write(active.data(), 64, a, 0, 8, why).ok &&
              need <= 64 - a, "cached destination can be replaced; active pages cannot");
        const auto prompt = main;
        check(arena.prepare_write(active.data(), 64, a, 8, 1, why).ok && need > 64 - a,
              "active survivor grows after preflight");
        const auto survivor = active;
        check(!arena.clone_prefix(main.data(), 64, slot.data(), 64, s, 124, src, dst, why) &&
              shared_kv_is_pool_oom_error(why) && s == 0 && main == prompt && active == survivor &&
              arena.used_pages == m + a, "late refusal releases destination only");
        arena.release_from(active.data(), a, 2);
        check(arena.clone_prefix(main.data(), 64, slot.data(), 64, s, 124, src, dst, why) &&
              arena.used_pages == 64, "retry reuses intact main cache and slot after pressure falls");
    }

    // A successful joint first read must leave room for the rest of the lead and its clone.
    struct Segment { int64_t n; };
    for (int first : {120, 32}) {
        for (int follower : {40, 16}) {
            SharedKvPageCore arena;
            arena.init(64, 4);
            std::vector<int32_t> main(64, -1), held(64, -1), slot(64, -1), src, dst;
            int64_t m = 0, h = 0, s = 0;
            std::string why;
            const std::vector<Segment> segs{{first}, {follower}};
            const SharedKvAdmission admission(8, false);
            const auto need = arena.estimate_write_pages(main.data(), 64, 0, 120);
            const bool joint = admission.co_read_fits(120, arena.page_size, arena.free_pages(), need, segs);
            check(arena.prepare_write(main.data(), 64, m, 0, first, why).ok &&
                  (!joint || arena.prepare_write(held.data(), 64, h, 0, follower, why).ok),
                  "selected first read fits");
            check(first == 120 || arena.prepare_write(main.data(), 64, m, first, 120 - first, why).ok,
                  "split prompt finishes with follower still held");
            check(arena.clone_prefix(main.data(), 64, slot.data(), 64, s, 120, src, dst, why) &&
                  m == 30 && s == 30 && h == (follower == 16 ? 4 : 0),
                  "64 pages: preserve both 30-page copies, keep only the fitting 4-page follower");
        }
    }

    {
        // A resumed lead has 8 pages resident. Each follower needs its own partial page.
        const std::vector<Segment> segs{{12}, {5}, {7}};
        const SharedKvAdmission admission(8, false);
        check(admission.co_read_fits(120, 4, 56, 22, segs) &&
              !admission.co_read_fits(120, 4, 55, 22, segs),
              "two followers fit stage zero but not a stage with one fewer free page");
        check(SharedKvAdmission(8, true).co_read_fits(120, 4, 55, 22, segs) &&
              SharedKvAdmission(1, false).co_read_fits(120, 4, 55, 22, segs),
              "CoW and one-token admissions keep the usual joint read");
    }

    {
        SharedKvPageCore arena;
        arena.init(64, 4);
        std::vector<int32_t> main(64, -1), held(64, -1), active(64, -1), slot(64, -1), src, dst;
        int64_t m = 0, h = 0, a = 0, s = 0;
        std::string why;
        check(arena.prepare_write(main.data(), 64, m, 0, 120, why).ok &&
              arena.prepare_write(held.data(), 64, h, 0, 16, why).ok &&
              arena.prepare_write(active.data(), 64, a, 0, 1, why).ok && arena.free_pages() == 29,
              "active growth consumes one reserved clone page after a fitting read");
        const auto protect = SharedKvAdmission::protect_follower;
        const auto order = shared_kv_pick_evict_order({
            {0, true, false, false, 9, a},
            {1, false, true, protect(10, 10, true), 10, 1},
            {2, false, true, protect(11, 10, true), 11, h},
        });
        check(order == std::vector<int>{2} && protect(11, 10, false) && protect(11, UINT64_MAX, true),
              "only this lead's new follower can be reclaimed, only with synchronization");
        if (order == std::vector<int>{2}) arena.release_from(held.data(), h, 0);
        check(arena.clone_prefix(main.data(), 64, slot.data(), 64, s, 120, src, dst, why) &&
              arena.used_pages == 61 && a == 1, "late clone succeeds without releasing the active slot");
    }

    {
        // A ten-page follower fits the initial budget exactly, then five active
        // writers grow between PREFILL_YIELD_TOKENS pieces of the same lead.
        SharedKvPageCore arena;
        arena.init(64, 64);
        std::vector<int32_t> main(64, -1), held(64, -1), slot(64, -1), src, dst;
        std::vector<std::vector<int32_t>> writer(5, std::vector<int32_t>(64, -1));
        int64_t used[5]{}, m = 0, h = 0, s = 0;
        std::string why;
        bool ok = true;
        for (int b = 0; b < 5; ++b)
            ok &= arena.prepare_write(writer[b].data(), 64, used[b], 0, (9 + (b == 0)) * 64, why).ok;
        check(ok && arena.used_pages == 46 &&
              arena.prepare_write(main.data(), 64, m, 0, 128, why).ok &&
              arena.prepare_write(held.data(), 64, h, 0, 640, why).ok,
              "joint first piece leaves six pages");
        for (int b = 0; b < 5; ++b)
            ok &= arena.prepare_write(writer[b].data(), 64, used[b], used[b] * 64, 1, why).ok;
        check(ok && arena.free_pages() == 1 && !arena.prepare_write(main.data(), 64, m, 128, 128, why).ok,
              "writer growth blocks a yielded tail without reclaim");
        const SharedKvAdmission lead(8, false);
        auto fits = [&](int64_t& need) {
            need = arena.estimate_write_pages(main.data(), 64, 128, 128);
            return need <= arena.free_pages();
        };
        int reclaimed = 0;
        auto reclaim = [&](int64_t need) {
            if (need != 2) return false;
            arena.release_from(held.data(), h, 0);
            ++reclaimed;
            return true;
        };
        check(lead.before_piece(true, fits, reclaim) && reclaimed == 1 &&
              lead.before_piece(true, fits, reclaim) && reclaimed == 1 &&
              arena.prepare_write(main.data(), 64, m, 128, 128, why).ok &&
              arena.clone_prefix(main.data(), 64, slot.data(), 64, s, 256, src, dst, why) &&
              arena.used_pages == 59, "reclaim before tail keeps all five writers and the lead clone");
    }

    // 1. Write 25 tokens into slot A (25 % 4 == 1 -> 7 pages: 0..6)
    auto r1 = pool.prepare_write(ptA.data(), 32, actA, 0, 25, err);
    check(r1.ok && r1.dirty_lo == 0 && r1.dirty_hi == 6 && r1.cow_copies.empty(),
          "alloc 25 tokens (7 pages) succeeds with 0 CoW copies");
    check(pool.used_pages == 7 && actA == 7 && ptA[0] == 0 && ptA[6] == 6,
          "sequential allocation assigns physical pages 0..6");

    // 2. Fast path: rewriting owned pages allocates nothing
    auto r2 = pool.prepare_write(ptA.data(), 32, actA, 20, 4, err);
    check(r2.ok && r2.dirty_hi < r2.dirty_lo && pool.used_pages == 7,
          "fast path on exclusive refcount==1 pages performs 0 allocs");

    // 3. Zero-copy CoW prefix share A -> B (25 tokens = 7 pages)
    int64_t shared_pages = 0;
    check(pool.share_prefix(ptA.data(), 32, ptB.data(), 32, actB, 25, shared_pages, err),
          "share_prefix 25 tokens A -> B succeeds");
    check(shared_pages == 7 && actB == 7 && pool.used_pages == 7 && pool.prefix_share_calls == 1,
          "share_prefix uses 0 extra physical pages");
    bool refs2 = true;
    for (int i = 0; i < 7; ++i) refs2 = refs2 && (ptB[i] == ptA[i]) && (pool.refcount[(size_t) ptA[i]] == 2u);
    check(refs2, "all 7 shared pages have refcount == 2 and aliased physical IDs");

    // 4. Diverge B at non-page-aligned boundary pos=25 (25 % 4 == 1), writing 1 token -> 1 CoW split on page 6
    auto r3 = pool.prepare_write(ptB.data(), 32, actB, 25, 1, err);
    check(r3.ok && r3.dirty_lo == 6 && r3.dirty_hi == 6 && r3.cow_copies.size() == 1,
          "diverge at pos=25 triggers exactly 1 CoW copy on boundary page 6");
    check(r3.cow_copies[0].src == ptA[6] && r3.cow_copies[0].dst == ptB[6] && ptB[6] != ptA[6],
          "CoW copy preserves source page 6 into fresh physical page for slot B");
    check(pool.refcount[(size_t) ptA[6]] == 1u && pool.refcount[(size_t) ptB[6]] == 1u && pool.used_pages == 8,
          "after boundary CoW, old and new page 6 both have refcount == 1 (8 used)");

    // 5. Full aligned overwrite of shared page 0 triggers split WITHOUT CoW data copy
    auto r4 = pool.prepare_write(ptB.data(), 32, actB, 0, 4, err);
    check(r4.ok && r4.cow_copies.empty() && ptB[0] != ptA[0] && pool.refcount[(size_t) ptA[0]] == 1u,
          "full page-aligned overwrite splits shared page without D2D CoW copy");

    // 6. Atomic OOM rollback: request more pages than remain free (used=9, free=23; ask for 25 new pages)
    const int64_t used_before = pool.used_pages;
    const size_t free_before = pool.free_list.size();
    const int64_t actB_before = actB;
    auto r_oom = pool.prepare_write(ptB.data(), 32, actB, 28, 100, err);
    check(!r_oom.ok && pool.used_pages == used_before && pool.free_list.size() == free_before && actB == actB_before,
          "OOM in prepare_write fails atomically with zero leaked pages or table mutation");
    bool tail_clean = true;
    for (int i = 7; i < 32; ++i) tail_clean = tail_clean && (ptB[i] == -1);
    check(tail_clean, "OOM rollback leaves unmapped logical tail untouched (-1)");

    // 7. Re-sharing onto self-overlapping target never prematurely frees shared pages
    check(pool.share_prefix(ptA.data(), 32, ptB.data(), 32, actB, 25, shared_pages, err),
          "re-sharing prefix A -> B releases B's diverged pages safely");
    check(pool.used_pages == 7 && pool.refcount[(size_t) ptA[6]] == 2u,
          "after re-share, diverged pages freed back to 7 used");

    // 8. Contiguous-run coalescing (save/restore + clone)
    std::vector<SharedKvPageRun> runs;
    check(shared_kv_coalesce_runs(ptA.data(), 7, runs, err) && runs.size() == 1 && runs[0].count == 7,
          "contiguous 7-page table coalesces into 1 run");

    std::vector<int32_t> src_p, dst_p;
    check(pool.clone_prefix(ptA.data(), 32, ptB.data(), 32, actB, 25, src_p, dst_p, err) && pool.used_pages == 14,
          "clone_prefix allocates 7 disjoint physical pages for slot B (14 used)");
    std::vector<SharedKvCopyRun> cruns;
    shared_kv_coalesce_copy_runs(src_p, dst_p, cruns);
    check(!cruns.empty() && cruns.size() <= 7, "clone copy-run coalescing produces valid runs");

    // 9. Suffix truncation and full release -> 0 leaked pages
    pool.release_from(ptA.data(), actA, 4);
    check(actA == 4 && pool.used_pages == 11, "truncate slot A to 4 pages frees 3 pages");
    pool.release_from(ptA.data(), actA, 0);
    pool.release_from(ptB.data(), actB, 0);
    check(pool.used_pages == 0 && pool.free_list.size() == 32 && actA == 0 && actB == 0,
          "releasing all slots returns 100% of physical pages (0 leaks)");

    // 10. PR #9141 regression: two sequential >50%-pool distinct prompts with 0 active slots
    //     Reproduces RTX 4090 48 GB Run 3 (STRATA_SHARED_KV_CELLS=1048576 -> 262144 pages,
    //     req0 = 548329 prompt + 13 decode -> 137086 pages pinned by idle cached slot 0).
    {
        constexpr int64_t kPoolPages = 262144;
        SharedKvPageCore big;
        big.init(kPoolPages, 4);
        std::vector<int32_t> main_pt((size_t) kPoolPages, -1), s0_pt((size_t) kPoolPages, -1);
        int64_t main_act = 0, s0_act = 0;
        std::string berr;

        // Req 0 prefills 548329 tokens into main, shares to slot 0, slot 0 decodes 12 more tokens and finishes cached.
        bool ok0 = true;
        for (int64_t pos = 0; pos < 548329 && ok0; pos += 4096) {
            const int64_t chunk = (pos + 4096 <= 548329) ? 4096 : (548329 - pos);
            ok0 = big.prepare_write(main_pt.data(), kPoolPages, main_act, pos, chunk, berr).ok;
        }
        int64_t sh = 0;
        ok0 = ok0 && big.share_prefix(main_pt.data(), kPoolPages, s0_pt.data(), kPoolPages, s0_act, 548330, sh, berr);
        for (int i = 0; i < 12 && ok0; ++i)
            ok0 = big.prepare_write(s0_pt.data(), kPoolPages, s0_act, 548330 + i, 1, berr).ok;
        check(ok0 && big.used_pages == 137087, "req0 (548329+13 tok) fills 137087 pages across main+slot0");

        // Req 1 (resume==0) zeros main -> refcount drops 2->1, idle cached slot 0 still pins 137086 pages.
        big.release_from(main_pt.data(), main_act, 0);
        check(big.used_pages == 137086 && big.free_pages() == 125058,
              "session_zero(main) leaves idle cached slot0 pinning 137086/262144 pages");

        const int64_t need_req1 = big.estimate_write_pages(main_pt.data(), kPoolPages, 0, 548329);
        check(need_req1 == 137083 && big.free_pages() < need_req1,
              "pre-flight estimate_write_pages detects shortfall (137083 > 125058) upfront");

        // Planner picks idle cached slot 0 -> evict -> full 262144 pages free -> req1 succeeds cleanly.
        const std::vector<SharedKvSlotEvictCandidate> cands = {
            {0, false, true, false, 1, s0_act},
            {1, false, false, false, 0, 0},
        };
        const auto order = shared_kv_pick_evict_order(cands, /*prefer_slot=*/0);
        check(order.size() == 1 && order[0] == 0, "evict planner selects idle cached slot 0");
        big.release_from(s0_pt.data(), s0_act, 0);
        check(big.free_pages() == kPoolPages && big.used_pages == 0,
              "evicting idle cached slot 0 restores 100% of pool pages (262144 free)");

        bool ok1 = true;
        for (int64_t pos = 0; pos < 548329 && ok1; pos += 4096) {
            const int64_t chunk = (pos + 4096 <= 548329) ? 4096 : (548329 - pos);
            ok1 = big.prepare_write(main_pt.data(), kPoolPages, main_act, pos, chunk, berr).ok;
        }
        check(ok1 && big.used_pages == 137083, "req1 (548329 tok) completes cleanly after idle slot eviction");
        big.release_from(main_pt.data(), main_act, 0);
        check(big.used_pages == 0 && big.free_pages() == kPoolPages, "sequential 2x548K releases cleanly with 0 leaks");
    }

    // 11. Eviction priority: uncached held -> prefer_slot (admit_slot) -> LRU cached; never active/protected
    {
        const std::vector<SharedKvSlotEvictCandidate> cands = {
            {0, true,  false, false, 10, 100},  // active: never evicted as idle
            {1, false, true,  true,  1,  500},  // protected (slot_source/co_pending/partial): never evicted
            {2, false, true,  false, 5,  200},  // cached, newer
            {3, false, true,  false, 2,  150},  // cached, oldest (LRU)
            {4, false, true,  false, 8,  300},  // cached, prefer_slot (admit_slot)
            {5, false, false, false, 9,  40},   // uncached holding leaked pages: evicted first
        };
        const auto order = shared_kv_pick_evict_order(cands, /*prefer_slot=*/4);
        check(order.size() == 4 && order[0] == 5 && order[1] == 4 && order[2] == 3 && order[3] == 2,
              "evict order: uncached(5) -> prefer_slot(4) -> LRU(3) -> newer(2); skips active(0)/protected(1)");

        // Active victim selection under active-only pool exhaustion: backward-compat tie-break when need=0.
        const std::vector<SharedKvSlotEvictCandidate> active_only = {
            {0, true, false, false, 10, 400, 0, 0},
            {1, true, false, false, 20, 200, 0, 0},
            {2, true, false, false, 20, 350, 0, 0},
        };
        check(shared_kv_pick_active_victim(active_only) == 2,
              "active victim picks newest admitted (tick 20) with largest held pages (slot 2)");
        check(shared_kv_is_pool_oom_error("shared_kv_pool: out of physical pages (10/10 used, need 1; increase STRATA_SHARED_KV_CELLS)") &&
              shared_kv_is_pool_oom_error("shared_kv_pool: clone_prefix out of physical pages (10/10, need 5)") &&
              !shared_kv_is_pool_oom_error("shared_kv_pool: page_table H2D failed: illegal memory access"),
              "shared_kv_is_pool_oom_error classifies atomic OOM cleanly and excludes CUDA faults");
    }

    // 12. Post-eviction CoW re-estimation (2 pages estimated pre-eviction, 1 actually needed, 1 available):
    // Evicting an idle co-owner drops refcount 2 -> 1 without increasing free_pages(), eliminating CoW demand.
    {
        SharedKvPageCore c;
        c.init(2, 4);
        std::vector<int32_t> main_pt(8, -1), idle_pt(8, -1);
        int64_t main_act = 0, idle_act = 0, shared_n = 0;
        std::string err;
        check(c.prepare_write(main_pt.data(), 8, main_act, 0, 4, err).ok, "CoW replay: main maps page 0");
        check(c.share_prefix(main_pt.data(), 8, idle_pt.data(), 8, idle_act, 4, shared_n, err),
              "CoW replay: idle slot shares page 0 (refcount=2)");
        check(c.free_pages() == 1 && c.refcount[(size_t) main_pt[0]] == 2u,
              "CoW replay: 1 free page available, page 0 shared");
        const int64_t need_before = c.estimate_write_pages(main_pt.data(), 8, 2, 4);
        check(need_before == 2 && c.free_pages() < need_before,
              "CoW replay: pre-eviction estimate is 2 (CoW page 0 + new page 1) > 1 free");
        // Evict idle slot 0: free_pages stays 1, but page 0 becomes exclusively owned by main!
        c.release_from(idle_pt.data(), idle_act, 0);
        const int64_t need_after = c.estimate_write_pages(main_pt.data(), 8, 2, 4);
        check(c.free_pages() == 1 && need_after == 1 && c.free_pages() >= need_after,
              "CoW replay: post-eviction estimate drops to 1 <= 1 free even though free_pages stayed 1");
        const auto res = c.prepare_write(main_pt.data(), 8, main_act, 2, 4, err);
        check(res.ok && res.cow_copies.empty() && c.free_pages() == 0,
              "CoW replay: prefill write [2, 6) succeeds with 0 CoW copies after recalculation");
        c.release_from(main_pt.data(), main_act, 0);
        check(c.used_pages == 0 && c.free_pages() == 2, "CoW replay: clean release");
    }

    // 13. Unpadded fallback & demand-aware active victim selection:
    //   (a) Dummy fixed_graph pad rows needing pages must not kill healthy 0-demand active slots.
    //   (b) A demanding slot (need > 0) is victimized before a healthy 0-demand slot regardless of age.
    //   (c) Among demanding slots, one whose single kill resolves deficit beats a 0-exclusive shared slot.
    //   (d) Ties on demand & deficit relief still pick newest admitted slot (least decode work lost).
    {
        SharedKvPageCore c;
        c.init(2, 4);
        std::vector<int32_t> s0(8, -1), s1(8, -1), pad2(8, -1), pad3(8, -1);
        int64_t a0 = 0, a1 = 0;
        std::string err;
        check(c.prepare_write(s0.data(), 8, a0, 0, 1, err).ok && c.prepare_write(s1.data(), 8, a1, 0, 1, err).ok,
              "pad replay: 2 active slots consume both physical pages (free=0)");
        const int64_t active_need = c.estimate_write_pages(s0.data(), 8, 1, 1) +
                                    c.estimate_write_pages(s1.data(), 8, 1, 1);
        const int64_t pad_need = c.estimate_write_pages(pad2.data(), 8, 0, 1) +
                                 c.estimate_write_pages(pad3.data(), 8, 0, 1);
        check(c.free_pages() == 0 && active_need == 0 && pad_need == 2,
              "pad replay: active slots need 0 pages while dummy fixed_graph pad rows need 2");
        check(c.prepare_write(s0.data(), 8, a0, 1, 1, err).ok && c.prepare_write(s1.data(), 8, a1, 1, 1, err).ok,
              "pad replay: unpadded execution succeeds for both active slots with 0 victims");
        c.release_from(s0.data(), a0, 0);
        c.release_from(s1.data(), a1, 0);

        // Demand beats admission age: older slot 0 needs 1 page; newer slot 1 needs 0 pages.
        const std::vector<SharedKvSlotEvictCandidate> demand_vs_age = {
            {0, true, false, false, 10, 5, /*need=*/1, /*excl=*/5},
            {1, true, false, false, 99, 5, /*need=*/0, /*excl=*/5},
        };
        check(shared_kv_pick_active_victim(demand_vs_age, /*deficit=*/1) == 0,
              "active victim prefers demanding slot 0 (need=1) over newer healthy slot 1 (need=0)");

        // Single-kill deficit relief: both need 1, deficit=2; slot 0 (excl=5, relief=6>=2) saves slot 1.
        const std::vector<SharedKvSlotEvictCandidate> relief_vs_shared = {
            {0, true, false, false, 10, 5, /*need=*/1, /*excl=*/5},
            {1, true, false, false, 99, 5, /*need=*/1, /*excl=*/0},
        };
        check(shared_kv_pick_active_victim(relief_vs_shared, /*deficit=*/2) == 0,
              "active victim prefers slot 0 whose single termination resolves deficit=2 over 0-exclusive slot 1");

        // Equal demand & deficit relief: still picks newest admitted slot (least decode work lost).
        const std::vector<SharedKvSlotEvictCandidate> equal_demand = {
            {0, true, false, false, 10, 5, /*need=*/1, /*excl=*/5},
            {1, true, false, false, 99, 5, /*need=*/1, /*excl=*/5},
        };
        check(shared_kv_pick_active_victim(equal_demand, /*deficit=*/2) == 1,
              "active victim breaks equal demand/relief ties by newest admitted slot 1");

        // All active slots need 0 (e.g., unavoidable interior pad deficit): prefer slot owning exclusive pages.
        const std::vector<SharedKvSlotEvictCandidate> zero_demand_excl = {
            {0, true, false, false, 99, 5, /*need=*/0, /*excl=*/0},
            {1, true, false, false, 10, 5, /*need=*/0, /*excl=*/3},
        };
        check(shared_kv_pick_active_victim(zero_demand_excl, /*deficit=*/1) == 1,
              "zero-demand fallback picks slot 1 with exclusive pages over shared-only slot 0");
    }

    // The reader has joined, but the active request still needs its prefix through the drain.
    {
        SharedKvPageCore c;
        c.init(1, 4);
        int32_t table[] = {-1};
        int64_t pages = 0;
        bool main_ss_in_use = false;
        auto reclaim_idle_main = [&] {
            if (!main_ss_in_use) c.release_from(table, pages, 0);
        };
        {
            SharedKvMainUse request(main_ss_in_use);
            check(c.prepare_write(table, 1, pages, 0, 3, err).ok, "concurrent read fills the main arena");
            reclaim_idle_main();
            check(pages == 1 && table[0] >= 0 && c.prepare_write(table, 1, pages, 3, 1, err).ok,
                  "post-join drain keeps the request's prefix mapped");
        }
        reclaim_idle_main();
        check(!main_ss_in_use && pages == 0 && c.free_pages() == 1, "request exit makes idle main reclaimable");
    }

    // Two committed tokens fit; only the first slot's proposal crosses a page boundary.
    {
        SharedKvPageCore c;
        c.init(2, 4);
        int32_t a[] = {-1, -1}, b[] = {-1, -1};
        int64_t na = 0, nb = 0;
        check(c.prepare_write(a, 2, na, 0, 3, err).ok && c.prepare_write(b, 2, nb, 0, 1, err).ok,
              "ordinary MTP replay: both slots have an open page");
        const int64_t deficit = c.estimate_write_pages(a, 2, 3, 2) + c.estimate_write_pages(b, 2, 1, 2) - c.free_pages();
        check(deficit == 1 && shared_kv_retry_without_drafts(4, 2, deficit, false),
              "ordinary MTP replay: retry without proposals before selecting a victim");
        check(c.prepare_write(a, 2, na, 3, 1, err).ok && c.prepare_write(b, 2, nb, 1, 1, err).ok,
              "ordinary MTP replay: one-row retry advances both slots");
        check(!shared_kv_retry_without_drafts(4, 2, 0, false) && shared_kv_retry_without_drafts(4, 2, 0, true)
              && !shared_kv_retry_without_drafts(2, 2, 1, true),
              "MTP: keep fitting drafts, retry a raced OOM, never retry an already bare window");
    }

    // A stage may prepare the proposal before the next slot runs out of pages.
    {
        SharedKvPageCore c;
        c.init(3, 4);
        int32_t table[2][2] = {{-1, -1}, {-1, -1}};
        int64_t pages[2] = {};
        check(c.prepare_write(table[0], 2, pages[0], 0, 5, err).ok &&
              c.prepare_write(table[1], 2, pages[1], 0, 4, err).ok &&
              !c.prepare_write(table[1], 2, pages[1], 4, 1, err).ok,
              "partial preparation: a draft took the page needed by the next real row");
        const int rows[] = {0, 0, 1};
        const int64_t pos[] = {3, 4, 4};
        shared_kv_trim_proposals(rows, pos, 3, [&](int b, int64_t keep) {
            c.release_from(table[b], pages[b], (keep + 3) / 4);
        });
        check(pages[0] == 1 && table[0][0] >= 0 && c.prepare_write(table[1], 2, pages[1], 4, 1, err).ok,
              "partial preparation: removing the proposal frees its page, keeping both requests");
    }

    // The newer slot in the next group fits independently and must never be considered.
    {
        const std::vector<SharedKvSlotEvictCandidate> cands = {
            {0, true, false, false, 1, 2, 1, 2}, {1, true, false, false, 2, 2, 1, 2},
            {2, true, false, false, 3, 2, 1, 2},
        };
        auto snapshot = [&](int slot, int, int) { return cands[(size_t) slot]; };
        int rows[] = {0, 1};
        check(shared_kv_pick_window_victim(rows, 2, 1, snapshot) == 1,
              "stage 0: two pages needed, one free: never end slot 2 in the other group");
        int forced[] = {2, 2};
        check(shared_kv_pick_window_victim(forced, 2, 1, snapshot) == 2,
              "read-ahead: use actual owners, not the borrowed group's slot range");
    }
    {
        int rows[] = {4, 5, 6, 7}, src[4] = {};
        int32_t tok[] = {40, 0, 60, 0};
        int64_t pos[] = {3, 0, 2, 0};
        const int n = batch_select_rows(rows, tok, pos, 4, src, [](int b, int) { return b == 4 || b == 6; });
        check(n == 2 && rows[0] == 4 && rows[1] == 6 && tok[1] == 60 && pos[1] == 2 &&
              src[0] == 0 && src[1] == 2 && !batch_rows_error(rows, n, pos, 8, 4, 4, true, 8),
              "compact interior and tail holes, preserving slot IDs, handoff base and positions");

        // With [R][bo][inj] planar storage, even trimming the tail changes two base offsets.
        auto replay = [&](const std::vector<int>& kept) {
            constexpr int S = 4, N = 3, HC = 2;
            std::vector<int> hand(S * (HC * N + N + HC));
            for (int i = 0; i < (int) hand.size(); ++i) hand[i] = i;
            batch_repack_handoff(S, (int) kept.size(), kept.data(), N, HC,
                [&](int64_t dst, int64_t from, int64_t width) {
                    for (int64_t j = 0; j < width; ++j) hand[dst + j] = hand[from + j];
                });
            int p = 0, off = 0;
            for (int width : {HC * N, N, HC}) {
                for (int r : kept) for (int j = 0; j < width; ++j)
                    if (hand[p++] != off + r * width + j) return false;
                off += S * width;
            }
            return true;
        };
        check(replay({0, 1, 2}) && replay({0, 2}) && replay({1, 3}) && replay({3}),
              "later stage: all three handoff planes survive tail, interior and leading removals");
        int draft_rows[] = {4, 4, 6, 6};
        const int bare = batch_select_rows(draft_rows, tok, pos, 4, src, [](int, int j) { return j == 0; });
        check(bare == 2 && draft_rows[0] == 4 && draft_rows[1] == 6 && src[0] == 0 && src[1] == 2,
              "deferred MTP: remove speculative rows while retaining each first saved commit row");
    }

    std::printf(g_fail == 0 ? "shared_kv_pool_test: all passed\n" : "shared_kv_pool_test: %d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
