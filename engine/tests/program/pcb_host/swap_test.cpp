#include "../../../src/program/pcb_swap.hpp"
#include <array>
#include <cstdio>
using namespace strata::core;
using strata::program::pcb::SwapImage;
static void require(bool ok) { if (!ok) std::abort(); }

namespace strata::core {
// Two layers, each with two KV planes and a pooled index. The arena is
// deliberately larger than the image so restoration can move every page.
static float storage[2][3][160];
SharedKvArena::~SharedKvArena() = default;
SharedKvBinding::~SharedKvBinding() = default;
void SessionState::flush_gdn_deferred(void*) const {}
bool SessionState::reset_gdn_deferred(void*) const { return true; }
bool conversation_session_sizes(const ModelGeometry&, const SessionState&, ConversationStateSizes& z, std::string&) {
    z = {16, 8, 4, 4, 4};
    return true;
}
bool shared_kv_prepare_write(SessionState& s, int64_t pos, int64_t n, void*, std::string& error) {
    auto& b = *s.shared_kv;
    return b.arena->core.prepare_write(b.host_page_table, b.max_pages, b.active_pages, pos, n, error).ok;
}
template<class Transfer>
bool transfer(const SharedKvBinding& b, int64_t l, int i, int64_t n, const Transfer& copy, std::string& error) {
    std::vector<SharedKvPageRun> runs;
    if (!shared_kv_coalesce_runs(b.host_page_table, n, runs, error)) return false;
    for (auto r : runs)
        if (!copy(r.logical_start * sizeof(float), storage[l][i] + r.phys_start, r.count * sizeof(float))) return false;
    return true;
}
using Save = std::function<bool(size_t,const void*,size_t)>;
using Load = std::function<bool(size_t,void*,size_t)>;
bool shared_kv_save_layer_array(const SharedKvBinding& b, int64_t l, int i, int64_t n, const Save& op, std::string& e) {
    return transfer(b,l,i,n,op,e);
}
bool shared_kv_restore_layer_array(const SharedKvBinding& b, int64_t l, int i, int64_t n, const Load& op, std::string& e) {
    return transfer(b,l,i,n,op,e);
}
bool shared_kv_save_idx_pooled(const SharedKvBinding& b, int64_t l, int64_t n, const Save& op, std::string& e) {
    return transfer(b,l,2,n,op,e);
}
bool shared_kv_restore_idx_pooled(const SharedKvBinding& b, int64_t l, int64_t n, const Load& op, std::string& e) {
    return transfer(b,l,2,n,op,e);
}
}

int main() {
    SessionState s;
    s.shared_kv = std::make_shared<SharedKvBinding>();
    auto& b = *s.shared_kv;
    b.arena = std::make_shared<SharedKvArena>();
    auto& a = *b.arena;
    a.core.init(160,4);
    a.n_qsa_layers = s.qsa_alloc = 2;
    a.n_arrays = 2;
    a.idx_pooled_enabled = true;
    a.idx_page_bytes = a.array_page_bytes[0] = a.array_page_bytes[1] = sizeof(float);
    int32_t table[160], peer[160];
    std::fill_n(table,160,-1);
    std::fill_n(peer,160,-1);
    b.host_page_table = table;
    b.max_pages = 160;
    std::string error;
    require(shared_kv_prepare_write(s,0,259,nullptr,error));
    const int32_t old = table[0];
    float gdn[4]{}, ple[2]{}, tails[2]{}, dead[2]{};
    int32_t positions[2]{};
    s.gdn_state = gdn;
    s.ple_hist = ple;
    QsaState layers[2];
    s.qsa_states = layers;
    for (int j = 0; j < 2; ++j) {
        layers[j].idx_tail = tails + j;
        layers[j].idx_dead = dead + j;
        layers[j].idx_block_pos = positions + j;
    }
    auto step = [&](int i, int tok) {
        const int l = i % 2;
        gdn[i%4] += tok;
        ple[l] += tok;
        s.ple_prev[l] = tok;
        tails[l] = tok + i;
        dead[l] = tok;
        positions[l] = i;
        for (int j = 0; j < 2; ++j)
            for (int k = 0; k < (i % 4 == 3 ? 3 : 2); ++k)
                storage[j][k][table[i/4]] = tok * (1 + k) + j;
    };
    auto snapshot = [&] {
        std::vector<float> v(gdn,gdn+4);
        for (int j = 0; j < 2; ++j) {
            v.insert(v.end(),{ple[j],float(s.ple_prev[j]),tails[j],dead[j],float(positions[j])});
            for (int k = 0; k < 3; ++k)
                for (int i = 0; i < (k == 2 ? 64 : 65); ++i) v.push_back(storage[j][k][table[i]]);
        }
        return v;
    };
    std::vector<int> ids;
    for (int i = 0; i < 259; ++i) { ids.push_back(i * 7 + 3); step(i,ids.back()); }
    const auto original = snapshot();
    ModelGeometry g;
    SwapImage image;
    require(!image.save(s,g,nullptr,255,11,65536,error) && error.empty());
    require(!image.save(s,g,nullptr,259,11,64,error) && error.empty());
    require(image.save(s,g,nullptr,259,11,65536,error) && pending.empty() && fences == 1);
    a.core.release_from(table,b.active_pages,0);
    int64_t held = 0;
    require(a.core.prepare_write(peer,160,held,0,260,error).ok);
    std::memset(storage,0,sizeof storage);
    std::fill_n(gdn,4,0);
    std::fill_n(ple,2,0);
    std::fill_n(tails,2,0);
    std::fill_n(dead,2,0);
    std::fill_n(positions,2,0);
    std::fill_n(s.ple_prev,2,0);
    require(!image.restore(s,nullptr,12,error) && b.active_pages == 0);
    require(image.restore(s,nullptr,11,error) && pending.empty() && fences == 2);
    require(table[0] != old && snapshot() == original);
    step(259,917);
    const auto resumed = snapshot();
    std::fill_n(gdn,4,0);
    std::fill_n(ple,2,0);
    std::memset(storage,0,sizeof storage);
    for (int i = 0; i < 259; ++i) step(i,ids[i]);
    step(259,917);
    require(snapshot() == resumed);
    a.core.release_from(peer,held,0);
    a.core.release_from(table,b.active_pages,0);
    require(a.core.free_pages() == 160);
    std::puts("PASS: host swap fence, remapped pages, generation, replay");
}
