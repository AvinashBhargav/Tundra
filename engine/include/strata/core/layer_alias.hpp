// SPDX-License-Identifier: MIT
// include/strata/core/layer_alias.hpp - logical-to-canonical layer weight aliasing.
//
// Models with tied transformer blocks (for example Agnes-3.1-Flash, where logical layers
// 20..23 and 24..27 are byte-identical copies of layers 16..19) execute every logical layer
// with its own recurrent / KV / indexer state while sharing one physical copy of the weights
// in VRAM.  A non-aliased model uses the identity map (canon[l] == l) and adds zero overhead.
#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace strata::core {

struct LayerAlias {
    std::vector<int32_t> canon;                 ///< [n_layers] -> canonical layer index c <= l
    std::vector<std::vector<int32_t>> groups;   ///< [n_layers] -> logical layers sharing c (non-empty iff c == l)
    std::vector<int32_t> phys_of;               ///< [n_layers] -> compact physical layer index in [0, unique_layers)
    int64_t unique_layers_ = 0;
    bool aliased_ = false;

    static LayerAlias identity(int64_t n_layers) {
        LayerAlias a;
        const int64_t nl = n_layers > 0 ? n_layers : 0;
        a.canon.resize((size_t) nl);
        a.groups.resize((size_t) nl);
        a.phys_of.resize((size_t) nl);
        for (int64_t l = 0; l < nl; ++l) {
            a.canon[(size_t) l] = (int32_t) l;
            a.groups[(size_t) l] = {(int32_t) l};
            a.phys_of[(size_t) l] = (int32_t) l;
        }
        a.unique_layers_ = nl;
        a.aliased_ = false;
        return a;
    }

    static bool from_map(const std::vector<int32_t>& map, int64_t n_layers, LayerAlias& out, std::string& err) {
        if (n_layers <= 0) {
            out = identity(0);
            return true;
        }
        if ((int64_t) map.size() != n_layers) {
            err = "layer_alias: map length " + std::to_string(map.size()) + " does not match n_layers " +
                  std::to_string(n_layers);
            return false;
        }
        LayerAlias a;
        a.canon = map;
        a.groups.resize((size_t) n_layers);
        a.phys_of.assign((size_t) n_layers, -1);
        for (int64_t l = 0; l < n_layers; ++l) {
            const int32_t c = map[(size_t) l];
            if (c < 0 || c >= n_layers || c > l) {
                err = "layer_alias: invalid canonical layer " + std::to_string(c) + " for logical layer " +
                      std::to_string(l);
                return false;
            }
            if (map[(size_t) c] != c) {
                err = "layer_alias: canonical target " + std::to_string(c) + " is not self-canonical";
                return false;
            }
            if (c != l) a.aliased_ = true;
            a.groups[(size_t) c].push_back((int32_t) l);
        }
        int32_t p = 0;
        for (int64_t l = 0; l < n_layers; ++l) {
            if (a.canon[(size_t) l] == l) {
                a.phys_of[(size_t) l] = p++;
            }
        }
        for (int64_t l = 0; l < n_layers; ++l) {
            a.phys_of[(size_t) l] = a.phys_of[(size_t) a.canon[(size_t) l]];
        }
        a.unique_layers_ = p;
        out = std::move(a);
        return true;
    }

    static bool load_from_pack(const std::string& pack_dir, int64_t n_layers, LayerAlias& out, std::string& err) {
        const std::string path = pack_dir + "/layer_alias.txt";
        std::ifstream in(path);
        if (!in) {
            out = identity(n_layers);
            return true;
        }
        int version = 0;
        bool seen_map = false;
        std::vector<int32_t> map;
        std::string line;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            if (line[0] == '#') {
                static const char tag[] = "# strata layer alias v";
                if (line.compare(0, sizeof tag - 1, tag) == 0) {
                    version = std::atoi(line.c_str() + sizeof tag - 1);
                    if (version != 1) {
                        err = "layer_alias.txt: unsupported version v" + std::to_string(version);
                        return false;
                    }
                }
                continue;
            }
            std::istringstream ss(line);
            std::string key;
            if (!(ss >> key)) continue;
            if (key == "map") {
                if (seen_map) { err = "layer_alias.txt: duplicate map"; return false; }
                seen_map = true;
                int32_t v = 0;
                while (ss >> std::ws && !ss.eof()) {
                    if (!(ss >> v) || (ss.peek() != std::char_traits<char>::eof() &&
                                      !std::isspace(static_cast<unsigned char>(ss.peek())))) {
                        err = "layer_alias.txt: invalid map entry";
                        return false;
                    }
                    map.push_back(v);
                }
            } else {
                err = "layer_alias.txt: unexpected key '" + key + "'";
                return false;
            }
        }
        if (map.empty()) {
            err = "layer_alias.txt: missing 'map' entry in " + path;
            return false;
        }
        return from_map(map, n_layers > 0 ? n_layers : (int64_t) map.size(), out, err);
    }

    static bool parse_blk_layer(const std::string& name, int64_t& layer, std::string& suffix) {
        if (name.rfind("blk.", 0) != 0) return false;
        const size_t dot = name.find('.', 4);
        if (dot == std::string::npos || dot == 4) return false;
        char* end = nullptr;
        const long long v = std::strtoll(name.c_str() + 4, &end, 10);
        if (end != name.c_str() + dot || v < 0) return false;
        layer = (int64_t) v;
        suffix = name.substr(dot + 1);
        return true;
    }

    bool has_aliasing() const { return aliased_; }
    int64_t n_layers() const { return (int64_t) canon.size(); }
    int64_t unique_layers() const { return unique_layers_; }

    int32_t canonical(int64_t l) const {
        if (l < 0 || l >= (int64_t) canon.size()) return (int32_t) l;
        return canon[(size_t) l];
    }

    bool is_canonical(int64_t l) const {
        return l >= 0 && l < (int64_t) canon.size() && canon[(size_t) l] == l;
    }

    int32_t phys_index(int64_t l) const {
        if (l < 0 || l >= (int64_t) phys_of.size()) return -1;
        return phys_of[(size_t) l];
    }

    const std::vector<int32_t>& group(int64_t l) const {
        static const std::vector<int32_t> kEmpty;
        if (l < 0 || l >= (int64_t) canon.size()) return kEmpty;
        return groups[(size_t) canon[(size_t) l]];
    }

    /// A fetch can replace a slot during a visit only if no other visit uses it.
    /// Shared slots are swapped between windows, when all rows can be published together.
    bool can_admit_during_visit(int64_t l) const { return group(l).size() == 1; }

    /// True if any logical layer in canonical layer `c`'s group lies in `[lb, le)`.
    bool group_intersects(int64_t c, int64_t lb, int64_t le) const {
        if (c < 0 || c >= (int64_t) canon.size()) return c >= lb && c < le;
        for (const int32_t l : group(c)) {
            if (l >= lb && l < le) return true;
        }
        return false;
    }

    /// True if any pipeline stage boundary in `split_at` separates two logical layers
    /// that share physical weights.  Optionally reports the `[cut_lo, cut_hi]` span
    /// of the first shared block violated.
    bool split_cuts_shared(const std::vector<int64_t>& split_at,
                           int64_t* cut_lo = nullptr, int64_t* cut_hi = nullptr) const {
        if (!aliased_ || split_at.empty()) return false;
        auto stage_of = [&](int64_t l) {
            size_t s = 0;
            while (s < split_at.size() && l >= split_at[s]) ++s;
            return s;
        };
        for (size_t c = 0; c < groups.size(); ++c) {
            const auto& grp = groups[c];
            if (grp.size() <= 1) continue;
            const size_t st0 = stage_of(grp.front());
            for (size_t i = 1; i < grp.size(); ++i) {
                if (stage_of(grp[i]) != st0) {
                    if (cut_lo || cut_hi) {
                        int64_t lo = grp.front(), hi = grp.back();
                        for (size_t k = 0; k < groups.size(); ++k) {
                            if (groups[k].size() <= 1) continue;
                            if (groups[k].front() <= hi + 1 && groups[k].back() >= lo - 1) {
                                lo = std::min<int64_t>(lo, groups[k].front());
                                hi = std::max<int64_t>(hi, groups[k].back());
                            }
                        }
                        if (cut_lo) *cut_lo = lo;
                        if (cut_hi) *cut_hi = hi;
                    }
                    return true;
                }
            }
        }
        return false;
    }

    /// Snap a single candidate split boundary `k` to the nearest valid boundary in `[lo, hi]`
    /// that does not split any shared layer group.
    int64_t snap_split_boundary(int64_t k, int64_t lo, int64_t hi) const {
        k = std::clamp(k, lo, hi);
        if (!aliased_) return k;
        auto ok = [&](int64_t b) { return !split_cuts_shared({b}); };
        if (ok(k)) return k;
        for (int64_t d = 1; k - d >= lo || k + d <= hi; ++d) {
            if (k + d <= hi && ok(k + d)) return k + d;
            if (k - d >= lo && ok(k - d)) return k - d;
        }
        return k;
    }
};

}  // namespace strata::core
