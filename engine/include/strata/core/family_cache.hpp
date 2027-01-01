#pragma once

#include <cstdint>

namespace strata::core {

// Scheduler coordinates are always logical, including when layers alias
// weights. Each device adapter owns its own mapping of these state keys.
struct CacheStateKey {
    uint64_t sequence;
    int32_t logical_layer;
    bool operator==(const CacheStateKey&) const = default;
};

enum class CacheFamily { Qwen4, DeepSeekV41, MuseGlimmer, Mistral5Nano, Agnes31Flash };
enum class CacheCodec {
    GqaInt8Qsa, GdnFp32, Ple, QsaIndex, QsaTail, KvFp8, KvFp4, KvFp4p, PartialCompressor,
    GlobalAttention, SlidingAttention, Gdp, Dsa, LayerState
};
enum class ForkPolicy { ShareImmutable, Snapshot };
struct CachePlane {
    CacheCodec codec;
    ForkPolicy fork;
    int ring_cells = 0;
    int row_alignment = 1;
    int logical_layers = 0;  // 0 uses the loaded geometry
    int subblock_cells = 0;
};
struct FamilyCacheLayout {
    CacheFamily family;
    int64_t page_cells;  // 0 leaves the granule to the native codec
    const CachePlane* planes;
    int count;
};

namespace cache_detail {
    using C = CacheCodec;
    using F = ForkPolicy;
    constexpr auto share = F::ShareImmutable;
    constexpr auto save = F::Snapshot;
    inline constexpr CachePlane qwen_planes[] = {
        {C::GqaInt8Qsa, share}, {C::GdnFp32, save}, {C::Ple, save}, {C::QsaIndex, share}, {C::QsaTail, save}};
    inline constexpr CachePlane deepseek_planes[] = {
        {C::KvFp8, save, 128, 16}, {C::KvFp4, share, 0, 16}, {C::KvFp4p, share, 0, 16}, {C::PartialCompressor, save}};
    inline constexpr CachePlane glimmer_planes[] = {
        {C::GlobalAttention, share, 0, 1, 0, 32}, {C::SlidingAttention, save, 2048}};
    inline constexpr CachePlane nano_planes[] = {{C::Gdp, save, 0, 1, 32}, {C::Dsa, share, 0, 1, 8}};
    inline constexpr CachePlane agnes_planes[] = {{C::LayerState, save, 0, 1, 48}};
}  // namespace cache_detail

inline constexpr FamilyCacheLayout family_cache_layout(CacheFamily family, int64_t page_cells) {
    using namespace cache_detail;
    switch (family) {
    case CacheFamily::Qwen4: return {family, page_cells, qwen_planes, 5};
    case CacheFamily::DeepSeekV41: return {family, 0, deepseek_planes, 4};
    case CacheFamily::MuseGlimmer: return {family, 512, glimmer_planes, 2};
    case CacheFamily::Mistral5Nano: return {family, 0, nano_planes, 2};
    case CacheFamily::Agnes31Flash: return {family, page_cells, agnes_planes, 1};
    }
    return {family, 0, nullptr, 0};
}

}  // namespace strata::core
