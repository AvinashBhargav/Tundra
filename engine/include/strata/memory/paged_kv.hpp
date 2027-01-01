#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_PAGE_HD __host__ __device__
#else
#define STRATA_PAGE_HD
#endif

namespace strata::memory {

// The signed storage preserves the existing 32-bit page-table ABI. Inspect
// tags as unsigned before using a payload as an address. The top quarter
// is reserved for control states, including transient claims by the pager.
enum class LocationTag : uint32_t { Device = 0, PinnedHost = 0x80000000u };
inline constexpr uint32_t kPageUnmapped = 0xffffffffu;
inline constexpr int32_t kPageLoading = -2;
inline constexpr int32_t kUnmappedId = static_cast<int32_t>(kPageUnmapped);

STRATA_PAGE_HD constexpr bool device_page(int32_t id) {
    return static_cast<uint32_t>(id) < static_cast<uint32_t>(LocationTag::PinnedHost);
}
STRATA_PAGE_HD constexpr bool host_page(int32_t id) {
    return (static_cast<uint32_t>(id) & 0xc0000000u) == static_cast<uint32_t>(LocationTag::PinnedHost);
}
STRATA_PAGE_HD constexpr int32_t page_id(LocationTag tag, uint32_t index) {
    return index < (tag == LocationTag::Device ? 0x80000000u : 0x40000000u)
        ? static_cast<int32_t>(static_cast<uint32_t>(tag) | index) : kUnmappedId;
}
STRATA_PAGE_HD constexpr int32_t host_id(uint32_t index) {
    return page_id(LocationTag::PinnedHost, index);
}
STRATA_PAGE_HD constexpr int32_t host_index(int32_t id) {
    return host_page(id) ? static_cast<int32_t>(static_cast<uint32_t>(id) & 0x3fffffffu) : kUnmappedId;
}

// Streaming uses a write-through identity backing. A device page retains
// that backing until eviction. Neither unmapped nor loading pages may write.
STRATA_PAGE_HD constexpr bool has_backing(int32_t id, int64_t logical) {
    return device_page(id) || (host_page(id) && host_index(id) == logical);
}

// Page layout is selected before model allocation. Kernel launches capture
// the shift by value. No device globals or expanded quartet table are needed.
enum class PagedKvVersion : uint8_t { V1 = 1, V2 = 2 };
struct PagedKvLayout {
    PagedKvVersion version = PagedKvVersion::V1;
    STRATA_PAGE_HD constexpr int cells() const { return version == PagedKvVersion::V2 ? 16 : 4; }
    STRATA_PAGE_HD constexpr int quartets() const { return cells() / 4; }
    STRATA_PAGE_HD constexpr int shift() const { return version == PagedKvVersion::V2 ? 2 : 0; }
    STRATA_PAGE_HD static constexpr PagedKvLayout for_cells(int64_t p) {
        return {p == 16 ? PagedKvVersion::V2 : PagedKvVersion::V1};
    }
};

STRATA_PAGE_HD inline int32_t quartet_row(const int32_t* pt, int64_t q, int shift) {
    if (!pt) return static_cast<int32_t>(q);
    const int32_t page = pt[q >> shift];
    if (!device_page(page)) return kUnmappedId;
    const uint32_t mask = (1u << shift) - 1u;
    return static_cast<int32_t>((static_cast<uint32_t>(page) << shift) | (static_cast<uint32_t>(q) & mask));
}
}  // namespace strata::memory

#undef STRATA_PAGE_HD
