#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <vector>
#include <onpair/api.h>

struct OffOnPairBlock {
    onpair::OnPairColumn col;
};

extern "C" {

OffOnPairBlock* off_onpair_encode(
    const uint8_t* flat_data,
    const uint32_t* offsets,
    size_t n_rows,
    uint8_t bits
) {
    onpair::encoding::TrainingConfig cfg;
    cfg.bits = bits;
    cfg.threshold = onpair::encoding::DynamicThreshold{0.15};
    cfg.seed = 42ULL;
    auto* blk = new OffOnPairBlock{
        onpair::OnPairColumn::compress(
            reinterpret_cast<const char*>(flat_data), offsets, n_rows, cfg)
    };
    return blk;
}

size_t off_onpair_compressed_bytes(const OffOnPairBlock* blk) {
    return blk->col.bytes_used();
}

size_t off_onpair_decode_all(
    const OffOnPairBlock* blk,
    uint8_t* out_buf,
    uint32_t* out_offsets
) {
    return blk->col.view().decompress_all(reinterpret_cast<char*>(out_buf), out_offsets);
}

size_t off_onpair_decode_row(
    const OffOnPairBlock* blk,
    size_t row_id,
    uint8_t* out_buf
) {
    return blk->col.view().decompress(row_id, reinterpret_cast<char*>(out_buf));
}

uint64_t off_onpair_bench_random_access(
    const OffOnPairBlock* blk,
    const uint32_t* row_ids,
    size_t n_queries,
    uint8_t* scratch
) {
    uint64_t acc = 0;
    auto view = blk->col.view();
    char* dst = reinterpret_cast<char*>(scratch);
    for (size_t q = 0; q < n_queries; ++q) {
        size_t len = view.decompress(row_ids[q], dst);
        acc += len;
        if (len > 0) acc ^= scratch[0];
    }
    return acc;
}

size_t off_onpair_contains_count(
    const OffOnPairBlock* blk,
    const uint8_t* needle,
    size_t needle_len
) {
    size_t count = 0;
    std::string_view sv(reinterpret_cast<const char*>(needle), needle_len);
    blk->col.view().contains(sv, [&](size_t) { ++count; });
    return count;
}

size_t off_onpair_starts_with_count(
    const OffOnPairBlock* blk,
    const uint8_t* prefix,
    size_t prefix_len
) {
    size_t count = 0;
    std::string_view sv(reinterpret_cast<const char*>(prefix), prefix_len);
    blk->col.view().starts_with(sv, [&](size_t) { ++count; });
    return count;
}

size_t off_onpair_equals_count(
    const OffOnPairBlock* blk,
    const uint8_t* val,
    size_t val_len
) {
    size_t count = 0;
    std::string_view sv(reinterpret_cast<const char*>(val), val_len);
    blk->col.view().equals(sv, [&](size_t) { ++count; });
    return count;
}

void off_onpair_free(OffOnPairBlock* blk) {
    delete blk;
}

} // extern "C"
