#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "fsst.h"

struct OffFsst8Block {
    fsst_decoder_t dec;
    uint32_t header_bytes;
    uint32_t max_row_len;
    std::vector<uint8_t> comp_data;
    std::vector<uint32_t> comp_offsets;
};

static OffFsst8Block* encode_fsst8_impl(
    const uint8_t* flat_data,
    const uint32_t* offsets,
    size_t n_rows,
    bool use_opt
) {
    auto* blk = new OffFsst8Block();
    blk->comp_offsets.resize(n_rows + 1, 0);
    blk->header_bytes = 0;
    blk->max_row_len = 0;
    if (n_rows == 0) {
        return blk;
    }

    std::vector<const unsigned char*> ptrs(n_rows);
    std::vector<size_t> lens(n_rows);
    size_t total_raw = offsets[n_rows];
    for (size_t i = 0; i < n_rows; ++i) {
        ptrs[i] = flat_data + offsets[i];
        size_t l = offsets[i + 1] - offsets[i];
        lens[i] = l;
        if (l > blk->max_row_len) blk->max_row_len = static_cast<uint32_t>(l);
    }

    fsst_options_t opt{FSST_OPT_DP_TRAIN | FSST_OPT_DP_ENCODE | FSST_OPT_TRIPLES | FSST_OPT_PRUNE};
    fsst_encoder_t* enc = use_opt
        ? Optfsst_create(n_rows, lens.data(), ptrs.data(), 0, &opt)
        : fsst_create(n_rows, lens.data(), ptrs.data(), 0);

    unsigned char hdr[FSST_MAXHEADER];
    blk->header_bytes = fsst_export(enc, hdr);
    fsst_import(&blk->dec, hdr);

    size_t out_cap = total_raw * 2 + n_rows * 2 + 64;
    blk->comp_data.resize(out_cap);
    std::vector<size_t> out_lens(n_rows);
    std::vector<unsigned char*> out_ptrs(n_rows);

    size_t done = 0;
    size_t comp_pos = 0;
    while (done < n_rows) {
        size_t rem = n_rows - done;
        size_t n_comp = use_opt
            ? Optfsst_compress(
                enc, rem, lens.data() + done, ptrs.data() + done,
                blk->comp_data.size() - comp_pos,
                blk->comp_data.data() + comp_pos,
                out_lens.data() + done,
                out_ptrs.data() + done,
                &opt)
            : fsst_compress(
                enc, rem, lens.data() + done, ptrs.data() + done,
                blk->comp_data.size() - comp_pos,
                blk->comp_data.data() + comp_pos,
                out_lens.data() + done,
                out_ptrs.data() + done);
        if (n_comp == 0) {
            blk->comp_data.resize(blk->comp_data.size() * 2 + 4096);
            continue;
        }
        for (size_t k = 0; k < n_comp; ++k) {
            blk->comp_offsets[done + k] = static_cast<uint32_t>(comp_pos);
            comp_pos += out_lens[done + k];
        }
        done += n_comp;
    }
    blk->comp_offsets[n_rows] = static_cast<uint32_t>(comp_pos);
    blk->comp_data.resize(comp_pos);
    fsst_destroy(enc);
    return blk;
}

extern "C" {

OffFsst8Block* off_fsst8_encode(const uint8_t* flat_data, const uint32_t* offsets, size_t n_rows) {
    return encode_fsst8_impl(flat_data, offsets, n_rows, false);
}

OffFsst8Block* off_optfsst8_encode(const uint8_t* flat_data, const uint32_t* offsets, size_t n_rows) {
    return encode_fsst8_impl(flat_data, offsets, n_rows, true);
}

size_t off_fsst8_compressed_bytes(const OffFsst8Block* blk) {
    return blk->header_bytes + blk->comp_data.size() + blk->comp_offsets.size() * sizeof(uint32_t);
}

size_t off_fsst8_payload_plus_dict_bytes(const OffFsst8Block* blk) {
    return blk->header_bytes + blk->comp_data.size();
}

size_t off_fsst8_decode_all(
    const OffFsst8Block* blk,
    uint8_t* out_buf,
    size_t out_cap,
    uint32_t* out_offsets
) {
    size_t n = blk->comp_offsets.size() - 1;
    size_t pos = 0;
    const uint8_t* src = blk->comp_data.data();
    const uint32_t* offs = blk->comp_offsets.data();
    for (size_t i = 0; i < n; ++i) {
        out_offsets[i] = static_cast<uint32_t>(pos);
        size_t s = offs[i];
        size_t l = offs[i + 1] - s;
        if (l > 0) {
            pos += fsst_decompress(&blk->dec, l, src + s, out_cap - pos, out_buf + pos);
        }
    }
    out_offsets[n] = static_cast<uint32_t>(pos);
    return pos;
}

size_t off_fsst8_decode_row(
    const OffFsst8Block* blk,
    size_t row_id,
    uint8_t* out_buf,
    size_t out_cap
) {
    size_t s = blk->comp_offsets[row_id];
    size_t l = blk->comp_offsets[row_id + 1] - s;
    if (l == 0) return 0;
    return fsst_decompress(&blk->dec, l, blk->comp_data.data() + s, out_cap, out_buf);
}

uint64_t off_fsst8_bench_random_access(
    const OffFsst8Block* blk,
    const uint32_t* row_ids,
    size_t n_queries,
    uint8_t* scratch,
    size_t scratch_cap
) {
    uint64_t acc = 0;
    const uint8_t* src = blk->comp_data.data();
    const uint32_t* offs = blk->comp_offsets.data();
    for (size_t q = 0; q < n_queries; ++q) {
        uint32_t r = row_ids[q];
        size_t s = offs[r];
        size_t l = offs[r + 1] - s;
        size_t dec_len = l > 0 ? fsst_decompress(&blk->dec, l, src + s, scratch_cap, scratch) : 0;
        acc += dec_len;
        if (dec_len > 0) acc ^= scratch[0];
    }
    return acc;
}

void off_fsst8_free(OffFsst8Block* blk) {
    delete blk;
}

} // extern "C"
