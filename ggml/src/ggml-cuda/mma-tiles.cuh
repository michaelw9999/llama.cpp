#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "ggml.h"
#include "ggml-common.h"
#ifndef GGML_HD
#define GGML_HD __host__ __device__
#endif // GGML_HD

static_assert(sizeof(tile_mxfp6_frag) == MXFP6_TILE_BYTES / MXFP6_TILE_FRAGS, "unexpected MXFP6 fragment size");
static_assert(sizeof(tile_mxfp6) == MXFP6_TILE_BYTES, "unexpected MXFP6 tile size");
static_assert(sizeof(tensor_mxfp6) == 32, "unexpected MXFP6 tensor header size");
static_assert(alignof(tile_mxfp6_frag) == 16, "MXFP6 fragment must be 16B aligned");
static_assert(alignof(tile_mxfp6) == 16, "MXFP6 tile must be 16B aligned");
static_assert(alignof(tensor_mxfp6) == 16, "MXFP6 tensor header must be 16B aligned");

static inline GGML_HD int64_t ggml_cuda_mxfp6_e2m3_frags_per_row(int64_t ne0) {
    return (ne0 + QK_MXFP6_E2M3 - 1) / QK_MXFP6_E2M3;
}

static inline GGML_HD uint32_t ggml_cuda_mxfp6_e2m3_codes_to_lanes(uint32_t packed) {
    packed &= 0x00FFFFFFu;
    return ((packed & 0x00003Fu) << 0) |
           ((packed & 0x000FC0u) << 2) |
           ((packed & 0x03F000u) << 4) |
           ((packed & 0xFC0000u) << 6);
}

static inline GGML_HD uint32_t ggml_cuda_mxfp6_e2m3_frag_codes_to_lanes(
        const tile_mxfp6_frag & frag, int row_in_tile, int pack_idx) {
    const int lane = ((row_in_tile & 7) * 4) + (pack_idx & 3);
    const uint32_t w0 = frag.lane[lane][0];
    const uint32_t w1 = frag.lane[lane][1];
    const uint32_t w2 = frag.lane[lane][2];
    const uint32_t packed = (row_in_tile & 8) ?
        ((pack_idx & 4) ? (w2 >> 8) : ((w0 >> 24) | (w1 << 8))) :
        ((pack_idx & 4) ? ((w1 >> 16) | (w2 << 16)) : w0);
    return ggml_cuda_mxfp6_e2m3_codes_to_lanes(packed);
}
