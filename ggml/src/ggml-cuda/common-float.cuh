#pragma once

#include "common.cuh"
#include "common-math.cuh"

static __device__ __forceinline__ float ggml_cuda_e8m0_to_fp32(uint8_t x) {
#if CUDART_VERSION >= 12080
    const nv_bfloat16 e = __nv_cvt_e8m0_to_bf16raw(x);
    return (float) e;
#else
    uint32_t bits;
    if (x == 0) {
        bits = 0x00400000;
    } else if (x == 0xFF) {
        bits = 0x7FC00000;
    } else {
        bits = (uint32_t) x << 23;
    }

    float result;
    memcpy(&result, &bits, sizeof(float));
    return result;
#endif // CUDART_VERSION >= 12080
}

static __device__ __forceinline__ float ggml_cuda_ue4m3_to_fp32(uint8_t x) {
#if defined(GGML_USE_HIP) && defined(CDNA3) && defined(FP8_AVAILABLE)
    // ROCm does not support fp8 in software on devices with fp8 hardware,
    // but CDNA3 supports only e4m3_fnuz (no inf).
    const uint32_t bits = x * (x != 0x7F && x != 0xFF); // Convert NaN to 0.0f to match CPU implementation.
    const __hip_fp8_e4m3_fnuz xf = *reinterpret_cast<const __hip_fp8_e4m3_fnuz *>(&bits);
    return static_cast<float>(xf);
#else
#if defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP)
    const uint32_t bits = x * (x != 0x7F && x != 0xFF); // Convert NaN to 0.0f to match CPU implementation.
    const __nv_fp8_e4m3 xf = *reinterpret_cast<const __nv_fp8_e4m3 *>(&bits);
    return static_cast<float>(xf) / 2;
#elif defined(GGML_USE_HIP) && (defined(GCN) || defined(CDNA))
    // Prefer v_ldexp_f32 over 32-bit literals in VGPRs to preserve occupancy; RDNA uses bit-construct because v_ldexp_f32 is quarter-rate.
    // Zero decodes naturally. Remap only 0x7F so the unrolled columns can share the weight decode.
    x = x == 0x7Fu ? 0u : x;
    const uint32_t exp = (x >> 3) & 0xFu;
    const float man = (float) ((x & 7u) | (exp ? 8u : 0u));
    return ldexpf(man, max((int) exp - 11, -10));
#elif defined(GGML_USE_HIP)
    const uint32_t mag = x & 0x7Fu;
    const uint32_t normal_bits = (mag << 20) + (119u << 23);
    float normal;
    memcpy(&normal, &normal_bits, sizeof(float));
    const float res = (mag < 8u) ? (float) mag * (1.0f / 1024.0f) : normal;
    return (x == 0x7Fu) ? 0.0f : res;
#else
    if (x == 0 || (x == 0x7F && x != 0xFF)) { // Convert NaN to 0.0f
        return 0.0f;
    }
    const int exp = (x >> 3) & 0xF;
    const int man = x & 0x7;
    float raw;
    if (exp == 0) {
        raw = ldexpf((float) man, -9);
    } else {
        raw = ldexpf(1.0f + (float) man / 8.0f, exp - 7);
    }
    return static_cast<float>(raw / 2);
#endif // defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP)
#endif // defined(GGML_USE_HIP) && defined(CDNA3) && defined(FP8_AVAILABLE) && HIP_VERSION >= 60200000
}

static __host__ __device__ __forceinline__ float ggml_cuda_f8_e4m3_to_fp32(uint8_t x) {
#if defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    __nv_fp8_e4m3 xf;
    xf.__x = x;
    return static_cast<float>(xf);
#elif defined(__HIP_DEVICE_COMPILE__)
    // Use v_ldexp_f32 and inline constant -1 (0xFFFFFFFFu quiet NaN) to avoid holding 32-bit literals in VGPRs.
    const uint32_t exp = (x >> 3) & 0xFu;
    const float man = (float) ((x & 7u) | (exp ? 8u : 0u));
    float out = ldexpf(man, max((int) exp - 10, -9));
    uint32_t out_bits;
    memcpy(&out_bits, &out, sizeof(float));
    out_bits |= uint32_t(x & 0x80u) << 24;
    out_bits = ((x & 0x7Fu) == 0x7Fu) ? 0xFFFFFFFFu : out_bits;
    memcpy(&out, &out_bits, sizeof(float));
    return out;
#elif defined(GGML_USE_HIP)
    // Host side of a HIP build.
    return ggml_f8_e4m3_to_fp32(x);
#else
    const uint8_t magnitude = x & 0x7F;
    if (magnitude == 0x7F) {
        return NAN;
    }

    const int exp = (magnitude >> 3) & 0x0F;
    const int man = magnitude & 0x07;
    float value;
    if (exp == 0) {
        value = ldexpf((float) man, -9);
    } else {
        value = ldexpf(1.0f + (float) man / 8.0f, exp - 7);
    }
    return x & 0x80 ? -value : value;
#endif // defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
}

static __host__ __device__ __forceinline__ uint8_t ggml_cuda_fp32_to_f8_e4m3(float x) {
#if defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    return __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
#elif !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__MUSA_ARCH__)
    // ggml_cuda_cast also runs on the host, where __float2int_rn is not available.
    return ggml_fp32_to_f8_e4m3(x);
#else
    const uint8_t sign = signbit(x) ? 0x80 : 0;
    x = fabsf(x);

    if (isnan(x)) {
        return sign | 0x7F;
    }
    if (x == 0.0f) {
        return sign;
    }
    if (isinf(x) || x >= 448.0f) {
        return sign | 0x7E;
    }
    if (x < 0.015625f) {
        return sign | (uint8_t) __float2int_rn(x * 512.0f);
    }

    int exp;
    const float mantissa = frexpf(x, &exp) * 2.0f;
    int encoded_exp = exp + 6;
    int encoded_man = __float2int_rn((mantissa - 1.0f) * 8.0f);
    if (encoded_man == 8) {
        encoded_man = 0;
        encoded_exp++;
    }
    if (encoded_exp > 15 || (encoded_exp == 15 && encoded_man > 6)) {
        return sign | 0x7E;
    }
    return sign | (uint8_t) (encoded_exp << 3) | (uint8_t) encoded_man;
#endif // defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
}

// 2 packed e4m3 codes in the low 16 bits.
static __device__ __forceinline__ float2 ggml_cuda_e4m3x2_to_fp32x2(uint32_t x2) {
#if defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (x2 & 0xFFFF), __NV_E4M3);
    return __half22float2(*reinterpret_cast<const __half2 *>(&h2));
#else
    return make_float2(ggml_cuda_f8_e4m3_to_fp32(x2 & 0xFF), ggml_cuda_f8_e4m3_to_fp32((x2 >> 8) & 0xFF));
#endif // defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
}

// Cooperatively load up to 8 contiguous 33-byte MXFP8 blocks (264 bytes) across 32 lanes.
// Lane l gets 8 E4M3 codes of block (l >> 2) at sub-chunk (l & 3) and its E8M0 scale; lanes past nb get 0 and e = 127.
static __device__ __forceinline__ void ggml_cuda_mxfp8_load_8blocks(
        const block_mxfp8_e4m3 * __restrict__ bx, const int nb, const int lane,
        uint2 & q2, uint8_t & e) {
    const int b = lane >> 2;
    const int s = lane & 3;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const uint8_t * base = (const uint8_t *) bx;
    const uintptr_t addr = (uintptr_t) base;
    if (nb == 8 && (addr & 3u) == 0u) {
        uint2 v0;
        uint2 tail_v1 = make_uint2(0u, 0u);
        if ((addr & 7u) == 0u) {
            const uint2 * raw = reinterpret_cast<const uint2 *>(base);
            v0 = raw[lane];
            if (lane == 31) {
                tail_v1 = raw[32];
            }
        } else {
            const uint32_t * raw4 = reinterpret_cast<const uint32_t *>(base);
            const uint32_t a4   = raw4[lane];
            const uint32_t b4   = raw4[lane + 32];
            const uint32_t tail = lane < 2 ? raw4[64 + lane] : 0u;
            const int idx = (lane & 15) * 2;
            const uint32_t ax  = __shfl_sync(0xFFFFFFFFu, a4, idx);
            const uint32_t ay  = __shfl_sync(0xFFFFFFFFu, a4, idx + 1);
            const uint32_t bx4 = __shfl_sync(0xFFFFFFFFu, b4, idx);
            const uint32_t by4 = __shfl_sync(0xFFFFFFFFu, b4, idx + 1);
            v0 = lane < 16 ? make_uint2(ax, ay) : make_uint2(bx4, by4);
            const uint32_t t0 = __shfl_sync(0xFFFFFFFFu, tail, 0);
            const uint32_t t1 = __shfl_sync(0xFFFFFFFFu, tail, 1);
            if (lane == 31) {
                tail_v1 = make_uint2(t0, t1);
            }
        }
        uint2 v1 = make_uint2(
            __shfl_down_sync(0xFFFFFFFFu, v0.x, 1),
            __shfl_down_sync(0xFFFFFFFFu, v0.y, 1));
        if (lane == 31) {
            v1 = tail_v1;
        }
        // Block b's payloads for lane = 4*b + s start at byte 33*b + 1 + 8*s = 8*lane + (b + 1).
        const int sh_b = b + 1;
        const uint32_t w0 = sh_b == 8 ? v1.x : (sh_b >= 4 ? v0.y : v0.x);
        const uint32_t w1 = sh_b == 8 ? v1.y : (sh_b >= 4 ? v1.x : v0.y);
        const uint32_t w2 = sh_b >= 4 ? v1.y : v1.x;
        const uint32_t bit_sh = (sh_b & 3) * 8;
        q2 = make_uint2(__funnelshift_r(w0, w1, bit_sh), __funnelshift_r(w1, w2, bit_sh));
        // Scale e[b] sits at byte 33*b = byte b of v0 in lane 4*b.
        const uint32_t ew = (b & 4) ? v0.y : v0.x;
        const uint32_t e_local = (ew >> ((b & 3) * 8)) & 0xFFu;
        e = (uint8_t) __shfl_sync(0xFFFFFFFFu, e_local, lane & ~3);
        return;
    }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (b < nb) {
        const block_mxfp8_e4m3 & blk = bx[b];
        ggml_cuda_memcpy_1<sizeof(q2), 1>(&q2, blk.qs + 8*s);
        e = blk.e;
    } else {
        q2 = make_uint2(0u, 0u);
        e = 127;
    }
}

static __device__ __forceinline__ uint8_t ggml_cuda_fp32_to_ue4m3(float x) {
#if defined(BLACKWELL_MMA_AVAILABLE) // This is used for NVFP4 subblock scale quantizations only
    if (!(x > 0.0f)) {
        return 0;
    }
    const __nv_fp8_e4m3 xf(x);
    return xf.__x;
#else
     GGML_UNUSED(x);
     NO_DEVICE_CODE; // Used only for NVFP4 Scales for Activations, only for Blackwell
     return 0;
#endif // defined(BLACKWELL_MMA_AVAILABLE)
}

__device__ __forceinline__ uint8_t ggml_cuda_float_to_fp4_e2m1(float x, float e) {
    const uint8_t sign_bit = (x < 0.0f) << 3;
    float         ax       = fabsf(x) * e;

    // Positive LUT
    static constexpr float pos_lut[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };

    int   best_i   = 0;
    float best_err = fabsf(ax - pos_lut[0]);

#pragma unroll
    for (int i = 1; i < 8; ++i) {
        const float err = fabsf(ax - pos_lut[i]);
        if (err < best_err) {
            best_err = err;
            best_i   = i;
        }
    }

    return static_cast<uint8_t>(best_i | sign_bit);
}
