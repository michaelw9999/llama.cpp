#pragma once

#include "common-math.cuh"

#include "mmq-config.cuh"
#include "mma.cuh"

using namespace ggml_cuda_mma;

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q4_0_q8_1(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I         = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);

    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int max_cpy     = ggml_cuda_get_max_cpy_bytes();
    constexpr int mcpy_int    = max_cpy / sizeof(int);
    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + MMQ_TILE_NE_K;
    const int   * y_qs = (const int   *) y + 4;
    const half2 * y_ds = (const half2 *) y;

// #pragma unroll
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
        const int k0 = k00 + k01;

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

#pragma unroll
            for (int i0 = 0; i0 < I; i0 += warp_size) {
                const int i = i0 + threadIdx.x;
                const int kyqs = QI8_1 * ((k01/2) / (QI8_1/2)) + (k01/2) % (QI8_1/2);

                int tmp0[4], tmp1[4];
#pragma unroll
                for (int l0 = 0; l0 < 4 / mcpy_int; ++l0) {
                    ggml_cuda_memcpy_1<max_cpy>(tmp0 + l0 * mcpy_int, &y_qs[j*MMQ_TILE_Y_K + kyqs + l0 * mcpy_int]);
                    ggml_cuda_memcpy_1<max_cpy>(tmp1 + l0 * mcpy_int, &y_qs[j*MMQ_TILE_Y_K + kyqs + QI4_0 + l0 * mcpy_int]);
                }

                int v[4];
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    v[l] = x_qs[i*sram_stride + k0/QR4_0 + l];
                }

                const float d4  = x_df[i*sram_stride + k0/(QR4_0*QI4_0)];
                const half2 ds8 = y_ds[j*MMQ_TILE_Y_K + k01/QI8_1];

                int sumi = 0;
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int vi0 = (v[l] >> 0) & 0x0F0F0F0F;
                    const int vi1 = (v[l] >> 4) & 0x0F0F0F0F;
                    sumi = ggml_cuda_dp4a(vi0, tmp0[l], sumi);
                    sumi = ggml_cuda_dp4a(vi1, tmp1[l], sumi);
                }

                const float2 ds8f = __half22float2(ds8);
                sum[j0/nwarps*I/warp_size + i0/warp_size] += d4 * (sumi * ds8f.x - 8.0f * ds8f.y);
            }
        }
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q4_1_q8_1(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I         = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);

    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int max_cpy     = ggml_cuda_get_max_cpy_bytes();
    constexpr int mcpy_int    = max_cpy / sizeof(int);
    const int   * x_qs = (const int   *) x;
    const half2 * x_dm = (const half2 *) x_qs + MMQ_TILE_NE_K;
    const int   * y_qs = (const int   *) y + 4;
    const half2 * y_ds = (const half2 *) y;

// #pragma unroll
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
        const int k0 = k00 + k01;

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

#pragma unroll
            for (int i0 = 0; i0 < I; i0 += warp_size) {
                const int i = i0 + threadIdx.x;
                const int kyqs = QI8_1 * ((k01/2) / (QI8_1/2)) + (k01/2) % (QI8_1/2);

                int tmp0[4], tmp1[4];
#pragma unroll
                for (int l0 = 0; l0 < 4 / mcpy_int; ++l0) {
                    ggml_cuda_memcpy_1<max_cpy>(tmp0 + l0 * mcpy_int, &y_qs[j*MMQ_TILE_Y_K + kyqs + l0 * mcpy_int]);
                    ggml_cuda_memcpy_1<max_cpy>(tmp1 + l0 * mcpy_int, &y_qs[j*MMQ_TILE_Y_K + kyqs + QI4_1 + l0 * mcpy_int]);
                }

                int v[4];
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    v[l] = x_qs[i*sram_stride + k0/QR4_1 + l];
                }

                const half2 dm4 = x_dm[i*sram_stride + k0/(QR4_1*QI4_1)];
                const half2 ds8 = y_ds[j*MMQ_TILE_Y_K + k01/QI8_1];

                int sumi = 0;
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int vi0 = (v[l] >> 0) & 0x0F0F0F0F;
                    const int vi1 = (v[l] >> 4) & 0x0F0F0F0F;
                    sumi = ggml_cuda_dp4a(vi0, tmp0[l], sumi);
                    sumi = ggml_cuda_dp4a(vi1, tmp1[l], sumi);
                }

#ifdef FAST_FP16_AVAILABLE
                const float2 tmp = __half22float2(__hmul2(dm4, ds8));
                const float d4d8 = tmp.x;
                const float m4s8 = tmp.y;
#else
                const float2 dm4f = __half22float2(dm4);
                const float2 ds8f = __half22float2(ds8);
                const float d4d8 = dm4f.x * ds8f.x;
                const float m4s8 = dm4f.y * ds8f.y;
#endif // FAST_FP16_AVAILABLE

                sum[j0/nwarps*I/warp_size + i0/warp_size] += sumi * d4d8 + m4s8;
            }
        }
    }
}

template <ggml_type type, int J, bool fallback, mmq_q8_1_ds_layout ds_layout>
static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q8_0_q8_1(
    const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
#if defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    constexpr data_layout input_layout = get_input_data_layout();
    typedef tile<16,  8, int, input_layout>        tile_A;
    typedef tile<16,  8, int, input_layout>        tile_B;
    typedef tile<16, 16, int, DATA_LAYOUT_J_MAJOR> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, GGML_PREC_Q8);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J*MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + 2*MMQ_TILE_NE_K;
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;
    const half2 * y_ds = (const half2 *) y;

    const int i0 = (threadIdx.y / ntx) * rows_per_warp;

#if defined(RDNA3)
    // On RDNA3 a fully unrolled k01 loop at J == 32 needs 256 VGPRs and spills to scratch: keep it rolled for J >= 32.
    constexpr int k01_unroll = J < 32 ? MMQ_TILE_NE_K/QI8_0 : 1;
#pragma unroll k01_unroll
#endif // defined(RDNA3)
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
        const int k0 = k00 + k01;

        tile_A A[ntx];
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
            load_ldmatrix(A[n], x_qs + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);
        }

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
            tile_B B;
            load_ldmatrix(B, y_qs + j0*MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K);

            float dB;
            const int j = j0 + tile_C::get_j(0);
            if (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
                dB = y_df[j*MMQ_TILE_Y_K + k01/QI8_1];
            } else {
                dB = __low2float(y_ds[j*MMQ_TILE_Y_K + k01/QI8_1]);
            }

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C;
                mma(C, A[n], B);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    const int i = i0 + n*tile_A::I + tile_C::get_i(l);
                    const float dA = x_df[i*sram_stride + k0/QI8_0];
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += C.x[l]*dA*dB;
                }
            }
        }
    }
#elif defined(TURING_MMA_AVAILABLE)
    typedef tile<16, 8, int> tile_A;
    typedef tile< 8, 8, int> tile_B;
    typedef tile<16, 8, int> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, GGML_PREC_Q8);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J*MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + 2*MMQ_TILE_NE_K;
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;
    const half2 * y_ds = (const half2 *) y;

    tile_A A[ntx][MMQ_TILE_NE_K/QI8_0];
    float dA[ntx][tile_C::ne/2][MMQ_TILE_NE_K/QI8_0];

    const int i0 = (threadIdx.y/ntx)*rows_per_warp;

#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
            const int k0 = k00 + k01;

            load_ldmatrix(A[n][k01/QI8_0], x_qs + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);
        }

#pragma unroll
        for (int l = 0; l < tile_C::ne/2; ++l) {
            const int i = i0 + n*tile_A::I + tile_C::get_i(2*l);

#pragma unroll
            for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
                const int k0 = k00 + k01;

                dA[n][l][k01/QI8_0] = x_df[i*sram_stride + k0/QI8_0];
            }
        }
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
            tile_B B;
            float dB[tile_C::ne/2];

            load_generic(B, y_qs + j0*MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K); // faster than load_ldmatrix

#pragma unroll
            for (int l = 0; l < tile_C::ne/2; ++l) {
                const int j = j0 + tile_C::get_j(l);

                if (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
                    dB[l] =             y_df[j*MMQ_TILE_Y_K + k01/QI8_1];
                } else {
                    dB[l] = __low2float(y_ds[j*MMQ_TILE_Y_K + k01/QI8_1]);
                }
            }

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C;
                mma(C, A[n][k01/QI8_0], B);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += C.x[l]*dA[n][l/2][k01/QI8_0]*dB[l%2];
                }
            }
        }
    }
#else
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I         = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);

    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int padding     = ggml_cuda_mmq_get_sram_padding(ggml_cuda_mmq_get_sram_layout(type, J, fallback, GGML_PREC_Q8));
    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + 2*MMQ_TILE_NE_K + (padding == 1 ? 0 : (threadIdx.x / 8) % 4);
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;

// #pragma unroll
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

#pragma unroll
            for (int i0 = 0; i0 < I; i0 += warp_size) {
                const int i = i0 + threadIdx.x;

                if constexpr (padding == 1) {
                    int sumi = 0;
#pragma unroll
                    for (int k2 = 0; k2 < QI8_0; ++k2) {
                        sumi = ggml_cuda_dp4a(
                            x_qs[i*sram_stride  +  k00 + k01 + k2],
                            y_qs[j*MMQ_TILE_Y_K + (k00 + k01 + k2) % MMQ_TILE_NE_K],
                            sumi);
                    }

                    sum[j0/nwarps*I/warp_size + i0/warp_size] += sumi
                        * x_df[i*sram_stride  +  (k00 + k01)/QI8_0]
                        * y_df[j*MMQ_TILE_Y_K + ((k00 + k01)/QI8_1) % (MMQ_TILE_NE_K/QI8_1)];
                } else {
                    int sumi = 0;
#pragma unroll
                    for (int k02 = 0; k02 < QI8_0; k02 += 4) {
                        const int k0 = k00 + k01 + k02;

                        int u[4];
                        int v[4];
                        ggml_cuda_memcpy_1<16>(u, x_qs + i*sram_stride  + k0);
                        ggml_cuda_memcpy_1<16>(v, y_qs + j*MMQ_TILE_Y_K + k0 % MMQ_TILE_NE_K);
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            sumi = ggml_cuda_dp4a(u[l], v[l], sumi);
                        }
                    }
                    const int k0 = k00 + k01;
                    sum[j0/nwarps*I/warp_size + i0/warp_size] += sumi * x_df[i*sram_stride + k0/QI8_0] * y_df[j*MMQ_TILE_Y_K + (k0/QI8_1) % (MMQ_TILE_NE_K/QI8_1)];
                }
            }
        }
    }
#endif // defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
}


template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q8_1_q8_1(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
#if defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    constexpr data_layout input_layout = get_input_data_layout();
    typedef tile<16,  8, int, input_layout>        tile_A;
    typedef tile<16,  8, int, input_layout>        tile_B;
    typedef tile<16, 16, int, DATA_LAYOUT_J_MAJOR> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, GGML_PREC_Q8);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J*MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const half2 * x_dm = (const half2 *) x_qs + 2*MMQ_TILE_NE_K;
    const int   * y_qs = (const int   *) y + 4;
    const half2 * y_dm = (const half2 *) y;

    const int i0 = (threadIdx.y / ntx) * rows_per_warp;

    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
        const int k0 = k00 + k01;

        tile_A A[ntx];
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
            load_ldmatrix(A[n], x_qs + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);
        }

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
            tile_B B;
            load_ldmatrix(B, y_qs + j0*MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K);

            const int j = j0 + tile_C::get_j(0);
            const float2 dsB = __half22float2(y_dm[j*MMQ_TILE_Y_K + k01/QI8_1]);

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C;
                mma(C, A[n], B);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    const int i = i0 + n*tile_A::I + tile_C::get_i(l);
                    float2 dmA = __half22float2(x_dm[i*sram_stride + k0/QI8_1]);
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += dmA.x*dsB.x*C.x[l];
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += dmA.y*dsB.y;
                }
            }
        }
    }
#elif defined(TURING_MMA_AVAILABLE)
    typedef tile<16,  8, int> tile_A;
    typedef tile< 8,  8, int> tile_B;
    typedef tile<16,  8, int> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, GGML_PREC_Q8);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J*MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const half2 * x_dm = (const half2 *) x_qs + 2*MMQ_TILE_NE_K;
    const int   * y_qs = (const int   *) y + 4;
    const half2 * y_dm = (const half2 *) y;

    tile_A   A[ntx][MMQ_TILE_NE_K/QI8_1];
    float2 dmA[ntx][tile_C::ne/2][MMQ_TILE_NE_K/QI8_1];

    const int i0 = (threadIdx.y/ntx)*rows_per_warp;

#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
            const int k0 = k00 + k01;

            load_ldmatrix(A[n][k01/QI8_1], x_qs + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);
        }

#pragma unroll
        for (int l = 0; l < tile_C::ne/2; ++l) {
            const int i = i0 + n*tile_A::I + tile_C::get_i(2*l);

#pragma unroll
            for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
                const int k0 = k00 + k01;

                dmA[n][l][k01/QI8_1] = __half22float2(x_dm[i*sram_stride + k0/QI8_1]);
            }
        }
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
            tile_B   B;
            float2 dsB[tile_C::ne/2];

            load_generic(B, y_qs + j0*MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K); // faster than load_ldmatrix

#pragma unroll
            for (int l = 0; l < tile_C::ne/2; ++l) {
                const int j = j0 + tile_C::get_j(l);

                dsB[l] = __half22float2(y_dm[j*MMQ_TILE_Y_K + k01/QI8_1]);
            }

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C;
                mma(C, A[n][k01/QI8_1], B);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += dmA[n][l/2][k01/QI8_1].x*dsB[l%2].x*C.x[l];
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += dmA[n][l/2][k01/QI8_1].y*dsB[l%2].y;
                }
            }
        }
    }
#else
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int padding     = ggml_cuda_mmq_get_sram_padding(ggml_cuda_mmq_get_sram_layout(type, J, fallback, GGML_PREC_Q8));

    const int   * x_qs = (const int   *) x;
    const half2 * x_dm = (const half2 *) x_qs + 2*MMQ_TILE_NE_K + (padding == 1 ? 0 : (threadIdx.x / 8) % 4);
    const int   * y_qs = (const int   *) y + 4;
    const half2 * y_ds = (const half2 *) y;

// #pragma unroll
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

#pragma unroll
            for (int i0 = 0; i0 < I; i0 += warp_size) {
                const int i = i0 + threadIdx.x;

                int sumi = 0;
                if constexpr (padding == 1) {
#pragma unroll
                    for (int k2 = 0; k2 < QI8_1; ++k2) {
                        sumi = ggml_cuda_dp4a(
                            x_qs[i*sram_stride  +  k00 + k01 + k2],
                            y_qs[j*MMQ_TILE_Y_K + (k00 + k01 + k2) % MMQ_TILE_NE_K],
                            sumi);
                    }
                } else {
#pragma unroll
                    for (int k02 = 0; k02 < QI8_1; k02 += 4) {
                        const int k0 = k00 + k01 + k02;

                        int u[4];
                        int v[4];
                        ggml_cuda_memcpy_1<16>(u, x_qs + i*sram_stride  + k0);
                        ggml_cuda_memcpy_1<16>(v, y_qs + j*MMQ_TILE_Y_K + k0 % MMQ_TILE_NE_K);
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            sumi = ggml_cuda_dp4a(u[l], v[l], sumi);
                        }
                    }
                }

                const int k0 = k00 + k01;
                const half2 dm = x_dm[i*sram_stride  + k0/QI8_1];
                const half2 ds = y_ds[j*MMQ_TILE_Y_K + k01/QI8_1];
#ifdef FAST_FP16_AVAILABLE
                const float2 tmp = __half22float2(__hmul2(dm, ds));
                const float d8d8 = tmp.x;
                const float m8s8 = tmp.y;
#else
                const float2 dmf = __half22float2(dm);
                const float2 dsf = __half22float2(ds);
                const float d8d8 = dmf.x * dsf.x;
                const float m8s8 = dmf.y * dsf.y;
#endif // FAST_FP16_AVAILABLE
                sum[j0/nwarps*I/warp_size + i0/warp_size] += sumi*d8d8 + m8s8;
            }
        }
    }
#endif // defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
}

// Used for Q3_K, IQ2_S, and IQ2_XS:
template <ggml_type type, int J, bool fallback, ggml_prec prec_src1> static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q8_0_16_q8_1(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
#if defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    constexpr data_layout input_layout = get_input_data_layout();
    typedef tile<16,  4, int, input_layout>        tile_A;
    typedef tile<16,  4, int, input_layout>        tile_B;
    typedef tile<16, 16, int, DATA_LAYOUT_J_MAJOR> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback, prec_src1);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, prec_src1);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J*MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + MMQ_TILE_NE_K*2;
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;

    const int i0 = (threadIdx.y / ntx) * rows_per_warp;

    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 4) {
        const int k0 = k00 + k01;

        tile_A A[ntx];
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
            load_ldmatrix(A[n], x_qs + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);
        }

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
            tile_B B;
            load_ldmatrix(B, y_qs + j0*MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K);

            const int j = j0 + tile_C::get_j(0);
            const float dB = y_df[j*MMQ_TILE_Y_K + k01/QI8_1];

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C;
                mma(C, A[n], B);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    const int i = i0 + n*tile_C::I + tile_C::get_i(l);
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += C.x[l] * x_df[i*sram_stride + k0/4] * dB;
                }
            }
        }
    }
#elif defined(TURING_MMA_AVAILABLE)

    typedef tile<16, 4, int> tile_A;
    typedef tile<16, 8, int> tile_A_8;
    typedef tile< 8, 4, int> tile_B;
    typedef tile<16, 8, int> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback, prec_src1);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, prec_src1);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J*MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + MMQ_TILE_NE_K*2;
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;

    const int i0 = (threadIdx.y / ntx) * (ntx*tile_A::I);

    tile_A  A[ntx][8];
    float  dA[ntx][tile_C::ne/2][8];

#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 8) {
            const int k0 = k00 + k01;

            load_ldmatrix(((tile_A_8 *) A[n])[k01/8], x_qs + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);
        }

#pragma unroll
        for (int l = 0; l < tile_C::ne/2; ++l) {
            const int i = i0 + n*tile_C::I + tile_C::get_i(2*l);

#pragma unroll
            for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 4) {
                const int k0 = k00 + k01;

                dA[n][l][k01/4] = x_df[i*sram_stride + k0/4];
            }
        }
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
            tile_B B[2];
            float dB[tile_C::ne/2];

            // Here load_generic is faster than load_ldmatrix.
            load_generic(B[0], y_qs + j0*MMQ_TILE_Y_K + (k01 + 0),         MMQ_TILE_Y_K);
            load_generic(B[1], y_qs + j0*MMQ_TILE_Y_K + (k01 + tile_B::J), MMQ_TILE_Y_K);

#pragma unroll
            for (int l = 0; l < tile_C::ne/2; ++l) {
                const int j = j0 + tile_C::get_j(l);

                dB[l] = y_df[j*MMQ_TILE_Y_K + k01/QI8_1];
            }

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C[2];
                mma(C[0], A[n][k01/4 + 0], B[0]);
                mma(C[1], A[n][k01/4 + 1], B[1]);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += dB[l%2]*(C[0].x[l]*dA[n][l/2][k01/4 + 0] + C[1].x[l]*dA[n][l/2][k01/4 + 1]);
                }
            }
        }
    }
#else
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int padding     = ggml_cuda_mmq_get_sram_padding(ggml_cuda_mmq_get_sram_layout(type, J, fallback, GGML_PREC_Q8));

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + 2*MMQ_TILE_NE_K + (padding == 1 ? 0 : (threadIdx.x / 8) % 4);
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;

// #pragma unroll
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
        const int k0 = k00 + k01;

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

#pragma unroll
            for (int i0 = 0; i0 < I; i0 += warp_size) {
                const int i = i0 + threadIdx.x;

                float sumf = 0.0f;
#pragma unroll
                for (int k02 = 0; k02 < QI8_0; k02 += QI8_0/2) {
                    int sumi = 0;
                    if constexpr (padding == 1) {
#pragma unroll
                        for (int l = 0; l < QI8_0/2; ++l) {
                            sumi = ggml_cuda_dp4a(
                                x_qs[i*sram_stride  + k0  + k02 + l],
                                y_qs[j*MMQ_TILE_Y_K + k01 + k02 + l],
                                sumi);
                        }
                    } else {
                        int u[4];
                        int v[4];
                        ggml_cuda_memcpy_1<16>(u, x_qs + i*sram_stride  + k0  + k02);
                        ggml_cuda_memcpy_1<16>(v, y_qs + j*MMQ_TILE_Y_K + k01 + k02);
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            sumi = ggml_cuda_dp4a(u[l], v[l], sumi);
                        }
                    }
                    sumf += sumi * x_df[i*sram_stride + (k0 + k02)/(QI8_0/2)];
                }
                sum[j0/nwarps*I/warp_size + i0/warp_size] += sumf * y_df[j*MMQ_TILE_Y_K + k01/QI8_1];
            }
        }
    }
#endif // AMD_MFMA_AVAILABLE || AMD_WMMA_AVAILABLE
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q6_K_q8_1(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
#if defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    constexpr data_layout input_layout = get_input_data_layout();
    typedef tile<16,  4, int, input_layout>        tile_A;
    typedef tile<16,  4, int, input_layout>        tile_B;
    typedef tile<16, 16, int, DATA_LAYOUT_J_MAJOR> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, GGML_PREC_Q8);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J*MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + MMQ_TILE_NE_K*2;
    const int   * x_sc = (const int   *) x_df + MMQ_TILE_NE_K/QI6_K;
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;

    const int i0 = (threadIdx.y / ntx) * rows_per_warp;

    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 4) {
        const int k0 = k00 + k01;

        tile_A A[ntx];
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
            load_ldmatrix(A[n], x_qs + (i0 + n*tile_A::I)*sram_stride + k0, sram_stride);
        }

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
            tile_B B;
            load_ldmatrix(B, y_qs + j0*MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K);

            const int j = j0 + tile_C::get_j(0);
            const float dB = y_df[j*MMQ_TILE_Y_K + k01/QI8_1];

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C;
                mma(C, A[n], B);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    const int i = i0 + n*tile_C::I + tile_C::get_i(l);
                    const int8_t * sc = (const int8_t *) (x_sc + i*sram_stride + k00/16);
                    sum[(j0/tile_C::J + n)*tile_C::ne + l] += C.x[l] * sc[k01/4] * x_df[i*sram_stride] * dB;
                }
            }
        }
    }
#elif defined(TURING_MMA_AVAILABLE)

    typedef tile<16, 4, int> tile_A;
    typedef tile< 8, 4, int> tile_B;
    typedef tile<16, 8, int> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, GGML_PREC_Q8);
    constexpr int ntx           = rows_per_warp/tile_C::I; // Number of x minitiles per warp.

    y += (threadIdx.y % ntx) * (tile_C::J*MMQ_TILE_Y_K);

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + MMQ_TILE_NE_K*2;
    const int   * x_sc = (const int   *) x_df + MMQ_TILE_NE_K/QI6_K;
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;

    const int i0 = (threadIdx.y / ntx) * (ntx*tile_A::I);

    tile_A   A[ntx][8];
    int    scA[ntx][tile_C::ne/2][8];
    float   dA[ntx][tile_C::ne/2];

#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 8) {
            const int k0 = k00 + k01;

            load_ldmatrix(A[n][k01/4 + 0], x_qs + (i0 + n*tile_A::I)*sram_stride + (k0 + 0),         sram_stride);
            load_ldmatrix(A[n][k01/4 + 1], x_qs + (i0 + n*tile_A::I)*sram_stride + (k0 + tile_A::J), sram_stride);
        }

#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 16) {
            const int k0 = k00 + k01;

#pragma unroll
            for (int l = 0; l < tile_C::ne/2; ++l) {
                const int i = i0 + n*tile_C::I + tile_C::get_i(2*l);

                const int      sc_packed = x_sc[i*sram_stride + k0/16];
                const int8_t * sc        = (const int8_t *) &sc_packed;

#pragma unroll
                for (int ksc = 0; ksc < sizeof(int); ++ksc) {
                    scA[n][l][k01/4 + ksc] = sc[ksc];
                }
            }
        }

#pragma unroll
        for (int l = 0; l < tile_C::ne/2; ++l) {
            const int i = i0 + n*tile_C::I + tile_C::get_i(2*l);

            dA[n][l] = x_df[i*sram_stride];
        }
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx*tile_C::J) {
        float tmp[ntx][tile_C::ne] = {{0.0f}};

#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 8) {
            tile_B B[2];
            float dB[tile_C::ne/2];

            // Here load_generic is faster than load_ldmatrix.
            load_generic(B[0], y_qs + j0*MMQ_TILE_Y_K + 0         + k01, MMQ_TILE_Y_K);
            load_generic(B[1], y_qs + j0*MMQ_TILE_Y_K + tile_B::J + k01, MMQ_TILE_Y_K);

#pragma unroll
            for (int l = 0; l < tile_C::ne/2; ++l) {
                const int j = j0 + tile_C::get_j(l);

                dB[l] = y_df[j*MMQ_TILE_Y_K + k01/QI8_1];
            }

#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C[2];
                mma(C[0], A[n][k01/4 + 0], B[0]);
                mma(C[1], A[n][k01/4 + 1], B[1]);

#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    tmp[n][l] += (C[0].x[l]*scA[n][l/2][k01/4 + 0] + C[1].x[l]*scA[n][l/2][k01/4 + 1])*dB[l%2];
                }
            }
        }

#pragma unroll
        for (int n = 0; n < ntx; ++n) {
#pragma unroll
            for (int l = 0; l < tile_C::ne; ++l) {
                sum[(j0/tile_C::J + n)*tile_C::ne + l] += tmp[n][l]*dA[n][l/2];
            }
        }
    }
#else
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int padding     = ggml_cuda_mmq_get_sram_padding(ggml_cuda_mmq_get_sram_layout(type, J, fallback, GGML_PREC_Q8));

    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) (x_qs + 2*MMQ_TILE_NE_K) + (padding == 1 ? 0 : (threadIdx.x / 8) % 4);
    const int   * x_sc = (const int   *) (x_qs + 2*MMQ_TILE_NE_K + MMQ_TILE_NE_K/QI6_K) + (padding == 1 ? 0 : (threadIdx.x / 8) % 4);
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;

// #pragma unroll
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 2*QI8_1) {
        const int k0 = k00 + k01;

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

#pragma unroll
            for (int i0 = 0; i0 < I; i0 += warp_size) {
                const int i = i0 + threadIdx.x;

                const int sc_packed = x_sc[i*sram_stride + k0/16];
                const int8_t * sc_reg = (const int8_t *) &sc_packed;

                float sumf_d = 0.0f;
#pragma unroll
                for (int k02 = 0; k02 < 2*QI8_1; k02 += 8) {
                    int sumi_d[2] = {0, 0};
                    if constexpr (padding == 1) {
#pragma unroll
                        for (int s = 0; s < 2; ++s) {
#pragma unroll
                            for (int l = 0; l < 4; ++l) {
                                sumi_d[s] = ggml_cuda_dp4a(
                                    x_qs[i*sram_stride  + k0  + k02 + 4*s + l],
                                    y_qs[j*MMQ_TILE_Y_K + k01 + k02 + 4*s + l],
                                    sumi_d[s]);
                            }
                        }
                    } else {
#pragma unroll
                        for (int s = 0; s < 2; ++s) {
                            int u[4];
                            int v[4];
                            ggml_cuda_memcpy_1<16>(u, x_qs + i*sram_stride  + k0  + k02 + 4*s);
                            ggml_cuda_memcpy_1<16>(v, y_qs + j*MMQ_TILE_Y_K + k01 + k02 + 4*s);
#pragma unroll
                            for (int l = 0; l < 4; ++l) {
                                sumi_d[s] = ggml_cuda_dp4a(u[l], v[l], sumi_d[s]);
                            }
                        }
                    }
                    sumf_d += y_df[j*MMQ_TILE_Y_K + (k01 + k02)/QI8_1] * (sc_reg[k02/4 + 0]*sumi_d[0] + sc_reg[k02/4 + 1]*sumi_d[1]);
                }
                sum[j0/nwarps*I/warp_size + i0/warp_size] += x_df[i*sram_stride] * sumf_d;
            }
        }
    }
#endif // AMD_MFMA_AVAILABLE || AMD_WMMA_AVAILABLE
}

// ---------------------------------------------------------------------------------------------

// Shared MMA kernel for MXFP4 and NVFP4 on Blackwell.
// Both quantizations encode values as e2m1 (FP4) and produce one uint32 scale per
// m16n8k64 MMA call; only the PTX kind (scale_vec::2X ue8m0 vs scale_vec::4X ue4m3)
// and the per-type stride constant differ.
template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_fp4_fp4(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {

    typedef tile<16, 8, int>   tile_A;
    typedef tile<8,  8, int>   tile_B;
    typedef tile<16, 8, float> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q4);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, GGML_PREC_Q4);
    constexpr int ntx           = rows_per_warp / tile_C::I;
    constexpr int nfrags        = MMQ_TILE_NE_K / tile_A::J;

    y += (threadIdx.y % ntx) * (tile_C::J * MMQ_TILE_Y_K);

    const int *      x_qs = (const int *) x;
    const uint32_t * x_sc = (const uint32_t *) (x_qs + 2 * MMQ_TILE_NE_K);
    const int *      y_qs = (const int *) y + 4;
    const uint32_t * y_sc = (const uint32_t *) y;

    // 2 threads per quad supply the packed scale register to the block_scale MMA,
    // see https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-block-scaling
    const int tidx_A = threadIdx.x / 4 + (threadIdx.x % 2) * 8;
    const int tidx_B = threadIdx.x / 4;
    const int i0     = (threadIdx.y / ntx) * rows_per_warp;

    tile_A   A[ntx][nfrags];
    uint32_t scaleA[ntx][nfrags];

#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int frag = 0; frag < nfrags; ++frag) {
            const int k0 = k00 + frag * tile_A::J;
            load_ldmatrix(A[n][frag], x_qs + (i0 + n * tile_A::I) * sram_stride + k0, sram_stride);
            scaleA[n][frag] = x_sc[(i0 + n * tile_A::I + tidx_A) * sram_stride + k0 / tile_A::J];
        }
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx * tile_C::J) {
        tile_B   B[nfrags];
        uint32_t scaleB[nfrags];

#pragma unroll
        for (int frag = 0; frag < nfrags; ++frag) {
            const int k0 = frag * tile_B::J;
            load_generic(B[frag], y_qs + j0 * MMQ_TILE_Y_K + k0, MMQ_TILE_Y_K);
            scaleB[frag] = y_sc[(j0 + tidx_B) * MMQ_TILE_Y_K + frag];
        }

#pragma unroll
        for (int n = 0; n < ntx; ++n) {
            // accumulate in place into the output sum array
            tile_C & C = *reinterpret_cast<tile_C *>(sum + (j0 / tile_C::J + n) * tile_C::ne);
#pragma unroll
            for (int frag = 0; frag < nfrags; ++frag) {
                mma_block_scaled_fp4<type>(C, A[n][frag], B[frag], scaleA[n][frag], scaleB[frag]);
            }
        }
    }
}

// Both microscaled weight formats consume the same two activation terms.
template <ggml_type type, int J, int ntx, int nfrags>
static __device__ __forceinline__ void ggml_cuda_mmq_dot_fp8_terms(
        const tile<16, 8, int> (&A)[ntx][nfrags], const uint32_t (&scaleA)[ntx][nfrags],
        const int * __restrict__ y, float * __restrict__ sum) {
    typedef tile<8,  8, int>   tile_B;
    typedef tile<16, 8, float> tile_C;
    const int tidx_B = threadIdx.x / 4;
    y += (threadIdx.y % ntx) * (tile_C::J * MMQ_TILE_Y_K);

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx * tile_C::J) {
#pragma unroll
        for (int term = 0; term < 2; ++term) {
            const int *      y_t  = y + term * J * MMQ_TILE_Y_K;
            const int *      y_qs = y_t + 4;
            const uint32_t * y_sc = (const uint32_t *) y_t;

#pragma unroll
            for (int frag = 0; frag < nfrags; ++frag) {
                const int k0 = frag * tile_B::J;
                tile_B B;
                load_generic(B, y_qs + j0 * MMQ_TILE_Y_K + k0, MMQ_TILE_Y_K);
                const uint32_t scaleB = y_sc[(j0 + tidx_B) * MMQ_TILE_Y_K + frag];
#pragma unroll
                for (int n = 0; n < ntx; ++n) {
                    tile_C & C = *reinterpret_cast<tile_C *>(sum + (j0 / tile_C::J + n) * tile_C::ne);
                    if constexpr (type == GGML_TYPE_MXFP6_E2M3) {
                        mma_block_scaled_mxfp6_e2m3_fp8_e4m3(C, A[n][frag], B, scaleA[n][frag], scaleB);
                    } else {
                        mma_block_scaled_mxfp8(C, A[n][frag], B, scaleA[n][frag], scaleB);
                    }
                }
            }
        }
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_mxfp8_mma(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {

    typedef tile<16, 8, int>   tile_A;
    typedef tile<16, 8, float> tile_C;

    constexpr int sram_stride   = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, GGML_PREC_Q8);
    constexpr int ntx           = rows_per_warp / tile_C::I;
    constexpr int nfrags        = MMQ_TILE_NE_K / tile_A::J;

    const int *      x_qs = x;
    const uint32_t * x_sc = (const uint32_t *) (x_qs + 2 * MMQ_TILE_NE_K);

    const int tidx_A = threadIdx.x / 4 + (threadIdx.x % 2) * 8;
    const int i0     = (threadIdx.y / ntx) * rows_per_warp;

    tile_A   A[ntx][nfrags];
    uint32_t scaleA[ntx][nfrags];

#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int frag = 0; frag < nfrags; ++frag) {
            const int k0 = k00 + frag * tile_A::J;
            load_ldmatrix(A[n][frag], x_qs + (i0 + n * tile_A::I) * sram_stride + k0, sram_stride);
            scaleA[n][frag] = x_sc[(i0 + n * tile_A::I + tidx_A) * sram_stride + k0 / tile_A::J];
        }
    }

    ggml_cuda_mmq_dot_fp8_terms<type, J>(A, scaleA, y, sum);
}

#ifdef BLACKWELL_MMA_AVAILABLE
// Type 50 already stores 16x32 MMA fragments. Do not expand them to a second shared tile.
template <int J, bool fallback, bool has_fusion>
static __device__ __forceinline__ void ggml_cuda_mmq_accumulate_mxfp6(
        const char * x, const char * gate, const int offset, const int stride, const int i_max,
        const int * y, const int ncols, const int k_begin, const int k_end, int * stages, float * sum) {
    constexpr ggml_type type = GGML_TYPE_MXFP6_E2M3;
    constexpr int ntx = ggml_cuda_mmq_get_rows_per_warp(type, J, fallback, GGML_PREC_Q8) / 16;
    constexpr int threads = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8);
    constexpr int nfrag = QK8_1_MMQ / QK_MXFP6_E2M3;
    constexpr int words = J*MMQ_TILE_Y_K;
    static_assert(nfrag == 4 && MMQ_ITER_K == 2*QK8_1_MMQ);
    const int tid = threadIdx.y*32 + threadIdx.x;
    const int lane = threadIdx.x;
    const auto * up = reinterpret_cast<const tile_mxfp6_frag *>(x + MXFP6_HEADER_OFFSET);
    const auto * other = has_fusion ? reinterpret_cast<const tile_mxfp6_frag *>(gate + MXFP6_HEADER_OFFSET) : up;
    const auto prefetch = [&](int k, int stage) {
        const int * src = y + (int64_t)(k/nfrag)*2*ncols*MMQ_TILE_Y_K;
        const unsigned dst = ggml_cuda_cvta_generic_to_shared(stages + 2*stage*words);
#pragma unroll
        for (int l = 0; l < words/4; l += threads) {
            const int j = tid + l;
            if (j < words/4) {
                cp_async_cg_16<0>(dst + 16*j, src + 4*j);
                cp_async_cg_16<0>(dst + 16*j + 4*words, src + ncols*MMQ_TILE_Y_K + 4*j);
            }
        }
        cp_async_commit_group();
    };
    if (k_begin >= k_end) {
        return;
    }
    prefetch(k_begin, 0);
    int stage = 0;
    for (int k = k_begin; k < k_end; k += nfrag, stage ^= 1) {
        const bool more = k + nfrag < k_end;
        if (more) {
            prefetch(k + nfrag, stage ^ 1);
        }
        tile<16, 8, int> A[ntx][nfrag];
        uint32_t scaleA[ntx][nfrag];
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
            const int group = (threadIdx.y / ntx)*ntx + n;
            const int row = (lane >> 2) + (has_fusion && (group & 1) ? 8 : 0);
            const int hi = has_fusion ? row : row + 8;
            const int pack = lane & 3;
#pragma unroll
            for (int f = 0; f < nfrag; ++f) {
                const int idx = offset + (has_fusion ? group/2 : group)*stride + k + f;
                if ((fallback && group*16 > i_max) || k + f >= k_end) {
                    A[n][f] = {};
                    scaleA[n][f] = 127;
                    continue;
                }
                A[n][f].x[0] = ggml_cuda_mxfp6_e2m3_frag_codes_to_lanes(up[idx], row, pack);
                A[n][f].x[1] = ggml_cuda_mxfp6_e2m3_frag_codes_to_lanes(other[idx], hi, pack);
                A[n][f].x[2] = ggml_cuda_mxfp6_e2m3_frag_codes_to_lanes(up[idx], row, pack + 4);
                A[n][f].x[3] = ggml_cuda_mxfp6_e2m3_frag_codes_to_lanes(other[idx], hi, pack + 4);
                scaleA[n][f] = has_fusion ? (pack == 1 ? other[idx] : up[idx]).scale[(lane & ~3) + (row >> 3)] : up[idx].scale[lane];
            }
        }
        if (more) {
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();
        ggml_cuda_mmq_dot_fp8_terms<type, J>(A, scaleA, stages + 2*stage*words, sum);
        __syncthreads();
    }
}
#endif

#if defined(BLACKWELL_MMA_AVAILABLE)
static __device__ __forceinline__ void ggml_cuda_mmq_load_mxfp6_e2m3_tileB(
        tile<8, 8, int> & t, uint32_t & scale, const block_mxfp6_e2m3_mmq * __restrict__ y_blocks_j) {
    const int lane = int(threadIdx.x) & 31;
    const int col  = lane >> 2;
    const int tid  = lane & 3;
    const block_mxfp6_e2m3_mmq & block = y_blocks_j[col];
    int * tx = (int *) t.x;

    tx[0] = (int) block.qs_u32[tid + 0];
    tx[1] = (int) block.qs_u32[tid + 4];

    const uint32_t sc = tid == 0 ? block.e : 0;
    scale = __shfl_sync(0xFFFFFFFFu, sc, lane & ~3);
}

template <int J, bool fallback, bool has_fusion, int k_blocks>
static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_mxfp6_e2m3(
        const tile_mxfp6_frag * __restrict__ x_blocks, const tile_mxfp6_frag * __restrict__ gate_blocks, const int stride_row_x,
        const block_mxfp6_e2m3_mmq * __restrict__ y, const int ncols_y,
        float * __restrict__ sum, const int i_max, const float weight_scale, const float gate_scale) {
    static_assert(k_blocks >= 1 && k_blocks <= 3, "MXFP6 MMQ path consumes one to three adjacent blocks");

    typedef tile<8,  8, int>   tile_B;
    typedef tile<16, 8, float> tile_C;

    constexpr int nwarps        = ggml_cuda_mmq_get_nthreads(GGML_TYPE_MXFP6_E2M3, J, fallback, GGML_PREC_Q8) / ggml_cuda_get_physical_warp_size();
    constexpr int I             = ggml_cuda_mmq_get_I(GGML_TYPE_MXFP6_E2M3, J, fallback, GGML_PREC_Q8);
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(GGML_TYPE_MXFP6_E2M3, J, fallback, GGML_PREC_Q8);
    constexpr int ntx           = rows_per_warp / tile_C::I;
    constexpr int rows_per_slab = nwarps * tile_C::I;
    constexpr int groups_per_slab = J / tile_C::J;

    const int ty = threadIdx.y;
    const int ty_ntx_mod = ty % ntx;
    const int ty_ntx_div = ty / ntx;
    const block_mxfp6_e2m3_mmq * __restrict__ y_blocks = y + ty_ntx_mod * tile_C::J;

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx * tile_C::J) {
        const block_mxfp6_e2m3_mmq * __restrict__ y_blocks_j = y_blocks + j0;
        tile_B B[k_blocks];
        uint32_t scaleB[k_blocks];

#pragma unroll
        for (int g = 0; g < k_blocks; ++g) {
            ggml_cuda_mmq_load_mxfp6_e2m3_tileB(B[g], scaleB[g], y_blocks_j + ncols_y*g);
        }

#pragma unroll
        for (int slab_row0 = 0; slab_row0 < I; slab_row0 += rows_per_slab) {
            const int i0 = slab_row0 + ty_ntx_div * rows_per_warp;
            const int sum_j = slab_row0 / rows_per_slab * groups_per_slab + j0 / tile_C::J;
#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C = {};
                const int row_base = i0 + n * tile_C::I;

#pragma unroll
                for (int g = 0; g < k_blocks; ++g) {
                    mma_block_scaled_mxfp6_e2m3<fallback, has_fusion>(C, x_blocks, gate_blocks, stride_row_x, row_base, g, i_max, B[g], scaleB[g]);
                }

                float * __restrict__ sum_n = sum + (sum_j + n) * tile_C::ne;
#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    sum_n[l] += (has_fusion && l >= tile_C::ne/2 ? gate_scale : weight_scale) * C.x[l];
                }
            }
        }
    }
}

template <int J, bool fallback, bool has_fusion, int nsum>
static __device__ __forceinline__ void ggml_cuda_mmq_accumulate_mxfp6_e2m3(
        const char * __restrict__ x, const char * __restrict__ gate, const int offset_x, const int * __restrict__ y,
        const int stride_row_x, const int ncols_y, const int tile_x_max_i,
        const int kb0_start, const int kb0_stop, const float * input_scale_ptr, float (&sum)[nsum]) {
    const block_mxfp6_e2m3_mmq * __restrict__ y_mx = reinterpret_cast<const block_mxfp6_e2m3_mmq *>(y);
    const tensor_mxfp6 * __restrict__ x_tensor = (const tensor_mxfp6 *) x;
    float weight_scale = x_tensor->weight_scale;
    float input_scale  = *input_scale_ptr;
    weight_scale = weight_scale > 0.0f && isfinite(weight_scale) ? weight_scale : 1.0f;
    input_scale  = input_scale  > 0.0f && isfinite(input_scale) ? input_scale  : 1.0f;

    const tile_mxfp6_frag * __restrict__ x_blocks =
        (const tile_mxfp6_frag *) ((const char *) x_tensor + MXFP6_HEADER_OFFSET) + offset_x;

    const tile_mxfp6_frag * gate_blocks = nullptr;
    float gate_scale = 1.0f;
    if constexpr (has_fusion) {
        gate_blocks = (const tile_mxfp6_frag *) (gate + MXFP6_HEADER_OFFSET) + offset_x;
        const float scale = ((const tensor_mxfp6 *) gate)->weight_scale;
        gate_scale = scale > 0.0f && isfinite(scale) ? scale : 1.0f;
    }

    // One K256 scheduling unit holds eight independently scaled K32 operands.
    static_assert(MMQ_ITER_K == 8 * QK_MXFP6_E2M3, "MXFP6 requires eight K32 groups per iteration");
    const auto dot = [&](auto count, int k) {
        ggml_cuda_mmq_vec_dot_mxfp6_e2m3<J, fallback, has_fusion, decltype(count)::value>(
            x_blocks + k, has_fusion ? gate_blocks + k : nullptr, stride_row_x, y_mx + ncols_y*k,
            ncols_y, sum, tile_x_max_i, weight_scale, gate_scale);
    };
    int k = kb0_start;
    for (; k + 8 <= kb0_stop; k += 8) {
        dot(std::integral_constant<int, 3>{}, k);
        dot(std::integral_constant<int, 3>{}, k + 3);
        dot(std::integral_constant<int, 2>{}, k + 6);
    }
    for (; k + 3 <= kb0_stop; k += 3) {
        dot(std::integral_constant<int, 3>{}, k);
    }
    if (k + 1 < kb0_stop) {
        dot(std::integral_constant<int, 2>{}, k);
    } else if (k < kb0_stop) {
        dot(std::integral_constant<int, 1>{}, k);
    }

    if (input_scale != 1.0f) {
#pragma unroll
        for (int i = 0; i < nsum; ++i) {
            sum[i] *= input_scale;
        }
    }
}
#endif // BLACKWELL_MMA_AVAILABLE
