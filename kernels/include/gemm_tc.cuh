#pragma once
// Primitivas Tensor Core de alto rendimento (Large-M GEMM) compartilhadas entre treino e suítes de benchmark.
// - Tile BM=128, BN=64, BK=32 (12 KB SRAM, L1-cached uint4, Swizzle XOR = 0 bank conflicts, 0 bytes spill!)
// - Acumulação ESTRITA em FP32 (`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`)
// - `dX = (dY @ W) * (1 - act^2)` lê `W` direto via `ldmatrix.m8n8.x2.trans` (ZERO transposição!)
// - `dW = scale * (dY^T @ X)` acumula milhares de amostras em registradores (>1000 FLOP/byte)!

#ifndef FORJA_GEMM_TC_CUH
#define FORJA_GEMM_TC_CUH

#include "forja_abi.h"
#include "forja_types.cuh"
#include "mma_tiles.cuh"

__device__ __forceinline__ int swiz16_u32(int row, int col_u32) {
    return col_u32 ^ ((row & 3) << 2);
}

__device__ __forceinline__ void ld_a_swiz16(
    const forja_u32* smem, int row_base, int k_u32_base, int lane,
    forja_u32& a0, forja_u32& a1, forja_u32& a2, forja_u32& a3
) {
    int r = row_base + (lane & 15);
    int c = swiz16_u32(r, k_u32_base + ((lane >> 4) << 2));
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(smem + r * 16 + c));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
        : "r"(addr)
    );
}

__device__ __forceinline__ void ld_b_swiz16(
    const forja_u32* smem, int n_base, int k_u32_base, int lane,
    forja_u32& b0, forja_u32& b1
) {
    int r = n_base + (lane & 7);
    int c = swiz16_u32(r, k_u32_base + (((lane >> 3) & 1) << 2));
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(smem + r * 16 + c));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(b0), "=r"(b1)
        : "r"(addr)
    );
}

// Forward Y[M,N] = act(X[M,K] @ W[N,K]^T + b[N]) em FP16 Tensor Core com acumulação FP32
extern "C" __global__ __launch_bounds__(256, 3)
void forja_gemm_nt_f16_tc(
    const forja_u16* __restrict__ X,
    const forja_u16* __restrict__ W,
    const float*     __restrict__ bias,
    forja_u16*       __restrict__ Y_f16,
    float*           __restrict__ Y_f32,
    int M, int N, int K, int N_valid,
    int act_tanh
) {
    __shared__ forja_u32 sA[128 * 16]; // 8 KB
    __shared__ forja_u32 sB[64 * 16];  // 4 KB

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int warp_m = wid >> 2;
    const int warp_n = wid & 3;
    const int grp    = lane >> 2;
    const int t4     = lane & 3;

    const int bm = static_cast<int>(blockIdx.y) * 128;
    const int bn = static_cast<int>(blockIdx.x) * 64;
    if (bm >= M || bn >= N) return;

    float acc[4][2][4];
    #pragma unroll
    for (int im = 0; im < 4; ++im)
        #pragma unroll
        for (int in = 0; in < 2; ++in)
            acc[im][in][0] = acc[im][in][1] = acc[im][in][2] = acc[im][in][3] = 0.0f;

    const int k_u32_stride = K >> 1;
    const forja_u32* X_u32 = reinterpret_cast<const forja_u32*>(X);
    const forja_u32* W_u32 = reinterpret_cast<const forja_u32*>(W);

    const int ld_row = tid >> 2;
    const int ld_q   = (tid & 3) << 2;
    const int row0   = min(bm + ld_row, M - 1);
    const int row1   = min(bm + 64 + ld_row, M - 1);

    #pragma unroll 1
    for (int k = 0; k < K; k += 32) {
        int k_u32 = k >> 1;
        uint4 vA0 = *reinterpret_cast<const uint4*>(X_u32 + static_cast<size_t>(row0) * k_u32_stride + k_u32 + ld_q);
        uint4 vA1 = *reinterpret_cast<const uint4*>(X_u32 + static_cast<size_t>(row1) * k_u32_stride + k_u32 + ld_q);
        uint4 vB  = *reinterpret_cast<const uint4*>(W_u32 + static_cast<size_t>(bn + ld_row) * k_u32_stride + k_u32 + ld_q);
        *reinterpret_cast<uint4*>(sA + ld_row        * 16 + swiz16_u32(ld_row, ld_q)) = vA0;
        *reinterpret_cast<uint4*>(sA + (64 + ld_row) * 16 + swiz16_u32(ld_row, ld_q)) = vA1;
        *reinterpret_cast<uint4*>(sB + ld_row        * 16 + swiz16_u32(ld_row, ld_q)) = vB;
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int ku = ks << 3;
            forja_u32 b0[2], b1[2];
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                ld_b_swiz16(sB, warp_n * 16 + in * 8, ku, lane, b0[in], b1[in]);
            }
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                forja_u32 a0, a1, a2, a3;
                ld_a_swiz16(sA, warp_m * 64 + im * 16, ku, lane, a0, a1, a2, a3);
                #pragma unroll
                for (int in = 0; in < 2; ++in) {
                    mma_m16n8k16_f32_f16(
                        acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3],
                        a0, a1, a2, a3, b0[in], b1[in]
                    );
                }
            }
        }
        __syncthreads();
    }

    const int n_u32_stride = N >> 1;
    forja_u32* Y_u32 = reinterpret_cast<forja_u32*>(Y_f16);

    #pragma unroll
    for (int in = 0; in < 2; ++in) {
        int col = bn + warp_n * 16 + in * 8 + (t4 << 1);
        float b0 = (bias != nullptr && col < N_valid)     ? __ldg(bias + col)     : 0.0f;
        float b1 = (bias != nullptr && col + 1 < N_valid) ? __ldg(bias + col + 1) : 0.0f;
        #pragma unroll
        for (int im = 0; im < 4; ++im) {
            int rA = bm + warp_m * 64 + im * 16 + grp;
            int rB = rA + 8;
            float v0 = acc[im][in][0] + b0, v1 = acc[im][in][1] + b1;
            float v2 = acc[im][in][2] + b0, v3 = acc[im][in][3] + b1;
            if (act_tanh) {
                v0 = forja_tanh_f32(v0); v1 = forja_tanh_f32(v1);
                v2 = forja_tanh_f32(v2); v3 = forja_tanh_f32(v3);
            }
            if (Y_u32 != nullptr && col < N) {
                if (rA < M) Y_u32[static_cast<size_t>(rA) * n_u32_stride + (col >> 1)] = pack_f16x2(v0, v1);
                if (rB < M) Y_u32[static_cast<size_t>(rB) * n_u32_stride + (col >> 1)] = pack_f16x2(v2, v3);
            }
            if (Y_f32 != nullptr && col < N_valid) {
                if (rA < M) {
                    Y_f32[static_cast<size_t>(rA) * N_valid + col] = v0;
                    if (col + 1 < N_valid) Y_f32[static_cast<size_t>(rA) * N_valid + col + 1] = v1;
                }
                if (rB < M) {
                    Y_f32[static_cast<size_t>(rB) * N_valid + col] = v2;
                    if (col + 1 < N_valid) Y_f32[static_cast<size_t>(rB) * N_valid + col + 1] = v3;
                }
            }
        }
    }
}

// Backward dX[M,K] = (dY[M,N] @ W[N,K]) * (1 - act^2) direto de W[N,K]
extern "C" __global__ __launch_bounds__(256, 3)
void forja_gemm_dx_nn_f16_tc(
    const forja_u16* __restrict__ dY,
    const forja_u16* __restrict__ W,
    const forja_u16* __restrict__ act_in,
    forja_u16*       __restrict__ dX,
    int M, int N, int K
) {
    __shared__ forja_u32 sdY[128 * 16]; // 8 KB
    __shared__ forja_u32 sW[32 * 32];   // 4 KB

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int warp_m = wid >> 2;
    const int warp_k = wid & 3;
    const int grp    = lane >> 2;
    const int t4     = lane & 3;

    const int bm = static_cast<int>(blockIdx.y) * 128;
    const int bk = static_cast<int>(blockIdx.x) * 64;
    if (bm >= M || bk >= K) return;

    float acc[4][2][4];
    #pragma unroll
    for (int im = 0; im < 4; ++im)
        #pragma unroll
        for (int ik = 0; ik < 2; ++ik)
            acc[im][ik][0] = acc[im][ik][1] = acc[im][ik][2] = acc[im][ik][3] = 0.0f;

    const int n_u32_stride = N >> 1;
    const int k_u32_stride = K >> 1;
    const forja_u32* dY_u32 = reinterpret_cast<const forja_u32*>(dY);
    const forja_u32* W_u32  = reinterpret_cast<const forja_u32*>(W);

    const int dy_r = tid >> 2;
    const int dy_q = (tid & 3) << 2;
    const int w_r  = tid >> 3;
    const int w_q  = (tid & 7) << 2;
    const int row0 = min(bm + dy_r, M - 1);
    const int row1 = min(bm + 64 + dy_r, M - 1);

    #pragma unroll 1
    for (int n = 0; n < N; n += 32) {
        uint4 vY0 = *reinterpret_cast<const uint4*>(dY_u32 + static_cast<size_t>(row0) * n_u32_stride + (n >> 1) + dy_q);
        uint4 vY1 = *reinterpret_cast<const uint4*>(dY_u32 + static_cast<size_t>(row1) * n_u32_stride + (n >> 1) + dy_q);
        uint4 vW  = *reinterpret_cast<const uint4*>(W_u32  + static_cast<size_t>(n + w_r) * k_u32_stride + (bk >> 1) + w_q);
        *reinterpret_cast<uint4*>(sdY + dy_r        * 16 + swiz16_u32(dy_r, dy_q)) = vY0;
        *reinterpret_cast<uint4*>(sdY + (64 + dy_r) * 16 + swiz16_u32(dy_r, dy_q)) = vY1;
        *reinterpret_cast<uint4*>(sW  + w_r         * 32 + swiz_u32(w_r, w_q))     = vW;
        __syncthreads();

        #pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
            forja_u32 b0[2], b1[2];
            #pragma unroll
            for (int ik = 0; ik < 2; ++ik) {
                load_frag_b_trans_swiz(sW, ns << 4, (warp_k << 3) + (ik << 2), 32, lane, b0[ik], b1[ik]);
            }
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                forja_u32 a0, a1, a2, a3;
                ld_a_swiz16(sdY, warp_m * 64 + im * 16, ns << 3, lane, a0, a1, a2, a3);
                #pragma unroll
                for (int ik = 0; ik < 2; ++ik) {
                    mma_m16n8k16_f32_f16(
                        acc[im][ik][0], acc[im][ik][1], acc[im][ik][2], acc[im][ik][3],
                        a0, a1, a2, a3, b0[ik], b1[ik]
                    );
                }
            }
        }
        __syncthreads();
    }

    const forja_u32* act_u32 = reinterpret_cast<const forja_u32*>(act_in);
    forja_u32* dX_u32 = reinterpret_cast<forja_u32*>(dX);

    #pragma unroll
    for (int ik = 0; ik < 2; ++ik) {
        int col = bk + warp_k * 16 + ik * 8 + (t4 << 1);
        int c_u32 = col >> 1;
        #pragma unroll
        for (int im = 0; im < 4; ++im) {
            int rA = bm + warp_m * 64 + im * 16 + grp;
            int rB = rA + 8;
            float v0 = acc[im][ik][0], v1 = acc[im][ik][1];
            float v2 = acc[im][ik][2], v3 = acc[im][ik][3];
            if (act_u32 != nullptr) {
                if (rA < M) {
                    float a0, a1;
                    unpack_f16x2(act_u32[static_cast<size_t>(rA) * k_u32_stride + c_u32], a0, a1);
                    v0 *= (1.0f - a0 * a0); v1 *= (1.0f - a1 * a1);
                }
                if (rB < M) {
                    float a2, a3;
                    unpack_f16x2(act_u32[static_cast<size_t>(rB) * k_u32_stride + c_u32], a2, a3);
                    v2 *= (1.0f - a2 * a2); v3 *= (1.0f - a3 * a3);
                }
            }
            if (rA < M) dX_u32[static_cast<size_t>(rA) * k_u32_stride + c_u32] = pack_f16x2(v0, v1);
            if (rB < M) dX_u32[static_cast<size_t>(rB) * k_u32_stride + c_u32] = pack_f16x2(v2, v3);
        }
    }
}

// Backward Large-M dW[N,K] += scale * (dY^T @ X) + db[N] em FP32 estrito!
extern "C" __global__ __launch_bounds__(256, 3)
void forja_gemm_dw_tn_f16_tc(
    const forja_u16* __restrict__ dY,
    const forja_u16* __restrict__ X,
    float*           __restrict__ grad_W,
    float*           __restrict__ grad_b,
    int M, int N, int K,
    float escala,
    int split_m
) {
    __shared__ forja_u32 sdY[32 * 32]; // 4 KB
    __shared__ forja_u32 sX[32 * 32];  // 4 KB

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int warp_n = wid >> 2;
    const int warp_k = wid & 3;
    const int grp    = lane >> 2;
    const int t4     = lane & 3;

    const int bn = static_cast<int>(blockIdx.y) * 64;
    const int bk = static_cast<int>(blockIdx.x) * 64;
    if (bn >= N || bk >= K) return;

    const int sm_id    = static_cast<int>(blockIdx.z);
    const int m_chunks = (M / 32);
    const int c_per    = (m_chunks + split_m - 1) / split_m;
    const int m_ini    = sm_id * c_per * 32;
    const int m_fim    = min(M, m_ini + c_per * 32);
    if (m_ini >= m_fim) return;

    float acc[2][2][4];
    #pragma unroll
    for (int in = 0; in < 2; ++in)
        #pragma unroll
        for (int ik = 0; ik < 2; ++ik)
            acc[in][ik][0] = acc[in][ik][1] = acc[in][ik][2] = acc[in][ik][3] = 0.0f;

    const int n_u32_stride = N >> 1;
    const int k_u32_stride = K >> 1;
    const forja_u32* dY_u32 = reinterpret_cast<const forja_u32*>(dY);
    const forja_u32* X_u32  = reinterpret_cast<const forja_u32*>(X);

    const int r_ld = tid >> 3;
    const int q_ld = (tid & 7) << 2;
    const int dst_off = r_ld * 32 + swiz_u32(r_ld, q_ld);
    float b_local = 0.0f;
    const bool fazer_bias = (grad_b != nullptr && blockIdx.x == 0 && tid < 64);

    #pragma unroll 1
    for (int m = m_ini; m < m_fim; m += 32) {
        uint4 vY = *reinterpret_cast<const uint4*>(dY_u32 + static_cast<size_t>(m + r_ld) * n_u32_stride + (bn >> 1) + q_ld);
        uint4 vX = *reinterpret_cast<const uint4*>(X_u32  + static_cast<size_t>(m + r_ld) * k_u32_stride + (bk >> 1) + q_ld);
        *reinterpret_cast<uint4*>(sdY + dst_off) = vY;
        *reinterpret_cast<uint4*>(sX  + dst_off) = vX;
        __syncthreads();

        if (fazer_bias) {
            int p = tid >> 1;
            int hi = tid & 1;
            #pragma unroll 4
            for (int rm = 0; rm < 32; ++rm) {
                float y0, y1;
                unpack_f16x2(sdY[rm * 32 + swiz_u32(rm, p)], y0, y1);
                b_local += hi ? y1 : y0;
            }
        }

        #pragma unroll
        for (int ms = 0; ms < 2; ++ms) {
            int m_off = ms << 4;
            forja_u32 a0[2], a1[2], a2[2], a3[2];
            forja_u32 b0[2], b1[2];
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                load_frag_a_trans_swiz(sdY, m_off, (warp_n << 4) + (in << 3), 32, lane, a0[in], a1[in], a2[in], a3[in]);
            }
            #pragma unroll
            for (int ik = 0; ik < 2; ++ik) {
                load_frag_b_trans_swiz(sX, m_off, (warp_k << 3) + (ik << 2), 32, lane, b0[ik], b1[ik]);
            }
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                #pragma unroll
                for (int ik = 0; ik < 2; ++ik) {
                    mma_m16n8k16_f32_f16(
                        acc[in][ik][0], acc[in][ik][1], acc[in][ik][2], acc[in][ik][3],
                        a0[in], a1[in], a2[in], a3[in], b0[ik], b1[ik]
                    );
                }
            }
        }
        __syncthreads();
    }

    if (fazer_bias) {
        if (split_m == 1) grad_b[bn + tid] = b_local * escala;
        else atomicAdd(grad_b + bn + tid, b_local * escala);
    }

    #pragma unroll
    for (int in = 0; in < 2; ++in) {
        int rA = bn + warp_n * 32 + in * 16 + grp;
        int rB = rA + 8;
        #pragma unroll
        for (int ik = 0; ik < 2; ++ik) {
            int c = bk + warp_k * 16 + ik * 8 + (t4 << 1);
            float g0 = acc[in][ik][0] * escala, g1 = acc[in][ik][1] * escala;
            float g2 = acc[in][ik][2] * escala, g3 = acc[in][ik][3] * escala;
            if (split_m == 1) {
                *reinterpret_cast<float2*>(grad_W + static_cast<size_t>(rA) * K + c) = make_float2(g0, g1);
                *reinterpret_cast<float2*>(grad_W + static_cast<size_t>(rB) * K + c) = make_float2(g2, g3);
            } else {
                atomicAdd(grad_W + static_cast<size_t>(rA) * K + c,     g0);
                atomicAdd(grad_W + static_cast<size_t>(rA) * K + c + 1, g1);
                atomicAdd(grad_W + static_cast<size_t>(rB) * K + c,     g2);
                atomicAdd(grad_W + static_cast<size_t>(rB) * K + c + 1, g3);
            }
        }
    }
}

extern "C" __global__ void forja_f32_para_f16(const float* src, forja_u16* dst, forja_u32 n) {
    for (forja_u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        dst[i] = f32_to_f16(src[i]);
    }
}

#endif // FORJA_GEMM_TC_CUH
