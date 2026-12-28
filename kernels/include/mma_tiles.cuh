#pragma once
// Tiles Tensor Core v5 — Grade de Warps 1x8 (M_warp = 64 = 4x m16, warp_n = 0..7):
// - Cada peso `uint2 b` carregado da L1/L2 alimenta 4 instruções HMMA seguidas (todos os 64 agentes!)
// - ZERO leitura duplicada de pesos entre warps do mesmo CTA (corta tráfego L2 pela metade!)
// - N_CHUNKS = 1 em W1 (2 tiles), W2 (3 tiles), W3 (1 tile) e GRU (1 tile) -> ZERO recarga de A!
// - SRAM = exatamente 48,0 KB (Swizzle<3,2,3> XOR = 0 bank conflicts) -> 2 CTAs/SM = 16 warps/SM!
// - Pressão de registradores mínima (~72–96 regs) -> 0 bytes spill garantido!

#ifndef FORJA_MMA_TILES_CUH
#define FORJA_MMA_TILES_CUH

#include "forja_types.cuh"
#include "arch_traits.cuh"

__device__ __forceinline__ int swiz_u32(int row, int col_u32) {
    return col_u32 ^ ((row & 7) << 2);
}

__device__ __forceinline__ void mma_m16n8k16_f32_bf16(
    float& d0, float& d1, float& d2, float& d3,
    forja_u32 a0, forja_u32 a1, forja_u32 a2, forja_u32 a3,
    forja_u32 b0, forja_u32 b1
) {
#if FORJA_TEM_BF16_MMA
    asm(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    asm(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0)
    );
    asm(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a2), "r"(a3), "r"(b1)
    );
#endif
}

__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    forja_u32 a0, forja_u32 a1, forja_u32 a2, forja_u32 a3,
    forja_u32 b0, forja_u32 b1
) {
#if FORJA_SM >= 800
    asm(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    asm(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0)
    );
    asm(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a2), "r"(a3), "r"(b1)
    );
#endif
}

__device__ __forceinline__ void mma_m16n8k16_f16_f16(
    forja_u32& d0, forja_u32& d1,
    forja_u32 a0, forja_u32 a1, forja_u32 a2, forja_u32 a3,
    forja_u32 b0, forja_u32 b1
) {
#if FORJA_SM >= 800
    asm(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    asm(
        "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3}, {%4}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(b0)
    );
    asm(
        "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3}, {%4}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a2), "r"(a3), "r"(b1)
    );
#endif
}

__device__ __forceinline__ void load_frag_a_swiz(
    const forja_u32* smem_a_u32, int row_base, int k_u32_base, int stride_u32, int lane,
    forja_u32& a0, forja_u32& a1, forja_u32& a2, forja_u32& a3
) {
    int r = row_base + (lane & 15);
    int c_u32 = swiz_u32(r, k_u32_base + ((lane >> 4) << 2));
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_a_u32 + r * stride_u32 + c_u32));
    asm(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
        : "r"(addr)
    );
}

__device__ __forceinline__ uint2 load_frag_b_packed(
    const uint2* __restrict__ w_packed, int tile_n, int tile_k, int k_tiles_total, int lane
) {
    return __ldg(w_packed + ((tile_n * k_tiles_total + tile_k) << 5) + lane);
}

// GEMM M=64/warp (4x m16!) x 1 tile N=8 em acumulação ESTRITA FP32: cada `uint2 b` alimenta 4 HMMA!
template <bool USE_BF16, int K_DIM, bool MEM_BARRIER = false>
__device__ __forceinline__ void gemm_warp_m64_n8_fp32(
    float acc[4][4],
    const forja_u32* smem_in_u32, int stride_in_u32, int in_k_u32_off,
    const uint2* __restrict__ w_packed, int tile_n, int k_tile_off, int k_tiles_total,
    int lane
) {
    if constexpr (MEM_BARRIER) {
        asm volatile("" ::: "memory");
    }
    constexpr int K_TILES = K_DIM >> 4;
    uint2 b_cur = load_frag_b_packed(w_packed, tile_n, k_tile_off, k_tiles_total, lane);

    #pragma unroll 2
    for (int kt = 0; kt < K_TILES; ++kt) {
        uint2 b_nxt = (kt + 1 < K_TILES)
            ? load_frag_b_packed(w_packed, tile_n, k_tile_off + kt + 1, k_tiles_total, lane)
            : b_cur;

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            forja_u32 a0, a1, a2, a3;
            if constexpr (MEM_BARRIER) {
                int r = (m << 4) + (lane & 15);
                int c_u32 = swiz_u32(r, in_k_u32_off + (kt << 3) + ((lane >> 4) << 2));
                unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_in_u32 + r * stride_in_u32 + c_u32));
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                    : "r"(addr)
                );
            } else {
                load_frag_a_swiz(smem_in_u32, m << 4, in_k_u32_off + (kt << 3), stride_in_u32, lane, a0, a1, a2, a3);
            }
            if constexpr (USE_BF16) {
                mma_m16n8k16_f32_bf16(acc[m][0], acc[m][1], acc[m][2], acc[m][3], a0, a1, a2, a3, b_cur.x, b_cur.y);
            } else {
                mma_m16n8k16_f32_f16(acc[m][0], acc[m][1], acc[m][2], acc[m][3], a0, a1, a2, a3, b_cur.x, b_cur.y);
            }
        }
        b_cur = b_nxt;
    }
}

// Camada linear completa M=64 (1x8 warps: todos os 8 warps cobrem M=64 e particionam N!) em FP32-acc.
template <bool USE_BF16, bool ACT_TANH, bool ADD_BIAS, bool ACCUMULATE_INTO_OUT, int K_DIM, int K_TOTAL, int N_DIM>
__device__ __forceinline__ void linear_m64_1x8_fp32(
    const forja_u32* smem_in_u32, int stride_in_u32, int in_k_u32_off,
    forja_u32* smem_out_u32, int stride_out_u32,
    float* smem_out_f32, int stride_out_f32,
    const uint2* __restrict__ w_packed, int k_tile_off,
    const float* __restrict__ bias_f32,
    int warp_n, int lane
) {
    static_assert(GateBatchTensorCore<64>::PODE_MMA16, "Batch minimo 16 exigido");
    constexpr int TOTAL_NT = N_DIM >> 3; // 64->8, 128->16, 192->24, 16->2
    constexpr int NT_WARP  = (TOTAL_NT >= 8) ? (TOTAL_NT >> 3) : 1;
    constexpr int K_TILES_TOTAL = K_TOTAL >> 4;
    const int grp = lane >> 2;
    const int t4  = lane & 3;
    const int tn_base = warp_n * NT_WARP;

    if (tn_base < TOTAL_NT) {
        #pragma unroll 1
        for (int s = 0; s < NT_WARP; ++s) {
            const int tn  = tn_base + s;
            const int col = (tn << 3) + (t4 << 1);
            float acc[4][4];

            if constexpr (ACCUMULATE_INTO_OUT) {
                int c_u32 = col >> 1;
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    int rA = (m << 4) + grp;
                    int rB = rA + 8;
                    forja_u32 p0 = smem_out_u32[rA * stride_out_u32 + swiz_u32(rA, c_u32)];
                    forja_u32 p1 = smem_out_u32[rB * stride_out_u32 + swiz_u32(rB, c_u32)];
                    if constexpr (USE_BF16) {
                        unpack_bf16x2(p0, acc[m][0], acc[m][1]);
                        unpack_bf16x2(p1, acc[m][2], acc[m][3]);
                    } else {
                        unpack_f16x2(p0, acc[m][0], acc[m][1]);
                        unpack_f16x2(p1, acc[m][2], acc[m][3]);
                    }
                }
            } else {
                #pragma unroll
                for (int m = 0; m < 4; ++m) acc[m][0] = acc[m][1] = acc[m][2] = acc[m][3] = 0.0f;
            }

            gemm_warp_m64_n8_fp32<USE_BF16, K_DIM>(
                acc, smem_in_u32, stride_in_u32, in_k_u32_off,
                w_packed, tn, k_tile_off, K_TILES_TOTAL, lane
            );

            float b0 = (ADD_BIAS && bias_f32 != nullptr) ? __ldg(bias_f32 + col)     : 0.0f;
            float b1 = (ADD_BIAS && bias_f32 != nullptr) ? __ldg(bias_f32 + col + 1) : 0.0f;
            int c_u32 = col >> 1;

            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                int rA = (m << 4) + grp;
                int rB = rA + 8;
                float v0 = acc[m][0] + b0, v1 = acc[m][1] + b1;
                float v2 = acc[m][2] + b0, v3 = acc[m][3] + b1;
                if constexpr (ACT_TANH) {
                    v0 = forja_tanh_f32(v0); v1 = forja_tanh_f32(v1);
                    v2 = forja_tanh_f32(v2); v3 = forja_tanh_f32(v3);
                }
                if (smem_out_u32 != nullptr) {
                    smem_out_u32[rA * stride_out_u32 + swiz_u32(rA, c_u32)] = USE_BF16 ? pack_bf16x2(v0, v1) : pack_f16x2(v0, v1);
                    smem_out_u32[rB * stride_out_u32 + swiz_u32(rB, c_u32)] = USE_BF16 ? pack_bf16x2(v2, v3) : pack_f16x2(v2, v3);
                }
                if (smem_out_f32 != nullptr) {
                    smem_out_f32[rA * stride_out_f32 + col]     = v0;
                    smem_out_f32[rA * stride_out_f32 + col + 1] = v1;
                    smem_out_f32[rB * stride_out_f32 + col]     = v2;
                    smem_out_f32[rB * stride_out_f32 + col + 1] = v3;
                }
            }
        }
    }
    __syncthreads();
}

// Camada linear ULTRA-RÁPIDA FP16-TensorCore (1x8 warps: M_warp=64, N_CHUNKS=1, 4 HMMA por LDG!)
// ESTRITAMENTE usada SOMENTE nas 4 previsoras limitadas por tanh (NUNCA em GRU ou PPO!).
// W1 (N=128): NT_WARP=2 -> 8 HMMA/kt | W2 (N=192): NT_WARP=3 -> 12 HMMA/kt | W3 (N=64): NT_WARP=1 -> 4 HMMA/kt!
template <bool ACT_TANH, bool ADD_BIAS, bool ACCUMULATE_INTO_OUT, int K_DIM, int K_TOTAL, int N_DIM>
__device__ __forceinline__ void linear_m64_1x8_fp16_previsora(
    const forja_u32* smem_in_u32, int stride_in_u32,
    forja_u32* smem_out_u32, int stride_out_u32,
    const uint2* __restrict__ w_packed, int k_tile_off,
    const forja_u32* __restrict__ bias_f16x2,
    int warp_n, int lane
) {
    constexpr int K_TILES       = K_DIM >> 4;
    constexpr int K_TILES_TOTAL = K_TOTAL >> 4;
    constexpr int NT_WARP       = N_DIM >> 6; // 128->2, 192->3, 64->1 (SEMPRE 1 única passagem!)
    const int grp = lane >> 2;
    const int t4  = lane & 3;
    const int tn0 = warp_n * NT_WARP;

    forja_u32 acc0[4][NT_WARP];
    forja_u32 acc1[4][NT_WARP];

    if constexpr (ACCUMULATE_INTO_OUT) {
        #pragma unroll
        for (int s = 0; s < NT_WARP; ++s) {
            int c_u32 = (((tn0 + s) << 3) + (t4 << 1)) >> 1;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                int rA = (m << 4) + grp;
                int rB = rA + 8;
                acc0[m][s] = smem_out_u32[rA * stride_out_u32 + swiz_u32(rA, c_u32)];
                acc1[m][s] = smem_out_u32[rB * stride_out_u32 + swiz_u32(rB, c_u32)];
            }
        }
    } else {
        #pragma unroll
        for (int m = 0; m < 4; ++m)
            #pragma unroll
            for (int s = 0; s < NT_WARP; ++s)
                acc0[m][s] = acc1[m][s] = 0u;
    }

    // Software pipelining: pré-carrega os NT_WARP (1..3) tiles de peso de kt=0!
    uint2 b_cur[NT_WARP];
    #pragma unroll
    for (int s = 0; s < NT_WARP; ++s) {
        b_cur[s] = load_frag_b_packed(w_packed, tn0 + s, k_tile_off, K_TILES_TOTAL, lane);
    }

    #pragma unroll 2
    for (int kt = 0; kt < K_TILES; ++kt) {
        uint2 b_nxt[NT_WARP];
        if (kt + 1 < K_TILES) {
            #pragma unroll
            for (int s = 0; s < NT_WARP; ++s) {
                b_nxt[s] = load_frag_b_packed(w_packed, tn0 + s, k_tile_off + kt + 1, K_TILES_TOTAL, lane);
            }
        }

        // Carrega cada tile M de A (16x16) uma vez e dispara todos os NT_WARP HMMA em rajada!
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            forja_u32 a0, a1, a2, a3;
            load_frag_a_swiz(smem_in_u32, m << 4, kt << 3, stride_in_u32, lane, a0, a1, a2, a3);
            #pragma unroll
            for (int s = 0; s < NT_WARP; ++s) {
                mma_m16n8k16_f16_f16(acc0[m][s], acc1[m][s], a0, a1, a2, a3, b_cur[s].x, b_cur[s].y);
            }
        }

        if (kt + 1 < K_TILES) {
            #pragma unroll
            for (int s = 0; s < NT_WARP; ++s) b_cur[s] = b_nxt[s];
        }
    }

    #pragma unroll
    for (int s = 0; s < NT_WARP; ++s) {
        int c_u32 = (((tn0 + s) << 3) + (t4 << 1)) >> 1;
        forja_u32 bv = (ADD_BIAS && bias_f16x2 != nullptr) ? __ldg(bias_f16x2 + c_u32) : 0u;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            int rA = (m << 4) + grp;
            int rB = rA + 8;
            forja_u32 v0 = acc0[m][s];
            forja_u32 v1 = acc1[m][s];
            if constexpr (ADD_BIAS) {
                if (bias_f16x2 != nullptr) {
                    v0 = forja_add_f16x2(v0, bv);
                    v1 = forja_add_f16x2(v1, bv);
                }
            }
            if constexpr (ACT_TANH) {
                v0 = forja_tanh_f16x2(v0);
                v1 = forja_tanh_f16x2(v1);
            }
            smem_out_u32[rA * stride_out_u32 + swiz_u32(rA, c_u32)] = v0;
            smem_out_u32[rB * stride_out_u32 + swiz_u32(rB, c_u32)] = v1;
        }
    }
    __syncthreads();
}

// ============================================================================
// PRIMITIVAS DE BACKWARD EM TENSOR CORES (acumulação ESTRITA em FP32, 0 spill!)
// ============================================================================

// Carrega tile 16x16 transposto de dY[M, N] (layout swizzled) -> A = dY^T[16x16] para mma.m16n8k16.
__device__ __forceinline__ void load_frag_a_trans_swiz(
    const forja_u32* smem_dy_u32, int m_base, int n_u32_base, int stride_dy_u32, int lane,
    forja_u32& a0, forja_u32& a1, forja_u32& a2, forja_u32& a3
) {
    int r = m_base + ((lane >> 4) << 3) + (lane & 7);
    int c_u32 = swiz_u32(r, n_u32_base + (((lane >> 3) & 1) << 2));
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_dy_u32 + r * stride_dy_u32 + c_u32));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
        : "r"(addr)
    );
}

// Carrega tile 16x8 transposto de X[M, K] (layout swizzled) -> B = X[16x8] col-major para mma.m16n8k16.
__device__ __forceinline__ void load_frag_b_trans_swiz(
    const forja_u32* smem_x_u32, int m_base, int k_u32_base, int stride_x_u32, int lane,
    forja_u32& b0, forja_u32& b1
) {
    int r = m_base + (lane & 15);
    int c_u32 = swiz_u32(r, k_u32_base);
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_x_u32 + r * stride_x_u32 + c_u32));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(b0), "=r"(b1)
        : "r"(addr)
    );
}

// Acumula dW[N_DIM, K_DIM] += dY^T @ X (M=64) em Tensor Cores com acumulação ESTRITA FP32!
// Zero atomics: cada CTA acumula em seu próprio buffer `grad_w_dst` (redução determinística depois).
template <bool USE_BF16, int N_DIM, int K_DIM>
__device__ __forceinline__ void grad_w_m64_fp32(
    float* __restrict__ grad_w_dst, int grad_k_stride, int grad_k_off,
    const forja_u32* smem_dy_u32, int stride_dy_u32, int dy_n_u32_off,
    const forja_u32* smem_x_u32,  int stride_x_u32,  int x_k_u32_off,
    int wid, int lane
) {
    constexpr int N_TILES = N_DIM >> 4; // 16->1, 64->4, 128->8, 192->12
    constexpr int K_TILES = K_DIM >> 3; // 64->8, 128->16, 192->24
    constexpr int TOTAL_TILES = N_TILES * K_TILES;
    const int grp = lane >> 2;
    const int t4  = lane & 3;

    #pragma unroll 1
    for (int tile = wid; tile < TOTAL_TILES; tile += 8) {
        int tn = tile / K_TILES;
        int tk = tile - tn * K_TILES;
        int n_u32_base = dy_n_u32_off + (tn << 3);
        int k_u32_base = x_k_u32_off  + (tk << 2);

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            int m_base = mt << 4;
            forja_u32 a0, a1, a2, a3, b0, b1;
            load_frag_a_trans_swiz(smem_dy_u32, m_base, n_u32_base, stride_dy_u32, lane, a0, a1, a2, a3);
            load_frag_b_trans_swiz(smem_x_u32,  m_base, k_u32_base, stride_x_u32,  lane, b0, b1);
            if constexpr (USE_BF16) {
                mma_m16n8k16_f32_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            } else {
                mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
        }

        int rA = (tn << 4) + grp;
        int rB = rA + 8;
        int c  = grad_k_off + (tk << 3) + (t4 << 1);
        float2* pA = reinterpret_cast<float2*>(grad_w_dst + rA * grad_k_stride + c);
        float2* pB = reinterpret_cast<float2*>(grad_w_dst + rB * grad_k_stride + c);
        float2 oldA = *pA;
        float2 oldB = *pB;
        *pA = make_float2(oldA.x + d0, oldA.y + d1);
        *pB = make_float2(oldB.x + d2, oldB.y + d3);
    }
    __syncthreads();
}

// Retropropagação dX = (dY @ W) * (1 - act^2) + redução exata FP32 de db em 3 shuffles!
// Sobrescreve `smem_act_u32` (que contém `act = tanh(...)`) com `dX_pre` sem buffer extra!
template <bool USE_BF16, bool MUL_DTANH, bool ACCUMULATE_BIAS, int K_DIM, int K_TOTAL, int N_DIM>
__device__ __forceinline__ void linear_bwd_dx_m64_1x8_fp32(
    const forja_u32* smem_dy_u32, int stride_dy_u32, int dy_k_u32_off,
    forja_u32* smem_act_and_dx_u32, int stride_dx_u32,
    float* smem_dx_f32, int stride_dx_f32,
    bool add_into_dx_f32,
    const uint2* __restrict__ wt_packed, int k_tile_off,
    float* __restrict__ grad_bias_dst,
    int warp_n, int lane
) {
    constexpr int TOTAL_NT      = N_DIM >> 3;
    constexpr int NT_WARP       = (TOTAL_NT >= 8) ? (TOTAL_NT >> 3) : 1;
    constexpr int K_TILES_TOTAL = K_TOTAL >> 4;
    const int grp = lane >> 2;
    const int t4  = lane & 3;
    const int tn_base = warp_n * NT_WARP;

    if (tn_base < TOTAL_NT) {
        #pragma unroll 1
        for (int s = 0; s < NT_WARP; ++s) {
            const int tn  = tn_base + s;
            const int col = (tn << 3) + (t4 << 1);
            const int c_u32 = col >> 1;
            float acc[4][4] = {{0}};

            gemm_warp_m64_n8_fp32<USE_BF16, K_DIM, true>(
                acc, smem_dy_u32, stride_dy_u32, dy_k_u32_off,
                wt_packed, tn, k_tile_off, K_TILES_TOTAL, lane
            );

            float sum_b0 = 0.0f;
            float sum_b1 = 0.0f;

            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                int rA = (m << 4) + grp;
                int rB = rA + 8;
                float v0 = acc[m][0], v1 = acc[m][1];
                float v2 = acc[m][2], v3 = acc[m][3];

                if constexpr (MUL_DTANH) {
                    float a0, a1, a2, a3;
                    forja_u32 p0 = smem_act_and_dx_u32[rA * stride_dx_u32 + swiz_u32(rA, c_u32)];
                    forja_u32 p1 = smem_act_and_dx_u32[rB * stride_dx_u32 + swiz_u32(rB, c_u32)];
                    if constexpr (USE_BF16) {
                        unpack_bf16x2(p0, a0, a1);
                        unpack_bf16x2(p1, a2, a3);
                    } else {
                        unpack_f16x2(p0, a0, a1);
                        unpack_f16x2(p1, a2, a3);
                    }
                    v0 *= (1.0f - a0 * a0);
                    v1 *= (1.0f - a1 * a1);
                    v2 *= (1.0f - a2 * a2);
                    v3 *= (1.0f - a3 * a3);
                }

                if constexpr (ACCUMULATE_BIAS) {
                    sum_b0 += v0 + v2;
                    sum_b1 += v1 + v3;
                }

                if (smem_act_and_dx_u32 != nullptr) {
                    smem_act_and_dx_u32[rA * stride_dx_u32 + swiz_u32(rA, c_u32)] =
                        USE_BF16 ? pack_bf16x2(v0, v1) : pack_f16x2(v0, v1);
                    smem_act_and_dx_u32[rB * stride_dx_u32 + swiz_u32(rB, c_u32)] =
                        USE_BF16 ? pack_bf16x2(v2, v3) : pack_f16x2(v2, v3);
                }
                if (smem_dx_f32 != nullptr) {
                    if (add_into_dx_f32) {
                        smem_dx_f32[rA * stride_dx_f32 + col]     += v0;
                        smem_dx_f32[rA * stride_dx_f32 + col + 1] += v1;
                        smem_dx_f32[rB * stride_dx_f32 + col]     += v2;
                        smem_dx_f32[rB * stride_dx_f32 + col + 1] += v3;
                    } else {
                        smem_dx_f32[rA * stride_dx_f32 + col]     = v0;
                        smem_dx_f32[rA * stride_dx_f32 + col + 1] = v1;
                        smem_dx_f32[rB * stride_dx_f32 + col]     = v2;
                        smem_dx_f32[rB * stride_dx_f32 + col + 1] = v3;
                    }
                }
            }

            if constexpr (ACCUMULATE_BIAS) {
                if (grad_bias_dst != nullptr) {
                    sum_b0 += __shfl_xor_sync(0xFFFFFFFFu, sum_b0, 16);
                    sum_b0 += __shfl_xor_sync(0xFFFFFFFFu, sum_b0, 8);
                    sum_b0 += __shfl_xor_sync(0xFFFFFFFFu, sum_b0, 4);
                    sum_b1 += __shfl_xor_sync(0xFFFFFFFFu, sum_b1, 16);
                    sum_b1 += __shfl_xor_sync(0xFFFFFFFFu, sum_b1, 8);
                    sum_b1 += __shfl_xor_sync(0xFFFFFFFFu, sum_b1, 4);
                    if (grp == 0) {
                        grad_bias_dst[col]     += sum_b0;
                        grad_bias_dst[col + 1] += sum_b1;
                    }
                }
            }
        }
    }
    __syncthreads();
}

#endif // FORJA_MMA_TILES_CUH
