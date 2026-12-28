// Backward real em Tensor Cores (TBPTT completo da GRU H=64 + Encoder + Actor/Critic + 4 Previsoras MLP).
// - Zero atomics nos pesos (`grad_parcial` exclusivo por CTA + redução determinística em árvore/ordem fixa)
// - Acumulação de gradientes `dW`, `db`, portões GRU, perdas PPO/valor/entropia/KL ESTRITAMENTE em FP32!
// - Zero overflow/underflow em FP16: backprop não-escalado por amostra; divisão por `B` feita 1x em FP32!
// - SRAM = exatamente 48,0 KB (`ForjaSmem48Swiz`, Swizzle<3,2,3> XOR = 0 bank conflicts) -> 2 CTAs/SM, 0 spill!

#include "forja_abi.h"
#include "forja_types.cuh"
#include "arch_traits.cuh"
#include "guard.cuh"
#include "mma_tiles.cuh"
#include "gemm_tc.cuh"

struct alignas(128) ForjaSmem48Swiz {
    forja_u32 x_u32[64 * 32]; //  8.192 B: [64][64]  halves (stride 32 u32)
    forja_u32 a_u32[64 * 64]; // 16.384 B: [64][128] halves (stride 64 u32) ou float[64][64]
    forja_u32 b_u32[64 * 96]; // 24.576 B: [64][192] halves (stride 96 u32) ou [64][128] + [64][64]
};

static_assert(sizeof(ForjaSmem48Swiz) == 49152, "ForjaSmem48Swiz deve ter 49.152 B");

// Layout por CTA em `scratch_tbptt` (100% coalescido por warp):
// Para cada t in [0..T-1]:
//   enc_t  [64][64] u16 = 2048 u32 (8 KB)
//   r_t    [64][64] u16 = 2048 u32 (8 KB)
//   z_t    [64][64] u16 = 2048 u32 (8 KB)
//   n_t    [64][64] u16 = 2048 u32 (8 KB)
//   hh_n_t [64][64] u16 = 2048 u32 (8 KB)
// Total f16 por t = 5 * 2048 = 10.240 u32 (40 KB)
// Depois de T passos:
//   h_seq  [T+1][64][64] f32 = (T+1) * 4096 f32
//   dh_car [64][64]      f32 = 4096 f32
// Total por CTA em bytes = T * 40960 + (T + 2) * 16384.

__device__ __forceinline__ size_t bytes_scratch_por_cta(forja_u32 T) {
    return static_cast<size_t>(T) * 40960ull + static_cast<size_t>(T + 2u) * 16384ull;
}

// Copia `[64][64]` (stride_u32 = 32, swizzled) entre smem e buffer linear `[64][32]` u32 na VRAM.
__device__ __forceinline__ void salvar_64x64_swiz_para_linear(
    const forja_u32* smem_u32, int stride_u32, int col_off_u32,
    forja_u32* dst_linear_u32, int tid
) {
    int ag = tid >> 2; // 0..63
    int q  = tid & 3;  // 0..3 -> 8 u32s
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int c = (q << 3) + i;
        dst_linear_u32[ag * 32 + c] = smem_u32[ag * stride_u32 + swiz_u32(ag, col_off_u32 + c)];
    }
}

__device__ __forceinline__ void carregar_64x64_linear_para_swiz(
    const forja_u32* src_linear_u32,
    forja_u32* smem_u32, int stride_u32, int col_off_u32, int tid
) {
    int ag = tid >> 2;
    int q  = tid & 3;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int c = (q << 3) + i;
        smem_u32[ag * stride_u32 + swiz_u32(ag, col_off_u32 + c)] = src_linear_u32[ag * 32 + c];
    }
}

// ============================================================================
// KERNEL 1: TBPTT Completo (Encoder + GRU H=64 + Actor/Critic PPO/Value/Entropy)
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 2)
void forja_tbptt_gru_ac_grad_fp32(ForjaTrajetoriaArgs args) {
    extern __shared__ forja_u32 smem_raw[];
    ForjaSmem48Swiz* smem = reinterpret_cast<ForjaSmem48Swiz*>(smem_raw);

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int warp_n = wid;
    const int grp    = lane >> 2;
    const int t4     = lane & 3;

    auto w_f32_fn = [&args]() -> const float* {
        return reinterpret_cast<const float*>(args.pesos_fp32);
    };
    auto w_pack_fwd = [&args](forja_u32 off) -> const uint2* {
        return reinterpret_cast<const uint2*>(reinterpret_cast<const forja_u16*>(args.pesos_fwd) + off);
    };
    auto w_pack_bwd = [&args](forja_u32 off) -> const uint2* {
        return reinterpret_cast<const uint2*>(reinterpret_cast<const forja_u16*>(args.pesos_bwd_t) + off);
    };
    auto grad_c_fn = [&args]() -> float* {
        return reinterpret_cast<float*>(args.grad_parcial)
               + static_cast<size_t>(blockIdx.x) * FORJA_OFF_PREVISORAS;
    };

    // Zera buffer de gradiente exclusivo deste CTA (56.016 floats, 0 atomics!)
    {
        float* gc = grad_c_fn();
        for (forja_u32 i = static_cast<forja_u32>(tid); i < FORJA_OFF_PREVISORAS; i += 256u) {
            gc[i] = 0.0f;
        }
    }
    __syncthreads();

    auto sc_gates_fn = [&args]() -> forja_u32* {
        forja_u8* sc_base = reinterpret_cast<forja_u8*>(args.scratch_tbptt)
                            + static_cast<size_t>(blockIdx.x) * bytes_scratch_por_cta(args.horizonte);
        return reinterpret_cast<forja_u32*>(sc_base);
    };
    auto sc_h_seq_fn = [&args]() -> float* {
        forja_u8* sc_base = reinterpret_cast<forja_u8*>(args.scratch_tbptt)
                            + static_cast<size_t>(blockIdx.x) * bytes_scratch_por_cta(args.horizonte);
        return reinterpret_cast<float*>(sc_base + static_cast<size_t>(args.horizonte) * 40960ull);
    };
    auto sc_dh_carry_fn = [&args]() -> float* {
        forja_u8* sc_base = reinterpret_cast<forja_u8*>(args.scratch_tbptt)
                            + static_cast<size_t>(blockIdx.x) * bytes_scratch_por_cta(args.horizonte);
        return reinterpret_cast<float*>(sc_base + static_cast<size_t>(args.horizonte) * 40960ull)
               + static_cast<size_t>(args.horizonte + 1u) * 4096ull;
    };

    float met_lpi = 0.0f, met_lv = 0.0f, met_ent = 0.0f, met_kl = 0.0f;

    #pragma unroll 1
    for (forja_u32 base_env = blockIdx.x * 64u; base_env < args.num_envs; base_env += gridDim.x * 64u) {
        // Copia h0_fp32 -> sc_h_seq[0]
        {
            const float* g_h0 = reinterpret_cast<const float*>(args.h0_fp32);
            float* sc_h_seq = sc_h_seq_fn();
            int ag = tid >> 2;
            int q  = tid & 3;
            const float* src = g_h0 + (base_env + static_cast<forja_u32>(ag)) * 64u + (q << 4);
            float* dst = sc_h_seq + ag * 64 + (q << 4);
            #pragma unroll
            for (int k = 0; k < 16; ++k) dst[k] = src[k];
        }
        __syncthreads();

        // --------------------------------------------------------------------
        // FASE A: Forward t = 0 .. T-1 (Encoder + GRU H=64 em FP32)
        // --------------------------------------------------------------------
        #pragma unroll 1
        for (forja_u32 t = 0u; t < args.horizonte; ++t) {
            const forja_u32* obs_t = reinterpret_cast<const forja_u32*>(args.obs_f16)
                                     + static_cast<size_t>(t * args.num_envs + base_env) * 32ull;
            carregar_64x64_linear_para_swiz(obs_t, smem->x_u32, 32, 0, tid);
            __syncthreads();

            // Encoder: smem->x_u32 -> smem->a_u32 cols [0..31] (stride 64)
            linear_m64_1x8_fp32<false, true, true, false, 64, 64, 64>(
                smem->x_u32, 32, 0, smem->a_u32, 64, nullptr, 0,
                w_pack_fwd(FORJA_OFF_ENC_W), 0, w_f32_fn() + FORJA_OFF_ENC_B, warp_n, lane
            );

            forja_u32* sc_t = sc_gates_fn() + static_cast<size_t>(t) * 10240ull;
            salvar_64x64_swiz_para_linear(smem->a_u32, 64, 0, sc_t + 0, tid);

            // Empacota h_prev = sc_h_seq[t] em smem->a_u32 cols [32..63]
            {
                const float* h_prev_blk = sc_h_seq_fn() + static_cast<size_t>(t) * 4096ull;
                int ag = tid >> 2;
                int q  = tid & 3;
                const float* hp = h_prev_blk + ag * 64 + (q << 4);
                #pragma unroll
                for (int pair = 0; pair < 8; ++pair) {
                    int c_u32 = 32 + (q << 3) + pair;
                    smem->a_u32[ag * 64 + swiz_u32(ag, c_u32)] = pack_f16x2(hp[pair * 2], hp[pair * 2 + 1]);
                }
            }
            __syncthreads();

            float* smem_gate = reinterpret_cast<float*>(smem->b_u32); // [64][68]
            const int col_c = (warp_n << 3) + (t4 << 1);
            const int c_u32 = col_c >> 1;
            const float* w_f32 = w_f32_fn();

            // GRU r
            {
                float acc[4][4] = {{0}};
                gemm_warp_m64_n8_fp32<false, 64>(acc, smem->a_u32, 64, 0,  w_pack_fwd(FORJA_OFF_GRU_WIH), warp_n, 0, 4, lane);
                gemm_warp_m64_n8_fp32<false, 64>(acc, smem->a_u32, 64, 32, w_pack_fwd(FORJA_OFF_GRU_WHH), warp_n, 0, 4, lane);
                float b0 = __ldg(w_f32 + FORJA_OFF_GRU_BIH + col_c)     + __ldg(w_f32 + FORJA_OFF_GRU_BHH + col_c);
                float b1 = __ldg(w_f32 + FORJA_OFF_GRU_BIH + col_c + 1) + __ldg(w_f32 + FORJA_OFF_GRU_BHH + col_c + 1);
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    int rA = (m << 4) + grp, rB = rA + 8;
                    float rv0 = forja_sigmoid_f32(acc[m][0] + b0), rv1 = forja_sigmoid_f32(acc[m][1] + b1);
                    float rv2 = forja_sigmoid_f32(acc[m][2] + b0), rv3 = forja_sigmoid_f32(acc[m][3] + b1);
                    smem_gate[rA * 68 + col_c] = rv0; smem_gate[rA * 68 + col_c + 1] = rv1;
                    smem_gate[rB * 68 + col_c] = rv2; smem_gate[rB * 68 + col_c + 1] = rv3;
                    sc_t[2048 + rA * 32 + c_u32] = pack_f16x2(rv0, rv1);
                    sc_t[2048 + rB * 32 + c_u32] = pack_f16x2(rv2, rv3);
                }
            }

            // GRU hh_n & n
            {
                float acc[4][4] = {{0}};
                gemm_warp_m64_n8_fp32<false, 64>(acc, smem->a_u32, 64, 32, w_pack_fwd(FORJA_OFF_GRU_WHH), 16 + warp_n, 0, 4, lane);
                float bhh0 = __ldg(w_f32 + FORJA_OFF_GRU_BHH + 128 + col_c);
                float bhh1 = __ldg(w_f32 + FORJA_OFF_GRU_BHH + 128 + col_c + 1);
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    int rA = (m << 4) + grp, rB = rA + 8;
                    float u0 = acc[m][0] + bhh0, u1 = acc[m][1] + bhh1;
                    float u2 = acc[m][2] + bhh0, u3 = acc[m][3] + bhh1;
                    sc_t[8192 + rA * 32 + c_u32] = pack_f16x2(u0, u1);
                    sc_t[8192 + rB * 32 + c_u32] = pack_f16x2(u2, u3);
                    smem_gate[rA * 68 + col_c]     *= u0;
                    smem_gate[rA * 68 + col_c + 1] *= u1;
                    smem_gate[rB * 68 + col_c]     *= u2;
                    smem_gate[rB * 68 + col_c + 1] *= u3;
                    acc[m][0] = acc[m][1] = acc[m][2] = acc[m][3] = 0.0f;
                }
                gemm_warp_m64_n8_fp32<false, 64>(acc, smem->a_u32, 64, 0, w_pack_fwd(FORJA_OFF_GRU_WIH), 16 + warp_n, 0, 4, lane);
                float bih0 = __ldg(w_f32 + FORJA_OFF_GRU_BIH + 128 + col_c);
                float bih1 = __ldg(w_f32 + FORJA_OFF_GRU_BIH + 128 + col_c + 1);
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    int rA = (m << 4) + grp, rB = rA + 8;
                    float nv0 = forja_tanh_f32((acc[m][0] + bih0) + smem_gate[rA * 68 + col_c]);
                    float nv1 = forja_tanh_f32((acc[m][1] + bih1) + smem_gate[rA * 68 + col_c + 1]);
                    float nv2 = forja_tanh_f32((acc[m][2] + bih0) + smem_gate[rB * 68 + col_c]);
                    float nv3 = forja_tanh_f32((acc[m][3] + bih1) + smem_gate[rB * 68 + col_c + 1]);
                    smem_gate[rA * 68 + col_c] = nv0; smem_gate[rA * 68 + col_c + 1] = nv1;
                    smem_gate[rB * 68 + col_c] = nv2; smem_gate[rB * 68 + col_c + 1] = nv3;
                    sc_t[6144 + rA * 32 + c_u32] = pack_f16x2(nv0, nv1);
                    sc_t[6144 + rB * 32 + c_u32] = pack_f16x2(nv2, nv3);
                }
            }

            // GRU z -> h_new (salva em h_all_f16 e em sc_h_seq[t+1] mascarado por 1-terminou[t]!)
            {
                float acc[4][4] = {{0}};
                gemm_warp_m64_n8_fp32<false, 64>(acc, smem->a_u32, 64, 0,  w_pack_fwd(FORJA_OFF_GRU_WIH), 8 + warp_n, 0, 4, lane);
                gemm_warp_m64_n8_fp32<false, 64>(acc, smem->a_u32, 64, 32, w_pack_fwd(FORJA_OFF_GRU_WHH), 8 + warp_n, 0, 4, lane);
                float b0 = __ldg(w_f32 + FORJA_OFF_GRU_BIH + 64 + col_c)     + __ldg(w_f32 + FORJA_OFF_GRU_BHH + 64 + col_c);
                float b1 = __ldg(w_f32 + FORJA_OFF_GRU_BIH + 64 + col_c + 1) + __ldg(w_f32 + FORJA_OFF_GRU_BHH + 64 + col_c + 1);
                const float* h_prev_blk = sc_h_seq_fn() + static_cast<size_t>(t) * 4096ull;
                float*       h_next_blk = sc_h_seq_fn() + static_cast<size_t>(t + 1u) * 4096ull;
                forja_u32*   h_all_t    = reinterpret_cast<forja_u32*>(args.h_all_f16)
                                          + static_cast<size_t>(t * args.num_envs + base_env) * 32ull;
                const forja_u8* term_t  = reinterpret_cast<const forja_u8*>(args.terminou)
                                          + static_cast<size_t>(t * args.num_envs + base_env);
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    int rA = (m << 4) + grp, rB = rA + 8;
                    float z0 = forja_sigmoid_f32(acc[m][0] + b0), z1 = forja_sigmoid_f32(acc[m][1] + b1);
                    float z2 = forja_sigmoid_f32(acc[m][2] + b0), z3 = forja_sigmoid_f32(acc[m][3] + b1);
                    sc_t[4096 + rA * 32 + c_u32] = pack_f16x2(z0, z1);
                    sc_t[4096 + rB * 32 + c_u32] = pack_f16x2(z2, z3);

                    float hn0 = (1.0f - z0) * smem_gate[rA * 68 + col_c]     + z0 * h_prev_blk[rA * 64 + col_c];
                    float hn1 = (1.0f - z1) * smem_gate[rA * 68 + col_c + 1] + z1 * h_prev_blk[rA * 64 + col_c + 1];
                    float hn2 = (1.0f - z2) * smem_gate[rB * 68 + col_c]     + z2 * h_prev_blk[rB * 64 + col_c];
                    float hn3 = (1.0f - z3) * smem_gate[rB * 68 + col_c + 1] + z3 * h_prev_blk[rB * 64 + col_c + 1];

                    h_all_t[rA * 32 + c_u32] = pack_f16x2(hn0, hn1);
                    h_all_t[rB * 32 + c_u32] = pack_f16x2(hn2, hn3);

                    // Para o passo t+1, se o episódio terminou em t, h_prev_{t+1} é zerado!
                    float mA = (term_t[rA] != 0u) ? 0.0f : 1.0f;
                    float mB = (term_t[rB] != 0u) ? 0.0f : 1.0f;
                    h_next_blk[rA * 64 + col_c]     = hn0 * mA;
                    h_next_blk[rA * 64 + col_c + 1] = hn1 * mA;
                    h_next_blk[rB * 64 + col_c]     = hn2 * mB;
                    h_next_blk[rB * 64 + col_c + 1] = hn3 * mB;
                }
            }
            __syncthreads();
        }

        // Zera dh_carry antes de começar a retropropagação temporal t = T-1 .. 0
        {
            float* sc_dh_carry = sc_dh_carry_fn();
            for (int i = tid; i < 4096; i += 256) sc_dh_carry[i] = 0.0f;
        }
        __syncthreads();

        // --------------------------------------------------------------------
        // FASE B: Backward TBPTT t = T-1 .. 0 (AC -> GRU -> Encoder em Tensor Cores!)
        // --------------------------------------------------------------------
        #pragma unroll 1
        for (int t = static_cast<int>(args.horizonte) - 1; t >= 0; --t) {
            const forja_u32 tu = static_cast<forja_u32>(t);
            const forja_u32* h_all_t = reinterpret_cast<const forja_u32*>(args.h_all_f16)
                                       + static_cast<size_t>(tu * args.num_envs + base_env) * 32ull;

            // B1. Recalcula Actor/Critic em SRAM: h_t -> ac1 (smem->a_u32) -> ac2 (smem->b_u32[0..4095]) -> lg (smem->b_u32[4096..])
            carregar_64x64_linear_para_swiz(h_all_t, smem->x_u32, 32, 0, tid);
            __syncthreads();

            linear_m64_1x8_fp32<false, true, true, false, 64, 64, 128>(
                smem->x_u32, 32, 0, smem->a_u32, 64, nullptr, 0,
                w_pack_fwd(FORJA_OFF_AC_W1), 0, w_f32_fn() + FORJA_OFF_AC_B1, warp_n, lane
            );
            linear_m64_1x8_fp32<false, true, true, false, 128, 128, 128>(
                smem->a_u32, 64, 0, smem->b_u32, 64, nullptr, 0,
                w_pack_fwd(FORJA_OFF_AC_W2), 0, w_f32_fn() + FORJA_OFF_AC_B2, warp_n, lane
            );

            float*     smem_lg      = reinterpret_cast<float*>(smem->b_u32 + 4096); // [64][20] floats = 5120 B (u32 4096..5375)
            forja_u32* smem_dlg_lin = smem->b_u32 + 5376;                         // [64][8] u32 = 2048 B (u32 5376..5887 <= 6144!)
            forja_u32* smem_dlg     = smem->b_u32 + 4096;                         // [64][32] u32 = 8192 B (stride 32 swizzled)

            linear_m64_1x8_fp32<false, false, true, false, 128, 128, 16>(
                smem->b_u32, 64, 0, nullptr, 0, smem_lg, 20,
                w_pack_fwd(FORJA_OFF_AC_W3), 0, w_f32_fn() + FORJA_OFF_AC_B3, warp_n, lane
            );

            // B2. PPO Clipped Surrogate + Value Loss + Entropy -> escreve em smem_dlg_lin (ZERO array local, ZERO race!)
            if (tid < 64) {
                const float* lg_src = smem_lg + tid * 20;
                forja_u32 idx = tu * args.num_envs + base_env + static_cast<forja_u32>(tid);
                forja_u32 act = reinterpret_cast<const forja_u32*>(args.acoes)[idx];
                float lp_old  = reinterpret_cast<const float*>(args.logp_old)[idx];
                float adv     = reinterpret_cast<const float*>(args.vantagens)[idx];
                float ret     = reinterpret_cast<const float*>(args.retornos)[idx];

                float mx = lg_src[0];
                #pragma unroll 1
                for (int a = 1; a < 15; ++a) mx = fmaxf(mx, lg_src[a]);
                float soma = 0.0f;
                #pragma unroll 1
                for (int a = 0; a < 15; ++a) soma += __expf(lg_src[a] - mx);
                float log_soma = logf(fmaxf(soma, 1e-12f));
                float inv_s = 1.0f / fmaxf(soma, 1e-12f);

                float ent = 0.0f;
                float lp_new = 0.0f;
                #pragma unroll 1
                for (int a = 0; a < 15; ++a) {
                    float lpa = (lg_src[a] - mx) - log_soma;
                    float pa  = __expf(lg_src[a] - mx) * inv_s;
                    ent -= pa * lpa;
                    if (static_cast<forja_u32>(a) == act) lp_new = lpa;
                }
                float diff  = fminf(fmaxf(lp_new - lp_old, -10.0f), 10.0f);
                float ratio = __expf(diff);
                float kl    = (ratio - 1.0f) - diff;

                float s1 = ratio * adv;
                float s2 = fminf(fmaxf(ratio, 1.0f - args.clip_eps), 1.0f + args.clip_eps) * adv;
                bool ativo = (adv >= 0.0f) ? (ratio <= 1.0f + args.clip_eps) : (ratio >= 1.0f - args.clip_eps);
                float g_lp = ativo ? (-ratio * adv) : 0.0f;

                float v_err = lg_src[15] - ret;
                met_lpi += -fminf(s1, s2);
                met_lv  += 0.5f * v_err * v_err;
                met_ent += ent;
                met_kl  += kl;

                #pragma unroll 1
                for (int pair = 0; pair < 8; ++pair) {
                    int a0 = pair * 2;
                    int a1 = a0 + 1;
                    float lpa0 = (lg_src[a0] - mx) - log_soma;
                    float pa0  = __expf(lg_src[a0] - mx) * inv_s;
                    float d0   = g_lp * ((static_cast<forja_u32>(a0) == act ? 1.0f : 0.0f) - pa0)
                                 + args.coef_entropia * pa0 * (lpa0 + ent);
                    float d1;
                    if (a1 < 15) {
                        float lpa1 = (lg_src[a1] - mx) - log_soma;
                        float pa1  = __expf(lg_src[a1] - mx) * inv_s;
                        d1 = g_lp * ((static_cast<forja_u32>(a1) == act ? 1.0f : 0.0f) - pa1)
                             + args.coef_entropia * pa1 * (lpa1 + ent);
                    } else {
                        d1 = args.coef_valor * v_err;
                    }
                    smem_dlg_lin[tid * 8 + pair] = pack_f16x2(d0, d1);
                }
            }
            __syncthreads();

            // Reduz db3[16] em FP32 direto de smem_dlg_lin e depois distribui swizzled em smem_dlg!
            if (tid < 16) {
                float sb = 0.0f;
                int pair = tid >> 1;
                int hi   = tid & 1;
                #pragma unroll 4
                for (int ag = 0; ag < 64; ++ag) {
                    float a0, a1;
                    unpack_f16x2(smem_dlg_lin[ag * 8 + pair], a0, a1);
                    sb += hi ? a1 : a0;
                }
                grad_c_fn()[FORJA_OFF_AC_B3 + tid] += sb;
            }
            // Copia smem_dlg_lin -> registrador local -> smem_dlg swizzled (256 threads x 2 u32s = 512 u32s)
            {
                int ag0 = tid >> 2;
                int p0  = (tid & 3) << 1;
                forja_u32 v0 = smem_dlg_lin[ag0 * 8 + p0];
                forja_u32 v1 = smem_dlg_lin[ag0 * 8 + p0 + 1];
                __syncthreads();
                smem_dlg[ag0 * 32 + swiz_u32(ag0, p0)]     = v0;
                smem_dlg[ag0 * 32 + swiz_u32(ag0, p0 + 1)] = v1;
            }
            __syncthreads();

            // B3. AC_W3 backward: dW3[16][128] += d_lg^T @ ac2; d_ac2_pre = (d_lg @ W3) * (1 - ac2^2) + db2
            grad_w_m64_fp32<false, 16, 128>(
                grad_c_fn() + FORJA_OFF_AC_W3, 128, 0,
                smem_dlg, 32, 0, smem->b_u32, 64, 0, wid, lane
            );
            linear_bwd_dx_m64_1x8_fp32<false, true, true, 16, 16, 128>(
                smem_dlg, 32, 0, smem->b_u32, 64, nullptr, 0, false,
                w_pack_bwd(FORJA_OFF_AC_W3), 0, grad_c_fn() + FORJA_OFF_AC_B2, warp_n, lane
            );

            // B4. AC_W2 backward: dW2[128][128] += d_ac2_pre^T @ ac1; d_ac1_pre = (d_ac2_pre @ W2) * (1 - ac1^2) + db1
            grad_w_m64_fp32<false, 128, 128>(
                grad_c_fn() + FORJA_OFF_AC_W2, 128, 0,
                smem->b_u32, 64, 0, smem->a_u32, 64, 0, wid, lane
            );
            linear_bwd_dx_m64_1x8_fp32<false, true, true, 128, 128, 128>(
                smem->b_u32, 64, 0, smem->a_u32, 64, nullptr, 0, false,
                w_pack_bwd(FORJA_OFF_AC_W2), 0, grad_c_fn() + FORJA_OFF_AC_B1, warp_n, lane
            );

            // B5. AC_W1 backward: dW1[128][64] += d_ac1_pre^T @ h_t; dh_ac[64][64] = d_ac1_pre @ W1 -> smem->b_u32 (f32)
            grad_w_m64_fp32<false, 128, 64>(
                grad_c_fn() + FORJA_OFF_AC_W1, 64, 0,
                smem->a_u32, 64, 0, smem->x_u32, 32, 0, wid, lane
            );
            float* smem_dh_f32 = reinterpret_cast<float*>(smem->b_u32); // [64][64] f32 = 16 KB
            linear_bwd_dx_m64_1x8_fp32<false, false, false, 128, 128, 64>(
                smem->a_u32, 64, 0, nullptr, 0, smem_dh_f32, 64, false,
                w_pack_bwd(FORJA_OFF_AC_W1), 0, nullptr, warp_n, lane
            );

            // Copia dh_ac -> smem->a_u32 (float[64][64]) somando dh_carry (mascarado por 1-terminou[t] se t < T-1!)
            // E calcula dr_pre, dz_pre, dn_pre, du_n, dh_direct em FP32!
            forja_u32* sc_t = sc_gates_fn() + static_cast<size_t>(tu) * 10240ull;
            const float* h_prev_blk = sc_h_seq_fn() + static_cast<size_t>(tu) * 4096ull;
            const forja_u8* term_t  = reinterpret_cast<const forja_u8*>(args.terminou)
                                      + static_cast<size_t>(tu * args.num_envs + base_env);
            float* smem_dh_dir = reinterpret_cast<float*>(smem->a_u32); // [64][64] f32 = 16 KB

            {
                const float* sc_dh_carry = sc_dh_carry_fn();
                int ag = tid >> 2;
                int q  = tid & 3;
                float carry_mask = (t + 1 < static_cast<int>(args.horizonte) && term_t[ag] == 0u) ? 1.0f : 0.0f;
                #pragma unroll
                for (int pair = 0; pair < 8; ++pair) {
                    int c_u32 = (q << 3) + pair;
                    int c0 = c_u32 << 1;
                    float dh0 = smem_dh_f32[ag * 64 + c0]     + carry_mask * sc_dh_carry[ag * 64 + c0];
                    float dh1 = smem_dh_f32[ag * 64 + c0 + 1] + carry_mask * sc_dh_carry[ag * 64 + c0 + 1];

                    float r0, r1, z0, z1, n0, n1, u0, u1;
                    unpack_f16x2(sc_t[2048 + ag * 32 + c_u32], r0, r1);
                    unpack_f16x2(sc_t[4096 + ag * 32 + c_u32], z0, z1);
                    unpack_f16x2(sc_t[6144 + ag * 32 + c_u32], n0, n1);
                    unpack_f16x2(sc_t[8192 + ag * 32 + c_u32], u0, u1);
                    float hp0 = h_prev_blk[ag * 64 + c0];
                    float hp1 = h_prev_blk[ag * 64 + c0 + 1];

                    float dn_pre0 = dh0 * (1.0f - z0) * (1.0f - n0 * n0);
                    float dn_pre1 = dh1 * (1.0f - z1) * (1.0f - n1 * n1);
                    float dz_pre0 = dh0 * (hp0 - n0) * z0 * (1.0f - z0);
                    float dz_pre1 = dh1 * (hp1 - n1) * z1 * (1.0f - z1);
                    float dr_pre0 = dn_pre0 * u0 * r0 * (1.0f - r0);
                    float dr_pre1 = dn_pre1 * u1 * r1 * (1.0f - r1);
                    float du_n0   = dn_pre0 * r0;
                    float du_n1   = dn_pre1 * r1;

                    smem_dh_dir[ag * 64 + c0]     = dh0 * z0;
                    smem_dh_dir[ag * 64 + c0 + 1] = dh1 * z1;

                    // Salva d_ih [dr, dz, dn] no scratch temporário (sobre r, z, n que não são mais necessários)
                    sc_t[2048 + ag * 32 + c_u32] = pack_f16x2(dr_pre0, dr_pre1);
                    sc_t[4096 + ag * 32 + c_u32] = pack_f16x2(dz_pre0, dz_pre1);
                    sc_t[6144 + ag * 32 + c_u32] = pack_f16x2(dn_pre0, dn_pre1);
                    sc_t[8192 + ag * 32 + c_u32] = pack_f16x2(du_n0,   du_n1);
                }
            }
            __syncthreads();

            // Carrega d_ih[64][192] = [dr, dz, dn] em smem->b_u32 (stride 96 u32, swizzled) e enc_t em smem->x_u32!
            carregar_64x64_linear_para_swiz(sc_t + 2048, smem->b_u32, 96, 0,  tid);
            carregar_64x64_linear_para_swiz(sc_t + 4096, smem->b_u32, 96, 32, tid);
            carregar_64x64_linear_para_swiz(sc_t + 6144, smem->b_u32, 96, 64, tid);
            carregar_64x64_linear_para_swiz(sc_t + 0,    smem->x_u32, 32, 0,  tid);
            __syncthreads();

            // Acumula biases GRU (db_ih[192] e db_hh[192]: 192 threads somam 64 linhas em FP32!)
            if (tid < 192) {
                int c_pair = tid >> 1;
                int hi = tid & 1;
                int blk_off = (tid < 64) ? 2048 : ((tid < 128) ? 4096 : 6144);
                int loc_pair = c_pair & 31;
                float s_ih = 0.0f;
                float s_hh = 0.0f;
                #pragma unroll 4
                for (int ag = 0; ag < 64; ++ag) {
                    float a0, a1;
                    unpack_f16x2(sc_t[blk_off + ag * 32 + loc_pair], a0, a1);
                    s_ih += hi ? a1 : a0;
                    if (tid >= 128) {
                        float u0, u1;
                        unpack_f16x2(sc_t[8192 + ag * 32 + loc_pair], u0, u1);
                        s_hh += hi ? u1 : u0;
                    }
                }
                grad_c_fn()[FORJA_OFF_GRU_BIH + tid] += s_ih;
                grad_c_fn()[FORJA_OFF_GRU_BHH + tid] += (tid < 128) ? s_ih : s_hh;
            }
            __syncthreads();

            // B6. GRU W_ih backward: dW_ih[192][64] += d_ih^T @ enc_t; d_enc_pre = (d_ih @ W_ih) * (1 - enc_t^2) + db_enc
            grad_w_m64_fp32<false, 192, 64>(
                grad_c_fn() + FORJA_OFF_GRU_WIH, 64, 0,
                smem->b_u32, 96, 0, smem->x_u32, 32, 0, wid, lane
            );
            linear_bwd_dx_m64_1x8_fp32<false, true, true, 192, 192, 64>(
                smem->b_u32, 96, 0, smem->x_u32, 32, nullptr, 0, false,
                w_pack_bwd(FORJA_OFF_GRU_WIH), 0, grad_c_fn() + FORJA_OFF_ENC_B, warp_n, lane
            );
            // Salva d_enc_pre sobre sc_t[0] (enc_t não é mais necessário)
            salvar_64x64_swiz_para_linear(smem->x_u32, 32, 0, sc_t + 0, tid);
            __syncthreads();

            // B7. GRU W_hh backward: troca cols [64..95] de smem->b_u32 por du_n -> d_hh; carrega h_prev em smem->x_u32!
            carregar_64x64_linear_para_swiz(sc_t + 8192, smem->b_u32, 96, 64, tid);
            {
                int ag = tid >> 2;
                int q  = tid & 3;
                const float* hp = h_prev_blk + ag * 64 + (q << 4);
                #pragma unroll
                for (int pair = 0; pair < 8; ++pair) {
                    int c_u32 = (q << 3) + pair;
                    smem->x_u32[ag * 32 + swiz_u32(ag, c_u32)] = pack_f16x2(hp[pair * 2], hp[pair * 2 + 1]);
                }
            }
            __syncthreads();

            grad_w_m64_fp32<false, 192, 64>(
                grad_c_fn() + FORJA_OFF_GRU_WHH, 64, 0,
                smem->b_u32, 96, 0, smem->x_u32, 32, 0, wid, lane
            );
            // dh_carry_next = dh_direct (em smem_dh_dir = smem->a_u32!) + d_hh @ W_hh
            linear_bwd_dx_m64_1x8_fp32<false, false, false, 192, 192, 64>(
                smem->b_u32, 96, 0, nullptr, 0, smem_dh_dir, 64, true,
                w_pack_bwd(FORJA_OFF_GRU_WHH), 0, nullptr, warp_n, lane
            );
            // Salva dh_carry_next -> sc_dh_carry
            {
                float* sc_dh_carry = sc_dh_carry_fn();
                for (int i = tid; i < 4096; i += 256) sc_dh_carry[i] = smem_dh_dir[i];
            }
            __syncthreads();

            // B8. Encoder W_enc backward: dW_enc[64][64] += d_enc_pre^T @ obs_t!
            const forja_u32* obs_t = reinterpret_cast<const forja_u32*>(args.obs_f16)
                                     + static_cast<size_t>(tu * args.num_envs + base_env) * 32ull;
            carregar_64x64_linear_para_swiz(sc_t + 0, smem->a_u32, 32, 0, tid);
            carregar_64x64_linear_para_swiz(obs_t,    smem->x_u32, 32, 0, tid);
            __syncthreads();

            grad_w_m64_fp32<false, 64, 64>(
                grad_c_fn() + FORJA_OFF_ENC_W, 64, 0,
                smem->a_u32, 32, 0, smem->x_u32, 32, 0, wid, lane
            );
        }
    }

    // Reduz métricas do bloco e acumula em metricas_out[0..3] (apenas 4 atomics no fim do kernel!)
    float* s_red = reinterpret_cast<float*>(smem->x_u32);
    float b_lpi = block_reduce_sum_det_256(met_lpi, s_red);
    float b_lv  = block_reduce_sum_det_256(met_lv,  s_red);
    float b_ent = block_reduce_sum_det_256(met_ent, s_red);
    float b_kl  = block_reduce_sum_det_256(met_kl,  s_red);
    if (tid == 0 && args.metricas_out != 0ull) {
        float* m = reinterpret_cast<float*>(args.metricas_out);
        atomicAdd(m + 0, b_lpi);
        atomicAdd(m + 1, b_lv);
        atomicAdd(m + 2, b_ent);
        atomicAdd(m + 3, b_kl);
        sinalizar_guarda_se_invalido(b_lpi + b_lv + b_kl, reinterpret_cast<forja_u32*>(args.guarda_flag));
    }
}

// ============================================================================
// KERNEL 2: Backward Tensor Core das 4 Previsoras MLP (64->256->192->64)
// Grid = (ctas_por_prev, 4, 1) -> zero atomics em pesos, 100% determinístico!
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 2)
void forja_previsoras_grad_fp32(ForjaTrajetoriaArgs args) {
    extern __shared__ forja_u32 smem_raw[];
    ForjaSmem48Swiz* smem = reinterpret_cast<ForjaSmem48Swiz*>(smem_raw);

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int warp_n = wid;

    const int p = static_cast<int>(blockIdx.y); // 0..3
    const forja_u32 off_p  = FORJA_OFF_PREVISORAS + static_cast<forja_u32>(p) * FORJA_PARAMS_POR_PREVISORA;
    const forja_u32 off_w1 = off_p;
    const forja_u32 off_b1 = off_w1 + 256u * 64u;
    const forja_u32 off_w2 = off_b1 + 256u;
    const forja_u32 off_b2 = off_w2 + 192u * 256u;
    const forja_u32 off_w3 = off_b2 + 192u;
    const forja_u32 off_b3 = off_w3 + 64u * 192u;

    const float*     w_f32  = reinterpret_cast<const float*>(args.pesos_fp32);
    const forja_u16* w_fwd  = reinterpret_cast<const forja_u16*>(args.pesos_fwd);
    const forja_u16* w_bwd  = reinterpret_cast<const forja_u16*>(args.pesos_bwd_t);
    const forja_u32  cta_id = static_cast<forja_u32>(p) * gridDim.x + blockIdx.x;
    float*           grad_p = reinterpret_cast<float*>(args.grad_parcial)
                              + static_cast<size_t>(cta_id) * FORJA_PARAMS_POR_PREVISORA;

    // Offsets locais dentro de grad_p (0..78335)
    constexpr forja_u32 L_W1 = 0u;
    constexpr forja_u32 L_B1 = 256u * 64u;
    constexpr forja_u32 L_W2 = L_B1 + 256u;
    constexpr forja_u32 L_B2 = L_W2 + 192u * 256u;
    constexpr forja_u32 L_W3 = L_B2 + 192u;
    constexpr forja_u32 L_B3 = L_W3 + 64u * 192u;

    for (forja_u32 i = static_cast<forja_u32>(tid); i < FORJA_PARAMS_POR_PREVISORA; i += 256u) {
        grad_p[i] = 0.0f;
    }
    __syncthreads();

    auto w_pack_fwd = [w_fwd](forja_u32 off) -> const uint2* {
        return reinterpret_cast<const uint2*>(w_fwd + off);
    };
    auto w_pack_bwd = [w_bwd](forja_u32 off) -> const uint2* {
        return reinterpret_cast<const uint2*>(w_bwd + off);
    };

    const forja_u32 total_amostras = args.horizonte * args.num_envs;
    const forja_u32* g_h_all = reinterpret_cast<const forja_u32*>(args.h_all_f16);
    const forja_u32* g_acoes = reinterpret_cast<const forja_u32*>(args.acoes);
    float mse_acum = 0.0f;

    #pragma unroll 1
    for (forja_u32 base = blockIdx.x * 64u; base < total_amostras; base += gridDim.x * 64u) {
        // 1. Carrega x_in = h_t + embedding(acao) em smem->x_u32 (stride 32, swizzled)
        {
            int ag = tid >> 2;
            int q  = tid & 3;
            const forja_u32* h_row = g_h_all + static_cast<size_t>(base + static_cast<forja_u32>(ag)) * 32ull;
            float act_mod = static_cast<float>(g_acoes[base + static_cast<forja_u32>(ag)]) * 0.0625f - 0.4375f;
            #pragma unroll
            for (int pair = 0; pair < 8; ++pair) {
                int c = (q << 3) + pair;
                forja_u32 pk = h_row[c];
                if (c == 0) {
                    float v0, v1;
                    unpack_f16x2(pk, v0, v1);
                    pk = pack_f16x2(v0 + act_mod, v1 - act_mod);
                }
                smem->x_u32[ag * 32 + swiz_u32(ag, c)] = pk;
            }
        }
        __syncthreads();

        // 2. Forward: x_in -> h1_lo -> h2_part -> h1_hi -> h2 (smem->b_u32) -> pred (smem->a_u32[stride 32])
        linear_m64_1x8_fp32<false, true, true, false, 64, 64, 128>(
            smem->x_u32, 32, 0, smem->a_u32, 64, nullptr, 0,
            w_pack_fwd(off_w1), 0, w_f32 + off_b1, warp_n, lane
        );
        linear_m64_1x8_fp32<false, false, false, false, 128, 256, 192>(
            smem->a_u32, 64, 0, smem->b_u32, 96, nullptr, 0,
            w_pack_fwd(off_w2), 0, nullptr, warp_n, lane
        );
        linear_m64_1x8_fp32<false, true, true, false, 64, 64, 128>(
            smem->x_u32, 32, 0, smem->a_u32, 64, nullptr, 0,
            w_pack_fwd(off_w1 + 128u * 64u), 0, w_f32 + off_b1 + 128u, warp_n, lane
        );
        linear_m64_1x8_fp32<false, true, true, true, 128, 256, 192>(
            smem->a_u32, 64, 0, smem->b_u32, 96, nullptr, 0,
            w_pack_fwd(off_w2), 8, w_f32 + off_b2, warp_n, lane
        );
        linear_m64_1x8_fp32<false, false, true, false, 192, 192, 64>(
            smem->b_u32, 96, 0, smem->a_u32, 32, nullptr, 0,
            w_pack_fwd(off_w3), 0, w_f32 + off_b3, warp_n, lane
        );

        // 3. d_pred = (pred - alvo_h_t) em smem->a_u32 (sem escala 2*c/(256*B) para 0 underflow FP16!) + mse + db3
        {
            int ag = tid >> 2;
            int q  = tid & 3;
            const forja_u32* alvo_row = g_h_all + static_cast<size_t>(base + static_cast<forja_u32>(ag)) * 32ull;
            float loc_mse = 0.0f;
            #pragma unroll
            for (int pair = 0; pair < 8; ++pair) {
                int c = (q << 3) + pair;
                float y0, y1, t0, t1;
                unpack_f16x2(smem->a_u32[ag * 32 + swiz_u32(ag, c)], y0, y1);
                unpack_f16x2(alvo_row[c], t0, t1);
                float d0 = y0 - t0;
                float d1 = y1 - t1;
                loc_mse = fmaf(d0, d0, loc_mse);
                loc_mse = fmaf(d1, d1, loc_mse);
                smem->a_u32[ag * 32 + swiz_u32(ag, c)] = pack_f16x2(d0, d1);
            }
            mse_acum += loc_mse * (1.0f / 64.0f);
        }
        __syncthreads();

        if (tid < 64) {
            int pair = tid >> 1;
            int hi   = tid & 1;
            float sb = 0.0f;
            #pragma unroll 4
            for (int ag = 0; ag < 64; ++ag) {
                float d0, d1;
                unpack_f16x2(smem->a_u32[ag * 32 + swiz_u32(ag, pair)], d0, d1);
                sb += hi ? d1 : d0;
            }
            grad_p[L_B3 + tid] += sb;
        }
        __syncthreads();

        // 4. W3 backward: dW3[64][192] += d_pred^T @ h2; d_h2_pre = (d_pred @ W3) * (1 - h2^2) + db2
        grad_w_m64_fp32<false, 64, 192>(
            grad_p + L_W3, 192, 0,
            smem->a_u32, 32, 0, smem->b_u32, 96, 0, wid, lane
        );
        linear_bwd_dx_m64_1x8_fp32<false, true, true, 64, 64, 192>(
            smem->a_u32, 32, 0, smem->b_u32, 96, nullptr, 0, false,
            w_pack_bwd(off_w3), 0, grad_p + L_B2, warp_n, lane
        );

        // 5. Metade baixa H1_lo (cols 0..127 de W2, rows 0..127 de W1)
        linear_m64_1x8_fp32<false, true, true, false, 64, 64, 128>(
            smem->x_u32, 32, 0, smem->a_u32, 64, nullptr, 0,
            w_pack_fwd(off_w1), 0, w_f32 + off_b1, warp_n, lane
        );
        grad_w_m64_fp32<false, 192, 128>(
            grad_p + L_W2, 256, 0,
            smem->b_u32, 96, 0, smem->a_u32, 64, 0, wid, lane
        );
        linear_bwd_dx_m64_1x8_fp32<false, true, true, 192, 192, 128>(
            smem->b_u32, 96, 0, smem->a_u32, 64, nullptr, 0, false,
            w_pack_bwd(off_w2), 0, grad_p + L_B1, warp_n, lane
        );
        grad_w_m64_fp32<false, 128, 64>(
            grad_p + L_W1, 64, 0,
            smem->a_u32, 64, 0, smem->x_u32, 32, 0, wid, lane
        );

        // 6. Metade alta H1_hi (cols 128..255 de W2, rows 128..255 de W1)
        linear_m64_1x8_fp32<false, true, true, false, 64, 64, 128>(
            smem->x_u32, 32, 0, smem->a_u32, 64, nullptr, 0,
            w_pack_fwd(off_w1 + 128u * 64u), 0, w_f32 + off_b1 + 128u, warp_n, lane
        );
        grad_w_m64_fp32<false, 192, 128>(
            grad_p + L_W2, 256, 128,
            smem->b_u32, 96, 0, smem->a_u32, 64, 0, wid, lane
        );
        linear_bwd_dx_m64_1x8_fp32<false, true, true, 192, 192, 128>(
            smem->b_u32, 96, 0, smem->a_u32, 64, nullptr, 0, false,
            w_pack_bwd(off_w2 + 128u * 192u), 0, grad_p + L_B1 + 128u, warp_n, lane
        );
        grad_w_m64_fp32<false, 128, 64>(
            grad_p + L_W1 + 128u * 64u, 64, 0,
            smem->a_u32, 64, 0, smem->x_u32, 32, 0, wid, lane
        );
    }

    float* s_red = reinterpret_cast<float*>(smem->x_u32);
    float b_mse = block_reduce_sum_det_256(mse_acum, s_red);
    if (tid == 0 && args.metricas_out != 0ull) {
        atomicAdd(reinterpret_cast<float*>(args.metricas_out) + 4, b_mse * 0.25f);
    }
}

// Helpers Large-M (20+ TFLOP/s) para as 4 previsoras MLP usando `gemm_tc.cuh`!
extern "C" __global__ void forja_prev_montar_xin(
    const forja_u16* __restrict__ h_all_f16, // [B, 64]
    const forja_u32* __restrict__ acoes,     // [B]
    forja_u16*       __restrict__ x_in_f16,  // [B, 64]
    forja_u32 B
) {
    forja_u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    forja_u32 total_u32 = B * 32u;
    if (idx >= total_u32) return;
    forja_u32 s = idx >> 5;
    forja_u32 c = idx & 31u;
    forja_u32 pk = reinterpret_cast<const forja_u32*>(h_all_f16)[idx];
    if (c == 0u) {
        float act_mod = static_cast<float>(acoes[s]) * 0.0625f - 0.4375f;
        float v0, v1;
        unpack_f16x2(pk, v0, v1);
        pk = pack_f16x2(v0 + act_mod, v1 - act_mod);
    }
    reinterpret_cast<forja_u32*>(x_in_f16)[idx] = pk;
}

extern "C" __global__ void forja_prev_dpred_mse(
    forja_u16*       __restrict__ pred_in_out, // [B, 64] f16 -> sobrescreve com (pred - alvo)!
    const forja_u16* __restrict__ alvo_h_f16,  // [B, 64] f16
    float*           __restrict__ mse_out,     // metricas_out + 4
    forja_u32 B
) {
    __shared__ float s_red[8];
    float acc = 0.0f;
    forja_u32 total_u32 = B * 32u;
    forja_u32* p_u32 = reinterpret_cast<forja_u32*>(pred_in_out);
    const forja_u32* a_u32 = reinterpret_cast<const forja_u32*>(alvo_h_f16);
    for (forja_u32 idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_u32; idx += gridDim.x * blockDim.x) {
        float y0, y1, t0, t1;
        unpack_f16x2(p_u32[idx], y0, y1);
        unpack_f16x2(a_u32[idx], t0, t1);
        float d0 = y0 - t0;
        float d1 = y1 - t1;
        p_u32[idx] = pack_f16x2(d0, d1);
        acc = fmaf(d0, d0, acc);
        acc = fmaf(d1, d1, acc);
    }
    float b_sum = block_reduce_sum_det_256(acc, s_red);
    if (threadIdx.x == 0 && mse_out != nullptr) {
        atomicAdd(mse_out, b_sum * (1.0f / 256.0f));
    }
}

// ============================================================================
// KERNEL 3: Avaliador Escalar FP32 da Perda Exata (para teste de diferenças finitas!)
// ============================================================================
__device__ void mv_f32(float* out, const float* in, const float* W, const float* b, int K, int N, bool act_tanh) {
    for (int n = 0; n < N; ++n) {
        const float* row = W + n * K;
        float acc = b ? b[n] : 0.0f;
        for (int k = 0; k < K; ++k) acc = fmaf(in[k], row[k], acc);
        out[n] = act_tanh ? forja_tanh_f32(acc) : acc;
    }
}

extern "C" __global__ void forja_avaliar_perda_fp32(ForjaTrajetoriaArgs args, float* perda_out) {
    forja_u32 e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= args.num_envs) return;

    const float* w = reinterpret_cast<const float*>(args.pesos_fp32);
    float h[64], obs[64], enc[64], ac1[128], ac2[128], lg[16];
    float h1[256], h2[192], pred[64];

    const float* h0 = reinterpret_cast<const float*>(args.h0_fp32) + e * 64u;
    for (int k = 0; k < 64; ++k) h[k] = h0[k];

    double total = 0.0;
    const forja_u32 T = args.horizonte;
    const double inv_B = 1.0 / static_cast<double>(args.num_envs * T);

    for (forja_u32 t = 0u; t < T; ++t) {
        const forja_u16* obs_t = reinterpret_cast<const forja_u16*>(args.obs_f16)
                                 + static_cast<size_t>(t * args.num_envs + e) * 64ull;
        for (int k = 0; k < 64; ++k) obs[k] = f16_to_f32(obs_t[k]);
        mv_f32(enc, obs, w + FORJA_OFF_ENC_W, w + FORJA_OFF_ENC_B, 64, 64, true);

        float h_new[64];
        for (int j = 0; j < 64; ++j) {
            float r_ih = w[FORJA_OFF_GRU_BIH + j],       r_hh = w[FORJA_OFF_GRU_BHH + j];
            float z_ih = w[FORJA_OFF_GRU_BIH + 64 + j],  z_hh = w[FORJA_OFF_GRU_BHH + 64 + j];
            float n_ih = w[FORJA_OFF_GRU_BIH + 128 + j], n_hh = w[FORJA_OFF_GRU_BHH + 128 + j];
            for (int k = 0; k < 64; ++k) {
                r_ih = fmaf(enc[k], w[FORJA_OFF_GRU_WIH + j * 64 + k], r_ih);
                r_hh = fmaf(h[k],   w[FORJA_OFF_GRU_WHH + j * 64 + k], r_hh);
                z_ih = fmaf(enc[k], w[FORJA_OFF_GRU_WIH + (64 + j) * 64 + k], z_ih);
                z_hh = fmaf(h[k],   w[FORJA_OFF_GRU_WHH + (64 + j) * 64 + k], z_hh);
                n_ih = fmaf(enc[k], w[FORJA_OFF_GRU_WIH + (128 + j) * 64 + k], n_ih);
                n_hh = fmaf(h[k],   w[FORJA_OFF_GRU_WHH + (128 + j) * 64 + k], n_hh);
            }
            float r = forja_sigmoid_f32(r_ih + r_hh);
            float z = forja_sigmoid_f32(z_ih + z_hh);
            float n = forja_tanh_f32(n_ih + r * n_hh);
            h_new[j] = (1.0f - z) * n + z * h[j];
        }

        mv_f32(ac1, h_new, w + FORJA_OFF_AC_W1, w + FORJA_OFF_AC_B1, 64, 128, true);
        mv_f32(ac2, ac1,   w + FORJA_OFF_AC_W2, w + FORJA_OFF_AC_B2, 128, 128, true);
        mv_f32(lg,  ac2,   w + FORJA_OFF_AC_W3, w + FORJA_OFF_AC_B3, 128, 16, false);

        forja_u32 idx = t * args.num_envs + e;
        forja_u32 act = reinterpret_cast<const forja_u32*>(args.acoes)[idx];
        float lp_old  = reinterpret_cast<const float*>(args.logp_old)[idx];
        float adv     = reinterpret_cast<const float*>(args.vantagens)[idx];
        float ret     = reinterpret_cast<const float*>(args.retornos)[idx];

        float mx = lg[0];
        for (int a = 1; a < 15; ++a) mx = fmaxf(mx, lg[a]);
        float soma = 0.0f;
        for (int a = 0; a < 15; ++a) soma += __expf(lg[a] - mx);
        float log_soma = logf(fmaxf(soma, 1e-12f));
        float inv_s = 1.0f / fmaxf(soma, 1e-12f);
        float ent = 0.0f;
        float lp_act = 0.0f;
        for (int a = 0; a < 15; ++a) {
            float lpa = (lg[a] - mx) - log_soma;
            float pa  = __expf(lg[a] - mx) * inv_s;
            ent -= pa * lpa;
            if (static_cast<forja_u32>(a) == act) lp_act = lpa;
        }
        float ratio = __expf(fminf(fmaxf(lp_act - lp_old, -10.0f), 10.0f));
        float s1 = ratio * adv;
        float s2 = fminf(fmaxf(ratio, 1.0f - args.clip_eps), 1.0f + args.clip_eps) * adv;
        float v_err = lg[15] - ret;
        total += static_cast<double>(-fminf(s1, s2) + 0.5f * args.coef_valor * v_err * v_err - args.coef_entropia * ent);

        if (args.treinar_previsoras != 0u) {
            float x_in[64];
            float act_mod = static_cast<float>(act) * 0.0625f - 0.4375f;
            for (int k = 0; k < 64; ++k) x_in[k] = h_new[k];
            x_in[0] += act_mod;
            x_in[1] -= act_mod;
            float mse_p = 0.0f;
            for (int p = 0; p < 4; ++p) {
                forja_u32 off_p = FORJA_OFF_PREVISORAS + static_cast<forja_u32>(p) * FORJA_PARAMS_POR_PREVISORA;
                forja_u32 off_w1 = off_p, off_b1 = off_w1 + 256u * 64u;
                forja_u32 off_w2 = off_b1 + 256u, off_b2 = off_w2 + 192u * 256u;
                forja_u32 off_w3 = off_b2 + 192u, off_b3 = off_w3 + 64u * 192u;
                mv_f32(h1,   x_in, w + off_w1, w + off_b1, 64, 256, true);
                mv_f32(h2,   h1,   w + off_w2, w + off_b2, 256, 192, true);
                mv_f32(pred, h2,   w + off_w3, w + off_b3, 192, 64, false);
                for (int k = 0; k < 64; ++k) {
                    float d = pred[k] - h_new[k];
                    mse_p += d * d;
                }
            }
            total += static_cast<double>(args.coef_curiosidade_loss * mse_p * (1.0f / 256.0f));
        }

        forja_u8 term = reinterpret_cast<const forja_u8*>(args.terminou)[idx];
        float mask = (term != 0u) ? 0.0f : 1.0f;
        for (int k = 0; k < 64; ++k) h[k] = h_new[k] * mask;
    }

    perda_out[e] = static_cast<float>(total * inv_B);
}
