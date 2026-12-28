// Megakernel persistente v4 de referência (~741.12 kFLOPs/passo: GRU H=64 + AC + 4x Previsoras MLP).
// Combina TODOS os ganhos de silício descobertos no profiling da RTX 3060 (sm_86):
//   - M = 64 agentes/CTA, 256 threads (8 warps = 2x4, 32 agentes/warp = 2x m16)
//   - SRAM = exatamente 48,0 KB (smem_X 8KB + smem_A 16KB + smem_B 24KB com Swizzle<3,2,3> XOR = 0 bank conflicts!)
//   - 2 CTAs/SM na RTX 3060/L4 = 16 warps/SM COM sobreposição inter-CTA + 128 regs/thread (0 spill!)
//   - Software pipelining de b_cur/b_nxt + `asm` não-volátil em HMMA -> saturação real dos Tensor Cores!
//   - H1=256 em apenas 2 metades de 128 (N_CHUNKS=1 em W1, W2 e W3 -> zero recarga de A!)
//   - Portões da GRU, estado oculto h_t, Actor/Critic e erro intrínseco ESTRITAMENTE em FP32!

#include "forja_abi.h"
#include "forja_types.cuh"
#include "philox.cuh"
#include "morton.cuh"
#include "arch_traits.cuh"
#include "guard.cuh"
#include "mma_tiles.cuh"

// Exatamente 49.152 B = 48,0 KB -> 2 CTAs/SM (96 KB <= 100 KB) em sm_86/sm_89, 3 CTAs/SM em sm_80, 4 em sm_90a!
struct alignas(128) ForjaSmem48Swiz {
    forja_u32 x_u32[64 * 32]; //  8.192 B: [64][64]  halves (stride 32 u32, swizzle XOR)
    forja_u32 a_u32[64 * 64]; // 16.384 B: [64][128] halves (stride 64 u32, swizzle XOR)
    forja_u32 b_u32[64 * 96]; // 24.576 B: [64][192] halves (stride 96 u32, swizzle XOR; ou [64][64] floats = 16 KB!)
};

static_assert(sizeof(ForjaSmem48Swiz) == 49152, "ForjaSmem48Swiz deve ter exatamente 49.152 B (48 KB)");

__device__ __forceinline__ float construir_obs_canal(
    int ch,
    float px, float pz, float vx, float vz, float rumo, float energia,
    float ax, float az, float lado_mundo, forja_u32 intervencao,
    const Philox4& rnd
) {
    float inv_meio = 2.0f / lado_mundo;
    float nx = px * inv_meio;
    float nz = pz * inv_meio;
    float dx = (ax - px) * inv_meio;
    float dz = (az - pz) * inv_meio;
    if (intervencao == 1u) {
        nx = -nx;
        dx = -dx;
    }
    float dist = sqrtf(dx * dx + dz * dz + 1e-6f);
    float s = __sinf(rumo);
    float c = __cosf(rumo);
    float rel_frente = (dx * s + dz * c) / dist;
    float rel_lado   = (dx * c - dz * s) / dist;
    float ruido = (u32_to_uniform01(rnd.x ^ (static_cast<forja_u32>(ch) * 2654435761u)) - 0.5f) * 0.02f;

    switch (ch & 15) {
        case 0:  return nx;
        case 1:  return nz;
        case 2:  return vx * 0.25f;
        case 3:  return vz * 0.25f;
        case 4:  return s;
        case 5:  return c;
        case 6:  return energia * 2.0f - 1.0f;
        case 7:  return rel_frente;
        case 8:  return rel_lado;
        case 9:  return 1.0f / (1.0f + dist * 4.0f);
        case 10: return __sinf(nx * 3.1415926f * static_cast<float>(1 + (ch >> 4)));
        case 11: return __cosf(nz * 3.1415926f * static_cast<float>(1 + (ch >> 4)));
        case 12: return forja_tanh_f32((px + pz) * inv_meio * 0.5f + static_cast<float>(ch >> 4) * 0.1f);
        case 13: return 1.0f - fminf(1.0f, fabsf(nx));
        case 14: return 1.0f - fminf(1.0f, fabsf(nz));
        default: return (intervencao == 2u ? -0.5f : 0.25f) * energia + ruido;
    }
}

__device__ __forceinline__ float passo_mundo_2d(
    forja_u32 acao,
    float& px, float& pz, float& vx, float& vz, float& rumo, float& energia,
    float& ax, float& az,
    float lado_mundo, forja_u32 intervencao,
    const Philox4& rnd,
    forja_u8& terminou_out
) {
    terminou_out = 0u;
    float d_prev = sqrtf((ax - px) * (ax - px) + (az - pz) * (az - pz) + 1e-6f);

    float giro = 0.0f;
    float empuxo = 0.0f;
    if (acao > 0u) {
        int dir_idx = static_cast<int>((acao - 1u) % 7u) - 3;
        int vel_idx = static_cast<int>((acao - 1u) / 7u);
        giro = static_cast<float>(dir_idx) * 0.18f;
        empuxo = (vel_idx == 1) ? 1.45f : 0.85f;
    }
    rumo += giro;
    if (rumo > 3.14159265f)  rumo -= 6.28318530f;
    if (rumo < -3.14159265f) rumo += 6.28318530f;

    float fx = __sinf(rumo) * empuxo;
    float fz = __cosf(rumo) * empuxo;
    vx = vx * 0.72f + fx * 0.28f;
    vz = vz * 0.72f + fz * 0.28f;

    float meio = lado_mundo * 0.48f;
    float nx = px + vx * 0.45f;
    float nz = pz + vz * 0.45f;
    float pen_borda = 0.0f;
    if (nx > meio)  { nx = meio;  vx = -vx * 0.3f; pen_borda -= 0.04f; }
    if (nx < -meio) { nx = -meio; vx = -vx * 0.3f; pen_borda -= 0.04f; }
    if (nz > meio)  { nz = meio;  vz = -vz * 0.3f; pen_borda -= 0.04f; }
    if (nz < -meio) { nz = -meio; vz = -vz * 0.3f; pen_borda -= 0.04f; }
    px = nx;
    pz = nz;

    float d2 = (ax - px) * (ax - px) + (az - pz) * (az - pz);
    float d = sqrtf(d2 + 1e-6f);
    float gasto = (intervencao == 2u ? 0.008f : 0.003f) + 0.0015f * empuxo;
    energia = fmaxf(0.0f, energia - gasto);

    float progresso = (d_prev - d) * 0.35f;
    float rew = pen_borda + progresso + 0.02f / (1.0f + d * 0.10f);
    if (d < 4.5f) {
        rew += (intervencao == 2u) ? 1.2f : 2.5f;
        energia = fminf(1.0f, energia + 0.50f);
        ax = (u32_to_uniform01(rnd.z) - 0.5f) * lado_mundo * 0.70f;
        az = (u32_to_uniform01(rnd.w) - 0.5f) * lado_mundo * 0.70f;
    }
    if (energia <= 0.001f) {
        rew -= 0.5f;
        energia = 1.0f;
        terminou_out = 1u;
    }
    return rew;
}

// ============================================================================
// KERNEL 1: Megakernel Tensor Core v5 (M=64, 2 CTAs/SM, 48KB Swizzled, Pipelined!)
// ============================================================================
template <bool USE_BF16, bool FAST_FP16_PREV, bool GRAVAR_TRAJ>
__device__ void executar_megakernel_tc(ForjaMegakernelArgs args) {
    extern __shared__ forja_u32 smem_raw[];
    ForjaSmem48Swiz* smem = reinterpret_cast<ForjaSmem48Swiz*>(smem_raw);

    const int tid    = threadIdx.x; // 0..255
    const int wid    = tid >> 5;    // 0..7 = warp_n (grade 1x8: cada warp cobre todos os M=64 agentes!)
    const int lane   = tid & 31;    // 0..31
    const int warp_n = wid;         // 0..7
    const int grp    = lane >> 2;   // 0..7
    const int t4     = lane & 3;    // 0..3

    const float*     w_f32  = reinterpret_cast<const float*>(args.pesos_fp32);
    const forja_u16* w_m16  = reinterpret_cast<const forja_u16*>(args.pesos_misto);
    float*           g_gruh = reinterpret_cast<float*>(args.gru_h);
    const ForjaTrajetoriaArgs* traj = GRAVAR_TRAJ
        ? reinterpret_cast<const ForjaTrajetoriaArgs*>(args.trajetoria_ptr)
        : nullptr;

    auto w_pack = [w_m16](forja_u32 off) -> const uint2* {
        return reinterpret_cast<const uint2*>(w_m16 + off);
    };

    for (forja_u32 base_env = blockIdx.x * 64u; base_env < args.num_envs; base_env += gridDim.x * 64u) {
        float px = 0.0f, pz = 0.0f, vx = 0.0f, vz = 0.0f;
        float rumo = 0.0f, ene = 1.0f, ax = 0.0f, az = 0.0f;
        float rew_acum = 0.0f, val_ult = 0.0f, logp_ult = 0.0f, cur_ult = 0.0f;
        forja_u32 act_ult = 0u;

        if (tid < 64) {
            forja_u32 e = base_env + static_cast<forja_u32>(tid);
            px   = reinterpret_cast<const float*>(args.pos_x)[e];
            pz   = reinterpret_cast<const float*>(args.pos_z)[e];
            vx   = reinterpret_cast<const float*>(args.vel_x)[e];
            vz   = reinterpret_cast<const float*>(args.vel_z)[e];
            rumo = reinterpret_cast<const float*>(args.rumo)[e];
            ene  = reinterpret_cast<const float*>(args.energia)[e];
            ax   = reinterpret_cast<const float*>(args.alvo_x)[e];
            az   = reinterpret_cast<const float*>(args.alvo_z)[e];
        }

        // Quando grava trajetória para TBPTT/PPO: salva h0_fp32 antes do primeiro passo!
        if constexpr (GRAVAR_TRAJ) {
            if (traj != nullptr) {
                float* g_h0 = reinterpret_cast<float*>(traj->h0_fp32);
                int ag = tid >> 2;
                int q  = tid & 3;
                forja_u32 env_id = base_env + static_cast<forja_u32>(ag);
                const float* src_h = g_gruh + env_id * 64u + (q << 4);
                float* dst_h0      = g_h0   + env_id * 64u + (q << 4);
                #pragma unroll
                for (int k = 0; k < 16; ++k) dst_h0[k] = src_h[k];
            }
            __syncthreads();
        }

        const forja_u32 total_iter = GRAVAR_TRAJ ? (args.passos_por_onda + 1u) : args.passos_por_onda;

        for (forja_u32 passo = 0u; passo < total_iter; ++passo) {
            const bool eh_bootstrap = GRAVAR_TRAJ && (passo == args.passos_por_onda);
            const forja_u32 tick = args.tick_base + passo;

            // --- 1. Observação [64][64] em smem->x_u32 (swizzled, stride 32) ---
            float* phys_s = reinterpret_cast<float*>(smem->a_u32);
            if (tid < 64) {
                phys_s[tid * 8 + 0] = px; phys_s[tid * 8 + 1] = pz;
                phys_s[tid * 8 + 2] = vx; phys_s[tid * 8 + 3] = vz;
                phys_s[tid * 8 + 4] = rumo; phys_s[tid * 8 + 5] = ene;
                phys_s[tid * 8 + 6] = ax; phys_s[tid * 8 + 7] = az;
            }
            __syncthreads();

            {
                int ag = tid >> 2; // 0..63
                int q  = tid & 3;  // 0..3 -> 16 canais (8 pares u32)
                forja_u32 env_id = base_env + static_cast<forja_u32>(ag);
                Philox4 rnd_obs = philox4x32_10(args.semente_lo, args.semente_hi, env_id, tick, 0u);
                float l_px = phys_s[ag * 8 + 0], l_pz = phys_s[ag * 8 + 1];
                float l_vx = phys_s[ag * 8 + 2], l_vz = phys_s[ag * 8 + 3];
                float l_ru = phys_s[ag * 8 + 4], l_en = phys_s[ag * 8 + 5];
                float l_ax = phys_s[ag * 8 + 6], l_az = phys_s[ag * 8 + 7];
                forja_u32* dst_obs_u32 = (GRAVAR_TRAJ && traj != nullptr && !eh_bootstrap)
                    ? (reinterpret_cast<forja_u32*>(traj->obs_f16) + ((passo * args.num_envs + env_id) * 32u) + (q << 3))
                    : nullptr;
                #pragma unroll
                for (int pair = 0; pair < 8; ++pair) {
                    int c0 = (q << 4) + (pair << 1);
                    float o0 = construir_obs_canal(c0,     l_px, l_pz, l_vx, l_vz, l_ru, l_en, l_ax, l_az, args.lado_mundo, args.intervencao_tipo, rnd_obs);
                    float o1 = construir_obs_canal(c0 + 1, l_px, l_pz, l_vx, l_vz, l_ru, l_en, l_ax, l_az, args.lado_mundo, args.intervencao_tipo, rnd_obs);
                    forja_u32 pk = USE_BF16 ? pack_bf16x2(o0, o1) : pack_f16x2(o0, o1);
                    smem->x_u32[ag * 32 + swiz_u32(ag, c0 >> 1)] = pk;
                    if constexpr (GRAVAR_TRAJ) {
                        if (dst_obs_u32 != nullptr) dst_obs_u32[pair] = pk;
                    }
                }
            }
            __syncthreads();

            // --- 2. Encoder 64 -> 64 (FP32 acc, tanh) -> x_enc em smem->a_u32 cols [0..31] (stride 64) ---
            linear_m64_1x8_fp32<USE_BF16, true, true, false, 64, 64, 64>(
                smem->x_u32, 32, 0,
                smem->a_u32, 64,
                nullptr, 0,
                w_pack(FORJA_OFF_ENC_W), 0,
                w_f32 + FORJA_OFF_ENC_B,
                warp_n, lane
            );

            // Empacota h_prev (FP32) na 2ª metade de smem->a_u32 cols [32..63] (stride 64)
            {
                int ag = tid >> 2;
                int q  = tid & 3;
                const float* h_ptr = g_gruh + (base_env + static_cast<forja_u32>(ag)) * 64u + (q << 4);
                #pragma unroll
                for (int pair = 0; pair < 8; ++pair) {
                    int c_u32 = 32 + (q << 3) + pair;
                    smem->a_u32[ag * 64 + swiz_u32(ag, c_u32)] = USE_BF16
                        ? pack_bf16x2(h_ptr[pair * 2], h_ptr[pair * 2 + 1])
                        : pack_f16x2(h_ptr[pair * 2], h_ptr[pair * 2 + 1]);
                }
            }
            __syncthreads();

            // --- 3. GRU H=64 (1x8 warps: 1 tile N=8/warp, 4x m16/warp, ESTRITAMENTE FP32, ZERO barreiras entre portões!) ---
            float* smem_gate = reinterpret_cast<float*>(smem->b_u32); // [64][68] floats = 17.408 B <= 24.576 B!
            int col_c = (warp_n << 3) + (t4 << 1);

            // 3a. Portão r
            {
                float acc[4][4] = {{0}};
                gemm_warp_m64_n8_fp32<USE_BF16, 64>(acc, smem->a_u32, 64, 0,  w_pack(FORJA_OFF_GRU_WIH), warp_n, 0, 4, lane);
                gemm_warp_m64_n8_fp32<USE_BF16, 64>(acc, smem->a_u32, 64, 32, w_pack(FORJA_OFF_GRU_WHH), warp_n, 0, 4, lane);
                float b0 = __ldg(w_f32 + FORJA_OFF_GRU_BIH + col_c)     + __ldg(w_f32 + FORJA_OFF_GRU_BHH + col_c);
                float b1 = __ldg(w_f32 + FORJA_OFF_GRU_BIH + col_c + 1) + __ldg(w_f32 + FORJA_OFF_GRU_BHH + col_c + 1);
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    int rA = (m << 4) + grp;
                    int rB = rA + 8;
                    smem_gate[rA * 68 + col_c]     = forja_sigmoid_f32(acc[m][0] + b0);
                    smem_gate[rA * 68 + col_c + 1] = forja_sigmoid_f32(acc[m][1] + b1);
                    smem_gate[rB * 68 + col_c]     = forja_sigmoid_f32(acc[m][2] + b0);
                    smem_gate[rB * 68 + col_c + 1] = forja_sigmoid_f32(acc[m][3] + b1);
                }
            }

            // 3b. Portão candidato n
            {
                float acc[4][4] = {{0}};
                gemm_warp_m64_n8_fp32<USE_BF16, 64>(acc, smem->a_u32, 64, 32, w_pack(FORJA_OFF_GRU_WHH), 16 + warp_n, 0, 4, lane);
                float bhh0 = __ldg(w_f32 + FORJA_OFF_GRU_BHH + 128 + col_c);
                float bhh1 = __ldg(w_f32 + FORJA_OFF_GRU_BHH + 128 + col_c + 1);
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    int rA = (m << 4) + grp;
                    int rB = rA + 8;
                    smem_gate[rA * 68 + col_c]     *= (acc[m][0] + bhh0);
                    smem_gate[rA * 68 + col_c + 1] *= (acc[m][1] + bhh1);
                    smem_gate[rB * 68 + col_c]     *= (acc[m][2] + bhh0);
                    smem_gate[rB * 68 + col_c + 1] *= (acc[m][3] + bhh1);
                    acc[m][0] = acc[m][1] = acc[m][2] = acc[m][3] = 0.0f;
                }
                gemm_warp_m64_n8_fp32<USE_BF16, 64>(acc, smem->a_u32, 64, 0, w_pack(FORJA_OFF_GRU_WIH), 16 + warp_n, 0, 4, lane);
                float bih0 = __ldg(w_f32 + FORJA_OFF_GRU_BIH + 128 + col_c);
                float bih1 = __ldg(w_f32 + FORJA_OFF_GRU_BIH + 128 + col_c + 1);
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    int rA = (m << 4) + grp;
                    int rB = rA + 8;
                    smem_gate[rA * 68 + col_c]     = forja_tanh_f32((acc[m][0] + bih0) + smem_gate[rA * 68 + col_c]);
                    smem_gate[rA * 68 + col_c + 1] = forja_tanh_f32((acc[m][1] + bih1) + smem_gate[rA * 68 + col_c + 1]);
                    smem_gate[rB * 68 + col_c]     = forja_tanh_f32((acc[m][2] + bih0) + smem_gate[rB * 68 + col_c]);
                    smem_gate[rB * 68 + col_c + 1] = forja_tanh_f32((acc[m][3] + bih1) + smem_gate[rB * 68 + col_c + 1]);
                }
            }

            // 3c. Portão z -> h_new em FP32 + empacota em smem->x_u32 (stride 32, swizzled!)
            {
                float acc[4][4] = {{0}};
                gemm_warp_m64_n8_fp32<USE_BF16, 64>(acc, smem->a_u32, 64, 0,  w_pack(FORJA_OFF_GRU_WIH), 8 + warp_n, 0, 4, lane);
                gemm_warp_m64_n8_fp32<USE_BF16, 64>(acc, smem->a_u32, 64, 32, w_pack(FORJA_OFF_GRU_WHH), 8 + warp_n, 0, 4, lane);
                float b0 = __ldg(w_f32 + FORJA_OFF_GRU_BIH + 64 + col_c)     + __ldg(w_f32 + FORJA_OFF_GRU_BHH + 64 + col_c);
                float b1 = __ldg(w_f32 + FORJA_OFF_GRU_BIH + 64 + col_c + 1) + __ldg(w_f32 + FORJA_OFF_GRU_BHH + 64 + col_c + 1);
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    int rA = (m << 4) + grp;
                    int rB = rA + 8;
                    float* hA = g_gruh + (base_env + static_cast<forja_u32>(rA)) * 64u;
                    float* hB = g_gruh + (base_env + static_cast<forja_u32>(rB)) * 64u;
                    float z0 = forja_sigmoid_f32(acc[m][0] + b0);
                    float z1 = forja_sigmoid_f32(acc[m][1] + b1);
                    float z2 = forja_sigmoid_f32(acc[m][2] + b0);
                    float z3 = forja_sigmoid_f32(acc[m][3] + b1);

                    float hn0 = (1.0f - z0) * smem_gate[rA * 68 + col_c]     + z0 * hA[col_c];
                    float hn1 = (1.0f - z1) * smem_gate[rA * 68 + col_c + 1] + z1 * hA[col_c + 1];
                    float hn2 = (1.0f - z2) * smem_gate[rB * 68 + col_c]     + z2 * hB[col_c];
                    float hn3 = (1.0f - z3) * smem_gate[rB * 68 + col_c + 1] + z3 * hB[col_c + 1];

                    if (!eh_bootstrap) {
                        hA[col_c] = hn0; hA[col_c + 1] = hn1;
                        hB[col_c] = hn2; hB[col_c + 1] = hn3;
                    }

                    smem->x_u32[rA * 32 + swiz_u32(rA, col_c >> 1)] = USE_BF16 ? pack_bf16x2(hn0, hn1) : pack_f16x2(hn0, hn1);
                    smem->x_u32[rB * 32 + swiz_u32(rB, col_c >> 1)] = USE_BF16 ? pack_bf16x2(hn2, hn3) : pack_f16x2(hn2, hn3);
                }
            }
            __syncthreads();

            // --- 4. Actor + Critic MLP: 64 -> 128 -> 128 -> 16 (ESTRITAMENTE FP32 accumulate!) ---
            linear_m64_1x8_fp32<USE_BF16, true, true, false, 64, 64, 128>(
                smem->x_u32, 32, 0, smem->a_u32, 64, nullptr, 0,
                w_pack(FORJA_OFF_AC_W1), 0, w_f32 + FORJA_OFF_AC_B1, warp_n, lane
            );
            linear_m64_1x8_fp32<USE_BF16, true, true, false, 128, 128, 128>(
                smem->a_u32, 64, 0, smem->b_u32, 64, nullptr, 0,
                w_pack(FORJA_OFF_AC_W2), 0, w_f32 + FORJA_OFF_AC_B2, warp_n, lane
            );
            float* smem_logits = reinterpret_cast<float*>(smem->a_u32);
            linear_m64_1x8_fp32<USE_BF16, false, true, false, 128, 128, 16>(
                smem->b_u32, 64, 0, nullptr, 0, smem_logits, 20,
                w_pack(FORJA_OFF_AC_W3), 0, w_f32 + FORJA_OFF_AC_B3, warp_n, lane
            );

            // Se é o passo extra de bootstrap, grava apenas V(s_T) e encerra o horizonte!
            if constexpr (GRAVAR_TRAJ) {
                if (eh_bootstrap) {
                    if (tid < 64 && traj != nullptr) {
                        forja_u32 env_id = base_env + static_cast<forja_u32>(tid);
                        reinterpret_cast<float*>(traj->valores_old)[args.passos_por_onda * args.num_envs + env_id] =
                            smem_logits[tid * 20 + 15];
                    }
                    __syncthreads();
                    break;
                }
            }

            // --- 5. Softmax FP32 + amostragem Philox4x32-10 + passo físico (threads 0..63) ---
            float rew_ext = 0.0f;
            forja_u8 terminou_flag = 0u;
            if (tid < 64) {
                const float* lg = smem_logits + tid * 20;
                float mx = lg[0];
                #pragma unroll
                for (int a = 1; a < 15; ++a) mx = fmaxf(mx, lg[a]);
                float soma = 0.0f;
                #pragma unroll
                for (int a = 0; a < 15; ++a) soma += __expf(lg[a] - mx);
                float inv_s = 1.0f / fmaxf(soma, 1e-12f);
                forja_u32 env_id = base_env + static_cast<forja_u32>(tid);
                Philox4 rnd_step = philox4x32_10(args.semente_lo, args.semente_hi, env_id, tick, 1u);
                float u = u32_to_uniform01(rnd_step.x);
                float cdf = 0.0f;
                forja_u32 escolhida = 14u;
                float prob_esc = 1e-12f;
                float* g_obs_act = reinterpret_cast<float*>(args.ativacoes_obs_ptr);
                bool gravar_obs = (g_obs_act != nullptr && passo + 1u == args.passos_por_onda && env_id < args.num_observados);
                float* dst_obs = gravar_obs ? (g_obs_act + env_id * 16u) : nullptr;
                #pragma unroll
                for (int a = 0; a < 15; ++a) {
                    float pa = __expf(lg[a] - mx) * inv_s;
                    if (gravar_obs) dst_obs[a] = pa;
                    cdf += pa;
                    if (u <= cdf && escolhida == 14u) {
                        escolhida = static_cast<forja_u32>(a);
                        prob_esc = pa;
                    }
                    if (a == 14 && escolhida == 14u) prob_esc = pa;
                }
                act_ult = escolhida;
                val_ult = lg[15];
                logp_ult = logf(fmaxf(prob_esc, 1e-12f));
                sinalizar_guarda_se_invalido(val_ult + logp_ult, reinterpret_cast<forja_u32*>(args.guarda_flag));
                if (gravar_obs) dst_obs[15] = val_ult;

                rew_ext = passo_mundo_2d(
                    escolhida, px, pz, vx, vz, rumo, ene, ax, az,
                    args.lado_mundo, args.intervencao_tipo, rnd_step, terminou_flag
                );

                // Aplica o embedding da ação diretamente no par 0 de smem->x_u32 (h_new JÁ está lá!!)
                float act_mod = static_cast<float>(escolhida) * 0.0625f - 0.4375f;
                const float* h_ptr = g_gruh + env_id * 64u;
                float v0 = h_ptr[0] + act_mod;
                float v1 = h_ptr[1] - act_mod;
                smem->x_u32[tid * 32 + swiz_u32(tid, 0)] = (USE_BF16 && !FAST_FP16_PREV)
                    ? pack_bf16x2(v0, v1)
                    : pack_f16x2(v0, v1);

                if constexpr (GRAVAR_TRAJ) {
                    if (traj != nullptr) {
                        forja_u32 tidx = passo * args.num_envs + env_id;
                        reinterpret_cast<forja_u32*>(traj->acoes)[tidx]       = escolhida;
                        reinterpret_cast<float*>(traj->logp_old)[tidx]        = logp_ult;
                        reinterpret_cast<float*>(traj->valores_old)[tidx]     = val_ult;
                        reinterpret_cast<forja_u8*>(traj->terminou)[tidx]     = terminou_flag;
                    }
                }
            }
            __syncthreads();

            // --- 6. 4x Previsoras MLP: 4 x (64 -> 256 [APENAS 2 metades de 128!] -> 192 -> 64) ---
            // smem->x_u32 (8KB) = X intacto; smem->a_u32 (16KB) = H1_half[64,128]; smem->b_u32 (24KB) = H2[64,192]!
            float cur_soma_reg = 0.0f;

            #pragma unroll 1
            for (int p = 0; p < 4; ++p) {
                const forja_u32 off_p  = FORJA_OFF_PREVISORAS + static_cast<forja_u32>(p) * FORJA_PARAMS_POR_PREVISORA;
                const forja_u32 off_w1 = off_p;
                const forja_u32 off_b1 = off_w1 + 256u * 64u;
                const forja_u32 off_w2 = off_b1 + 256u;
                const forja_u32 off_b2 = off_w2 + 192u * 256u;
                const forja_u32 off_w3 = off_b2 + 192u;
                const forja_u32 off_b3 = off_w3 + 64u * 192u;

                if constexpr (FAST_FP16_PREV) {
                    // 1x8 warps: N_CHUNKS=1 em TODAS as camadas (W1=2, W2=3, W3=1 tiles/warp, 4 HMMA/LDG!)
                    linear_m64_1x8_fp16_previsora<true, true, false, 64, 64, 128>(
                        smem->x_u32, 32, smem->a_u32, 64,
                        w_pack(off_w1), 0, reinterpret_cast<const forja_u32*>(w_m16 + off_b1),
                        warp_n, lane
                    );
                    linear_m64_1x8_fp16_previsora<false, false, false, 128, 256, 192>(
                        smem->a_u32, 64, smem->b_u32, 96,
                        w_pack(off_w2), 0, nullptr,
                        warp_n, lane
                    );
                    linear_m64_1x8_fp16_previsora<true, true, false, 64, 64, 128>(
                        smem->x_u32, 32, smem->a_u32, 64,
                        w_pack(off_w1 + 128u * 64u), 0, reinterpret_cast<const forja_u32*>(w_m16 + off_b1 + 128u),
                        warp_n, lane
                    );
                    linear_m64_1x8_fp16_previsora<true, true, true, 128, 256, 192>(
                        smem->a_u32, 64, smem->b_u32, 96,
                        w_pack(off_w2), 8, reinterpret_cast<const forja_u32*>(w_m16 + off_b2),
                        warp_n, lane
                    );
                    linear_m64_1x8_fp16_previsora<false, true, false, 192, 192, 64>(
                        smem->b_u32, 96, smem->a_u32, 32,
                        w_pack(off_w3), 0, reinterpret_cast<const forja_u32*>(w_m16 + off_b3),
                        warp_n, lane
                    );
                } else {
                    linear_m64_1x8_fp32<USE_BF16, true, true, false, 64, 64, 128>(
                        smem->x_u32, 32, 0, smem->a_u32, 64, nullptr, 0,
                        w_pack(off_w1), 0, w_f32 + off_b1, warp_n, lane
                    );
                    linear_m64_1x8_fp32<USE_BF16, false, false, false, 128, 256, 192>(
                        smem->a_u32, 64, 0, smem->b_u32, 96, nullptr, 0,
                        w_pack(off_w2), 0, nullptr, warp_n, lane
                    );
                    linear_m64_1x8_fp32<USE_BF16, true, true, false, 64, 64, 128>(
                        smem->x_u32, 32, 0, smem->a_u32, 64, nullptr, 0,
                        w_pack(off_w1 + 128u * 64u), 0, w_f32 + off_b1 + 128u, warp_n, lane
                    );
                    linear_m64_1x8_fp32<USE_BF16, true, true, true, 128, 256, 192>(
                        smem->a_u32, 64, 0, smem->b_u32, 96, nullptr, 0,
                        w_pack(off_w2), 8, w_f32 + off_b2, warp_n, lane
                    );
                    linear_m64_1x8_fp32<USE_BF16, false, true, false, 192, 192, 64>(
                        smem->b_u32, 96, 0, smem->a_u32, 32, nullptr, 0,
                        w_pack(off_w3), 0, w_f32 + off_b3, warp_n, lane
                    );
                }

                // MSE intrínseco em FP32 (threads 0..63 -> 1 agente/thread, leitura swizzled de smem->a_u32[stride 32])
                if (tid < 64) {
                    const float* alvo = g_gruh + (base_env + static_cast<forja_u32>(tid)) * 64u;
                    float mse = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 32; ++k) {
                        float y0, y1;
                        forja_u32 packed = smem->a_u32[tid * 32 + swiz_u32(tid, k)];
                        if constexpr (USE_BF16 && !FAST_FP16_PREV) {
                            unpack_bf16x2(packed, y0, y1);
                        } else {
                            unpack_f16x2(packed, y0, y1);
                        }
                        float d0 = y0 - alvo[k * 2];
                        float d1 = y1 - alvo[k * 2 + 1];
                        mse = fmaf(d0, d0, mse);
                        mse = fmaf(d1, d1, mse);
                    }
                    cur_soma_reg += mse * (1.0f / 64.0f);
                }
                __syncthreads();
            }

            if (tid < 64) {
                cur_ult = cur_soma_reg * 0.25f;
                float rew_total = rew_ext + args.peso_curiosidade * cur_ult;
                sinalizar_guarda_se_invalido(rew_total, reinterpret_cast<forja_u32*>(args.guarda_flag));
                rew_acum += rew_total;
                if constexpr (GRAVAR_TRAJ) {
                    forja_u32 env_id = base_env + static_cast<forja_u32>(tid);
                    if (traj != nullptr) {
                        reinterpret_cast<float*>(traj->recompensas)[passo * args.num_envs + env_id] = rew_total;
                    }
                    if (terminou_flag != 0u) {
                        float* h_rst = g_gruh + env_id * 64u;
                        #pragma unroll 1
                        for (int k = 0; k < 64; ++k) h_rst[k] = 0.0f;
                    }
                }
            }
            __syncthreads();
        }

        if (tid < 64) {
            forja_u32 e = base_env + static_cast<forja_u32>(tid);
            reinterpret_cast<float*>(args.pos_x)[e]           = px;
            reinterpret_cast<float*>(args.pos_z)[e]           = pz;
            reinterpret_cast<float*>(args.vel_x)[e]           = vx;
            reinterpret_cast<float*>(args.vel_z)[e]           = vz;
            reinterpret_cast<float*>(args.rumo)[e]            = rumo;
            reinterpret_cast<float*>(args.energia)[e]         = ene;
            reinterpret_cast<float*>(args.alvo_x)[e]          = ax;
            reinterpret_cast<float*>(args.alvo_z)[e]          = az;
            reinterpret_cast<forja_u32*>(args.acao_out)[e]    = act_ult;
            reinterpret_cast<float*>(args.recompensa_out)[e]  = rew_acum;
            reinterpret_cast<float*>(args.valor_out)[e]       = val_ult;
            reinterpret_cast<float*>(args.logp_out)[e]        = logp_ult;
            reinterpret_cast<float*>(args.curiosidade_out)[e] = cur_ult;
            forja_u32* g_mort = reinterpret_cast<forja_u32*>(args.morton_out);
            if (g_mort != nullptr) g_mort[e] = morton_2d_mundo(px, pz, args.lado_mundo);
        }
        __syncthreads();
    }
}

// ============================================================================
// KERNEL 2: Referência Estrita FP32 (para gate de paridade numérica)
// ============================================================================
__device__ void matvec_f32_tanh(
    float* out, const float* in, const float* W, const float* b, int K, int N, bool act_tanh
) {
    for (int n = 0; n < N; ++n) {
        const float* row = W + n * K;
        float acc = b ? b[n] : 0.0f;
        for (int k = 0; k < K; ++k) acc = fmaf(in[k], row[k], acc);
        out[n] = act_tanh ? forja_tanh_f32(acc) : acc;
    }
}

extern "C" __global__ void forja_megakernel_regua_fp32(ForjaMegakernelArgs args) {
    forja_u32 env_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (env_id >= args.num_envs) return;

    const float* w_f32 = reinterpret_cast<const float*>(args.pesos_fp32);
    float* g_gruh = reinterpret_cast<float*>(args.gru_h);
    float px = reinterpret_cast<float*>(args.pos_x)[env_id];
    float pz = reinterpret_cast<float*>(args.pos_z)[env_id];
    float vx = reinterpret_cast<float*>(args.vel_x)[env_id];
    float vz = reinterpret_cast<float*>(args.vel_z)[env_id];
    float rumo = reinterpret_cast<float*>(args.rumo)[env_id];
    float ene  = reinterpret_cast<float*>(args.energia)[env_id];
    float ax   = reinterpret_cast<float*>(args.alvo_x)[env_id];
    float az   = reinterpret_cast<float*>(args.alvo_z)[env_id];
    float* h_ptr = g_gruh + env_id * 64u;

    float obs[64], enc[64], h_prev[64], ac1[128], ac2[128], lg[16];
    float h1[256], h2[192], pred[64];
    float rew_acum = 0.0f, val_ult = 0.0f, logp_ult = 0.0f, cur_ult = 0.0f;
    forja_u32 act_ult = 0u;

    for (forja_u32 passo = 0u; passo < args.passos_por_onda; ++passo) {
        const forja_u32 tick = args.tick_base + passo;
        Philox4 rnd_obs = philox4x32_10(args.semente_lo, args.semente_hi, env_id, tick, 0u);
        for (int c = 0; c < 64; ++c) {
            obs[c] = construir_obs_canal(c, px, pz, vx, vz, rumo, ene, ax, az, args.lado_mundo, args.intervencao_tipo, rnd_obs);
            h_prev[c] = h_ptr[c];
        }
        matvec_f32_tanh(enc, obs, w_f32 + FORJA_OFF_ENC_W, w_f32 + FORJA_OFF_ENC_B, 64, 64, true);

        for (int j = 0; j < 64; ++j) {
            float r_ih = w_f32[FORJA_OFF_GRU_BIH + j],       r_hh = w_f32[FORJA_OFF_GRU_BHH + j];
            float z_ih = w_f32[FORJA_OFF_GRU_BIH + 64 + j],  z_hh = w_f32[FORJA_OFF_GRU_BHH + 64 + j];
            float n_ih = w_f32[FORJA_OFF_GRU_BIH + 128 + j], n_hh = w_f32[FORJA_OFF_GRU_BHH + 128 + j];
            const float* w_r_ih = w_f32 + FORJA_OFF_GRU_WIH + j * 64;
            const float* w_r_hh = w_f32 + FORJA_OFF_GRU_WHH + j * 64;
            const float* w_z_ih = w_f32 + FORJA_OFF_GRU_WIH + (64 + j) * 64;
            const float* w_z_hh = w_f32 + FORJA_OFF_GRU_WHH + (64 + j) * 64;
            const float* w_n_ih = w_f32 + FORJA_OFF_GRU_WIH + (128 + j) * 64;
            const float* w_n_hh = w_f32 + FORJA_OFF_GRU_WHH + (128 + j) * 64;
            for (int k = 0; k < 64; ++k) {
                r_ih = fmaf(enc[k], w_r_ih[k], r_ih); r_hh = fmaf(h_prev[k], w_r_hh[k], r_hh);
                z_ih = fmaf(enc[k], w_z_ih[k], z_ih); z_hh = fmaf(h_prev[k], w_z_hh[k], z_hh);
                n_ih = fmaf(enc[k], w_n_ih[k], n_ih); n_hh = fmaf(h_prev[k], w_n_hh[k], n_hh);
            }
            float r = forja_sigmoid_f32(r_ih + r_hh);
            float z = forja_sigmoid_f32(z_ih + z_hh);
            float n = forja_tanh_f32(n_ih + r * n_hh);
            h_ptr[j] = (1.0f - z) * n + z * h_prev[j];
        }

        matvec_f32_tanh(ac1, h_ptr, w_f32 + FORJA_OFF_AC_W1, w_f32 + FORJA_OFF_AC_B1, 64, 128, true);
        matvec_f32_tanh(ac2, ac1,   w_f32 + FORJA_OFF_AC_W2, w_f32 + FORJA_OFF_AC_B2, 128, 128, true);
        matvec_f32_tanh(lg,  ac2,   w_f32 + FORJA_OFF_AC_W3, w_f32 + FORJA_OFF_AC_B3, 128, 16, false);

        float mx = lg[0];
        for (int a = 1; a < 15; ++a) mx = fmaxf(mx, lg[a]);
        float soma = 0.0f;
        for (int a = 0; a < 15; ++a) soma += __expf(lg[a] - mx);
        float inv_s = 1.0f / fmaxf(soma, 1e-12f);
        Philox4 rnd_step = philox4x32_10(args.semente_lo, args.semente_hi, env_id, tick, 1u);
        float u = u32_to_uniform01(rnd_step.x);
        float cdf = 0.0f;
        forja_u32 escolhida = 14u;
        float prob_esc = 1e-12f;
        for (int a = 0; a < 15; ++a) {
            float pa = __expf(lg[a] - mx) * inv_s;
            cdf += pa;
            if (u <= cdf && escolhida == 14u) { escolhida = static_cast<forja_u32>(a); prob_esc = pa; }
            if (a == 14 && escolhida == 14u) prob_esc = pa;
        }
        act_ult = escolhida;
        val_ult = lg[15];
        logp_ult = logf(fmaxf(prob_esc, 1e-12f));
        forja_u8 terminou_flag = 0u;
        float rew_ext = passo_mundo_2d(escolhida, px, pz, vx, vz, rumo, ene, ax, az, args.lado_mundo, args.intervencao_tipo, rnd_step, terminou_flag);

        float act_mod = static_cast<float>(escolhida) * 0.0625f - 0.4375f;
        float x_in[64];
        for (int k = 0; k < 64; ++k) x_in[k] = h_ptr[k];
        x_in[0] += act_mod;
        x_in[1] -= act_mod;

        float cur_soma = 0.0f;
        for (int p = 0; p < 4; ++p) {
            const forja_u32 off_p  = FORJA_OFF_PREVISORAS + static_cast<forja_u32>(p) * FORJA_PARAMS_POR_PREVISORA;
            const forja_u32 off_w1 = off_p;
            const forja_u32 off_b1 = off_w1 + 256u * 64u;
            const forja_u32 off_w2 = off_b1 + 256u;
            const forja_u32 off_b2 = off_w2 + 192u * 256u;
            const forja_u32 off_w3 = off_b2 + 192u;
            const forja_u32 off_b3 = off_w3 + 64u * 192u;

            matvec_f32_tanh(h1,   x_in, w_f32 + off_w1, w_f32 + off_b1, 64, 256, true);
            matvec_f32_tanh(h2,   h1,   w_f32 + off_w2, w_f32 + off_b2, 256, 192, true);
            matvec_f32_tanh(pred, h2,   w_f32 + off_w3, w_f32 + off_b3, 192, 64, false);
            float mse = 0.0f;
            for (int k = 0; k < 64; ++k) {
                float d = pred[k] - h_ptr[k];
                mse = fmaf(d, d, mse);
            }
            cur_soma += mse * (1.0f / 64.0f);
        }
        cur_ult = cur_soma * 0.25f;
        rew_acum += rew_ext + args.peso_curiosidade * cur_ult;
    }

    reinterpret_cast<float*>(args.pos_x)[env_id] = px;
    reinterpret_cast<float*>(args.pos_z)[env_id] = pz;
    reinterpret_cast<float*>(args.vel_x)[env_id] = vx;
    reinterpret_cast<float*>(args.vel_z)[env_id] = vz;
    reinterpret_cast<float*>(args.rumo)[env_id]  = rumo;
    reinterpret_cast<float*>(args.energia)[env_id] = ene;
    reinterpret_cast<float*>(args.alvo_x)[env_id] = ax;
    reinterpret_cast<float*>(args.alvo_z)[env_id] = az;
    reinterpret_cast<forja_u32*>(args.acao_out)[env_id] = act_ult;
    reinterpret_cast<float*>(args.recompensa_out)[env_id] = rew_acum;
    reinterpret_cast<float*>(args.valor_out)[env_id] = val_ult;
    reinterpret_cast<float*>(args.logp_out)[env_id] = logp_ult;
    reinterpret_cast<float*>(args.curiosidade_out)[env_id] = cur_ult;
    forja_u32* g_mort = reinterpret_cast<forja_u32*>(args.morton_out);
    if (g_mort != nullptr) g_mort[env_id] = morton_2d_mundo(px, pz, args.lado_mundo);
}

// Entrypoints especializados (256 threads/CTA, 2 CTAs/SM -> 16 warps/SM, 128 regs/thread, 0 spill!)
extern "C" __global__ __launch_bounds__(256, 2)
void forja_megakernel_regua_bf16(ForjaMegakernelArgs args) {
    executar_megakernel_tc<true, false, false>(args);
}

extern "C" __global__ __launch_bounds__(256, 2)
void forja_megakernel_regua_fp16_acc32(ForjaMegakernelArgs args) {
    executar_megakernel_tc<false, false, false>(args);
}

extern "C" __global__ __launch_bounds__(256, 2)
void forja_megakernel_regua_hibrido(ForjaMegakernelArgs args) {
    executar_megakernel_tc<false, true, false>(args);
}

extern "C" __global__ __launch_bounds__(256, 2)
void forja_megakernel_rollout_traj_fp16(ForjaMegakernelArgs args) {
    executar_megakernel_tc<false, true, true>(args);
}

__device__ void empacotar_matriz_mma(
    const float* src, forja_u16* dst_u16, int N, int K, forja_u32 usar_bf16
) {
    int total_lanes = (N >> 3) * (K >> 4) * 32;
    uint2* dst = reinterpret_cast<uint2*>(dst_u16);
    int k_tiles = K >> 4;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_lanes; idx += gridDim.x * blockDim.x) {
        int lane   = idx & 31;
        int tile   = idx >> 5;
        int tile_n = tile / k_tiles;
        int tile_k = tile - tile_n * k_tiles;
        int grp    = lane >> 2;
        int t4     = lane & 3;
        int n      = (tile_n << 3) + grp;
        int k0     = (tile_k << 4) + (t4 << 1);
        int k1     = k0 + 8;
        const float* row = src + n * K;
        forja_u32 b0 = usar_bf16 ? pack_bf16x2(row[k0], row[k0 + 1]) : pack_f16x2(row[k0], row[k0 + 1]);
        forja_u32 b1 = usar_bf16 ? pack_bf16x2(row[k1], row[k1 + 1]) : pack_f16x2(row[k1], row[k1 + 1]);
        dst[idx] = make_uint2(b0, b1);
    }
}

// Empacota W^T [K, N] para backward dX = dY @ W usando o mesmo pipeline Tensor Core do forward!
__device__ void empacotar_matriz_mma_trans(
    const float* src_nk, forja_u16* dst_u16, int N, int K, forja_u32 usar_bf16
) {
    // Na transposta, linhas de saída = K (tiles_k = K/8) e dimensão de redução = N (tiles_n = N/16)
    int n_tiles = N >> 4;
    int total_lanes = (K >> 3) * n_tiles * 32;
    uint2* dst = reinterpret_cast<uint2*>(dst_u16);
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_lanes; idx += gridDim.x * blockDim.x) {
        int lane   = idx & 31;
        int tile   = idx >> 5;
        int tile_k = tile / n_tiles;
        int tile_n = tile - tile_k * n_tiles;
        int grp    = lane >> 2;
        int t4     = lane & 3;
        int k      = (tile_k << 3) + grp;
        int n0     = (tile_n << 4) + (t4 << 1);
        int n1     = n0 + 8;
        float v00 = src_nk[n0 * K + k],       v01 = src_nk[(n0 + 1) * K + k];
        float v10 = src_nk[n1 * K + k],       v11 = src_nk[(n1 + 1) * K + k];
        forja_u32 b0 = usar_bf16 ? pack_bf16x2(v00, v01) : pack_f16x2(v00, v01);
        forja_u32 b1 = usar_bf16 ? pack_bf16x2(v10, v11) : pack_f16x2(v10, v11);
        dst[idx] = make_uint2(b0, b1);
    }
}

__device__ void copiar_vetor_misto(
    const float* src, forja_u16* dst, int len, forja_u32 usar_bf16
) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < len; i += gridDim.x * blockDim.x) {
        dst[i] = usar_bf16 ? f32_to_bf16(src[i]) : f32_to_f16(src[i]);
    }
}

extern "C" __global__ void forja_sincronizar_espelho_pesos(
    const float* pesos_fp32,
    forja_u16* pesos_misto,
    forja_u32 total_params,
    forja_u32 usar_bf16
) {
    (void)total_params;
    empacotar_matriz_mma(pesos_fp32 + FORJA_OFF_ENC_W,   pesos_misto + FORJA_OFF_ENC_W,   64,  64,  usar_bf16);
    copiar_vetor_misto  (pesos_fp32 + FORJA_OFF_ENC_B,   pesos_misto + FORJA_OFF_ENC_B,   64,       usar_bf16);
    empacotar_matriz_mma(pesos_fp32 + FORJA_OFF_GRU_WIH, pesos_misto + FORJA_OFF_GRU_WIH, 192, 64,  usar_bf16);
    empacotar_matriz_mma(pesos_fp32 + FORJA_OFF_GRU_WHH, pesos_misto + FORJA_OFF_GRU_WHH, 192, 64,  usar_bf16);
    copiar_vetor_misto  (pesos_fp32 + FORJA_OFF_GRU_BIH, pesos_misto + FORJA_OFF_GRU_BIH, 192,      usar_bf16);
    copiar_vetor_misto  (pesos_fp32 + FORJA_OFF_GRU_BHH, pesos_misto + FORJA_OFF_GRU_BHH, 192,      usar_bf16);
    empacotar_matriz_mma(pesos_fp32 + FORJA_OFF_AC_W1,   pesos_misto + FORJA_OFF_AC_W1,   128, 64,  usar_bf16);
    copiar_vetor_misto  (pesos_fp32 + FORJA_OFF_AC_B1,   pesos_misto + FORJA_OFF_AC_B1,   128,      usar_bf16);
    empacotar_matriz_mma(pesos_fp32 + FORJA_OFF_AC_W2,   pesos_misto + FORJA_OFF_AC_W2,   128, 128, usar_bf16);
    copiar_vetor_misto  (pesos_fp32 + FORJA_OFF_AC_B2,   pesos_misto + FORJA_OFF_AC_B2,   128,      usar_bf16);
    empacotar_matriz_mma(pesos_fp32 + FORJA_OFF_AC_W3,   pesos_misto + FORJA_OFF_AC_W3,   16,  128, usar_bf16);
    copiar_vetor_misto  (pesos_fp32 + FORJA_OFF_AC_B3,   pesos_misto + FORJA_OFF_AC_B3,   16,       usar_bf16);

    for (int p = 0; p < 4; ++p) {
        forja_u32 off_p  = FORJA_OFF_PREVISORAS + static_cast<forja_u32>(p) * FORJA_PARAMS_POR_PREVISORA;
        forja_u32 off_w1 = off_p;
        forja_u32 off_b1 = off_w1 + 256u * 64u;
        forja_u32 off_w2 = off_b1 + 256u;
        forja_u32 off_b2 = off_w2 + 192u * 256u;
        forja_u32 off_w3 = off_b2 + 192u;
        forja_u32 off_b3 = off_w3 + 64u * 192u;
        empacotar_matriz_mma(pesos_fp32 + off_w1, pesos_misto + off_w1, 256, 64,  usar_bf16);
        copiar_vetor_misto  (pesos_fp32 + off_b1, pesos_misto + off_b1, 256,      usar_bf16);
        empacotar_matriz_mma(pesos_fp32 + off_w2, pesos_misto + off_w2, 192, 256, usar_bf16);
        copiar_vetor_misto  (pesos_fp32 + off_b2, pesos_misto + off_b2, 192,      usar_bf16);
        empacotar_matriz_mma(pesos_fp32 + off_w3, pesos_misto + off_w3, 64,  192, usar_bf16);
        copiar_vetor_misto  (pesos_fp32 + off_b3, pesos_misto + off_b3, 64,       usar_bf16);
    }
}

extern "C" __global__ void forja_empacotar_pesos_bwd_t(
    const float* pesos_fp32,
    forja_u16* pesos_bwd_t,
    forja_u32 usar_bf16
) {
    empacotar_matriz_mma_trans(pesos_fp32 + FORJA_OFF_ENC_W,   pesos_bwd_t + FORJA_OFF_ENC_W,   64,  64,  usar_bf16);
    empacotar_matriz_mma_trans(pesos_fp32 + FORJA_OFF_GRU_WIH, pesos_bwd_t + FORJA_OFF_GRU_WIH, 192, 64,  usar_bf16);
    empacotar_matriz_mma_trans(pesos_fp32 + FORJA_OFF_GRU_WHH, pesos_bwd_t + FORJA_OFF_GRU_WHH, 192, 64,  usar_bf16);
    empacotar_matriz_mma_trans(pesos_fp32 + FORJA_OFF_AC_W1,   pesos_bwd_t + FORJA_OFF_AC_W1,   128, 64,  usar_bf16);
    empacotar_matriz_mma_trans(pesos_fp32 + FORJA_OFF_AC_W2,   pesos_bwd_t + FORJA_OFF_AC_W2,   128, 128, usar_bf16);
    empacotar_matriz_mma_trans(pesos_fp32 + FORJA_OFF_AC_W3,   pesos_bwd_t + FORJA_OFF_AC_W3,   16,  128, usar_bf16);

    for (int p = 0; p < 4; ++p) {
        forja_u32 off_p  = FORJA_OFF_PREVISORAS + static_cast<forja_u32>(p) * FORJA_PARAMS_POR_PREVISORA;
        forja_u32 off_w1 = off_p;
        forja_u32 off_b1 = off_w1 + 256u * 64u;
        forja_u32 off_w2 = off_b1 + 256u;
        forja_u32 off_b2 = off_w2 + 192u * 256u;
        forja_u32 off_w3 = off_b2 + 192u;
        empacotar_matriz_mma_trans(pesos_fp32 + off_w1, pesos_bwd_t + off_w1, 256, 64,  usar_bf16);
        empacotar_matriz_mma_trans(pesos_fp32 + off_w2, pesos_bwd_t + off_w2, 192, 256, usar_bf16);
        empacotar_matriz_mma_trans(pesos_fp32 + off_w3, pesos_bwd_t + off_w3, 64,  192, usar_bf16);
    }
}
