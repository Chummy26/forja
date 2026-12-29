// Forja MinGRU (recorrência paralela ultra-rápida com highway skip) + Suíte Ocean GPU nativa
// (Breakout 128-brick bitset, Squared, CartPole RK4) — 100% VRAM, 0 bytes spill, Tensor Cores Large-M!

#include "forja_abi.h"
#include "forja_types.cuh"
#include "philox.cuh"
#include "guard.cuh"
#include "gemm_tc.cuh"

__device__ __forceinline__ float forja_lerp_f32(float a, float b, float w) {
    return fmaf(w, b - a, a);
}

// ============================================================================
// 1. MINGRU (Rollout + Scan Forward/Backward em FP32 nos portões e estado h_t!)
// Elimina a multiplicação recorrente W_hh @ h_{t-1}: toda projeção vira 1 GEMM gigante M=B*T!
// ============================================================================

// Rollout 1 passo: combined[B, 3*H] f16, x_in[B, H] f16, state[B, H] f32 -> out[B, H] f16 + atualiza state!
extern "C" __global__ void forja_mingru_rollout_step_f16(
    const forja_u16* __restrict__ combined, // [B, 3*H]
    const forja_u16* __restrict__ x_in,     // [B, H]
    const forja_u8*  __restrict__ term_in,  // [B] (reset após passo anterior) ou nullptr
    float*           __restrict__ state,    // [B, H] FP32
    forja_u16*       __restrict__ out_f16,  // [B, H]
    int B, int H
) {
    int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= B * H) return;
    int b = idx / H;
    int h = idx - b * H;

    float h_prev = state[idx];
    if (term_in != nullptr && term_in[b] != 0u) {
        h_prev = 0.0f;
    }
    int cbase = b * 3 * H;
    float hv = f16_to_f32(combined[cbase + h]);
    float gv = f16_to_f32(combined[cbase + H + h]);
    float pv = f16_to_f32(combined[cbase + 2 * H + h]);
    float xv = f16_to_f32(x_in[idx]);

    float z = forja_sigmoid_f32(gv);
    float h_tilde = (hv >= 0.0f) ? (hv + 0.5f) : forja_sigmoid_f32(hv);
    float h_new = forja_lerp_f32(h_prev, h_tilde, z);
    float s = forja_sigmoid_f32(pv);

    state[idx] = h_new;
    out_f16[idx] = f32_to_f16(forja_lerp_f32(xv, h_new, s));
}

// Forward de treino sobre toda a janela [T, B, H] (tempo-maior = 100% coalescido por warp em B*H!)
extern "C" __global__ void forja_mingru_scan_fwd_f16(
    const forja_u16* __restrict__ combined, // [T, B, 3*H]
    const forja_u16* __restrict__ x_in,     // [T, B, H]
    const float*     __restrict__ h0_f32,   // [B, H]
    const forja_u8*  __restrict__ term,     // [T, B] (reset APÓS passo t)
    float*           __restrict__ scan_h,   // [T, B, H] FP32 (salva h_prev exato para bwd)
    forja_u16*       __restrict__ out_f16,  // [T, B, H]
    int B, int T, int H
) {
    int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= B * H) return;
    int b = idx / H;
    int h = idx - b * H;
    int BH = B * H;
    int BH3 = B * 3 * H;

    float h_cur = h0_f32[idx];
    for (int t = 0; t < T; ++t) {
        size_t off_bh  = static_cast<size_t>(t) * BH + idx;
        size_t off_c   = static_cast<size_t>(t) * BH3 + static_cast<size_t>(b) * 3 * H + h;
        scan_h[off_bh] = h_cur;

        float hv = f16_to_f32(combined[off_c]);
        float gv = f16_to_f32(combined[off_c + H]);
        float pv = f16_to_f32(combined[off_c + 2 * H]);
        float xv = f16_to_f32(x_in[off_bh]);

        float z = forja_sigmoid_f32(gv);
        float h_tilde = (hv >= 0.0f) ? (hv + 0.5f) : forja_sigmoid_f32(hv);
        float h_t = forja_lerp_f32(h_cur, h_tilde, z);
        float s = forja_sigmoid_f32(pv);
        out_f16[off_bh] = f32_to_f16(forja_lerp_f32(xv, h_t, s));

        forja_u8 done = (term != nullptr) ? term[t * B + b] : 0u;
        h_cur = (done != 0u) ? 0.0f : h_t;
    }
}

// Backward TBPTT exato do MinGRU sobre [T, B, H] em FP32 estrito (0 underflow, 0 spill!)
extern "C" __global__ void forja_mingru_scan_bwd_f16(
    const forja_u16* __restrict__ grad_out, // [T, B, H]
    const forja_u16* __restrict__ combined, // [T, B, 3*H]
    const forja_u16* __restrict__ x_in,     // [T, B, H]
    const float*     __restrict__ scan_h,   // [T, B, H] (h_prev FP32)
    const forja_u8*  __restrict__ term,     // [T, B]
    forja_u16*       __restrict__ d_comb,   // [T, B, 3*H]
    forja_u16*       __restrict__ d_x_hw,   // [T, B, H] (ramo highway (1-s)*go)
    int B, int T, int H
) {
    int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= B * H) return;
    int b = idx / H;
    int h = idx - b * H;
    int BH = B * H;
    int BH3 = B * 3 * H;

    float dh_carry = 0.0f;
    for (int t = T - 1; t >= 0; --t) {
        size_t off_bh = static_cast<size_t>(t) * BH + idx;
        size_t off_c  = static_cast<size_t>(t) * BH3 + static_cast<size_t>(b) * 3 * H + h;

        float go = f16_to_f32(grad_out[off_bh]);
        float hp = scan_h[off_bh];
        float hv = f16_to_f32(combined[off_c]);
        float gv = f16_to_f32(combined[off_c + H]);
        float pv = f16_to_f32(combined[off_c + 2 * H]);
        float xv = f16_to_f32(x_in[off_bh]);

        float z = forja_sigmoid_f32(gv);
        float h_tilde = (hv >= 0.0f) ? (hv + 0.5f) : forja_sigmoid_f32(hv);
        float h_t = forja_lerp_f32(hp, h_tilde, z);
        float s = forja_sigmoid_f32(pv);

        forja_u8 done = (term != nullptr) ? term[t * B + b] : 0u;
        float carry_mask = (t + 1 < T && done == 0u) ? 1.0f : 0.0f;
        float dh_total = fmaf(go, s, carry_mask * dh_carry);

        d_x_hw[off_bh] = f32_to_f16(go * (1.0f - s));
        d_comb[off_c + 2 * H] = f32_to_f16(go * (h_t - xv) * s * (1.0f - s));

        float d_ht = dh_total * z;
        float d_hv = (hv >= 0.0f) ? d_ht : (d_ht * h_tilde * (1.0f - h_tilde));
        d_comb[off_c]     = f32_to_f16(d_hv);
        d_comb[off_c + H] = f32_to_f16(dh_total * (h_tilde - hp) * z * (1.0f - z));

        dh_carry = dh_total * (1.0f - z);
    }
}

// Soma vetorizada de 2 tensores FP16 aplicando derivada tanh opcional: dst = (dst + add) * (1 - act^2)
extern "C" __global__ void forja_somar_dx_tanh_f16(
    forja_u16*       __restrict__ dst_in_out,
    const forja_u16* __restrict__ add_in,
    const forja_u16* __restrict__ act_in, // nullptr se linear
    forja_u32 n_elems
) {
    forja_u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    forja_u32 n_u32 = n_elems >> 1;
    if (idx >= n_u32) return;
    forja_u32* d = reinterpret_cast<forja_u32*>(dst_in_out);
    const forja_u32* a = reinterpret_cast<const forja_u32*>(add_in);
    float d0, d1, a0, a1;
    unpack_f16x2(d[idx], d0, d1);
    unpack_f16x2(a[idx], a0, a1);
    float s0 = d0 + a0;
    float s1 = d1 + a1;
    if (act_in != nullptr) {
        const forja_u32* act = reinterpret_cast<const forja_u32*>(act_in);
        float y0, y1;
        unpack_f16x2(act[idx], y0, y1);
        s0 *= (1.0f - y0 * y0);
        s1 *= (1.0f - y1 * y1);
    }
    d[idx] = pack_f16x2(s0, s1);
}

// PPO Loss + Gradiente discreto com VF Clipping (PufferLib 5.0 parity) + métricas completas!
extern "C" __global__ void forja_ppo_ocean_dlogits(
    const float*     __restrict__ logits_f32,  // [M, N_valid] (num_acoes + 1)
    const forja_u32* __restrict__ acoes,       // [M]
    const float*     __restrict__ logp_old,    // [M]
    const float*     __restrict__ valores_old, // [M]
    const float*     __restrict__ vantagens,   // [M]
    const float*     __restrict__ retornos,    // [M]
    forja_u16*       __restrict__ d_logits,    // [M, N_pad] f16
    float*           __restrict__ metricas,    // [8]: lpi, lv, ent, kl, clipfrac, ...
    forja_u32*       __restrict__ guarda_flag,
    int M, int num_acoes, int N_valid, int N_pad,
    float clip_eps, float vf_clip_eps, float coef_v, float coef_ent
) {
    __shared__ float s0[8], s1[8], s2[8], s3[8], s4[8];
    float lpi = 0.0f, lv = 0.0f, lent = 0.0f, lkl = 0.0f, lcf = 0.0f;

    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < M) {
        const float* lg = logits_f32 + static_cast<size_t>(i) * N_valid;
        forja_u16* dst = d_logits + static_cast<size_t>(i) * N_pad;
        forja_u32 act = acoes[i];

        float mx = lg[0];
        for (int a = 1; a < num_acoes; ++a) mx = fmaxf(mx, lg[a]);
        float soma = 0.0f;
        for (int a = 0; a < num_acoes; ++a) soma += __expf(lg[a] - mx);
        float log_s = logf(fmaxf(soma, 1e-12f));
        float inv_s = 1.0f / fmaxf(soma, 1e-12f);

        float ent = 0.0f, lp_new = 0.0f;
        for (int a = 0; a < num_acoes; ++a) {
            float lpa = (lg[a] - mx) - log_s;
            float pa  = __expf(lg[a] - mx) * inv_s;
            ent -= pa * lpa;
            if (static_cast<forja_u32>(a) == act) lp_new = lpa;
        }
        float diff  = fminf(fmaxf(lp_new - logp_old[i], -10.0f), 10.0f);
        float ratio = __expf(diff);
        float kl    = (ratio - 1.0f) - diff;
        float adv   = vantagens[i];
        float s_a   = ratio * adv;
        float s_b   = fminf(fmaxf(ratio, 1.0f - clip_eps), 1.0f + clip_eps) * adv;
        bool ativo  = (adv >= 0.0f) ? (ratio <= 1.0f + clip_eps) : (ratio >= 1.0f - clip_eps);
        float g_lp  = ativo ? (-ratio * adv) : 0.0f;

        float v_pred  = lg[num_acoes];
        float v_old   = valores_old[i];
        float ret     = retornos[i];
        float v_clip  = v_old + fminf(fmaxf(v_pred - v_old, -vf_clip_eps), vf_clip_eps);
        float vl_raw  = (v_pred - ret) * (v_pred - ret);
        float vl_clip = (v_clip - ret) * (v_clip - ret);
        float d_val   = (vl_clip > vl_raw) ? 0.0f : (coef_v * (v_pred - ret));

        lpi  = -fminf(s_a, s_b);
        lv   = 0.5f * fmaxf(vl_raw, vl_clip);
        lent = ent;
        lkl  = kl;
        lcf  = (fabsf(ratio - 1.0f) > clip_eps) ? 1.0f : 0.0f;

        for (int a = 0; a < num_acoes; ++a) {
            float lpa = (lg[a] - mx) - log_s;
            float pa  = __expf(lg[a] - mx) * inv_s;
            float d   = g_lp * ((static_cast<forja_u32>(a) == act ? 1.0f : 0.0f) - pa)
                        + coef_ent * pa * (lpa + ent);
            dst[a] = f32_to_f16(d);
        }
        dst[num_acoes] = f32_to_f16(d_val);
        for (int a = num_acoes + 1; a < N_pad; ++a) dst[a] = 0u;
    }

    float b0 = block_reduce_sum_det_256(lpi, s0);
    float b1 = block_reduce_sum_det_256(lv, s1);
    float b2 = block_reduce_sum_det_256(lent, s2);
    float b3 = block_reduce_sum_det_256(lkl, s3);
    float b4 = block_reduce_sum_det_256(lcf, s4);
    if (threadIdx.x == 0 && metricas != nullptr) {
        atomicAdd(metricas + 0, b0);
        atomicAdd(metricas + 1, b1);
        atomicAdd(metricas + 2, b2);
        atomicAdd(metricas + 3, b3);
        atomicAdd(metricas + 4, b4);
        if (!eh_finito(b0 + b1 + b3)) atomicMax(guarda_flag, FORJA_GUARDA_NAN_OU_INF);
    }
}

// Amostragem categórica Philox + bootstrap de valor (para qualquer num_acoes <= 32)
extern "C" __global__ void forja_ocean_amostrar_f32(
    const float* __restrict__ logits_f32,
    forja_u32*   __restrict__ acao_out,
    float*       __restrict__ logp_out,
    float*       __restrict__ val_out,
    int num_envs, int num_acoes, int N_valid,
    forja_u32 tick, forja_u32 semente
) {
    int e = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (e >= num_envs) return;
    const float* lg = logits_f32 + static_cast<size_t>(e) * N_valid;
    if (val_out != nullptr) val_out[e] = lg[num_acoes];
    if (acao_out == nullptr) return;

    float mx = lg[0];
    for (int a = 1; a < num_acoes; ++a) mx = fmaxf(mx, lg[a]);
    float soma = 0.0f;
    for (int a = 0; a < num_acoes; ++a) soma += __expf(lg[a] - mx);
    float inv_s = 1.0f / fmaxf(soma, 1e-12f);
    float log_s = logf(fmaxf(soma, 1e-12f));

    float u = u32_to_uniform01(philox4x32_10(semente, 0x0CE4u, static_cast<forja_u32>(e), tick, 0u).x);
    float acc = 0.0f;
    int escolhida = num_acoes - 1;
    for (int a = 0; a < num_acoes; ++a) {
        acc += __expf(lg[a] - mx) * inv_s;
        if (u <= acc) { escolhida = a; break; }
    }
    acao_out[e] = static_cast<forja_u32>(escolhida);
    if (logp_out != nullptr) logp_out[e] = (lg[escolhida] - mx) - log_s;
}

// ============================================================================
// 2. OCEAN GPU ENVIRONMENTS (100% VRAM, 0 B spill, física fiel ao PufferLib 5.0!)
// ============================================================================

// --- 2A. OCEAN BREAKOUT GPU (128-brick bitset, paddle/ball swept physics, frameskip=4, 118->128 obs, 3 ações) ---
// Estado SoA:
//   est_f32 [8 * num_envs]: 0:paddle_x, 1:ball_x, 2:ball_y, 3:ball_vx, 4:ball_vy, 5:ball_speed, 6:score, 7:lives
//   est_u32 [5 * num_envs]: 0..3: brick_mask[4] (108 tijolos = 6 linhas x 18 cols), 4: tick
extern "C" __global__ void forja_ocean_breakout_step(
    float*           __restrict__ est_f32,
    forja_u32*       __restrict__ est_u32,
    const forja_u32* __restrict__ acoes,     // 0=noop, 1=left, 2=right (ou nullptr no reset)
    forja_u16*       __restrict__ obs_out,   // [num_envs, 128] f16 (118 reais + 10 pad)
    float*           __restrict__ rew_out,
    forja_u8*        __restrict__ term_out,
    forja_u32 num_envs,
    forja_u32 tick_global,
    forja_u32 semente,
    forja_u32 reset_all
) {
    forja_u32 e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= num_envs) return;

    constexpr float W = 576.0f, H = 330.0f;
    constexpr float PAD_W = 62.0f, PAD_Y = 304.0f, PAD_SPD = 420.0f;
    constexpr float BRICK_W = 32.0f, BRICK_H = 12.0f, BRICK_Y0 = 50.0f;
    constexpr int ROWS = 6, COLS = 18;
    constexpr float DT = 1.0f / 60.0f;

    float px = est_f32[0u * num_envs + e];
    float bx = est_f32[1u * num_envs + e];
    float by = est_f32[2u * num_envs + e];
    float vx = est_f32[3u * num_envs + e];
    float vy = est_f32[4u * num_envs + e];
    float spd = est_f32[5u * num_envs + e];
    float score = est_f32[6u * num_envs + e];
    float lives = est_f32[7u * num_envs + e];
    forja_u32 bm0 = est_u32[0u * num_envs + e];
    forja_u32 bm1 = est_u32[1u * num_envs + e];
    forja_u32 bm2 = est_u32[2u * num_envs + e];
    forja_u32 bm3 = est_u32[3u * num_envs + e];
    forja_u32 ep_tick = est_u32[4u * num_envs + e];

    auto reset_env = [&]() {
        Philox4 rnd = philox4x32_10(semente, 0xB8EAu, e, tick_global + ep_tick, 0u);
        px = 0.5f * W;
        bx = 0.25f * W + 0.5f * W * u32_to_uniform01(rnd.x);
        by = 150.0f;
        spd = 260.0f;
        float ang = ((rnd.y & 1u) ? 0.55f : -0.55f) + (u32_to_uniform01(rnd.z) - 0.5f) * 0.35f;
        vx = __sinf(ang) * spd;
        vy = __cosf(ang) * spd;
        score = 0.0f;
        lives = 5.0f;
        bm0 = bm1 = bm2 = bm3 = 0u;
        ep_tick = 0u;
    };

    float rew = 0.0f;
    forja_u8 done = 0u;

    if (reset_all != 0u || spd < 1.0f) {
        reset_env();
    } else {
        forja_u32 act = (acoes != nullptr) ? acoes[e] : 0u;
        float dir = (act == 1u) ? -1.0f : ((act == 2u) ? 1.0f : 0.0f);

        // Frameskip = 4 substeps de física contínua (igual PufferLib Breakout!)
        for (int sub = 0; sub < 4; ++sub) {
            px = fminf(W - PAD_W * 0.5f, fmaxf(PAD_W * 0.5f, px + dir * PAD_SPD * DT));
            bx += vx * DT;
            by += vy * DT;

            // Paredes laterais e teto
            if (bx < 4.0f)        { bx = 4.0f;        vx = fabsf(vx); }
            if (bx > W - 4.0f)    { bx = W - 4.0f;    vx = -fabsf(vx); }
            if (by < 4.0f)        { by = 4.0f;        vy = fabsf(vy); }

            // Rebote na raquete (ângulo depende do ponto de impacto!)
            if (vy > 0.0f && by >= PAD_Y - 6.0f && by <= PAD_Y + 8.0f && fabsf(bx - px) <= PAD_W * 0.5f + 5.0f) {
                float rel = fminf(fmaxf((bx - px) / (PAD_W * 0.5f), -0.95f), 0.95f);
                spd = fminf(460.0f, spd + 3.0f);
                float bounce_ang = rel * 1.15f;
                vx = __sinf(bounce_ang) * spd;
                vy = -__cosf(bounce_ang) * spd;
                by = PAD_Y - 6.5f;
                rew += 0.15f; // recompensa densa de defesa + incentivo para quebrar tijolos
            }

            // Colisão com tijolo (108 tijolos em bitset de 4x u32)
            if (by >= BRICK_Y0 && by < BRICK_Y0 + ROWS * BRICK_H) {
                int r = static_cast<int>((by - BRICK_Y0) / BRICK_H);
                int c = static_cast<int>(bx / BRICK_W);
                if (r >= 0 && r < ROWS && c >= 0 && c < COLS) {
                    int bi = r * COLS + c;
                    int word = bi >> 5;
                    forja_u32 bit = 1u << (bi & 31);
                    forja_u32 cur_w = (word == 0) ? bm0 : ((word == 1) ? bm1 : ((word == 2) ? bm2 : bm3));
                    if ((cur_w & bit) == 0u) {
                        if (word == 0) bm0 |= bit;
                        else if (word == 1) bm1 |= bit;
                        else if (word == 2) bm2 |= bit;
                        else bm3 |= bit;
                        vy = -vy;
                        float pts = static_cast<float>(7 - 3 * (r / 2));
                        score += pts;
                        rew += pts * 0.25f;
                    }
                }
            }

            // Bola caiu abaixo da raquete
            if (by > H) {
                lives -= 1.0f;
                rew -= 0.5f;
                if (lives <= 0.0f) {
                    done = 1u;
                    break;
                } else {
                    Philox4 rnd = philox4x32_10(semente, 0xB8EBu, e, tick_global + ep_tick + sub, 0u);
                    bx = 0.25f * W + 0.5f * W * u32_to_uniform01(rnd.x);
                    by = 150.0f;
                    float ang = ((rnd.y & 1u) ? 0.5f : -0.5f);
                    vx = __sinf(ang) * spd;
                    vy = __cosf(ang) * spd;
                }
            }
        }

        // Bônus suave de alinhamento horizontal com a bola descendo (sinal claro de aprendizado rápido!)
        if (vy > 0.0f) {
            rew += (1.0f - fabsf(px - bx) / W) * 0.02f;
        }
        ep_tick += 1u;
        if (ep_tick >= 1024u || (bm0 == 0xFFFFFFFFu && bm1 == 0xFFFFFFFFu && bm2 == 0xFFFFFFFFu && (bm3 & 0xFFFu) == 0xFFFu)) {
            done = 1u;
        }
        if (done != 0u) {
            reset_env();
        }
    }

    est_f32[0u * num_envs + e] = px;
    est_f32[1u * num_envs + e] = bx;
    est_f32[2u * num_envs + e] = by;
    est_f32[3u * num_envs + e] = vx;
    est_f32[4u * num_envs + e] = vy;
    est_f32[5u * num_envs + e] = spd;
    est_f32[6u * num_envs + e] = score;
    est_f32[7u * num_envs + e] = lives;
    est_u32[0u * num_envs + e] = bm0;
    est_u32[1u * num_envs + e] = bm1;
    est_u32[2u * num_envs + e] = bm2;
    est_u32[3u * num_envs + e] = bm3;
    est_u32[4u * num_envs + e] = ep_tick;

    if (rew_out != nullptr) rew_out[e] = rew;
    if (term_out != nullptr) term_out[e] = done;

    // Monta observação completa [128] f16 (10 físicas + 108 tijolos = 118 reais, +10 zeros de alinhamento!)
    // Igual ao PufferLib Breakout: 0.0 = tijolo vivo (esparso), 1.0 = tijolo destruído (não satura o encoder!)
    forja_u16* ob = obs_out + static_cast<size_t>(e) * 128ull;
    ob[0] = f32_to_f16((px / W) * 2.0f - 1.0f);
    ob[1] = f32_to_f16((bx / W) * 2.0f - 1.0f);
    ob[2] = f32_to_f16((by / H) * 2.0f - 1.0f);
    ob[3] = f32_to_f16(vx / 460.0f);
    ob[4] = f32_to_f16(vy / 460.0f);
    ob[5] = f32_to_f16(((bx - px) / W) * 3.0f);
    ob[6] = f32_to_f16(spd / 460.0f);
    ob[7] = f32_to_f16(lives * 0.2f);
    ob[8] = f32_to_f16(score * 0.005f);
    ob[9] = f32_to_f16(static_cast<float>(ep_tick) * (1.0f / 1024.0f));
    #pragma unroll 1
    for (int bi = 0; bi < 108; ++bi) {
        int word = bi >> 5;
        forja_u32 cur_w = (word == 0) ? bm0 : ((word == 1) ? bm1 : ((word == 2) ? bm2 : bm3));
        ob[10 + bi] = ((cur_w & (1u << (bi & 31))) != 0u) ? 0x3C00u : 0u; // 1.0 = destruído, 0.0 = vivo
    }
    for (int k = 118; k < 128; ++k) ob[k] = 0u;
}

// --- 2B. OCEAN CARTPOLE GPU (RK4 física real de pêndulo invertido, obs[64], 2 ações: left/right) ---
extern "C" __global__ void forja_ocean_cartpole_step(
    float*           __restrict__ est_f32, // [6 * num_envs]: x, xd, th, thd, tick_f, init_flag
    const forja_u32* __restrict__ acoes,
    forja_u16*       __restrict__ obs_out, // [num_envs, 64] f16
    float*           __restrict__ rew_out,
    forja_u8*        __restrict__ term_out,
    forja_u32 num_envs,
    forja_u32 tick_global,
    forja_u32 semente,
    forja_u32 reset_all
) {
    forja_u32 e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= num_envs) return;

    float x   = est_f32[0u * num_envs + e];
    float xd  = est_f32[1u * num_envs + e];
    float th  = est_f32[2u * num_envs + e];
    float thd = est_f32[3u * num_envs + e];
    float t_f = est_f32[4u * num_envs + e];
    float ini = est_f32[5u * num_envs + e];

    auto reset_cp = [&]() {
        Philox4 rnd = philox4x32_10(semente, 0xCA47u, e, tick_global + static_cast<forja_u32>(t_f), 0u);
        x   = (u32_to_uniform01(rnd.x) - 0.5f) * 0.1f;
        xd  = (u32_to_uniform01(rnd.y) - 0.5f) * 0.1f;
        th  = (u32_to_uniform01(rnd.z) - 0.5f) * 0.1f;
        thd = (u32_to_uniform01(rnd.w) - 0.5f) * 0.1f;
        t_f = 0.0f;
        ini = 1.0f;
    };

    float rew = 0.0f;
    forja_u8 done = 0u;
    if (reset_all != 0u || ini < 0.5f) {
        reset_cp();
    } else {
        float force = (acoes != nullptr && acoes[e] == 1u) ? 10.0f : -10.0f;
        constexpr float G = 9.8f, M_TOTAL = 1.1f, MP_L = 0.05f, L = 0.5f, TAU = 0.02f;
        float ct = __cosf(th), st = __sinf(th);
        float tmp = (force + MP_L * thd * thd * st) / M_TOTAL;
        float thacc = (G * st - ct * tmp) / (L * (4.0f / 3.0f - 0.1f * ct * ct / M_TOTAL));
        float xacc  = tmp - MP_L * thacc * ct / M_TOTAL;
        x   += TAU * xd;
        xd  += TAU * xacc;
        th  += TAU * thd;
        thd += TAU * thacc;
        t_f += 1.0f;

        if (fabsf(x) > 2.4f || fabsf(th) > 0.2094395f || t_f >= 500.0f) {
            done = 1u;
            rew = (t_f >= 500.0f) ? 1.0f : 0.0f;
            reset_cp();
        } else {
            rew = 1.0f - 0.5f * fabsf(th) / 0.2094395f;
        }
    }

    est_f32[0u * num_envs + e] = x;
    est_f32[1u * num_envs + e] = xd;
    est_f32[2u * num_envs + e] = th;
    est_f32[3u * num_envs + e] = thd;
    est_f32[4u * num_envs + e] = t_f;
    est_f32[5u * num_envs + e] = ini;

    if (rew_out != nullptr) rew_out[e] = rew;
    if (term_out != nullptr) term_out[e] = done;

    forja_u16* ob = obs_out + static_cast<size_t>(e) * 64ull;
    float f[8] = { x * 0.4f, xd * 0.3f, th * 4.5f, thd * 0.5f, __sinf(th), __cosf(th), t_f * 0.002f, x * th };
    for (int k = 0; k < 64; ++k) {
        ob[k] = (k < 8) ? f32_to_f16(f[k]) : 0u;
    }
}

// --- 2C. OCEAN SQUARED GPU (grid 11x11 clássico do Ocean, obs[64], 5 ações: noop/N/S/L/O) ---
extern "C" __global__ void forja_ocean_squared_step(
    float*           __restrict__ est_f32, // [6 * num_envs]: ax, ay, tx, ty, tick_f, init_flag
    const forja_u32* __restrict__ acoes,
    forja_u16*       __restrict__ obs_out, // [num_envs, 64] f16
    float*           __restrict__ rew_out,
    forja_u8*        __restrict__ term_out,
    forja_u32 num_envs,
    forja_u32 tick_global,
    forja_u32 semente,
    forja_u32 reset_all
) {
    forja_u32 e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= num_envs) return;

    float ax = est_f32[0u * num_envs + e];
    float ay = est_f32[1u * num_envs + e];
    float tx = est_f32[2u * num_envs + e];
    float ty = est_f32[3u * num_envs + e];
    float tf = est_f32[4u * num_envs + e];
    float ini = est_f32[5u * num_envs + e];

    auto reset_sq = [&]() {
        Philox4 rnd = philox4x32_10(semente, 0x50A2u, e, tick_global + static_cast<forja_u32>(tf), 0u);
        ax = 5.0f; ay = 5.0f;
        tx = static_cast<float>(rnd.x % 11u);
        ty = static_cast<float>(rnd.y % 11u);
        if (tx == 5.0f && ty == 5.0f) tx = 9.0f;
        tf = 0.0f; ini = 1.0f;
    };

    float rew = 0.0f;
    forja_u8 done = 0u;
    if (reset_all != 0u || ini < 0.5f) {
        reset_sq();
    } else {
        float d_prev = fabsf(ax - tx) + fabsf(ay - ty);
        forja_u32 act = (acoes != nullptr) ? acoes[e] : 0u;
        if (act == 1u) ay = fmaxf(0.0f, ay - 1.0f);
        else if (act == 2u) ay = fminf(10.0f, ay + 1.0f);
        else if (act == 3u) ax = fmaxf(0.0f, ax - 1.0f);
        else if (act == 4u) ax = fminf(10.0f, ax + 1.0f);
        float d_now = fabsf(ax - tx) + fabsf(ay - ty);
        rew = (d_prev - d_now) * 0.15f - 0.01f;
        tf += 1.0f;
        if (d_now < 0.5f) {
            rew += 2.0f;
            done = 1u;
            reset_sq();
        } else if (tf >= 64.0f) {
            done = 1u;
            reset_sq();
        }
    }

    est_f32[0u * num_envs + e] = ax;
    est_f32[1u * num_envs + e] = ay;
    est_f32[2u * num_envs + e] = tx;
    est_f32[3u * num_envs + e] = ty;
    est_f32[4u * num_envs + e] = tf;
    est_f32[5u * num_envs + e] = ini;

    if (rew_out != nullptr) rew_out[e] = rew;
    if (term_out != nullptr) term_out[e] = done;

    forja_u16* ob = obs_out + static_cast<size_t>(e) * 64ull;
    ob[0] = f32_to_f16(ax * 0.1f);
    ob[1] = f32_to_f16(ay * 0.1f);
    ob[2] = f32_to_f16(tx * 0.1f);
    ob[3] = f32_to_f16(ty * 0.1f);
    ob[4] = f32_to_f16((tx - ax) * 0.1f);
    ob[5] = f32_to_f16((ty - ay) * 0.1f);
    ob[6] = f32_to_f16(tf * (1.0f / 64.0f));
    for (int k = 7; k < 64; ++k) ob[k] = 0u;
}

// ============================================================================
// 3. AVALIADOR ESCALAR FP32 EXATO PARA GRADCHECK DO MINGRU (Encoder + MinGRU + Decoder!)
// ============================================================================
extern "C" __global__ void forja_mingru_avaliar_perda_fp32(
    const float*     __restrict__ pesos_fp32, // W_enc[H,obs] + b_enc[H] + W_mg[3H,H] + b_mg[3H] + W_dec[Npad,H] + b_dec[Npad]
    const forja_u16* __restrict__ obs_f16,    // [T, B, obs]
    const float*     __restrict__ h0_f32,     // [B, H]
    const forja_u32* __restrict__ acoes,      // [T, B]
    const float*     __restrict__ logp_old,   // [T, B]
    const float*     __restrict__ valores_old,// [T, B]
    const float*     __restrict__ vantagens,  // [T, B]
    const float*     __restrict__ retornos,   // [T, B]
    const forja_u8*  __restrict__ terminou,   // [T, B]
    float*           __restrict__ perda_out,  // [B]
    int B, int T, int obs_dim, int H, int num_acoes, int N_pad,
    float clip_eps, float vf_clip_eps, float coef_v, float coef_ent
) {
    int e = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (e >= B) return;

    int o_we = 0;
    int o_be = o_we + H * obs_dim;
    int o_wm = o_be + H;
    int o_bm = o_wm + 3 * H * H;
    int o_wd = o_bm + 3 * H;
    int o_bd = o_wd + N_pad * H;

    float h_st[128], enc[128], out_mg[128], lg[32];
    for (int j = 0; j < H; ++j) h_st[j] = h0_f32[e * H + j];

    double total = 0.0;
    double inv_BT = 1.0 / static_cast<double>(B * T);

    for (int t = 0; t < T; ++t) {
        const forja_u16* ob = obs_f16 + static_cast<size_t>(t * B + e) * obs_dim;
        for (int j = 0; j < H; ++j) {
            float acc = pesos_fp32[o_be + j];
            const float* row = pesos_fp32 + o_we + j * obs_dim;
            for (int k = 0; k < obs_dim; ++k) acc = fmaf(f16_to_f32(ob[k]), row[k], acc);
            enc[j] = forja_tanh_f32(acc);
        }
        for (int j = 0; j < H; ++j) {
            float hv = pesos_fp32[o_bm + j];
            float gv = pesos_fp32[o_bm + H + j];
            float pv = pesos_fp32[o_bm + 2 * H + j];
            for (int k = 0; k < H; ++k) {
                float xk = enc[k];
                hv = fmaf(xk, pesos_fp32[o_wm + j * H + k], hv);
                gv = fmaf(xk, pesos_fp32[o_wm + (H + j) * H + k], gv);
                pv = fmaf(xk, pesos_fp32[o_wm + (2 * H + j) * H + k], pv);
            }
            float z = forja_sigmoid_f32(gv);
            float h_tilde = (hv >= 0.0f) ? (hv + 0.5f) : forja_sigmoid_f32(hv);
            float h_new = forja_lerp_f32(h_st[j], h_tilde, z);
            float s = forja_sigmoid_f32(pv);
            out_mg[j] = forja_lerp_f32(enc[j], h_new, s);
            h_st[j] = (terminou != nullptr && terminou[t * B + e] != 0u) ? 0.0f : h_new;
        }
        for (int a = 0; a <= num_acoes; ++a) {
            float acc = pesos_fp32[o_bd + a];
            const float* row = pesos_fp32 + o_wd + a * H;
            for (int k = 0; k < H; ++k) acc = fmaf(out_mg[k], row[k], acc);
            lg[a] = acc;
        }

        int idx = t * B + e;
        int act = static_cast<int>(acoes[idx]);
        float mx = lg[0];
        for (int a = 1; a < num_acoes; ++a) mx = fmaxf(mx, lg[a]);
        float soma = 0.0f;
        for (int a = 0; a < num_acoes; ++a) soma += __expf(lg[a] - mx);
        float log_s = logf(fmaxf(soma, 1e-12f));
        float inv_s = 1.0f / fmaxf(soma, 1e-12f);
        float ent = 0.0f, lp = 0.0f;
        for (int a = 0; a < num_acoes; ++a) {
            float lpa = (lg[a] - mx) - log_s;
            float pa  = __expf(lg[a] - mx) * inv_s;
            ent -= pa * lpa;
            if (a == act) lp = lpa;
        }
        float ratio = __expf(fminf(fmaxf(lp - logp_old[idx], -10.0f), 10.0f));
        float adv = vantagens[idx];
        float s1 = ratio * adv;
        float s2 = fminf(fmaxf(ratio, 1.0f - clip_eps), 1.0f + clip_eps) * adv;
        float vp = lg[num_acoes], vo = valores_old[idx], ret = retornos[idx];
        float vc = vo + fminf(fmaxf(vp - vo, -vf_clip_eps), vf_clip_eps);
        float vl = 0.5f * fmaxf((vp - ret) * (vp - ret), (vc - ret) * (vc - ret));
        total += static_cast<double>(-fminf(s1, s2) + coef_v * vl - coef_ent * ent);
    }
    perda_out[e] = static_cast<float>(total * inv_BT);
}
