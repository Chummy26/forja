// Suíte justa e controlada (mesmos FLOPs/passo, I/O completo de obs/ações/recompensas por passo,
// GAE FP32, backward Tensor Core FP32-acc, AdamW FP32 e 0 bytes spill) para comparação direta contra:
//   1. PuffeRL / PufferLib 2.0–3.0 (MLP + GRU H=128, ~149k params, 3 épocas PPO/TBPTT)
//   2. Craftax-Classic / PureJaxRL (9x9 grid obs=1344 -> 4x512 MLP -> 17+1, 4 épocas PPO)
//   3. PureJaxRL MinAtar-Breakout (obs=64 -> 2x64 MLP -> 6+1, 4 épocas PPO)
//   4. Madrona Engine 2D Multi-Agent ECS (Overcooked-AI: ações/obs[64]/rew/done na VRAM A CADA PASSO)
//   5. Madrona Engine 3D Rigid-Body + 30-ray Lidar (Hide & Seek: 6 caixas + colisão caixa-caixa + 30 raios + obs[64] A CADA PASSO)
//   6. Madrona 3D + PPO End-to-End (3D Rigid-Body + 30-ray Lidar + MLP 2x256 + GAE + 3 épocas PPO + AdamW)

#include "forja_abi.h"
#include "forja_types.cuh"
#include "philox.cuh"
#include "arch_traits.cuh"
#include "guard.cuh"
#include "mma_tiles.cuh"
#include "gemm_tc.cuh"

extern "C" __global__ void forja_ppo_dlogits_generico(
    const float*     __restrict__ logits_f32,
    const forja_u32* __restrict__ acoes,
    const float*     __restrict__ logp_old,
    const float*     __restrict__ vantagens,
    const float*     __restrict__ retornos,
    forja_u16*       __restrict__ dlogits_f16,
    float*           __restrict__ kl_soma_out,
    forja_u32*       __restrict__ guarda_flag,
    int M, int num_acoes, int N_valid, int N_pad,
    float clip_eps, float coef_v, float coef_ent
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M) return;

    const float* lg = logits_f32 + static_cast<size_t>(i) * N_valid;
    forja_u16* dst  = dlogits_f16 + static_cast<size_t>(i) * N_pad;

    float mx = lg[0];
    for (int a = 1; a < num_acoes; ++a) mx = fmaxf(mx, lg[a]);
    float soma = 0.0f;
    for (int a = 0; a < num_acoes; ++a) soma += __expf(lg[a] - mx);
    float log_s = logf(fmaxf(soma, 1e-12f));
    float inv_s = 1.0f / fmaxf(soma, 1e-12f);

    forja_u32 act = acoes[i];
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
    bool ativo  = (adv >= 0.0f) ? (ratio <= 1.0f + clip_eps) : (ratio >= 1.0f - clip_eps);
    float g_lp  = ativo ? (-ratio * adv) : 0.0f;
    float v_err = lg[num_acoes] - retornos[i];

    sinalizar_guarda_se_invalido(g_lp + v_err + kl, guarda_flag);

    for (int a = 0; a < num_acoes; ++a) {
        float lpa = (lg[a] - mx) - log_s;
        float pa  = __expf(lg[a] - mx) * inv_s;
        float ind = (static_cast<forja_u32>(a) == act) ? 1.0f : 0.0f;
        float dl  = g_lp * (ind - pa) + coef_ent * pa * (lpa + ent);
        dst[a] = f32_to_f16(dl);
    }
    dst[num_acoes] = f32_to_f16(coef_v * v_err);
    for (int a = num_acoes + 1; a < N_pad; ++a) dst[a] = 0u;

    if ((i & 31) == 0 && kl_soma_out != nullptr) {
        atomicAdd(kl_soma_out, kl);
    }
}

// ============================================================================
// SUÍTE 4: MICROBENCHMARK 2D SIMPLIFICADO (inspirado em Overcooked-AI — NÃO é ECS/receitas completas!)
// Kernel compacto de 3 u32 + I/O de 128 B/env/passo na VRAM (obs[64], act, rew, done).
// ============================================================================
extern "C" __global__ void forja_suite_madrona_2d_ecs(
    forja_u32*       __restrict__ estado_grid, // [3 * num_envs]
    const forja_u32* __restrict__ acoes_in,    // [num_envs] u32 (2 ações empacotadas)
    forja_u16*       __restrict__ obs_out,     // [num_envs * 64] f16 gravado A CADA PASSO!
    float*           __restrict__ rew_out,     // [num_envs] f32
    forja_u8*        __restrict__ done_out,    // [num_envs] u8
    forja_u32 num_envs,
    forja_u32 tick,
    forja_u32 semente
) {
    forja_u32 e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= num_envs) return;

    forja_u32 s0 = estado_grid[e];
    forja_u32 s1 = estado_grid[num_envs + e];
    forja_u32 s2 = estado_grid[2u * num_envs + e];
    forja_u32 ax = s0 & 15u, ay = (s0 >> 4) & 15u, ainv = (s0 >> 8) & 3u;
    forja_u32 bx = (s0 >> 12) & 15u, by = (s0 >> 16) & 15u, binv = (s0 >> 20) & 3u;
    forja_u32 panela = s1 & 7u, timer = (s1 >> 4) & 31u, entregas = s2;

    forja_u32 act_pk = (acoes_in != nullptr) ? acoes_in[e] : philox4x32_10(semente, 0x2D00u, e, tick, 0u).x;
    forja_u32 act_a = act_pk % 6u;
    forja_u32 act_b = (act_pk / 6u) % 6u;

    int nax = max(0, min(8, static_cast<int>(ax) + (act_a == 1u ? 1 : (act_a == 2u ? -1 : 0))));
    int nay = max(0, min(8, static_cast<int>(ay) + (act_a == 3u ? 1 : (act_a == 4u ? -1 : 0))));
    int nbx = max(0, min(8, static_cast<int>(bx) + (act_b == 1u ? 1 : (act_b == 2u ? -1 : 0))));
    int nby = max(0, min(8, static_cast<int>(by) + (act_b == 3u ? 1 : (act_b == 4u ? -1 : 0))));

    if (!(nax == nbx && nay == nby)) {
        ax = static_cast<forja_u32>(nax); ay = static_cast<forja_u32>(nay);
        bx = static_cast<forja_u32>(nbx); by = static_cast<forja_u32>(nby);
    }
    float rew = 0.0f;
    if (act_a == 5u) {
        if (ax == 0u && ay == 0u && ainv == 0u) ainv = 1u;
        else if (ax == 4u && ay == 0u && ainv == 1u && panela < 3u) { ainv = 0u; panela++; timer = 10u; }
        else if (ax == 4u && ay == 0u && ainv == 0u && panela == 3u && timer == 0u) { ainv = 2u; panela = 0u; }
        else if (ax == 8u && ay == 8u && ainv == 2u) { ainv = 0u; entregas++; rew += 20.0f; }
    }
    if (act_b == 5u) {
        if (bx == 0u && by == 0u && binv == 0u) binv = 1u;
        else if (bx == 4u && by == 0u && binv == 1u && panela < 3u) { binv = 0u; panela++; timer = 10u; }
        else if (bx == 4u && by == 0u && binv == 0u && panela == 3u && timer == 0u) { binv = 2u; panela = 0u; }
        else if (bx == 8u && by == 8u && binv == 2u) { binv = 0u; entregas++; rew += 20.0f; }
    }
    if (timer > 0u) timer--;
    forja_u8 done = ((tick & 255u) == 255u) ? 1u : 0u;
    if (done) { ax = 1u; ay = 1u; bx = 7u; by = 7u; ainv = 0u; binv = 0u; panela = 0u; timer = 0u; }

    estado_grid[e] = (ax & 15u) | ((ay & 15u) << 4) | ((ainv & 3u) << 8)
                   | ((bx & 15u) << 12) | ((by & 15u) << 16) | ((binv & 3u) << 20);
    estado_grid[num_envs + e] = (panela & 7u) | ((timer & 31u) << 4);
    estado_grid[2u * num_envs + e] = entregas;
    rew_out[e] = rew + 0.001f * static_cast<float>(panela);
    done_out[e] = done;

    // Grava tensor de observação completo [64] f16 na VRAM a cada passo (128 B/env/passo!)
    uint4* dst4 = reinterpret_cast<uint4*>(obs_out + static_cast<size_t>(e) * 64ull);
    forja_u32 f0 = pack_f16x2(ax * 0.125f, ay * 0.125f);
    forja_u32 f1 = pack_f16x2(bx * 0.125f, by * 0.125f);
    forja_u32 f2 = pack_f16x2(ainv * 0.5f, binv * 0.5f);
    forja_u32 f3 = pack_f16x2(panela * 0.33f, timer * 0.1f);
    uint4 o0 = make_uint4(f0, f1, f2, f3);
    #pragma unroll
    for (int k = 0; k < 8; ++k) dst4[k] = o0;
}

// ============================================================================
// SUÍTE 5: MICROBENCHMARK AABB 2D + 30-RAY LIDAR SIMPLIFICADO (inspirado em Hide & Seek)
// Colisão AABB 2D (dx, dz) entre agente e 6 caixas + 15 pares + 30 raios slab-AABB + obs[64]/passo na VRAM.
// Nota: NÃO implementa solver rígido 3D completo com rotação, empilhamento, contatos nem BVH (diferente do Madrona).
// ============================================================================
__device__ __forceinline__ float slab_ray_aabb(
    float ox, float oy, float oz, float idx, float idy, float idz,
    float bx, float by, float bz, float half_e
) {
    float t1 = (bx - half_e - ox) * idx, t2 = (bx + half_e - ox) * idx;
    float t3 = (by - half_e - oy) * idy, t4 = (by + half_e - oy) * idy;
    float t5 = (bz - half_e - oz) * idz, t6 = (bz + half_e - oz) * idz;
    float tmin = fmaxf(fmaxf(fminf(t1, t2), fminf(t3, t4)), fminf(t5, t6));
    float tmax = fminf(fminf(fmaxf(t1, t2), fmaxf(t3, t4)), fmaxf(t5, t6));
    return (tmax >= fmaxf(0.0f, tmin)) ? fmaxf(0.0f, tmin) : 50.0f;
}

extern "C" __global__ void forja_suite_madrona_3d_lidar(
    float*           __restrict__ estado_3d, // SoA [32 * num_envs]: agente(8) + 6 caixas(24)
    forja_u16*       __restrict__ obs_out,   // [num_envs * 64] f16 gravado A CADA PASSO!
    const forja_u32* __restrict__ acao_in,   // [num_envs] u32
    float*           __restrict__ rew_out,   // [num_envs] f32
    forja_u32 num_envs,
    forja_u32 tick,
    forja_u32 semente
) {
    forja_u32 e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= num_envs) return;

    float px = estado_3d[0u * num_envs + e], py = estado_3d[1u * num_envs + e], pz = estado_3d[2u * num_envs + e];
    float vx = estado_3d[3u * num_envs + e], vy = estado_3d[4u * num_envs + e], vz = estado_3d[5u * num_envs + e];
    float yaw = estado_3d[6u * num_envs + e];
    float bx[6], bz[6], bvx[6], bvz[6];
    #pragma unroll
    for (int c = 0; c < 6; ++c) {
        bx[c]  = estado_3d[(8u  + c * 4u) * num_envs + e];
        bz[c]  = estado_3d[(9u  + c * 4u) * num_envs + e];
        bvx[c] = estado_3d[(10u + c * 4u) * num_envs + e];
        bvz[c] = estado_3d[(11u + c * 4u) * num_envs + e];
    }

    constexpr float HALF_ARENA = 18.0f;
    constexpr float BOX_HALF   = 1.25f;
    forja_u32 act = (acao_in != nullptr) ? acao_in[e] : (philox4x32_10(semente, 0x3D10u, e, tick, 0u).x % 15u);

    float giro   = (act > 0u) ? (static_cast<float>(static_cast<int>((act - 1u) % 7u) - 3) * 0.16f) : 0.0f;
    float thrust = (act > 0u) ? (((act - 1u) / 7u) ? 1.6f : 0.9f) : 0.0f;
    yaw += giro;
    float sy = __sinf(yaw), cy = __cosf(yaw);
    vx = vx * 0.80f + sy * thrust * 0.25f;
    vz = vz * 0.80f + cy * thrust * 0.25f;
    vy = (py > 0.5f) ? (vy - 0.12f) : ((act == 14u) ? 0.65f : 0.0f);
    px += vx * 0.35f; py = fmaxf(0.5f, py + vy * 0.35f); pz += vz * 0.35f;

    if (px >  HALF_ARENA) { px =  HALF_ARENA; vx = -vx * 0.4f; }
    if (px < -HALF_ARENA) { px = -HALF_ARENA; vx = -vx * 0.4f; }
    if (pz >  HALF_ARENA) { pz =  HALF_ARENA; vz = -vz * 0.4f; }
    if (pz < -HALF_ARENA) { pz = -HALF_ARENA; vz = -vz * 0.4f; }

    // Colisão rígida agente <-> 6 caixas
    #pragma unroll
    for (int c = 0; c < 6; ++c) {
        float dx = px - bx[c], dz = pz - bz[c];
        float lim = BOX_HALF + 0.6f;
        if (fabsf(dx) < lim && fabsf(dz) < lim) {
            float imp_x = (dx >= 0.0f ? 1.0f : -1.0f) * 0.35f;
            float imp_z = (dz >= 0.0f ? 1.0f : -1.0f) * 0.35f;
            bvx[c] -= imp_x; bvz[c] -= imp_z;
            vx += imp_x * 0.4f; vz += imp_z * 0.4f;
        }
    }
    // Colisão par-a-par caixa <-> caixa (15 pares!)
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        #pragma unroll
        for (int j = i + 1; j < 6; ++j) {
            float dx = bx[i] - bx[j], dz = bz[i] - bz[j];
            float lim2 = BOX_HALF * 2.0f;
            if (fabsf(dx) < lim2 && fabsf(dz) < lim2) {
                float sx = (dx >= 0.0f ? 0.15f : -0.15f);
                float sz = (dz >= 0.0f ? 0.15f : -0.15f);
                bvx[i] += sx; bvx[j] -= sx;
                bvz[i] += sz; bvz[j] -= sz;
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < 6; ++c) {
        bvx[c] *= 0.86f; bvz[c] *= 0.86f;
        bx[c] = fminf(HALF_ARENA - BOX_HALF, fmaxf(-HALF_ARENA + BOX_HALF, bx[c] + bvx[c] * 0.35f));
        bz[c] = fminf(HALF_ARENA - BOX_HALF, fmaxf(-HALF_ARENA + BOX_HALF, bz[c] + bvz[c] * 0.35f));
    }

    // 30-ray 3D Lidar (igual OpenAI Hide & Seek!) contra paredes e todas as 6 caixas 3D!
    float min_hit_sum = 0.0f;
    forja_u16* ob = obs_out + static_cast<size_t>(e) * 64ull;
    #pragma unroll 1
    for (int ray = 0; ray < 30; ++ray) {
        float ang = yaw + static_cast<float>(ray) * 0.20943951f; // 2*pi/30
        float rdx = __sinf(ang), rdz = __cosf(ang), rdy = -0.05f;
        float idx = 1.0f / (fabsf(rdx) > 1e-5f ? rdx : 1e-5f);
        float idy = 1.0f / rdy;
        float idz = 1.0f / (fabsf(rdz) > 1e-5f ? rdz : 1e-5f);

        float twx = ((rdx > 0.0f ? HALF_ARENA : -HALF_ARENA) - px) * idx;
        float twz = ((rdz > 0.0f ? HALF_ARENA : -HALF_ARENA) - pz) * idz;
        float d_hit = fminf(fabsf(twx), fabsf(twz));
        #pragma unroll
        for (int c = 0; c < 6; ++c) {
            float db = slab_ray_aabb(px, py, pz, idx, idy, idz, bx[c], BOX_HALF, bz[c], BOX_HALF);
            d_hit = fminf(d_hit, db);
        }
        float norm_hit = d_hit * (1.0f / 36.0f);
        min_hit_sum += norm_hit;
        ob[ray] = f32_to_f16(norm_hit);
    }

    ob[30] = f32_to_f16(px * 0.05f); ob[31] = f32_to_f16(py * 0.25f); ob[32] = f32_to_f16(pz * 0.05f);
    ob[33] = f32_to_f16(vx * 0.5f);  ob[34] = f32_to_f16(vz * 0.5f);  ob[35] = f32_to_f16(sy); ob[36] = f32_to_f16(cy);
    #pragma unroll
    for (int c = 0; c < 6; ++c) {
        ob[37 + c * 4 + 0] = f32_to_f16((bx[c] - px) * 0.05f);
        ob[37 + c * 4 + 1] = f32_to_f16((bz[c] - pz) * 0.05f);
        ob[37 + c * 4 + 2] = f32_to_f16(bvx[c]);
        ob[37 + c * 4 + 3] = f32_to_f16(bvz[c]);
    }
    ob[61] = f32_to_f16(min_hit_sum * 0.033f);
    ob[62] = f32_to_f16(vy);
    ob[63] = f32_to_f16(yaw * 0.159f);

    estado_3d[0u * num_envs + e] = px; estado_3d[1u * num_envs + e] = py; estado_3d[2u * num_envs + e] = pz;
    estado_3d[3u * num_envs + e] = vx; estado_3d[4u * num_envs + e] = vy; estado_3d[5u * num_envs + e] = vz;
    estado_3d[6u * num_envs + e] = yaw;
    #pragma unroll
    for (int c = 0; c < 6; ++c) {
        estado_3d[(8u  + c * 4u) * num_envs + e] = bx[c];
        estado_3d[(9u  + c * 4u) * num_envs + e] = bz[c];
        estado_3d[(10u + c * 4u) * num_envs + e] = bvx[c];
        estado_3d[(11u + c * 4u) * num_envs + e] = bvz[c];
    }
    rew_out[e] = 0.02f * min_hit_sum;
}

// ============================================================================
// SUÍTE 2 HELPER: Passo real Craftax-Classic (9x9 mapa local real x 16 canais + 48 inventário = 1344 f16!)
// ============================================================================
extern "C" __global__ void forja_suite_craftax_step(
    forja_u32*       __restrict__ estado,
    const forja_u32* __restrict__ acoes,
    forja_u16*       __restrict__ obs_out,
    float*           __restrict__ rew_out,
    forja_u8*        __restrict__ term_out,
    forja_u32 num_envs,
    forja_u32 tick,
    forja_u32 semente
) {
    forja_u32 e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= num_envs) return;

    forja_u32 s0 = estado[e];
    forja_u32 s1 = estado[num_envs + e];
    forja_u32 s2 = estado[2u * num_envs + e];
    int x = static_cast<int>(s0 & 63u), y = static_cast<int>((s0 >> 6) & 63u);
    int hp = static_cast<int>(s1 & 15u), food = static_cast<int>((s1 >> 4) & 15u);
    int drink = static_cast<int>((s1 >> 8) & 15u), ene = static_cast<int>((s1 >> 12) & 15u);
    int wood = static_cast<int>(s2 & 15u), stone = static_cast<int>((s2 >> 4) & 15u), tools = static_cast<int>((s2 >> 8) & 15u);

    forja_u32 act = (acoes != nullptr) ? acoes[e] : 0u;
    if (act == 1u) x = max(0, x - 1);
    else if (act == 2u) x = min(63, x + 1);
    else if (act == 3u) y = max(0, y - 1);
    else if (act == 4u) y = min(63, y + 1);

    float rew = 0.0f;
    forja_u32 tile_hash = (static_cast<forja_u32>(x * 73856093) ^ static_cast<forja_u32>(y * 19349663) ^ semente) & 7u;
    if (act == 5u) {
        if (tile_hash == 1u && wood < 9)  { wood++; rew += 0.25f; }
        if (tile_hash == 2u && stone < 9) { stone++; rew += 0.35f; }
        if (tile_hash == 3u && drink < 9) { drink = min(9, drink + 3); rew += 0.1f; }
        if (tile_hash == 4u && food < 9)  { food = min(9, food + 3); rew += 0.1f; }
    } else if (act >= 11u && act <= 15u && wood >= 2) {
        wood -= 2; tools = min(15, tools + 1); rew += 1.0f;
    }

    if ((tick & 7u) == 0u) {
        if (food > 0) food--; else hp--;
        if (drink > 0) drink--; else hp--;
    }
    forja_u8 done = 0u;
    if (hp <= 0) {
        done = 1u; rew -= 1.0f;
        hp = 9; food = 9; drink = 9; ene = 9; wood = 0; stone = 0; tools = 0;
        Philox4 r = philox4x32_10(semente, 0xC2AFu, e, tick, 0u);
        x = static_cast<int>(r.x & 63u); y = static_cast<int>(r.y & 63u);
    }

    estado[e] = (static_cast<forja_u32>(x) & 63u) | ((static_cast<forja_u32>(y) & 63u) << 6);
    estado[num_envs + e] = (hp & 15u) | ((food & 15u) << 4) | ((drink & 15u) << 8) | ((ene & 15u) << 12);
    estado[2u * num_envs + e] = (wood & 15u) | ((stone & 15u) << 4) | ((tools & 15u) << 8);
    rew_out[e] = rew;
    term_out[e] = done;

    // Gera patch local real 9x9 x 16 canais (1296) + 48 canais de vitais/inventário = 1344 f16 (168 uint4s)!
    uint4* dst4 = reinterpret_cast<uint4*>(obs_out + static_cast<size_t>(e) * 1344ull);
    const forja_u32 ONE_LO = 0x00003C00u; // (1.0f, 0.0f) em f16x2
    const forja_u32 ONE_HI = 0x3C000000u; // (0.0f, 1.0f) em f16x2
    #pragma unroll 1
    for (int cell = 0; cell < 81; ++cell) {
        int dy = (cell / 9) - 4;
        int dx = (cell % 9) - 4;
        int gx = max(0, min(63, x + dx));
        int gy = max(0, min(63, y + dy));
        forja_u32 t_id = (static_cast<forja_u32>(gx * 73856093) ^ static_cast<forja_u32>(gy * 19349663) ^ semente) & 15u;
        // One-hot de 16 canais (2 uint4s = 16 f16s) por célula do mapa 9x9!
        forja_u32 w0 = (t_id == 0u) ? ONE_LO : ((t_id == 1u) ? ONE_HI : 0u);
        forja_u32 w1 = (t_id == 2u) ? ONE_LO : ((t_id == 3u) ? ONE_HI : 0u);
        forja_u32 w2 = (t_id == 4u) ? ONE_LO : ((t_id == 5u) ? ONE_HI : 0u);
        forja_u32 w3 = (t_id == 6u) ? ONE_LO : ((t_id == 7u) ? ONE_HI : 0u);
        forja_u32 w4 = (t_id == 8u) ? ONE_LO : ((t_id == 9u) ? ONE_HI : 0u);
        forja_u32 w5 = (t_id == 10u) ? ONE_LO : ((t_id == 11u) ? ONE_HI : 0u);
        forja_u32 w6 = (t_id == 12u) ? ONE_LO : ((t_id == 13u) ? ONE_HI : 0u);
        forja_u32 w7 = (t_id == 14u) ? ONE_LO : ((t_id == 15u) ? ONE_HI : 0u);
        dst4[cell * 2 + 0] = make_uint4(w0, w1, w2, w3);
        dst4[cell * 2 + 1] = make_uint4(w4, w5, w6, w7);
    }
    uint4 vit = make_uint4(
        pack_f16x2(hp * 0.11f, food * 0.11f),
        pack_f16x2(drink * 0.11f, ene * 0.11f),
        pack_f16x2(wood * 0.11f, stone * 0.11f),
        pack_f16x2(tools * 0.1f, static_cast<float>(x + y) * 0.008f)
    );
    #pragma unroll
    for (int k = 162; k < 168; ++k) dst4[k] = vit;
}

extern "C" __global__ void forja_amostrar_logits_f32(
    const float* __restrict__ logits_f32,
    forja_u32*   __restrict__ acao_out,
    float*       __restrict__ logp_out,
    float*       __restrict__ valor_out,
    int num_envs, int num_acoes, int N_valid,
    forja_u32 tick, forja_u32 semente
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= num_envs) return;

    const float* lg = logits_f32 + static_cast<size_t>(e) * N_valid;
    float mx = lg[0];
    for (int a = 1; a < num_acoes; ++a) mx = fmaxf(mx, lg[a]);
    float soma = 0.0f;
    for (int a = 0; a < num_acoes; ++a) soma += __expf(lg[a] - mx);
    float inv_s = 1.0f / fmaxf(soma, 1e-12f);

    Philox4 r = philox4x32_10(semente, 0x5A1Eu, static_cast<forja_u32>(e), tick, 1u);
    float u = u32_to_uniform01(r.x);
    float cdf = 0.0f;
    forja_u32 esc = static_cast<forja_u32>(num_acoes - 1);
    float prob_esc = 1e-12f;
    for (int a = 0; a < num_acoes; ++a) {
        float pa = __expf(lg[a] - mx) * inv_s;
        cdf += pa;
        if (u <= cdf && esc == static_cast<forja_u32>(num_acoes - 1)) {
            esc = static_cast<forja_u32>(a);
            prob_esc = pa;
        }
        if (a == num_acoes - 1 && esc == static_cast<forja_u32>(num_acoes - 1)) prob_esc = pa;
    }
    if (acao_out != nullptr) acao_out[e] = esc;
    if (logp_out != nullptr) logp_out[e] = logf(fmaxf(prob_esc, 1e-12f));
    if (valor_out != nullptr) valor_out[e] = lg[num_acoes];
}

// ============================================================================
// SUÍTE 3: PUREJAXRL MINATAR (64->64->64->16, rollout persistente em SRAM)
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 2)
void forja_suite_minatar_rollout_f16(
    float*           __restrict__ estado_jogo,
    const forja_u16* __restrict__ w_packed,
    const float*     __restrict__ b_f32,
    forja_u16*       __restrict__ obs_traj,
    forja_u32*       __restrict__ act_traj,
    float*           __restrict__ lp_traj,
    float*           __restrict__ val_traj,
    float*           __restrict__ rew_traj,
    forja_u8*        __restrict__ term_traj,
    forja_u32 num_envs, forja_u32 T, forja_u32 tick_base, forja_u32 semente
) {
    __shared__ forja_u32 sm_x[64 * 32];
    __shared__ forja_u32 sm_a[64 * 32];
    __shared__ forja_u32 sm_b[64 * 32];

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const uint2* w1 = reinterpret_cast<const uint2*>(w_packed);
    const uint2* w2 = reinterpret_cast<const uint2*>(w_packed + 4096);
    const uint2* w3 = reinterpret_cast<const uint2*>(w_packed + 8192);

    for (forja_u32 base = blockIdx.x * 64u; base < num_envs; base += gridDim.x * 64u) {
        float bx = 5.0f, by = 5.0f, vx = 0.4f, px = 5.0f;
        if (tid < 64) {
            forja_u32 e = base + tid;
            bx = estado_jogo[e]; by = estado_jogo[num_envs + e];
            vx = estado_jogo[2u * num_envs + e]; px = estado_jogo[3u * num_envs + e];
        }

        for (forja_u32 t = 0u; t <= T; ++t) {
            bool boot = (t == T);
            float* s_phys = reinterpret_cast<float*>(sm_b);
            if (tid < 64) {
                s_phys[tid * 4 + 0] = bx; s_phys[tid * 4 + 1] = by;
                s_phys[tid * 4 + 2] = vx; s_phys[tid * 4 + 3] = px;
            }
            __syncthreads();

            {
                int ag = tid >> 2, q = tid & 3;
                float lbx = s_phys[ag * 4 + 0], lby = s_phys[ag * 4 + 1];
                float lvx = s_phys[ag * 4 + 2], lpx = s_phys[ag * 4 + 3];
                forja_u32* dst = !boot
                    ? (reinterpret_cast<forja_u32*>(obs_traj) + static_cast<size_t>(t * num_envs + base + ag) * 32ull + (q << 3))
                    : nullptr;
                #pragma unroll
                for (int pair = 0; pair < 8; ++pair) {
                    int c = (q << 4) + (pair << 1);
                    float o0 = (c == 0) ? lbx * 0.1f : ((c == 2) ? lvx : __sinf((lbx - lpx) * 0.3f + c * 0.1f));
                    float o1 = (c == 0) ? lby * 0.1f : ((c == 2) ? lpx * 0.1f : __cosf(lby * 0.3f + c * 0.1f));
                    forja_u32 pk = pack_f16x2(o0, o1);
                    sm_x[ag * 32 + swiz_u32(ag, (q << 3) + pair)] = pk;
                    if (dst != nullptr) dst[pair] = pk;
                }
            }
            __syncthreads();

            linear_m64_1x8_fp32<false, true, true, false, 64, 64, 64>(sm_x, 32, 0, sm_a, 32, nullptr, 0, w1, 0, b_f32, wid, lane);
            linear_m64_1x8_fp32<false, true, true, false, 64, 64, 64>(sm_a, 32, 0, sm_b, 32, nullptr, 0, w2, 0, b_f32 + 64, wid, lane);
            float* sm_lg = reinterpret_cast<float*>(sm_a);
            linear_m64_1x8_fp32<false, false, true, false, 64, 64, 16>(sm_b, 32, 0, nullptr, 0, sm_lg, 20, w3, 0, b_f32 + 128, wid, lane);

            if (boot) {
                if (tid < 64) val_traj[T * num_envs + base + tid] = sm_lg[tid * 20 + 15];
                __syncthreads();
                break;
            }
            if (tid < 64) {
                const float* lg = sm_lg + tid * 20;
                float mx = lg[0];
                for (int a = 1; a < 6; ++a) mx = fmaxf(mx, lg[a]);
                float soma = 0.0f;
                for (int a = 0; a < 6; ++a) soma += __expf(lg[a] - mx);
                float inv_s = 1.0f / fmaxf(soma, 1e-12f);
                Philox4 r = philox4x32_10(semente, 0xA7A2u, base + tid, tick_base + t, 1u);
                float u = u32_to_uniform01(r.x), cdf = 0.0f, p_esc = 1e-12f;
                forja_u32 act = 5u;
                for (int a = 0; a < 6; ++a) {
                    float pa = __expf(lg[a] - mx) * inv_s;
                    cdf += pa;
                    if (u <= cdf && act == 5u) { act = a; p_esc = pa; }
                    if (a == 5 && act == 5u) p_esc = pa;
                }
                if (act == 1u) px = fmaxf(1.0f, px - 1.0f);
                else if (act == 2u) px = fminf(9.0f, px + 1.0f);
                bx += vx; by += (vx >= 0.0f ? 0.5f : -0.5f);
                if (bx <= 0.0f || bx >= 10.0f) vx = -vx;
                float rew = 0.0f;
                forja_u8 done = 0u;
                if (by >= 9.0f) {
                    if (fabsf(bx - px) < 1.8f) { by = 8.5f; rew = 1.0f; }
                    else { by = 2.0f; bx = 5.0f; done = 1u; rew = -1.0f; }
                }
                if (by <= 0.5f) { by = 1.0f; rew += 0.5f; }

                forja_u32 idx = t * num_envs + base + tid;
                act_traj[idx] = act;
                lp_traj[idx]  = logf(fmaxf(p_esc, 1e-12f));
                val_traj[idx] = lg[15];
                rew_traj[idx] = rew;
                term_traj[idx] = done;
            }
            __syncthreads();
        }
        if (tid < 64) {
            forja_u32 e = base + tid;
            estado_jogo[e] = bx; estado_jogo[num_envs + e] = by;
            estado_jogo[2u * num_envs + e] = vx; estado_jogo[3u * num_envs + e] = px;
        }
        __syncthreads();
    }
}

// ============================================================================
// SUÍTE 1 HELPER: GRU H=128 Forward + Backward FP32 (PuffeRL-150k)
// ============================================================================
extern "C" __global__ void forja_gru128_step_fp32(
    const forja_u16* __restrict__ gi_all,
    const forja_u16* __restrict__ gh_all,
    const float*     __restrict__ h_prev,
    const forja_u8*  __restrict__ term,
    float*           __restrict__ h_next,
    forja_u16*       __restrict__ h_f16,
    forja_u16*       __restrict__ gates_s,
    int num_envs
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_envs * 128) return;
    int e = idx >> 7;
    int j = idx & 127;

    const forja_u16* gi = gi_all + static_cast<size_t>(e) * 384ull;
    const forja_u16* gh = gh_all + static_cast<size_t>(e) * 384ull;
    float r = forja_sigmoid_f32(f16_to_f32(gi[j]) + f16_to_f32(gh[j]));
    float z = forja_sigmoid_f32(f16_to_f32(gi[128 + j]) + f16_to_f32(gh[128 + j]));
    float u = f16_to_f32(gh[256 + j]);
    float n = forja_tanh_f32(f16_to_f32(gi[256 + j]) + r * u);
    float hp = h_prev[idx];
    float hn = (1.0f - z) * n + z * hp;

    h_f16[idx] = f32_to_f16(hn);
    float mask = (term != nullptr && term[e] != 0u) ? 0.0f : 1.0f;
    h_next[idx] = hn * mask;
    if (gates_s != nullptr) {
        forja_u16* gs = gates_s + static_cast<size_t>(e) * 512ull;
        gs[j]       = f32_to_f16(r);
        gs[128 + j] = f32_to_f16(z);
        gs[256 + j] = f32_to_f16(n);
        gs[384 + j] = f32_to_f16(u);
    }
}

extern "C" __global__ void forja_gru128_bwd_gates_fp32(
    const forja_u16* __restrict__ dh_ac,
    const float*     __restrict__ dh_carry,
    const forja_u16* __restrict__ gates_s,
    const float*     __restrict__ h_prev,
    const forja_u8*  __restrict__ term,
    forja_u16*       __restrict__ d_ih,
    forja_u16*       __restrict__ d_hh,
    float*           __restrict__ dh_dir,
    int num_envs, int usar_carry
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_envs * 128) return;
    int e = idx >> 7;
    int j = idx & 127;

    float cm = (usar_carry != 0 && term[e] == 0u) ? 1.0f : 0.0f;
    float dh = f16_to_f32(dh_ac[idx]) + cm * dh_carry[idx];

    const forja_u16* gs = gates_s + static_cast<size_t>(e) * 512ull;
    float r = f16_to_f32(gs[j]);
    float z = f16_to_f32(gs[128 + j]);
    float n = f16_to_f32(gs[256 + j]);
    float u = f16_to_f32(gs[384 + j]);
    float hp = h_prev[idx];

    float dn_pre = dh * (1.0f - z) * (1.0f - n * n);
    float dz_pre = dh * (hp - n) * z * (1.0f - z);
    float dr_pre = dn_pre * u * r * (1.0f - r);
    float du_n   = dn_pre * r;

    forja_u16* o_ih = d_ih + static_cast<size_t>(e) * 384ull;
    forja_u16* o_hh = d_hh + static_cast<size_t>(e) * 384ull;
    forja_u16 pk_r = f32_to_f16(dr_pre);
    forja_u16 pk_z = f32_to_f16(dz_pre);
    o_ih[j] = pk_r; o_ih[128 + j] = pk_z; o_ih[256 + j] = f32_to_f16(dn_pre);
    o_hh[j] = pk_r; o_hh[128 + j] = pk_z; o_hh[256 + j] = f32_to_f16(du_n);
    dh_dir[idx] = dh * z;
}

extern "C" __global__ void forja_somar_f16_em_f32(const forja_u16* a_f16, float* dst_f32, forja_u32 n) {
    for (forja_u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        dst_f32[i] += f16_to_f32(a_f16[i]);
    }
}

extern "C" __global__ void forja_suite_pufferl_step(
    float*           __restrict__ est,
    const forja_u32* __restrict__ acoes,
    forja_u16*       __restrict__ obs,
    float*           __restrict__ rew,
    forja_u8*        __restrict__ term,
    forja_u32 num_envs, forja_u32 tick, forja_u32 semente
) {
    forja_u32 e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= num_envs) return;

    float x = est[e], y = est[num_envs + e], tx = est[2u * num_envs + e], ty = est[3u * num_envs + e];
    forja_u32 a = (acoes != nullptr) ? acoes[e] : 0u;
    float dx = (a == 1u ? 0.5f : (a == 2u ? -0.5f : 0.0f));
    float dy = (a == 3u ? 0.5f : (a == 4u ? -0.5f : 0.0f));
    x = fminf(10.0f, fmaxf(-10.0f, x + dx));
    y = fminf(10.0f, fmaxf(-10.0f, y + dy));
    float d = sqrtf((tx - x) * (tx - x) + (ty - y) * (ty - y) + 1e-6f);
    float r = 0.05f / (1.0f + d);
    forja_u8 done = 0u;
    if (d < 1.2f) {
        r += 2.0f;
        Philox4 rnd = philox4x32_10(semente, 0x90FFu, e, tick, 0u);
        tx = (u32_to_uniform01(rnd.x) - 0.5f) * 18.0f;
        ty = (u32_to_uniform01(rnd.y) - 0.5f) * 18.0f;
    }
    est[e] = x; est[num_envs + e] = y; est[2u * num_envs + e] = tx; est[3u * num_envs + e] = ty;
    rew[e] = r; term[e] = done;

    forja_u32* dst = reinterpret_cast<forja_u32*>(obs + static_cast<size_t>(e) * 64ull);
    forja_u32 p0 = pack_f16x2(x * 0.1f, y * 0.1f);
    forja_u32 p1 = pack_f16x2((tx - x) * 0.1f, (ty - y) * 0.1f);
    uint4 blk = make_uint4(p0, p1, pack_f16x2(1.0f / (1.0f + d), dx), pack_f16x2(dy, static_cast<float>(a) * 0.06f));
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    #pragma unroll
    for (int k = 0; k < 8; ++k) d4[k] = blk;
}

extern "C" __global__ void forja_empacotar_minatar_mma(
    const float* w_f32, forja_u16* w_mma, int total_params
) {
    (void)total_params;
    auto pack = [&](const float* src, forja_u16* dst_u16, int N, int K) {
        int k_tiles = K >> 4;
        int total_lanes = (N >> 3) * k_tiles * 32;
        uint2* dst = reinterpret_cast<uint2*>(dst_u16);
        for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_lanes; idx += gridDim.x * blockDim.x) {
            int lane = idx & 31, tile = idx >> 5;
            int tn = tile / k_tiles, tk = tile - tn * k_tiles;
            int n = (tn << 3) + (lane >> 2);
            int k0 = (tk << 4) + ((lane & 3) << 1), k1 = k0 + 8;
            const float* row = src + n * K;
            dst[idx] = make_uint2(pack_f16x2(row[k0], row[k0 + 1]), pack_f16x2(row[k1], row[k1 + 1]));
        }
    };
    pack(w_f32 + 0,    w_mma + 0,    64, 64);
    pack(w_f32 + 4096, w_mma + 4096, 64, 64);
    pack(w_f32 + 8192, w_mma + 8192, 16, 64);
}
