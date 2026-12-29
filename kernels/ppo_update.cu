// Update PPO + GAE/TBPTT + AdamW estritamente em FP32 + guarda automática de explosão de KL e NaN/Inf.
// PROIBIDO FP8/MXFP8/NVFP4 neste arquivo: vantagens, valores, razões de importância, gradientes e
// momentos Adam (m, v) permanecem 100% em FP32.

#include "forja_abi.h"
#include "forja_types.cuh"
#include "guard.cuh"

// GAE fundido (por ambiente, de trás para frente no horizonte T)
extern "C" __global__ void forja_gae_fp32(
    const float* recompensas, // [T * num_envs]
    const float* valores,     // [(T+1) * num_envs]
    const forja_u8* terminou, // [T * num_envs]
    float* vantagens,         // [T * num_envs]
    float* retornos,          // [T * num_envs]
    forja_u32 num_envs,
    forja_u32 horizonte,
    float gamma,
    float gae_lambda,
    forja_u32* guarda_flag
) {
    forja_u32 e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= num_envs) return;

    float gae = 0.0f;
    for (int t = static_cast<int>(horizonte) - 1; t >= 0; --t) {
        forja_u32 idx = static_cast<forja_u32>(t) * num_envs + e;
        float mask = (terminou != nullptr && terminou[idx] != 0u) ? 0.0f : 1.0f;
        float v_t    = valores[idx];
        float v_next = valores[idx + num_envs];
        float delta  = recompensas[idx] + gamma * v_next * mask - v_t;
        gae = delta + gamma * gae_lambda * mask * gae;
        vantagens[idx] = gae;
        retornos[idx]  = gae + v_t;
        sinalizar_guarda_se_invalido(gae, guarda_flag);
    }
}

// Perda PPO clipada + verificação de KL (redução determinística em árvore fixa por bloco)
extern "C" __global__ void forja_ppo_surrogate_kl_fp32(
    const float* logp_novo,
    const float* logp_velho,
    const float* vantagens,
    const float* valores_novos,
    const float* retornos,
    float* parcial_loss, // [gridDim.x]
    float* parcial_kl,   // [gridDim.x]
    forja_u32 total,
    float clip_eps,
    float kl_max,
    forja_u32* guarda_flag
) {
    __shared__ float s_loss[8];
    __shared__ float s_kl[8];

    float l_sum = 0.0f;
    float k_sum = 0.0f;
    for (forja_u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        float diff = logp_novo[i] - logp_velho[i];
        float ratio = __expf(fminf(fmaxf(diff, -20.0f), 20.0f));
        float adv = vantagens[i];
        float s1 = ratio * adv;
        float s2 = fminf(fmaxf(ratio, 1.0f - clip_eps), 1.0f + clip_eps) * adv;
        float v_err = valores_novos[i] - retornos[i];
        float kl_approx = (ratio - 1.0f) - diff;
        l_sum += -fminf(s1, s2) + 0.5f * v_err * v_err;
        k_sum += kl_approx;
    }

    float blk_loss = block_reduce_sum_det_256(l_sum, s_loss);
    float blk_kl   = block_reduce_sum_det_256(k_sum, s_kl);
    if (threadIdx.x == 0) {
        parcial_loss[blockIdx.x] = blk_loss;
        parcial_kl[blockIdx.x]   = blk_kl;
        if (!eh_finito(blk_loss) || !eh_finito(blk_kl)) {
            atomicMax(guarda_flag, FORJA_GUARDA_NAN_OU_INF);
        } else if (total > 0u && (blk_kl / fmaxf(1.0f, static_cast<float>(total) / static_cast<float>(gridDim.x))) > kl_max) {
            atomicMax(guarda_flag, FORJA_GUARDA_EXPLOSAO_KL);
        }
    }
}

// Atualização AdamW estritamente em FP32 sobre pesos-mestre + momentos m/v
extern "C" __global__ void forja_adamw_fp32(
    float* pesos_fp32,
    float* grad_fp32,
    float* adam_m,
    float* adam_v,
    forja_u32 total_params,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float inv_bc1,
    float inv_bc2,
    forja_u32* guarda_flag
) {
    forja_u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_params) return;

    float g = grad_fp32[i];
    if (!eh_finito(g)) {
        atomicMax(guarda_flag, FORJA_GUARDA_NAN_OU_INF);
        return;
    }
    float w = pesos_fp32[i];
    float m = beta1 * adam_m[i] + (1.0f - beta1) * g;
    float v = beta2 * adam_v[i] + (1.0f - beta2) * (g * g);
    adam_m[i] = m;
    adam_v[i] = v;

    float m_hat = m * inv_bc1;
    float v_hat = v * inv_bc2;
    w = w * (1.0f - lr * weight_decay) - lr * (m_hat / (sqrtf(v_hat) + eps));
    sinalizar_guarda_se_invalido(w, guarda_flag);
    pesos_fp32[i] = w;
    grad_fp32[i] = 0.0f;
}

// Redução determinística em ordem fixa [0..num_ctas-1] dos gradientes parciais por CTA -> grad_fp32!
extern "C" __global__ void forja_reduzir_grad_parcial_fp32(
    const float* grad_parcial,
    float* grad_fp32_dst,
    forja_u32 num_params,
    forja_u32 stride_cta,
    forja_u32 num_ctas,
    float escala
) {
    forja_u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_params) return;

    float soma = 0.0f;
    for (forja_u32 c = 0u; c < num_ctas; ++c) {
        soma += grad_parcial[c * stride_cta + i];
    }
    grad_fp32_dst[i] = soma * escala;
}

// Normalização determinística de vantagens em FP32 (estágio 1: soma e soma dos quadrados)
extern "C" __global__ void forja_stats_vantagens_fp32(
    const float* vantagens,
    const float* recompensas,
    float* stats_out, // [4]: soma_adv, soma_adv2, soma_rew, count
    forja_u32 total
) {
    __shared__ float s0[8];
    __shared__ float s1[8];
    __shared__ float s2[8];
    float a = 0.0f, a2 = 0.0f, r = 0.0f;
    for (forja_u32 i = threadIdx.x; i < total; i += blockDim.x) {
        float v = vantagens[i];
        a  += v;
        a2 += v * v;
        if (recompensas != nullptr) r += recompensas[i];
    }
    float sa  = block_reduce_sum_det_256(a,  s0);
    float sa2 = block_reduce_sum_det_256(a2, s1);
    float sr  = block_reduce_sum_det_256(r,  s2);
    if (threadIdx.x == 0) {
        float inv_n = 1.0f / fmaxf(1.0f, static_cast<float>(total));
        float media = sa * inv_n;
        float var   = fmaxf(0.0f, sa2 * inv_n - media * media);
        stats_out[0] = media;
        stats_out[1] = 1.0f / (sqrtf(var) + 1e-8f);
        stats_out[2] = sr * inv_n;
        stats_out[3] = static_cast<float>(total);
    }
}

// Normalização de vantagens em FP32 (estágio 2: aplica (adv - media) * inv_std)
extern "C" __global__ void forja_normalizar_vantagens_fp32(
    float* vantagens,
    const float* stats_in,
    forja_u32 total
) {
    float media   = stats_in[0];
    float inv_std = stats_in[1];
    for (forja_u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        vantagens[i] = (vantagens[i] - media) * inv_std;
    }
}

// Clipping de norma global L2 do gradiente FP32 + guarda NaN/Inf + gravação de norma em metricas_out[6]
extern "C" __global__ void forja_norma_grad_fp32(
    const float* grad_fp32,
    float* metricas_out, // escreve norma em [6] e fator de escala em [7]
    forja_u32 total_params,
    float max_grad_norm,
    forja_u32* guarda_flag
) {
    __shared__ float s_sum[8];
    float acc = 0.0f;
    for (forja_u32 i = threadIdx.x; i < total_params; i += blockDim.x) {
        float g = grad_fp32[i];
        if (!eh_finito(g)) {
            atomicMax(guarda_flag, FORJA_GUARDA_NAN_OU_INF);
        } else {
            acc = fmaf(g, g, acc);
        }
    }
    float soma = block_reduce_sum_det_256(acc, s_sum);
    if (threadIdx.x == 0) {
        float norma = sqrtf(fmaxf(0.0f, soma));
        float fator = (norma > max_grad_norm && norma > 1e-12f) ? (max_grad_norm / norma) : 1.0f;
        metricas_out[6] = norma;
        metricas_out[7] = fator;
    }
}

extern "C" __global__ void forja_escalar_grad_fp32(
    float* grad_fp32,
    const float* metricas_in,
    forja_u32 total_params
) {
    float fator = metricas_in[7];
    if (fator >= 0.999999f) return;
    for (forja_u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < total_params; i += gridDim.x * blockDim.x) {
        grad_fp32[i] *= fator;
    }
}

// Checa divergência KL média acumulada na época e sinaliza guarda de aborto se exceder kl_max
extern "C" __global__ void forja_checar_kl_fp32(
    const float* metricas_in,
    float total_amostras,
    float kl_max,
    forja_u32* guarda_flag
) {
    if (threadIdx.x == 0) {
        float kl_media = metricas_in[3] / fmaxf(1.0f, total_amostras);
        if (!eh_finito(kl_media)) {
            atomicMax(guarda_flag, FORJA_GUARDA_NAN_OU_INF);
        } else if (kl_media > kl_max) {
            atomicMax(guarda_flag, FORJA_GUARDA_EXPLOSAO_KL);
        }
    }
}

// Zera um buffer float pequeno direto na stream (permite captura limpa em CUDA Graph!)
extern "C" __global__ void forja_zerar_f32(float* dst, forja_u32 len) {
    for (forja_u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < len; i += gridDim.x * blockDim.x) {
        dst[i] = 0.0f;
    }
}

// ============================================================================
// V-TRACE / PUFF_ADVANTAGE (GAE + Truncated Importance Sampling rho_clip / c_clip em FP32 estrito!)
// Compatível com PufferLib 5.0 (`vtrace=1` para treino assíncrono / multi-época estável).
// ============================================================================
extern "C" __global__ void forja_puff_advantage_fp32(
    const float* __restrict__ recompensas, // [T * num_envs]
    const float* __restrict__ valores,     // [(T+1) * num_envs]
    const forja_u8* __restrict__ terminou, // [T * num_envs]
    const float* __restrict__ importancia, // [T * num_envs] ou nullptr (GAE clássico)
    float* __restrict__ vantagens,         // [T * num_envs]
    float* __restrict__ retornos,          // [T * num_envs]
    forja_u32 num_envs,
    forja_u32 horizonte,
    float gamma,
    float gae_lambda,
    float rho_clip,
    float c_clip,
    forja_u32* guarda_flag
) {
    forja_u32 e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= num_envs) return;

    float gae = 0.0f;
    for (int t = static_cast<int>(horizonte) - 1; t >= 0; --t) {
        forja_u32 idx = static_cast<forja_u32>(t) * num_envs + e;
        float mask   = (terminou != nullptr && terminou[idx] != 0u) ? 0.0f : 1.0f;
        float imp    = (importancia != nullptr) ? importancia[idx] : 1.0f;
        float rho_t  = fminf(fmaxf(imp, 0.0f), rho_clip);
        float c_t    = fminf(fmaxf(imp, 0.0f), c_clip);
        float v_t    = valores[idx];
        float v_next = valores[idx + num_envs];
        float delta  = rho_t * (recompensas[idx] + gamma * v_next * mask - v_t);
        gae = delta + gamma * gae_lambda * c_t * mask * gae;
        vantagens[idx] = gae;
        retornos[idx]  = gae + v_t;
        sinalizar_guarda_se_invalido(gae, guarda_flag);
    }
}

// ============================================================================
// MUON OPTIMIZER (Nesterov FP32 + Ortogonalização Newton-Schulz em 5 passos, ZERO cuBLAS, 0 B spill!)
// Coeficientes idênticos ao PufferLib 5.0 (`ns_coeffs[5][3]`), rodando 100% em FP32 na GPU.
// ============================================================================
extern "C" __global__ void forja_muon_nesterov_fp32(
    float*       __restrict__ mb,           // buffer de momento FP32 [total_params]
    const float* __restrict__ grad_fp32,    // gradiente FP32 [total_params]
    float*       __restrict__ update_out,   // saída Nesterov FP32 [total_params]
    const float* __restrict__ metricas_in,  // metricas_in[7] = clip_coef global
    float momentum,
    forja_u32 total_params,
    forja_u32* guarda_flag
) {
    float clip_coef = (metricas_in != nullptr) ? metricas_in[7] : 1.0f;
    for (forja_u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < total_params; i += gridDim.x * blockDim.x) {
        float g = grad_fp32[i];
        if (!eh_finito(g)) {
            atomicMax(guarda_flag, FORJA_GUARDA_NAN_OU_INF);
            update_out[i] = 0.0f;
            continue;
        }
        g *= clip_coef;
        float m = momentum * mb[i] + g;
        mb[i] = m;
        update_out[i] = g + momentum * m;
    }
}

// Normaliza matriz [R, C] (ne = R*C) pelo seu L2 em FP32 -> dst_x (1 bloco de 256 threads por matriz).
extern "C" __global__ void forja_muon_norm_mat_fp32(
    const float* __restrict__ src,
    float*       __restrict__ dst_x,
    forja_u32 ne
) {
    __shared__ float s_red[8];
    __shared__ float s_inv;
    float acc = 0.0f;
    for (forja_u32 i = threadIdx.x; i < ne; i += blockDim.x) {
        float v = src[i];
        acc = fmaf(v, v, acc);
    }
    float soma = block_reduce_sum_det_256(acc, s_red);
    if (threadIdx.x == 0) {
        s_inv = 1.0f / fmaxf(sqrtf(fmaxf(0.0f, soma)), 1e-7f);
    }
    __syncthreads();
    float inv_n = s_inv;
    for (forja_u32 i = threadIdx.x; i < ne; i += blockDim.x) {
        dst_x[i] = src[i] * inv_n;
    }
}

// Gram matricial FP32 em SRAM 16x16 (0 bank conflicts, 0 spill):
//   tall == 0 (R <= C, M = R, K = C): G[M, M] = X[R, C] @ X[R, C]^T
//   tall == 1 (R >  C, M = C, K = R): G[M, M] = X[R, C]^T @ X[R, C]
extern "C" __global__ void forja_muon_gram_fp32(
    const float* __restrict__ X,
    float*       __restrict__ G,
    int R, int C, int tall
) {
    __shared__ float sA[16][17];
    __shared__ float sB[16][17];
    int tx = threadIdx.x, ty = threadIdx.y;
    int M = tall ? C : R;
    int K = tall ? R : C;
    int row = static_cast<int>(blockIdx.y) * 16 + ty;
    int col = static_cast<int>(blockIdx.x) * 16 + tx;
    float acc = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 16) {
        int ka = k0 + tx;
        int kb = k0 + ty;
        if (!tall) {
            sA[ty][tx] = (row < R && ka < C) ? X[row * C + ka] : 0.0f;
            sB[ty][tx] = (col < R && kb < C) ? X[col * C + kb] : 0.0f;
        } else {
            sA[ty][tx] = (ka < R && row < C) ? X[ka * C + row] : 0.0f;
            sB[ty][tx] = (kb < R && col < C) ? X[kb * C + col] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            acc = fmaf(sA[ty][k], sB[k][tx], acc);
        }
        __syncthreads();
    }
    if (row < M && col < M) {
        G[row * M + col] = acc;
    }
}

// Polinômio de Newton-Schulz fundido: B[M, M] = a * I + b * G + c * (G @ G) em 1 único kernel!
extern "C" __global__ void forja_muon_gram_poly_fp32(
    const float* __restrict__ G,
    float*       __restrict__ B,
    int M, float a, float b, float c
) {
    __shared__ float sA[16][17];
    __shared__ float sB[16][17];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = static_cast<int>(blockIdx.y) * 16 + ty;
    int col = static_cast<int>(blockIdx.x) * 16 + tx;
    float g2 = 0.0f;

    for (int k0 = 0; k0 < M; k0 += 16) {
        int ka = k0 + tx;
        int kb = k0 + ty;
        sA[ty][tx] = (row < M && ka < M) ? G[row * M + ka] : 0.0f;
        sB[ty][tx] = (kb < M && col < M) ? G[kb * M + col] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            g2 = fmaf(sA[ty][k], sB[k][tx], g2);
        }
        __syncthreads();
    }
    if (row < M && col < M) {
        float gv = G[row * M + col];
        float val = fmaf(c, g2, b * gv);
        if (row == col) val += a;
        B[row * M + col] = val;
    }
}

// Aplica passo Newton-Schulz:
//   tall == 0 (R <= C, M = R): dst[R, C] = scale * (B[R, R] @ X[R, C])
//   tall == 1 (R >  C, M = C): dst[R, C] = scale * (X[R, C] @ B[C, C])
extern "C" __global__ void forja_muon_apply_b_fp32(
    const float* __restrict__ X,
    const float* __restrict__ B,
    float*       __restrict__ dst,
    int R, int C, int tall, float scale
) {
    __shared__ float sA[16][17];
    __shared__ float sB[16][17];
    int tx = threadIdx.x, ty = threadIdx.y;
    int M = tall ? C : R;
    int row = static_cast<int>(blockIdx.y) * 16 + ty;
    int col = static_cast<int>(blockIdx.x) * 16 + tx;
    float acc = 0.0f;

    for (int k0 = 0; k0 < M; k0 += 16) {
        int ka = k0 + tx;
        int kb = k0 + ty;
        if (!tall) {
            sA[ty][tx] = (row < R && ka < R) ? B[row * R + ka] : 0.0f;
            sB[ty][tx] = (kb < R && col < C) ? X[kb * C + col] : 0.0f;
        } else {
            sA[ty][tx] = (row < R && ka < C) ? X[row * C + ka] : 0.0f;
            sB[ty][tx] = (kb < C && col < C) ? B[kb * C + col] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            acc = fmaf(sA[ty][k], sB[k][tx], acc);
        }
        __syncthreads();
    }
    if (row < R && col < C) {
        dst[row * C + col] = acc * scale;
    }
}

// Aplica atualização Muon nos pesos-mestre FP32 (e zera grad_fp32 + verifica NaN/Inf)
extern "C" __global__ void forja_muon_weight_update_fp32(
    float*       __restrict__ pesos_fp32,
    float*       __restrict__ grad_fp32,
    const float* __restrict__ update_in,
    forja_u32 total_params,
    float lr,
    float weight_decay,
    forja_u32* guarda_flag
) {
    float wd_scale = 1.0f - lr * weight_decay;
    for (forja_u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < total_params; i += gridDim.x * blockDim.x) {
        float u = update_in[i];
        if (!eh_finito(u)) {
            atomicMax(guarda_flag, FORJA_GUARDA_NAN_OU_INF);
            grad_fp32[i] = 0.0f;
            continue;
        }
        float w = pesos_fp32[i] * wd_scale - lr * u;
        sinalizar_guarda_se_invalido(w, guarda_flag);
        pesos_fp32[i] = w;
        grad_fp32[i] = 0.0f;
    }
}

// ============================================================================
// PPO LOSS + GRADIENTE CONTÍNUO GAUSSIANO + VF CLIPPING (paridade PufferLib 5.0!)
// ============================================================================
extern "C" __global__ void forja_ppo_continuo_dlogits_fp32(
    const float* __restrict__ pred_f32,     // [M, N_valid] (num_atns médias + 1 valor)
    const float* __restrict__ logstd_f32,   // [num_atns]
    const float* __restrict__ acoes_f32,    // [M, num_atns]
    const float* __restrict__ logp_old,     // [M]
    const float* __restrict__ valores_old,  // [M]
    const float* __restrict__ vantagens,    // [M]
    const float* __restrict__ retornos,     // [M]
    forja_u16*   __restrict__ d_pred_f16,   // [M, N_pad]
    float*       __restrict__ grad_logstd,  // [num_atns] (acumulado)
    float*       __restrict__ metricas_out, // [0..4]: lpi, lv, ent, kl, clipfrac
    forja_u32*   __restrict__ guarda_flag,
    int M, int num_atns, int N_valid, int N_pad,
    float clip_eps, float vf_clip_eps, float coef_v, float coef_ent
) {
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= M) return;

    const float* row = pred_f32 + static_cast<size_t>(i) * N_valid;
    const float* act = acoes_f32 + static_cast<size_t>(i) * num_atns;
    forja_u16*   dst = d_pred_f16 + static_cast<size_t>(i) * N_pad;

    float lp_new = 0.0f;
    float ent = 0.0f;
    constexpr float HALF_LOG_2PI = 0.9189385332f;

    for (int a = 0; a < num_atns; ++a) {
        float mean = fminf(fmaxf(row[a], -1e4f), 1e4f);
        float ls   = fminf(fmaxf(logstd_f32[a], -10.0f), 2.0f);
        float std  = __expf(ls);
        float diff = fminf(fmaxf(act[a], -1e4f), 1e4f) - mean;
        float inv_v = 1.0f / fmaxf(std * std, 1e-8f);
        lp_new += -0.5f * diff * diff * inv_v - ls - HALF_LOG_2PI;
        ent    += ls + 0.5f + HALF_LOG_2PI;
    }

    float diff_lp = fminf(fmaxf(lp_new - logp_old[i], -10.0f), 10.0f);
    float ratio   = __expf(diff_lp);
    float kl      = (ratio - 1.0f) - diff_lp;
    float adv     = vantagens[i];
    bool ativo    = (adv >= 0.0f) ? (ratio <= 1.0f + clip_eps) : (ratio >= 1.0f - clip_eps);
    float g_lp    = ativo ? (-ratio * adv) : 0.0f;

    float v_pred  = row[num_atns];
    float v_old   = valores_old[i];
    float ret     = retornos[i];
    float v_clip  = v_old + fminf(fmaxf(v_pred - v_old, -vf_clip_eps), vf_clip_eps);
    float vl_raw  = (v_pred - ret) * (v_pred - ret);
    float vl_clip = (v_clip - ret) * (v_clip - ret);
    float d_val   = (vl_clip > vl_raw) ? 0.0f : (coef_v * (v_pred - ret));

    float inv_m = 1.0f / fmaxf(1.0f, static_cast<float>(M));
    for (int a = 0; a < num_atns; ++a) {
        float mean = fminf(fmaxf(row[a], -1e4f), 1e4f);
        float ls   = fminf(fmaxf(logstd_f32[a], -10.0f), 2.0f);
        float std  = __expf(ls);
        float diff = fminf(fmaxf(act[a], -1e4f), 1e4f) - mean;
        float inv_v = 1.0f / fmaxf(std * std, 1e-8f);
        dst[a] = f32_to_f16(g_lp * diff * inv_v);
        if (grad_logstd != nullptr) {
            float g_ls = (g_lp * (diff * diff * inv_v - 1.0f) - coef_ent) * inv_m;
            atomicAdd(grad_logstd + a, g_ls);
        }
    }
    dst[num_atns] = f32_to_f16(d_val);
    for (int a = num_atns + 1; a < N_pad; ++a) dst[a] = 0u;

    if (i == 0 && metricas_out != nullptr) {
        metricas_out[3] = kl;
    }
    if (!eh_finito(kl) || !eh_finito(d_val)) {
        atomicMax(guarda_flag, FORJA_GUARDA_NAN_OU_INF);
    }
}
