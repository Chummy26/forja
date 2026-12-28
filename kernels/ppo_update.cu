// Update PPO + GAE/TBPTT + AdamW estritamente em FP32 + guarda automática de explosão de KL e NaN/Inf.
// PROIBIDO FP8/MXFP8/NVFP4 neste arquivo: vantagens, valores, razões de importância, gradientes e
// momentos Adam (m, v) permanecem 100% em FP32.

#include "forja_abi.h"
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
