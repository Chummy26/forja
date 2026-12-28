#pragma once
// Contrato C-ABI rígido da Forja (espelho exato de `crates/forja-abi/src/lib.rs`).
// Compilável em NVRTC (zero headers externos) e nvcc C++20.

#ifndef FORJA_ABI_H
#define FORJA_ABI_H

typedef unsigned char      forja_u8;
typedef unsigned short     forja_u16;
typedef unsigned int       forja_u32;
typedef unsigned long long forja_u64;
typedef int                forja_i32;
typedef long long          forja_i64;

#define FORJA_VERSAO_ABI           2u
#define FORJA_ALINHAMENTO_ARENA    128u

// Dimensões do workload recorrente padrão (~741.12 kFLOPs/passo fwd: Encoder + GRU H=64 + AC + 4 Previsoras MLP)
#define FORJA_OBS_DIM              64u
#define FORJA_GRU_H                64u
#define FORJA_AC_H1                128u
#define FORJA_AC_H2                128u
#define FORJA_AC_OUT               16u
#define FORJA_ACOES                15u
#define FORJA_NUM_PREVISORAS       4u
#define FORJA_PREV_H1              256u
#define FORJA_PREV_H2              192u
#define FORJA_PREV_OUT             64u

// Offsets exatos no vetor linear de parâmetros (369.360 floats)
#define FORJA_OFF_ENC_W            0u
#define FORJA_OFF_ENC_B            4096u
#define FORJA_OFF_GRU_WIH          4160u
#define FORJA_OFF_GRU_WHH          16448u
#define FORJA_OFF_GRU_BIH          28736u
#define FORJA_OFF_GRU_BHH          28928u
#define FORJA_OFF_AC_W1            29120u
#define FORJA_OFF_AC_B1            37312u
#define FORJA_OFF_AC_W2            37440u
#define FORJA_OFF_AC_B2            53824u
#define FORJA_OFF_AC_W3            53952u
#define FORJA_OFF_AC_B3            56000u
#define FORJA_OFF_PREVISORAS       56016u
#define FORJA_PARAMS_POR_PREVISORA 78336u
#define FORJA_TOTAL_PARAMETROS     369360u

// Modos de precisão (ModoPrecisao)
#define FORJA_PREC_FP32_ESTRITO        0u
#define FORJA_PREC_BF16_ACC_FP32       1u
#define FORJA_PREC_FP16_ACC_FP32       2u
#define FORJA_PREC_HIBRIDO_FP16_PREV   3u
#define FORJA_PREC_FP8_PREV_VALIDADO   4u
#define FORJA_PREC_BLACKWELL_SCALED    5u

// Códigos de guarda (CodigoGuarda)
#define FORJA_GUARDA_OK            0u
#define FORJA_GUARDA_NAN_OU_INF    1u
#define FORJA_GUARDA_EXPLOSAO_KL   2u
#define FORJA_GUARDA_ERRO_ABI      3u

struct ForjaMegakernelArgs {
    forja_u64 pos_x;
    forja_u64 pos_z;
    forja_u64 vel_x;
    forja_u64 vel_z;
    forja_u64 rumo;
    forja_u64 energia;
    forja_u64 alvo_x;
    forja_u64 alvo_z;
    forja_u64 gru_h;
    forja_u64 pesos_fp32;
    forja_u64 pesos_misto;
    forja_u64 acao_out;
    forja_u64 recompensa_out;
    forja_u64 valor_out;
    forja_u64 logp_out;
    forja_u64 curiosidade_out;
    forja_u64 guarda_flag;
    forja_u64 trajetoria_ptr;
    forja_u64 ativacoes_obs_ptr;
    forja_u64 morton_out;
    forja_u32 num_envs;
    forja_u32 passos_por_onda;
    forja_u32 tick_base;
    forja_u32 semente_lo;
    forja_u32 semente_hi;
    forja_u32 modo_precisao;
    forja_u32 intervencao_tipo;
    forja_u32 num_observados;
    float     lado_mundo;
    float     peso_curiosidade;
    forja_u32 _pad[2];
};

static_assert(sizeof(ForjaMegakernelArgs) == 208, "ForjaMegakernelArgs ABI size mismatch");

// Ponteiros de trajetória em VRAM (SoA, 128 B alinhados) para coleta de rollout e TBPTT/PPO real.
struct ForjaTrajetoriaArgs {
    forja_u64 obs_f16;      // [T * num_envs * 64] f16
    forja_u64 h_all_f16;    // [T * num_envs * 64] f16 (saída GRU h_t para previsoras)
    forja_u64 h0_fp32;      // [num_envs * 64] f32 (estado oculto da GRU no início do rollout)
    forja_u64 acoes;        // [T * num_envs] u32
    forja_u64 logp_old;     // [T * num_envs] f32
    forja_u64 valores_old;  // [(T + 1) * num_envs] f32 (inclui bootstrap V(s_T))
    forja_u64 recompensas;  // [T * num_envs] f32
    forja_u64 terminou;     // [T * num_envs] u8
    forja_u64 vantagens;    // [T * num_envs] f32 (preenchido por forja_gae_fp32)
    forja_u64 retornos;     // [T * num_envs] f32 (preenchido por forja_gae_fp32)
    forja_u64 pesos_fp32;   // [TOTAL_PARAMETROS] f32
    forja_u64 pesos_fwd;    // [TOTAL_PARAMETROS] f16/bf16 empacotado [N/8][K/16][32] uint2
    forja_u64 pesos_bwd_t;  // [TOTAL_PARAMETROS] f16/bf16 empacotado W^T [K/8][N/16][32] uint2
    forja_u64 grad_fp32;    // [TOTAL_PARAMETROS] f32 (gradiente reduzido determinístico em FP32!)
    forja_u64 grad_parcial; // [grid * max(56016, 78336)] f32 (acumulação zero-atomic por CTA!)
    forja_u64 scratch_tbptt;// scratch por bloco para estados GRU + dh_carry
    forja_u64 metricas_out; // [8] f32: [loss_pi, loss_v, entropia, kl, loss_cur, rew_sum, norm_g, cnt]
    forja_u64 guarda_flag;  // u32*
    forja_u32 num_envs;
    forja_u32 horizonte;
    float     clip_eps;
    float     coef_valor;
    float     coef_entropia;
    float     coef_curiosidade_loss;
    float     kl_max;
    forja_u32 treinar_previsoras; // 1 = backward completo nas 4 previsoras também; 0 = só policy/GRU
};

static_assert(sizeof(ForjaTrajetoriaArgs) == 176, "ForjaTrajetoriaArgs ABI size mismatch");

#endif // FORJA_ABI_H
