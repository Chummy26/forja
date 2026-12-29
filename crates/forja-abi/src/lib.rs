//! ABIs universais da **Forja** — contrato rígido entre Rust 2024 e CUDA C++20/PTX.
//!
//! Separa estritamente os 3 pilares do motor:
//! 1. [`Nucleo`]: arena SoA/AoSoA alinhada a 128 B na VRAM, megakernels persistentes,
//!    CUDA Graphs, Philox4x32-10, Morton, ring buffer de outliers, checkpoints e fork CoW.
//! 2. [`Algoritmo`]: PPO+TBPTT/GAE, GRU/LSTM/SSM, curiosidade (4-MLP / RND),
//!    Self-Play/PBT/ELO, ES/MAP-Elites e solver esparso LIF CSR (`Janelia MaleCNS`).
//! 3. [`Experimento`]: definição compilável via NVRTC de mundo, sensores, ações,
//!    recompensa e intervenções (*Modo Deus*, lesão neural, inversão de mapa).
#![deny(missing_docs)]

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

/// Alinhamento obrigatório da arena VRAM em bytes (`float4` x 8 = linha de cache L2 de 128 B).
pub const ALINHAMENTO_ARENA: usize = 128;

/// Número mágico do cabeçalho de checkpoint binário da Forja (`"FORJCKPT"`).
pub const MAGIC_CHECKPOINT: [u8; 8] = *b"FORJCKPT";

/// Versão atual da ABI binária Rust <-> CUDA (`forja_abi.h`).
pub const VERSAO_ABI: u32 = 2;

/// Constantes da régua de referência (`GRU H=64 + 4×MLP` de curiosidade, baseline CPU de `180k passos/s`, `~736 kFLOPs/passo`).
pub mod regua_historica {
    /// Vazão de referência em CPU usada como baseline de comparação (passos por segundo).
    pub const PASSOS_POR_SEGUNDO_CPU: f64 = 180_000.0;
    /// Custo aritmético mínimo de referência por passo (FLOPs por passo).
    pub const FLOPS_POR_PASSO_REF: f64 = 736_000.0;
    /// Total de passos de uma corrida completa de referência (157,3 milhões).
    pub const PASSOS_CORRIDA_COMPLETA: u64 = 157_300_000;
    /// Dimensão oculta da GRU de referência.
    pub const GRU_H: usize = 64;
    /// Dimensão da observação compactada de entrada (múltiplo de 16 para Tensor Cores).
    pub const OBS_DIM: usize = 64;
    /// Dimensão de saída (15 logits de ação + 1 valor do crítico = 16).
    pub const SAIDA_AC_DIM: usize = 16;
    /// Quantidade de ações discretas.
    pub const ACOES_DISCRETAS: usize = 15;
    /// Quantidade de redes previsoras MLP de curiosidade intrínseca.
    pub const NUM_PREVISORAS: usize = 4;
    /// Largura da 1ª camada oculta de cada previsora (processada em 2 tiles fundidos de 128 na SRAM).
    pub const PREV_H1: usize = 256;
    /// Largura da 2ª camada oculta de cada previsora.
    pub const PREV_H2: usize = 192;
    /// Dimensão latente predita por cada previsora.
    pub const PREV_OUT: usize = 64;

    /// Total exato de parâmetros da rede de referência (Encoder + GRU + Actor/Critic + 4 Previsoras).
    ///
    /// - Encoder `64->64`: `64*64 + 64 = 4_160`
    /// - GRU `in=64, H=64`: `(64+64)*192 + 3*64 + 3*64 = 24_960`
    /// - Actor+Critic `64->128->128->16`: `(64*128+128) + (128*128+128) + (128*16+16) = 26_896`
    /// - 4 Previsoras `4 x (64->256->192->64)`: `4 * ((64*256+256) + (256*192+192) + (192*64+64)) = 313_344`
    pub const TOTAL_PARAMETROS: usize = 4_160 + 24_960 + 26_896 + 313_344;

    /// FLOPs reais executados por passo pelo megakernel de referência (`741.120` FLOPs >= `736.000`).
    pub const FLOPS_POR_PASSO_REAL: f64 = 741_120.0;

    /// Offset em elementos dentro do vetor linear de parâmetros (cada matriz alinhada a 16 elementos).
    pub const OFF_ENC_W: usize = 0; // 64*64 = 4096
    /// Offset do bias do encoder.
    pub const OFF_ENC_B: usize = OFF_ENC_W + 4096; // 64
    /// Offset de `W_ih` da GRU (`64 x 192`).
    pub const OFF_GRU_WIH: usize = OFF_ENC_B + 64; // 12288
    /// Offset de `W_hh` da GRU (`64 x 192`).
    pub const OFF_GRU_WHH: usize = OFF_GRU_WIH + 12288; // 12288
    /// Offset dos biases `b_ih` da GRU (`192`).
    pub const OFF_GRU_BIH: usize = OFF_GRU_WHH + 12288; // 192
    /// Offset dos biases `b_hh` da GRU (`192`).
    pub const OFF_GRU_BHH: usize = OFF_GRU_BIH + 192; // 192
    /// Offset da camada 1 Actor/Critic (`64 x 128`).
    pub const OFF_AC_W1: usize = OFF_GRU_BHH + 192; // 8192
    /// Offset do bias 1 Actor/Critic (`128`).
    pub const OFF_AC_B1: usize = OFF_AC_W1 + 8192; // 128
    /// Offset da camada 2 Actor/Critic (`128 x 128`).
    pub const OFF_AC_W2: usize = OFF_AC_B1 + 128; // 16384
    /// Offset do bias 2 Actor/Critic (`128`).
    pub const OFF_AC_B2: usize = OFF_AC_W2 + 16384; // 128
    /// Offset da camada de saída Actor/Critic (`128 x 16`).
    pub const OFF_AC_W3: usize = OFF_AC_B2 + 128; // 2048
    /// Offset do bias de saída Actor/Critic (`16`).
    pub const OFF_AC_B3: usize = OFF_AC_W3 + 2048; // 16
    /// Offset do bloco das 4 previsoras MLP.
    pub const OFF_PREVISORAS: usize = OFF_AC_B3 + 16;
    /// Parâmetros por previsora (`64*256 + 256 + 256*192 + 192 + 192*64 + 64 = 78_336`).
    pub const PARAMS_POR_PREVISORA: usize = 64 * 256 + 256 + 256 * 192 + 192 + 192 * 64 + 64;
}

/// Arquitetura de silício suportada pela Forja (cubins separados para `sm_100a` e `sm_120`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum ArquiteturaSm {
    /// Turing (T4) — FP16 enxuto + `mma.sync.m16n8k8`, economia de VRAM.
    Sm75 = 750,
    /// Ampere Datacenter (A100 40/80GB) — saturação HBM2e + `cp.async` + ondas gigantes.
    Sm80 = 800,
    /// Ampere Consumer/Workstation (RTX 3060/3080/3090, A10G, A40) — `cp.async`, BF16/FP16, 0 spill.
    Sm86 = 860,
    /// Ada Lovelace (L4, RTX 4070–4090, L40/L40S, RTX 6000 Ada) — pinagem L2 (48–96 MB) + FP8 validado.
    Sm89 = 890,
    /// Hopper (H100, H200) — TMA, `wgmma` (`M>=64`), warp specialization, Clusters + DSMEM.
    Sm90a = 900,
    /// Blackwell Datacenter (B200) — cubin dedicado com `tcgen05` (`M>=64`) + MXFP8/NVFP4 sob gate.
    Sm100a = 1000,
    /// Blackwell GeForce/Workstation (RTX 5070/5080/5090, PRO 6000) — cubin separado, sem `tcgen05` datacenter.
    Sm120 = 1200,
    /// Fallback portátil `wgpu` somente para rascunho local sem CUDA.
    WgpuRascunho = 0,
}

impl ArquiteturaSm {
    /// Nome oficial da flag de arquitetura para `nvcc`/`nvrtc`/`ptxas`.
    #[must_use]
    pub const fn tag_cuda(self) -> &'static str {
        match self {
            Self::Sm75 => "sm_75",
            Self::Sm80 => "sm_80",
            Self::Sm86 => "sm_86",
            Self::Sm89 => "sm_89",
            Self::Sm90a => "sm_90a",
            Self::Sm100a => "sm_100a",
            Self::Sm120 => "sm_120",
            Self::WgpuRascunho => "wgpu",
        }
    }

    /// Flag virtual `compute_*` correspondente para geração de PTX portável.
    #[must_use]
    pub const fn tag_compute(self) -> &'static str {
        match self {
            Self::Sm75 => "compute_75",
            Self::Sm80 => "compute_80",
            Self::Sm86 => "compute_86",
            Self::Sm89 => "compute_89",
            Self::Sm90a => "compute_90a",
            Self::Sm100a => "compute_100a",
            Self::Sm120 => "compute_120",
            Self::WgpuRascunho => "wgpu",
        }
    }

    /// Mapeia `(major, minor)` reportado pelo driver CUDA para a arquitetura especializada.
    #[must_use]
    pub const fn de_compute_cap(major: i32, minor: i32) -> Self {
        match (major, minor) {
            (7, 5) => Self::Sm75,
            (8, 0) => Self::Sm80,
            (8, 6) | (8, 7) => Self::Sm86,
            (8, 9) => Self::Sm89,
            (9, _) => Self::Sm90a,
            (10, _) => Self::Sm100a,
            (12, _) => Self::Sm120,
            (m, _) if m > 12 => Self::Sm120,
            _ => Self::Sm75,
        }
    }

    /// Indica se a arquitetura suporta `cp.async` de hardware (`sm_80+`).
    #[must_use]
    pub const fn tem_cp_async(self) -> bool {
        (self as u32) >= 800
    }

    /// Indica se a arquitetura tem L2 gigante com política de persistência (`sm_89+`).
    #[must_use]
    pub const fn tem_l2_pinning_forte(self) -> bool {
        (self as u32) >= 890
    }

    /// Indica se suporta TMA + `wgmma` + Clusters/DSMEM (`sm_90a+`).
    #[must_use]
    pub const fn tem_hopper_tma_wgmma(self) -> bool {
        matches!(self, Self::Sm90a | Self::Sm100a)
    }

    /// Indica se suporta `tcgen05` datacenter (`sm_100a` exclusivamente; `sm_120` usa cubin separado).
    #[must_use]
    pub const fn tem_tcgen05(self) -> bool {
        matches!(self, Self::Sm100a)
    }
}

/// Modo de precisão do rollout.
///
/// Regra inviolável: portões da GRU, estado oculto `h_t`, logits/valor do PPO, GAE e pesos-mestre Adam
/// permanecem **sempre** em `FP32` em todos os modos.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum ModoPrecisao {
    /// Referência estrita: tudo em FP32 (CUDA cores).
    Fp32Estrito = 0,
    /// BF16 Tensor Core com acumulação FP32 (`mma.sync.m16n8k16.f32.bf16.bf16.f32`).
    Bf16AccFp32 = 1,
    /// FP16 Tensor Core com acumulação FP32 (`mma.sync.m16n8k16.f32.f16.f16.f32`).
    Fp16AccFp32 = 2,
    /// Híbrido de máxima vazão validado por gate: GRU/Actor/Critic/PPO em FP32-acc,
    /// 4 previsoras MLP limitadas em FP16 Tensor Core (`mma.sync.m16n8k16.f16.f16.f16.f16`).
    HibridoFp16Previsoras = 3,
    /// FP8 (`e4m3`) somente nas previsoras em inferência validada (`sm_89`/`sm_90a`), GRU/PPO em FP32.
    Fp8PrevisorasValidado = 4,
    /// MXFP8/NVFP4 somente nas previsoras em Blackwell (`sm_100a`/`sm_120`) atrás de gate numérico.
    BlackwellBlockScaled = 5,
}

impl ModoPrecisao {
    /// Nome legível curto para tabelas e relatórios.
    #[must_use]
    pub const fn nome(self) -> &'static str {
        match self {
            Self::Fp32Estrito => "fp32",
            Self::Bf16AccFp32 => "bf16-fp32acc",
            Self::Fp16AccFp32 => "fp16-fp32acc",
            Self::HibridoFp16Previsoras => "fp16-prev+fp32-gru",
            Self::Fp8PrevisorasValidado => "fp8-prev+fp32-gru",
            Self::BlackwellBlockScaled => "mxfp8-prev+fp32-gru",
        }
    }
}

/// Códigos de erro de guarda de sanidade gravados pela GPU (sem sync por passo).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum CodigoGuarda {
    /// Execução limpa.
    Ok = 0,
    /// Detectado NaN ou Inf em estado/rede.
    NanOuInf = 1,
    /// Explosão de divergência KL no update PPO.
    ExplosaoKl = 2,
    /// Erro de contrato/dimensão na ABI.
    ErroAbi = 3,
}

/// Otimizador de pesos suportado pela Forja (`AdamW` clássico ou `Muon` ortogonalizado via Newton-Schulz).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[repr(u32)]
pub enum Otimizador {
    /// AdamW estritamente em FP32 (pesos-mestre + momentos m/v FP32).
    #[default]
    AdamW = 0,
    /// Muon (Nesterov FP32 + ortogonalização Newton-Schulz em 5 passos para matrizes 2D, padrão PufferLib 5.0).
    Muon = 1,
}

/// Descritor zero-copy compatível com DLPack / CUDA Device Pointer para interoperabilidade externa (Python/PyTorch/C++).
///
/// Permite compartilhar tensores residentes na VRAM (`obs`, `acoes`, `recompensas`, `terminou`, `action_mask`)
/// sem nenhuma cópia CPU↔GPU, mantendo o núcleo da Forja 100% livre de Python.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(C)]
pub struct ForjaDlpackView {
    /// Ponteiro bruto na VRAM (`CUdeviceptr`).
    pub device_ptr: u64,
    /// Índice ordinal do dispositivo CUDA.
    pub device_id: i32,
    /// Código de tipo: `0 = f32`, `1 = f16`, `2 = bf16`, `3 = u32`, `4 = u8`.
    pub dtype_code: u32,
    /// Número de dimensões ativas (`1..=4`).
    pub ndim: u32,
    /// Padding de alinhamento.
    pub _pad: u32,
    /// Forma do tensor (`shape[0..ndim]`).
    pub shape: [u64; 4],
    /// Strides em elementos (`strides[0..ndim]`).
    pub strides: [u64; 4],
}

/// Os 4 arquétipos universais de simulação suportados nativamente pela Forja.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u32)]
pub enum ArquetipoExperimento {
    /// (A) Mundos 2D/2.5D multiagente (arenas territoriais, sobrevivência, cooperação, captura e exploração).
    Mundo2dMultiagente = 0,
    /// (B) Campos granulares/feromônios + enxames massivos de milhões de agentes.
    CamposGranularesEnxame = 1,
    /// (C) Física rígida/articulada 3D e criaturas modulares em lote.
    Fisica3dArticulada = 2,
    /// (D) Conectoma biológico esparso LIF CSR (`Janelia MaleCNS`, 165k+ neurônios).
    ConectomaBiologicoLif = 3,
}

/// Intervenções do experimentador (*Modo Deus*, lesão neural, inversão de mapa).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[repr(C)]
pub struct Intervencao {
    /// Tipo: 0 = nenhuma, 1 = inverter/espelhar mapa, 2 = seca/escassez, 3 = lesão sináptica (% apagado), 4 = choque de perigo.
    pub tipo: u32,
    /// Tick exato em que a intervenção dispara.
    pub tick_inicio: u32,
    /// Intensidade normalizada `[0, 1]` (ex.: fração do cérebro lesionada ou severidade da seca).
    pub intensidade: f32,
    /// Semente determinística para máscara de lesão/aleatoriedade da intervenção.
    pub semente: u32,
}

impl Default for Intervencao {
    fn default() -> Self {
        Self { tipo: 0, tick_inicio: u32::MAX, intensidade: 0.0, semente: 0 }
    }
}

/// Descritor imutável de entrada do megakernel persistente — espelhado exatamente em `forja_abi.h`.
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct ForjaMegakernelArgs {
    /// Ponteiro VRAM (SoA): posição X (`[num_envs]`, f32).
    pub pos_x: u64,
    /// Ponteiro VRAM (SoA): posição Z (`[num_envs]`, f32).
    pub pos_z: u64,
    /// Ponteiro VRAM (SoA): velocidade X (`[num_envs]`, f32).
    pub vel_x: u64,
    /// Ponteiro VRAM (SoA): velocidade Z (`[num_envs]`, f32).
    pub vel_z: u64,
    /// Ponteiro VRAM (SoA): rumo em radianos (`[num_envs]`, f32).
    pub rumo: u64,
    /// Ponteiro VRAM (SoA): energia `[0, 1]` (`[num_envs]`, f32).
    pub energia: u64,
    /// Ponteiro VRAM (SoA): alvo X (`[num_envs]`, f32).
    pub alvo_x: u64,
    /// Ponteiro VRAM (SoA): alvo Z (`[num_envs]`, f32).
    pub alvo_z: u64,
    /// Ponteiro VRAM (SoA): estado oculto da GRU em **FP32** (`[num_envs * 64]`, layout `[cta][64][M]` ou `[M][64]`).
    pub gru_h: u64,
    /// Ponteiro VRAM: pesos-mestre em **FP32** (`[TOTAL_PARAMETROS]`).
    pub pesos_fp32: u64,
    /// Ponteiro VRAM: espelho de pesos em **FP16/BF16** (alinhado a 128 B, pinado em L2 na `sm_89+`).
    pub pesos_misto: u64,
    /// Ponteiro VRAM: ações escolhidas no último passo (`[num_envs]`, u32).
    pub acao_out: u64,
    /// Ponteiro VRAM: recompensa acumulada total (extrínseca + curiosidade) (`[num_envs]`, f32).
    pub recompensa_out: u64,
    /// Ponteiro VRAM: valor estimado do crítico `V(s)` em FP32 (`[num_envs]`, f32).
    pub valor_out: u64,
    /// Ponteiro VRAM: `log_prob(a|s)` em FP32 (`[num_envs]`, f32).
    pub logp_out: u64,
    /// Ponteiro VRAM: erro de curiosidade (variância/MSE das 4 previsoras) (`[num_envs]`, f32).
    pub curiosidade_out: u64,
    /// Ponteiro VRAM: flag atômica da guarda NaN/Inf (`u32`, 0 = OK).
    pub guarda_flag: u64,
    /// Ponteiro VRAM: buffer de saída de trajetória compacta (opcional; 0 = não gravar trajetória).
    pub trajetoria_ptr: u64,
    /// Ponteiro VRAM: buffer de ativações dos agentes observados para o Cronista (opcional; 0 = desligado).
    pub ativacoes_obs_ptr: u64,
    /// Ponteiro VRAM: códigos de curva Z de Morton por agente (opcional; 0 = desligado).
    pub morton_out: u64,
    /// Número total de ambientes/agentes paralelos (múltiplo de 64).
    pub num_envs: u32,
    /// Quantos passos internos o megakernel persistente funde em um único disparo.
    pub passos_por_onda: u32,
    /// Tick inicial desta onda (entra no RNG Philox4x32-10).
    pub tick_base: u32,
    /// Semente global determinística (parte baixa).
    pub semente_lo: u32,
    /// Semente global determinística (parte alta).
    pub semente_hi: u32,
    /// Modo de precisão (`ModoPrecisao as u32`).
    pub modo_precisao: u32,
    /// Flag de intervenção (*Modo Deus*): 0 = normal, 1 = espelhar mapa, 2 = seca extrema.
    pub intervencao_tipo: u32,
    /// Quantos agentes gravam ativações completas (0..256).
    pub num_observados: u32,
    /// Lado do mundo em metros.
    pub lado_mundo: f32,
    /// Escala da recompensa intrínseca de curiosidade.
    pub peso_curiosidade: f32,
    /// Padding para alinhamento exato a 8 bytes / 192 bytes.
    pub _pad: [u32; 2],
}

/// Descritor de trajetória e treino TBPTT/PPO na VRAM — espelho exato de `ForjaTrajetoriaArgs` em `forja_abi.h`.
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct ForjaTrajetoriaArgs {
    /// Observações coletadas `[T * num_envs * 64]` em f16.
    pub obs_f16: u64,
    /// Saída `h_t` da GRU `[T * num_envs * 64]` em f16 para backward das previsoras.
    pub h_all_f16: u64,
    /// Estado oculto inicial `h_0` da GRU no início do rollout `[num_envs * 64]` em FP32.
    pub h0_fp32: u64,
    /// Ações escolhidas `[T * num_envs]` em u32.
    pub acoes: u64,
    /// `log_prob` antigo `[T * num_envs]` em FP32.
    pub logp_old: u64,
    /// Valores antigos `[(T + 1) * num_envs]` em FP32 (inclui bootstrap `V(s_T)`).
    pub valores_old: u64,
    /// Recompensas `[T * num_envs]` em FP32.
    pub recompensas: u64,
    /// Máscaras de término `[T * num_envs]` em u8.
    pub terminou: u64,
    /// Vantagens GAE `[T * num_envs]` em FP32.
    pub vantagens: u64,
    /// Retornos `adv + V` `[T * num_envs]` em FP32.
    pub retornos: u64,
    /// Pesos-mestre em FP32.
    pub pesos_fp32: u64,
    /// Pesos empacotados forward `[N/8][K/16][32]` uint2.
    pub pesos_fwd: u64,
    /// Pesos transpostos empacotados backward `W^T [K/8][N/16][32]` uint2.
    pub pesos_bwd_t: u64,
    /// Gradientes reduzidos deterministicamente em FP32 (`[TOTAL_PARAMETROS]`).
    pub grad_fp32: u64,
    /// Acumulação parcial zero-atomic por CTA (`[grid * max(56016, 78336)]` f32).
    pub grad_parcial: u64,
    /// Scratch na VRAM por bloco para salvar `enc`, `h`, `r`, `z`, `n`, `hh_n` e `dh_carry`.
    pub scratch_tbptt: u64,
    /// Métricas reduzidas `[8]` f32 (`loss_pi, loss_v, entropia, kl, loss_cur, rew_sum, norm_g, cnt`).
    pub metricas_out: u64,
    /// Ponteiro da guarda NaN/Inf/KL (`u32`).
    pub guarda_flag: u64,
    /// Quantidade de ambientes paralelos (múltiplo de 64).
    pub num_envs: u32,
    /// Horizonte `T` do rollout / janela TBPTT.
    pub horizonte: u32,
    /// Clipping PPO (`epsilon`, ex.: `0.2`).
    pub clip_eps: f32,
    /// Peso da perda de valor do crítico (`c_v`, ex.: `0.5`).
    pub coef_valor: f32,
    /// Peso do bônus de entropia (`c_ent`, ex.: `0.01`).
    pub coef_entropia: f32,
    /// Peso da perda MSE das 4 previsoras de curiosidade.
    pub coef_curiosidade_loss: f32,
    /// Limiar de explosão de KL para aborto automático.
    pub kl_max: f32,
    /// `1` para executar backward completo também nas 4 previsoras MLP; `0` apenas policy/GRU.
    pub treinar_previsoras: u32,
}

/// Registro de outlier ou marco gravado no ring buffer automático durante o treino.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[repr(C)]
pub struct MarcoOutlier {
    /// Passo global do experimento.
    pub passo_global: u64,
    /// Índice do ambiente/agente destaque.
    pub env_id: u32,
    /// Categoria: 0=marco_geracao, 1=recorde_recompensa, 2=pico_curiosidade, 3=colapso, 4=intervencao.
    pub categoria: u32,
    /// Valor da métrica que disparou o registro.
    pub valor: f32,
    /// Média da população naquele instante (para contraste no roteiro).
    pub media_populacao: f32,
}

/// Métricas reais de desempenho, hardware e qualidade medidas em um benchmark ou treino.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RelatorioDesempenho {
    /// Nome da GPU onde o teste rodou.
    pub gpu_nome: String,
    /// Arquitetura SM (`sm_86`, `sm_89`, etc.).
    pub sm: ArquiteturaSm,
    /// PCI device ID (ex.: `0x250410DE`).
    pub pci_id: u32,
    /// Modo de precisão executado.
    pub modo_precisao: ModoPrecisao,
    /// Ambientes paralelos simultâneos.
    pub num_envs: u32,
    /// Passos fundidos por onda do megakernel.
    pub passos_por_onda: u32,
    /// Total de passos simulados na medição.
    pub total_passos: u64,
    /// Tempo total medido em segundos (GPU CUDA Event).
    pub segundos: f64,
    /// Vazão real medida em passos/segundo.
    pub passos_por_segundo: f64,
    /// Multiplicador real sobre a baseline CPU de referência (`180k passos/s`).
    pub speedup_vs_regua: f64,
    /// Vazão efetiva de cálculo em TFLOP/s (`passos/s * 741.12 kFLOPs`).
    pub tflops_efetivos: f64,
    /// Largura de banda efetiva da arena VRAM em GB/s.
    pub vram_gbs: f64,
    /// Fração estimada da ocupação/saturação de SM (`0..100%`).
    pub ocupacao_sm_pct: f64,
    /// Taxa estimada/projetada de acerto na cache L2 (`0..100%`).
    pub l2_hit_rate_pct: f64,
    /// Bytes de register spilling reportados pelo compilador JIT/`ptxas` (obrigatório = 0).
    pub spill_bytes: u32,
    /// Registradores alocados por thread no megakernel.
    pub registradores_por_thread: u32,
    /// Memória compartilhada estática + dinâmica por bloco em bytes.
    pub smem_por_bloco_bytes: u32,
    /// Memória VRAM total alocada pela arena em MiB.
    pub vram_arena_mib: f64,
    /// Se usou CUDA Graphs na medição.
    pub usou_cuda_graph: bool,
    /// Se a guarda NaN/Inf terminou limpa (`0`).
    pub guarda_limpa: bool,
}

/// Alinha `valor` para cima ao próximo múltiplo de `alinhamento` (potência de 2).
#[must_use]
pub const fn alinhar_cima(valor: usize, alinhamento: usize) -> usize {
    (valor + alinhamento - 1) & !(alinhamento - 1)
}

/// Trait universal 1: **Núcleo** imortal residente na VRAM.
pub trait Nucleo {
    /// Nome do backend em execução (`cuda-sm86`, `wgpu-rascunho`, etc.).
    fn nome_backend(&self) -> &str;
    /// Quantidade total de bytes alocados na arena VRAM.
    fn bytes_arena(&self) -> usize;
    /// Executa `ondas` de `passos_por_onda` passos (preferencialmente via CUDA Graph) e retorna o tempo em segundos.
    fn executar_ondas(&mut self, ondas: u32, passos_por_onda: u32) -> anyhow::Result<f64>;
    /// Verifica a guarda de sanidade (`NaN/Inf/KL`) na fronteira de onda/update.
    fn verificar_guarda(&self) -> anyhow::Result<CodigoGuarda>;
}

/// Trait universal 2: **Algoritmo** de aprendizado ou dinâmica neural plugável.
pub trait Algoritmo {
    /// Identificador curto (`ppo-gru-curiosidade`, `lif-csr-malecns`, `es-map-elites`, etc.).
    fn nome(&self) -> &'static str;
    /// Quantidade de parâmetros em `FP32` gerenciados pelo algoritmo.
    fn num_parametros(&self) -> usize;
    /// FLOPs estimados por agente por passo.
    fn flops_por_passo(&self) -> f64;
}

/// Trait universal 3: **Experimento** plugável (mundo, sensores, ações, recompensa e intervenções).
pub trait Experimento {
    /// Identificador único do experimento (entra no `env_hash` do autotuner).
    fn id(&self) -> &'static str;
    /// Arquétipo universal de simulação (`A`, `B`, `C` ou `D`).
    fn arquetipo(&self) -> ArquetipoExperimento;
    /// Lado do mundo em metros.
    fn lado_mundo(&self) -> f32;
    /// Dimensão do vetor de observação.
    fn dim_obs(&self) -> usize;
    /// Quantidade de ações discretas (ou contínuas).
    fn dim_acao(&self) -> usize;
    /// Fonte CUDA C++20 do passo de ambiente compilável via NVRTC.
    fn fonte_cuda_passo(&self) -> &'static str;
    /// Intervenção ativa (*Modo Deus*, lesão, inversão de mapa).
    fn intervencao(&self) -> Intervencao {
        Intervencao::default()
    }
}

#[cfg(test)]
mod testes {
    use super::*;

    #[test]
    fn alinhamento_arena_128b() {
        assert_eq!(alinhar_cima(1, ALINHAMENTO_ARENA), 128);
        assert_eq!(alinhar_cima(128, ALINHAMENTO_ARENA), 128);
        assert_eq!(alinhar_cima(129, ALINHAMENTO_ARENA), 256);
    }

    #[test]
    fn layout_regua_historica_bate_com_constantes() {
        let fim = regua_historica::OFF_PREVISORAS
            + regua_historica::NUM_PREVISORAS * regua_historica::PARAMS_POR_PREVISORA;
        assert_eq!(fim, regua_historica::TOTAL_PARAMETROS);
        const { assert!(regua_historica::FLOPS_POR_PASSO_REAL >= regua_historica::FLOPS_POR_PASSO_REF); }
    }

    #[test]
    fn abi_struct_tamanho_estavel() {
        assert_eq!(size_of::<ForjaMegakernelArgs>(), 208);
        assert_eq!(size_of::<ForjaTrajetoriaArgs>(), 176);
    }
}
