//! Treinador GPU nativo para a suíte **Ocean** (`Breakout`, `CartPole`, `Squared`) com
//! **MinGRU** + **Muon (Newton-Schulz FP32)** / **AdamW** + **V-trace** + **Side-Stream `dW // dX`**
//! + **CUDA Graphs** + **Zero-Copy DLPack Views** (`0 bytes spill`, zero cuBLAS, zero Python).

use std::ffi::c_void;
use std::sync::Arc;

use anyhow::{Result, ensure};
use bytemuck::cast_slice;
use forja_abi::{CodigoGuarda, ForjaDlpackView, Otimizador};
use forja_silicio::cuda_ffi::{
    CUdevice, CUevent, CUfunction, CUmodule, CUstream, DriverCuda, EstatisticasKernel,
    InfoDispositivoCuda,
};
use forja_silicio::nvrtc_ffi::CompiladorNvrtc;

use crate::arena::{BlocoVram, Fatiador128};
use crate::motor::{FONTE_MINGRU_OCEAN, FONTE_PPO_UPDATE, HEADERS_CUDA};
use crate::philox::{philox4x32_10, u32_para_uniform01};
use crate::treino::{MetricasAtualizacao, RelatorioGradCheck, RelatorioTreinoReal};

/// Coeficientes de ortogonalização Newton-Schulz de 5 passos (idênticos ao PufferLib 5.0 Muon).
pub const MUON_NS_COEFFS: [[f32; 3]; 5] = [
    [4.0848, -6.8946, 2.9270],
    [3.9505, -6.3029, 2.6377],
    [3.7418, -5.5913, 2.3037],
    [2.8769, -3.1427, 1.2046],
    [2.8366, -3.0525, 1.2012],
];

/// Ambiente nativo da suíte Ocean GPU residente na VRAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AmbienteOcean {
    /// Ocean Breakout (128-brick bitset, física contínua frameskip=4, 118->128 obs, 3 ações).
    Breakout,
    /// Ocean CartPole (física RK4 de pêndulo invertido, 64 obs, 2 ações).
    CartPole,
    /// Ocean Squared (grid 11×11 clássico de sanity-check, 64 obs, 5 ações).
    Squared,
}

impl AmbienteOcean {
    /// Nome canônico do ambiente.
    #[must_use]
    pub const fn nome(self) -> &'static str {
        match self {
            Self::Breakout => "breakout",
            Self::CartPole => "cartpole",
            Self::Squared => "squared",
        }
    }

    /// Dimensão da observação alinhada para Tensor Cores.
    #[must_use]
    pub const fn obs_dim(self) -> usize {
        match self {
            Self::Breakout => 128,
            Self::CartPole | Self::Squared => 64,
        }
    }

    /// Quantidade de ações discretas.
    #[must_use]
    pub const fn num_acoes(self) -> usize {
        match self {
            Self::Breakout => 3,
            Self::CartPole => 2,
            Self::Squared => 5,
        }
    }
}

/// Configuração de treino Ocean + MinGRU + Muon/AdamW + V-trace.
#[derive(Debug, Clone, Copy)]
pub struct ConfigTreinoOcean {
    /// Ambiente Ocean alvo.
    pub ambiente: AmbienteOcean,
    /// Ambientes paralelos (múltiplo de 64).
    pub num_envs: u32,
    /// Horizonte `T` do rollout e janela MinGRU.
    pub horizonte: u32,
    /// Dimensão oculta `H` do MinGRU (múltiplo de 64; padrão `128`).
    pub hidden: u32,
    /// Épocas PPO por rollout (padrão `2` ou `3`).
    pub epocas_ppo: u32,
    /// Otimizador (`Muon` ou `AdamW`).
    pub otimizador: Otimizador,
    /// Taxa de aprendizado inicial.
    pub lr: f32,
    /// Decaimento cosseno do LR (`anneal_lr`).
    pub anneal_lr: bool,
    /// Decaimento cosseno do coeficiente de entropia (`anneal_ent`).
    pub anneal_ent: bool,
    /// Momentum Nesterov do Muon (padrão `0.95`).
    pub muon_momentum: f32,
    /// Fator de desconto `gamma`.
    pub gamma: f32,
    /// Fator `lambda` do GAE/V-trace.
    pub gae_lambda: f32,
    /// Ativa truncamento V-trace (`rho_clip` / `c_clip`).
    pub vtrace: bool,
    /// Limite `rho_clip` do V-trace.
    pub vtrace_rho_clip: f32,
    /// Limite `c_clip` do V-trace.
    pub vtrace_c_clip: f32,
    /// Clipping PPO `clip_eps`.
    pub clip_eps: f32,
    /// Clipping da perda do crítico `vf_clip_eps`.
    pub vf_clip_eps: f32,
    /// Peso da perda do crítico `vf_coef`.
    pub vf_coef: f32,
    /// Peso da entropia `ent_coef`.
    pub ent_coef: f32,
    /// Limite global de norma L2 do gradiente.
    pub max_grad_norm: f32,
    /// Limite de divergência KL para guarda automática.
    pub kl_max: f32,
}

impl Default for ConfigTreinoOcean {
    fn default() -> Self {
        Self {
            ambiente: AmbienteOcean::Breakout,
            num_envs: 4096,
            horizonte: 16,
            hidden: 128,
            epocas_ppo: 2,
            otimizador: Otimizador::Muon,
            lr: 0.015,
            anneal_lr: true,
            anneal_ent: false,
            muon_momentum: 0.95,
            gamma: 0.99,
            gae_lambda: 0.95,
            vtrace: true,
            vtrace_rho_clip: 1.0,
            vtrace_c_clip: 1.0,
            clip_eps: 0.2,
            vf_clip_eps: 0.2,
            vf_coef: 0.5,
            ent_coef: 0.01,
            max_grad_norm: 1.0,
            kl_max: 0.5,
        }
    }
}

struct OffsetsOcean {
    w_f32: usize,
    w_f16: usize,
    g_f32: usize,
    opt_m: usize,
    opt_v: usize,
    muon_u: usize,
    muon_x: usize,
    muon_g: usize,
    muon_b: usize,
    est_f32: usize,
    est_u32: usize,
    obs_f16: usize,
    enc_f16: usize,
    comb_f16: usize,
    h_roll_f32: usize,
    h0_f32: usize,
    scan_h_f32: usize,
    mg_out_f16: usize,
    lg_f32: usize,
    dlg_f16: usize,
    dmg_out_f16: usize,
    dcomb_f16: usize,
    dx_hw_f16: usize,
    denc_f16: usize,
    acoes: usize,
    logp_old: usize,
    valores_old: usize,
    recompensas: usize,
    terminou: usize,
    vantagens: usize,
    retornos: usize,
    metricas: usize,
    stats_adv: usize,
    guarda: usize,
    total_bytes: usize,
}

/// Treinador Ocean GPU (`MinGRU` + `Muon`/`AdamW` + `V-trace` + Side-Stream `dW // dX` + CUDA Graphs).
pub struct TreinadorOceanCuda {
    drv: Arc<DriverCuda>,
    dev: CUdevice,
    ordinal: i32,
    info: InfoDispositivoCuda,
    stream: CUstream,
    stream_dw: CUstream,
    ev_main_ready: CUevent,
    ev_dw_done: CUevent,
    mod_oc: CUmodule,
    mod_ppo: CUmodule,
    fn_gemm_nt: CUfunction,
    fn_gemm_dx: CUfunction,
    fn_gemm_dw: CUfunction,
    fn_f32_to_f16: CUfunction,
    fn_mg_roll: CUfunction,
    fn_mg_fwd: CUfunction,
    fn_mg_bwd: CUfunction,
    fn_somar_dx: CUfunction,
    fn_ppo_dlg: CUfunction,
    fn_amostrar: CUfunction,
    fn_env_step: CUfunction,
    fn_avaliar_perda: CUfunction,
    fn_vtrace_gae: CUfunction,
    fn_stats_adv: CUfunction,
    fn_norm_adv: CUfunction,
    fn_norma_grad: CUfunction,
    fn_escalar_grad: CUfunction,
    fn_adamw: CUfunction,
    fn_muon_nest: CUfunction,
    fn_muon_norm: CUfunction,
    fn_muon_gram: CUfunction,
    fn_muon_poly: CUfunction,
    fn_muon_apply: CUfunction,
    fn_muon_upd: CUfunction,
    fn_copiar_f32: CUfunction,
    fn_zerar_f32: CUfunction,
    bloco: BlocoVram,
    off: OffsetsOcean,
    cfg: ConfigTreinoOcean,
    obs_dim: usize,
    n_acoes: usize,
    n_valid: usize,
    n_pad: usize,
    o_we: usize,
    o_be: usize,
    o_wm: usize,
    o_bm: usize,
    o_wd: usize,
    o_bd: usize,
    n_params: usize,
    spill_max: u32,
    semente: u64,
    tick_atual: u32,
    passo_opt: u32,
    atualizacao: u32,
}

impl TreinadorOceanCuda {
    /// Cria o treinador Ocean completo na GPU `ordinal` validando `0 bytes spill` em todos os kernels quentes.
    pub fn criar(ordinal: i32, cfg: ConfigTreinoOcean, semente: u64) -> Result<Self> {
        ensure!(cfg.num_envs >= 64 && cfg.num_envs.is_multiple_of(64), "num_envs deve ser múltiplo de 64");
        ensure!(cfg.hidden >= 64 && cfg.hidden.is_multiple_of(64) && cfg.hidden <= 256, "hidden deve ser 64, 128, 192 ou 256");

        let drv = Arc::new(DriverCuda::carregar()?);
        let info = drv.inspecionar(ordinal)?;
        let (dev, _ctx) = drv.reter_contexto(ordinal)?;
        let stream = drv.criar_stream()?;
        let stream_dw = drv.criar_stream()?;
        let ev_main_ready = drv.criar_evento_sem_timing()?;
        let ev_dw_done = drv.criar_evento_sem_timing()?;

        let nvrtc = CompiladorNvrtc::carregar()?;
        let art_oc = nvrtc.compilar("mingru_ocean.cu", FONTE_MINGRU_OCEAN, HEADERS_CUDA, info.sm, false, &[])?;
        let art_ppo = nvrtc.compilar("ppo_update.cu", FONTE_PPO_UPDATE, HEADERS_CUDA, info.sm, false, &[])?;
        let (mod_oc, log_oc) = drv.carregar_modulo(&art_oc.bytes)?;
        let (mod_ppo, log_ppo) = drv.carregar_modulo(&art_ppo.bytes)?;

        let mut spill_max = 0u32;
        let mut pegar = |m: CUmodule, nome: &str, log: &str, exigir_zero: bool| -> Result<CUfunction> {
            let (f, st): (CUfunction, EstatisticasKernel) = drv.obter_funcao(m, nome, log)?;
            if exigir_zero {
                ensure!(
                    st.total_spill_bytes() == 0,
                    "GATE DE SPILLING VIOLADO em {nome}: local={}B stores={}B loads={}B regs={}",
                    st.local_bytes,
                    st.spill_stores,
                    st.spill_loads,
                    st.registradores
                );
                spill_max = spill_max.max(st.total_spill_bytes());
            }
            Ok(f)
        };

        let fn_gemm_nt = pegar(mod_oc, "forja_gemm_nt_f16_tc", &log_oc, true)?;
        let fn_gemm_dx = pegar(mod_oc, "forja_gemm_dx_nn_f16_tc", &log_oc, true)?;
        let fn_gemm_dw = pegar(mod_oc, "forja_gemm_dw_tn_f16_tc", &log_oc, true)?;
        let fn_f32_to_f16 = pegar(mod_oc, "forja_f32_para_f16", &log_oc, true)?;
        let fn_mg_roll = pegar(mod_oc, "forja_mingru_rollout_step_f16", &log_oc, true)?;
        let fn_mg_fwd = pegar(mod_oc, "forja_mingru_scan_fwd_f16", &log_oc, true)?;
        let fn_mg_bwd = pegar(mod_oc, "forja_mingru_scan_bwd_f16", &log_oc, true)?;
        let fn_somar_dx = pegar(mod_oc, "forja_somar_dx_tanh_f16", &log_oc, true)?;
        let fn_ppo_dlg = pegar(mod_oc, "forja_ppo_ocean_dlogits", &log_oc, true)?;
        let fn_amostrar = pegar(mod_oc, "forja_ocean_amostrar_f32", &log_oc, true)?;
        let nome_env = match cfg.ambiente {
            AmbienteOcean::Breakout => "forja_ocean_breakout_step",
            AmbienteOcean::CartPole => "forja_ocean_cartpole_step",
            AmbienteOcean::Squared => "forja_ocean_squared_step",
        };
        let fn_env_step = pegar(mod_oc, nome_env, &log_oc, true)?;
        let fn_avaliar_perda = pegar(mod_oc, "forja_mingru_avaliar_perda_fp32", &log_oc, false)?;

        let fn_vtrace_gae = pegar(mod_ppo, "forja_puff_advantage_fp32", &log_ppo, true)?;
        let fn_stats_adv = pegar(mod_ppo, "forja_stats_vantagens_fp32", &log_ppo, false)?;
        let fn_norm_adv = pegar(mod_ppo, "forja_normalizar_vantagens_fp32", &log_ppo, false)?;
        let fn_norma_grad = pegar(mod_ppo, "forja_norma_grad_fp32", &log_ppo, false)?;
        let fn_escalar_grad = pegar(mod_ppo, "forja_escalar_grad_fp32", &log_ppo, false)?;
        let fn_adamw = pegar(mod_ppo, "forja_adamw_fp32", &log_ppo, false)?;
        let fn_muon_nest = pegar(mod_ppo, "forja_muon_nesterov_fp32", &log_ppo, true)?;
        let fn_muon_norm = pegar(mod_ppo, "forja_muon_norm_mat_fp32", &log_ppo, true)?;
        let fn_muon_gram = pegar(mod_ppo, "forja_muon_gram_fp32", &log_ppo, true)?;
        let fn_muon_poly = pegar(mod_ppo, "forja_muon_gram_poly_fp32", &log_ppo, true)?;
        let fn_muon_apply = pegar(mod_ppo, "forja_muon_apply_b_fp32", &log_ppo, true)?;
        let fn_muon_upd = pegar(mod_ppo, "forja_muon_weight_update_fp32", &log_ppo, true)?;
        let fn_copiar_f32 = pegar(mod_ppo, "forja_reduzir_grad_parcial_fp32", &log_ppo, false)?;
        let fn_zerar_f32 = pegar(mod_ppo, "forja_zerar_f32", &log_ppo, false)?;

        let obs_dim = cfg.ambiente.obs_dim();
        let h = cfg.hidden as usize;
        let n_acoes = cfg.ambiente.num_acoes();
        let n_valid = n_acoes + 1;
        let n_pad = 64usize;

        let o_we = 0usize;
        let o_be = o_we + h * obs_dim;
        let o_wm = o_be + h;
        let o_bm = o_wm + 3 * h * h;
        let o_wd = o_bm + 3 * h;
        let o_bd = o_wd + n_pad * h;
        let n_params = o_bd + n_pad;

        let n = cfg.num_envs as usize;
        let t = cfg.horizonte as usize;
        let b = n * t;
        let max_mat = (3 * h * h).max(h * obs_dim).max(n_pad * h);
        let max_gram = h * h;

        let mut f = Fatiador128::default();
        let off = OffsetsOcean {
            w_f32: f.reservar(n_params * 4),
            w_f16: f.reservar(n_params * 2),
            g_f32: f.reservar(n_params * 4),
            opt_m: f.reservar(n_params * 4),
            opt_v: f.reservar(n_params * 4),
            muon_u: f.reservar(n_params * 4),
            muon_x: f.reservar(max_mat * 4),
            muon_g: f.reservar(max_gram * 4),
            muon_b: f.reservar(max_gram * 4),
            est_f32: f.reservar(8 * n * 4),
            est_u32: f.reservar(5 * n * 4),
            obs_f16: f.reservar((b + n) * obs_dim * 2),
            enc_f16: f.reservar(b * h * 2),
            comb_f16: f.reservar(b * 3 * h * 2),
            h_roll_f32: f.reservar(n * h * 4),
            h0_f32: f.reservar(n * h * 4),
            scan_h_f32: f.reservar(b * h * 4),
            mg_out_f16: f.reservar(b * h * 2),
            lg_f32: f.reservar(b * n_valid * 4),
            dlg_f16: f.reservar(b * n_pad * 2),
            dmg_out_f16: f.reservar(b * h * 2),
            dcomb_f16: f.reservar(b * 3 * h * 2),
            dx_hw_f16: f.reservar(b * h * 2),
            denc_f16: f.reservar(b * h * 2),
            acoes: f.reservar(b * 4),
            logp_old: f.reservar(b * 4),
            valores_old: f.reservar((t + 1) * n * 4),
            recompensas: f.reservar(b * 4),
            terminou: f.reservar(b),
            vantagens: f.reservar(b * 4),
            retornos: f.reservar(b * 4),
            metricas: f.reservar(8 * 4),
            stats_adv: f.reservar(4 * 4),
            guarda: f.reservar(16),
            total_bytes: 0,
        };
        let off = OffsetsOcean { total_bytes: f.total(), ..off };
        let bloco = BlocoVram::alocar_zerado(Arc::clone(&drv), off.total_bytes)?;

        let mut tr = Self {
            drv,
            dev,
            ordinal,
            info,
            stream,
            stream_dw,
            ev_main_ready,
            ev_dw_done,
            mod_oc,
            mod_ppo,
            fn_gemm_nt,
            fn_gemm_dx,
            fn_gemm_dw,
            fn_f32_to_f16,
            fn_mg_roll,
            fn_mg_fwd,
            fn_mg_bwd,
            fn_somar_dx,
            fn_ppo_dlg,
            fn_amostrar,
            fn_env_step,
            fn_avaliar_perda,
            fn_vtrace_gae,
            fn_stats_adv,
            fn_norm_adv,
            fn_norma_grad,
            fn_escalar_grad,
            fn_adamw,
            fn_muon_nest,
            fn_muon_norm,
            fn_muon_gram,
            fn_muon_poly,
            fn_muon_apply,
            fn_muon_upd,
            fn_copiar_f32,
            fn_zerar_f32,
            bloco,
            off,
            cfg,
            obs_dim,
            n_acoes,
            n_valid,
            n_pad,
            o_we,
            o_be,
            o_wm,
            o_bm,
            o_wd,
            o_bd,
            n_params,
            spill_max,
            semente,
            tick_atual: 0,
            passo_opt: 0,
            atualizacao: 0,
        };
        tr.inicializar(semente)?;
        Ok(tr)
    }

    /// Quantidade total de parâmetros da rede (`Encoder + MinGRU + Decoder`).
    #[must_use]
    pub const fn num_parametros(&self) -> usize {
        self.n_params
    }

    /// Bytes de register spill (sempre 0).
    #[must_use]
    pub const fn spill_bytes(&self) -> u32 {
        self.spill_max
    }

    /// Nome da GPU física.
    #[must_use]
    pub fn gpu_nome(&self) -> &str {
        &self.info.nome
    }

    /// Expõe visões zero-copy (`ForjaDlpackView`) dos tensores residentes na VRAM para interop externa.
    #[must_use]
    pub fn dlpack_views(&self) -> Vec<(&'static str, ForjaDlpackView)> {
        let base = self.bloco.ptr();
        let n = u64::from(self.cfg.num_envs);
        let t = u64::from(self.cfg.horizonte);
        let od = self.obs_dim as u64;
        vec![
            (
                "observations",
                ForjaDlpackView {
                    device_ptr: base + self.off.obs_f16 as u64,
                    device_id: self.ordinal,
                    dtype_code: 1, // f16
                    ndim: 3,
                    _pad: 0,
                    shape: [t, n, od, 0],
                    strides: [n * od, od, 1, 0],
                },
            ),
            (
                "actions",
                ForjaDlpackView {
                    device_ptr: base + self.off.acoes as u64,
                    device_id: self.ordinal,
                    dtype_code: 3, // u32
                    ndim: 2,
                    _pad: 0,
                    shape: [t, n, 0, 0],
                    strides: [n, 1, 0, 0],
                },
            ),
            (
                "rewards",
                ForjaDlpackView {
                    device_ptr: base + self.off.recompensas as u64,
                    device_id: self.ordinal,
                    dtype_code: 0, // f32
                    ndim: 2,
                    _pad: 0,
                    shape: [t, n, 0, 0],
                    strides: [n, 1, 0, 0],
                },
            ),
            (
                "terminals",
                ForjaDlpackView {
                    device_ptr: base + self.off.terminou as u64,
                    device_id: self.ordinal,
                    dtype_code: 4, // u8
                    ndim: 2,
                    _pad: 0,
                    shape: [t, n, 0, 0],
                    strides: [n, 1, 0, 0],
                },
            ),
        ]
    }

    /// Inicializa pesos com escala Kaiming/ortogonal e reinicia todos os ambientes Ocean na GPU.
    pub fn inicializar(&mut self, semente: u64) -> Result<()> {
        self.semente = semente;
        self.tick_atual = 0;
        self.passo_opt = 0;
        self.atualizacao = 0;

        let mut pesos = vec![0.0f32; self.n_params];
        let h = self.cfg.hidden as usize;
        let preencher = |buf: &mut [f32], off: usize, len: usize, escala: f32, tag: u32| {
            for k in 0..len {
                let r = philox4x32_10(semente ^ 0x0CE4_900D_1234_5678, (off + k) as u32, tag, 7);
                let u = u32_para_uniform01(r[0]) * 2.0 - 1.0;
                buf[off + k] = u * escala;
            }
        };
        preencher(&mut pesos, self.o_we, h * self.obs_dim, (2.0f32 / (self.obs_dim + h) as f32).sqrt(), 1);
        preencher(&mut pesos, self.o_wm, 3 * h * h, (1.5f32 / (2 * h) as f32).sqrt(), 2);
        // Cabeça política com ganho pequeno (entropia inicial máxima) e crítico estável
        preencher(&mut pesos, self.o_wd, self.n_acoes * h, 0.02, 3);
        preencher(&mut pesos, self.o_wd + self.n_acoes * h, h, 0.10, 4);

        let base = self.bloco.ptr();
        self.drv.preencher_u8(base, 0, self.bloco.bytes())?;
        self.drv.copiar_htod(base + self.off.w_f32 as u64, cast_slice(&pesos))?;
        self.drv.sincronizar_contexto()?;
        self.enfileirar_cast_pesos(self.stream)?;
        // Reset inicial do ambiente gera obs[0] na VRAM!
        self.enfileirar_env_step(0, base + self.off.obs_f16 as u64, 0, 0, 0, 1)?;
        self.drv.sincronizar_stream(self.stream)?;
        Ok(())
    }

    fn enfileirar_cast_pesos(&self, stream: CUstream) -> Result<()> {
        let base = self.bloco.ptr();
        let mut src = base + self.off.w_f32 as u64;
        let mut dst = base + self.off.w_f16 as u64;
        let mut np = self.n_params as u32;
        let mut args: [*mut c_void; 3] = [(&raw mut src).cast(), (&raw mut dst).cast(), (&raw mut np).cast()];
        unsafe {
            self.drv.lancar_kernel(self.fn_f32_to_f16, (np.div_ceil(256), 1, 1), (256, 1, 1), 0, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn enfileirar_env_step(
        &self,
        mut acoes: u64,
        mut obs_out: u64,
        mut rew_out: u64,
        mut term_out: u64,
        mut tick: u32,
        mut reset_all: u32,
    ) -> Result<()> {
        let base = self.bloco.ptr();
        let mut est_f32 = base + self.off.est_f32 as u64;
        let mut est_u32 = base + self.off.est_u32 as u64;
        let mut ne = self.cfg.num_envs;
        let mut sem = self.semente as u32;
        let grid = (ne.div_ceil(256), 1, 1);

        if self.cfg.ambiente == AmbienteOcean::Breakout {
            let mut args: [*mut c_void; 10] = [
                (&raw mut est_f32).cast(),
                (&raw mut est_u32).cast(),
                (&raw mut acoes).cast(),
                (&raw mut obs_out).cast(),
                (&raw mut rew_out).cast(),
                (&raw mut term_out).cast(),
                (&raw mut ne).cast(),
                (&raw mut tick).cast(),
                (&raw mut sem).cast(),
                (&raw mut reset_all).cast(),
            ];
            unsafe { self.drv.lancar_kernel(self.fn_env_step, grid, (256, 1, 1), 0, self.stream, &mut args) }
        } else {
            let mut args: [*mut c_void; 9] = [
                (&raw mut est_f32).cast(),
                (&raw mut acoes).cast(),
                (&raw mut obs_out).cast(),
                (&raw mut rew_out).cast(),
                (&raw mut term_out).cast(),
                (&raw mut ne).cast(),
                (&raw mut tick).cast(),
                (&raw mut sem).cast(),
                (&raw mut reset_all).cast(),
            ];
            unsafe { self.drv.lancar_kernel(self.fn_env_step, grid, (256, 1, 1), 0, self.stream, &mut args) }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_nt(
        &self,
        stream: CUstream,
        mut x: u64,
        mut w: u64,
        mut b: u64,
        mut y_f16: u64,
        mut y_f32: u64,
        mut m: i32,
        mut n: i32,
        mut k: i32,
        mut n_valid: i32,
        mut act_tanh: i32,
    ) -> Result<()> {
        let mut args: [*mut c_void; 10] = [
            (&raw mut x).cast(),
            (&raw mut w).cast(),
            (&raw mut b).cast(),
            (&raw mut y_f16).cast(),
            (&raw mut y_f32).cast(),
            (&raw mut m).cast(),
            (&raw mut n).cast(),
            (&raw mut k).cast(),
            (&raw mut n_valid).cast(),
            (&raw mut act_tanh).cast(),
        ];
        unsafe {
            self.drv.lancar_kernel(
                self.fn_gemm_nt,
                ((n as u32).div_ceil(64), (m as u32).div_ceil(128), 1),
                (256, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_dx(
        &self,
        stream: CUstream,
        mut dy: u64,
        mut w: u64,
        mut act_in: u64,
        mut dx: u64,
        mut m: i32,
        mut n: i32,
        mut k: i32,
    ) -> Result<()> {
        let mut args: [*mut c_void; 7] = [
            (&raw mut dy).cast(),
            (&raw mut w).cast(),
            (&raw mut act_in).cast(),
            (&raw mut dx).cast(),
            (&raw mut m).cast(),
            (&raw mut n).cast(),
            (&raw mut k).cast(),
        ];
        unsafe {
            self.drv.lancar_kernel(
                self.fn_gemm_dx,
                ((k as u32).div_ceil(64), (m as u32).div_ceil(128), 1),
                (256, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_dw(
        &self,
        stream: CUstream,
        mut dy: u64,
        mut x: u64,
        mut gw: u64,
        mut gb: u64,
        mut m: i32,
        mut n: i32,
        mut k: i32,
        mut escala: f32,
        mut split_m: i32,
    ) -> Result<()> {
        let mut args: [*mut c_void; 9] = [
            (&raw mut dy).cast(),
            (&raw mut x).cast(),
            (&raw mut gw).cast(),
            (&raw mut gb).cast(),
            (&raw mut m).cast(),
            (&raw mut n).cast(),
            (&raw mut k).cast(),
            (&raw mut escala).cast(),
            (&raw mut split_m).cast(),
        ];
        unsafe {
            self.drv.lancar_kernel(
                self.fn_gemm_dw,
                ((k as u32).div_ceil(64), (n as u32).div_ceil(64), split_m as u32),
                (256, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }

    /// Enfileira rollout de `T` passos + bootstrap `V(s_T)` + V-trace/GAE + normalização FP32.
    fn enfileirar_rollout_e_gae(&self, tick_base: u32) -> Result<()> {
        let base = self.bloco.ptr();
        let n = self.cfg.num_envs as usize;
        let t_hor = self.cfg.horizonte as usize;
        let h = self.cfg.hidden as usize;
        let wf16 = base + self.off.w_f16 as u64;
        let wf32 = base + self.off.w_f32 as u64;

        // Salva h0_f32 = h_roll_f32 (início da janela MinGRU para o TBPTT dentro do CUDA Graph!)
        let mut src_h = base + self.off.h_roll_f32 as u64;
        let mut dst_h = base + self.off.h0_f32 as u64;
        let mut nh_u32 = (n * h) as u32;
        let mut st_h = nh_u32;
        let mut nc_1 = 1u32;
        let mut esc_1 = 1.0f32;
        let mut pc: [*mut c_void; 6] = [
            (&raw mut src_h).cast(),
            (&raw mut dst_h).cast(),
            (&raw mut nh_u32).cast(),
            (&raw mut st_h).cast(),
            (&raw mut nc_1).cast(),
            (&raw mut esc_1).cast(),
        ];
        unsafe {
            self.drv.lancar_kernel(self.fn_copiar_f32, (nh_u32.div_ceil(256), 1, 1), (256, 1, 1), 0, self.stream, &mut pc)?;
        }

        // Loop temporal t = 0..T-1
        for t in 0..t_hor {
            let obs_t = base + self.off.obs_f16 as u64 + (t * n * self.obs_dim * 2) as u64;
            let obs_next = base + self.off.obs_f16 as u64 + ((t + 1) * n * self.obs_dim * 2) as u64;
            let enc_t = base + self.off.enc_f16 as u64 + (t * n * h * 2) as u64;
            let comb_t = base + self.off.comb_f16 as u64 + (t * n * 3 * h * 2) as u64;
            let mg_t = base + self.off.mg_out_f16 as u64 + (t * n * h * 2) as u64;
            let lg_t = base + self.off.lg_f32 as u64 + (t * n * self.n_valid * 4) as u64;
            let act_t = base + self.off.acoes as u64 + (t * n * 4) as u64;
            let lp_t = base + self.off.logp_old as u64 + (t * n * 4) as u64;
            let val_t = base + self.off.valores_old as u64 + (t * n * 4) as u64;
            let rew_t = base + self.off.recompensas as u64 + (t * n * 4) as u64;
            let term_t = base + self.off.terminou as u64 + (t * n) as u64;
            let term_prev = if t == 0 { 0u64 } else { base + self.off.terminou as u64 + ((t - 1) * n) as u64 };

            self.gemm_nt(self.stream, obs_t, wf16 + (self.o_we * 2) as u64, wf32 + (self.o_be * 4) as u64, enc_t, 0, n as i32, h as i32, self.obs_dim as i32, h as i32, 1)?;
            self.gemm_nt(self.stream, enc_t, wf16 + (self.o_wm * 2) as u64, wf32 + (self.o_bm * 4) as u64, comb_t, 0, n as i32, (3 * h) as i32, h as i32, (3 * h) as i32, 0)?;

            let mut c_p = comb_t;
            let mut x_p = enc_t;
            let mut tm_p = term_prev;
            let mut st_p = base + self.off.h_roll_f32 as u64;
            let mut out_p = mg_t;
            let mut bi = n as i32;
            let mut hi = h as i32;
            let mut pmg: [*mut c_void; 7] = [
                (&raw mut c_p).cast(), (&raw mut x_p).cast(), (&raw mut tm_p).cast(),
                (&raw mut st_p).cast(), (&raw mut out_p).cast(), (&raw mut bi).cast(), (&raw mut hi).cast(),
            ];
            unsafe {
                self.drv.lancar_kernel(self.fn_mg_roll, (((n * h) as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, self.stream, &mut pmg)?;
            }

            self.gemm_nt(self.stream, mg_t, wf16 + (self.o_wd * 2) as u64, wf32 + (self.o_bd * 4) as u64, 0, lg_t, n as i32, self.n_pad as i32, h as i32, self.n_valid as i32, 0)?;

            let mut lg_p = lg_t;
            let mut ac_p = act_t;
            let mut lp_p = lp_t;
            let mut va_p = val_t;
            let mut nei = n as i32;
            let mut na = self.n_acoes as i32;
            let mut nv = self.n_valid as i32;
            let mut tk = tick_base.wrapping_add(t as u32);
            let mut sm = self.semente as u32;
            let mut pam: [*mut c_void; 9] = [
                (&raw mut lg_p).cast(), (&raw mut ac_p).cast(), (&raw mut lp_p).cast(), (&raw mut va_p).cast(),
                (&raw mut nei).cast(), (&raw mut na).cast(), (&raw mut nv).cast(), (&raw mut tk).cast(), (&raw mut sm).cast(),
            ];
            unsafe {
                self.drv.lancar_kernel(self.fn_amostrar, ((n as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, self.stream, &mut pam)?;
            }

            // Passo real do ambiente Ocean na GPU -> produz obs[t+1], rew[t], term[t]
            self.enfileirar_env_step(act_t, obs_next, rew_t, term_t, tk, 0)?;
        }

        // Bootstrap V(s_T) usando obs[T] e h_roll_f32 (mascarado por term[T-1])
        {
            let obs_last = base + self.off.obs_f16 as u64 + (t_hor * n * self.obs_dim * 2) as u64;
            let enc_tmp = base + self.off.enc_f16 as u64; // reaproveita slot 0 (recomputado no treino)
            let comb_tmp = base + self.off.comb_f16 as u64;
            let mg_tmp = base + self.off.mg_out_f16 as u64;
            let lg_tmp = base + self.off.lg_f32 as u64;
            let val_last = base + self.off.valores_old as u64 + (t_hor * n * 4) as u64;
            let term_last = base + self.off.terminou as u64 + ((t_hor - 1) * n) as u64;

            self.gemm_nt(self.stream, obs_last, wf16 + (self.o_we * 2) as u64, wf32 + (self.o_be * 4) as u64, enc_tmp, 0, n as i32, h as i32, self.obs_dim as i32, h as i32, 1)?;
            self.gemm_nt(self.stream, enc_tmp, wf16 + (self.o_wm * 2) as u64, wf32 + (self.o_bm * 4) as u64, comb_tmp, 0, n as i32, (3 * h) as i32, h as i32, (3 * h) as i32, 0)?;
            // Usa scan_h_f32[0..n*h] como cópia temporária de h para não corromper h_roll_f32 antes do próximo rollout!
            let mut src_h2 = base + self.off.h_roll_f32 as u64;
            let mut tmp_h2 = base + self.off.scan_h_f32 as u64;
            let mut nh2 = (n * h) as u32;
            let mut st2 = nh2;
            let mut nc1 = 1u32;
            let mut esc1 = 1.0f32;
            let mut pc2: [*mut c_void; 6] = [(&raw mut src_h2).cast(), (&raw mut tmp_h2).cast(), (&raw mut nh2).cast(), (&raw mut st2).cast(), (&raw mut nc1).cast(), (&raw mut esc1).cast()];
            unsafe { self.drv.lancar_kernel(self.fn_copiar_f32, (nh2.div_ceil(256), 1, 1), (256, 1, 1), 0, self.stream, &mut pc2)?; }

            let mut c_p = comb_tmp;
            let mut x_p = enc_tmp;
            let mut tm_p = term_last;
            let mut st_p = tmp_h2;
            let mut out_p = mg_tmp;
            let mut bi = n as i32;
            let mut hi = h as i32;
            let mut pmg: [*mut c_void; 7] = [
                (&raw mut c_p).cast(), (&raw mut x_p).cast(), (&raw mut tm_p).cast(),
                (&raw mut st_p).cast(), (&raw mut out_p).cast(), (&raw mut bi).cast(), (&raw mut hi).cast(),
            ];
            unsafe { self.drv.lancar_kernel(self.fn_mg_roll, (((n * h) as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, self.stream, &mut pmg)?; }

            self.gemm_nt(self.stream, mg_tmp, wf16 + (self.o_wd * 2) as u64, wf32 + (self.o_bd * 4) as u64, 0, lg_tmp, n as i32, self.n_pad as i32, h as i32, self.n_valid as i32, 0)?;

            let mut lg_p = lg_tmp;
            let mut ac_null = 0u64;
            let mut lp_null = 0u64;
            let mut va_p = val_last;
            let mut nei = n as i32;
            let mut na = self.n_acoes as i32;
            let mut nv = self.n_valid as i32;
            let mut tk = tick_base.wrapping_add(t_hor as u32);
            let mut sm = self.semente as u32;
            let mut pam: [*mut c_void; 9] = [
                (&raw mut lg_p).cast(), (&raw mut ac_null).cast(), (&raw mut lp_null).cast(), (&raw mut va_p).cast(),
                (&raw mut nei).cast(), (&raw mut na).cast(), (&raw mut nv).cast(), (&raw mut tk).cast(), (&raw mut sm).cast(),
            ];
            unsafe { self.drv.lancar_kernel(self.fn_amostrar, ((n as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, self.stream, &mut pam)?; }
        }

        // V-trace / GAE FP32 + normalização de vantagens
        let mut rew = base + self.off.recompensas as u64;
        let mut val = base + self.off.valores_old as u64;
        let mut term = base + self.off.terminou as u64;
        let mut imp_null = 0u64;
        let mut adv = base + self.off.vantagens as u64;
        let mut ret = base + self.off.retornos as u64;
        let mut ne = self.cfg.num_envs;
        let mut hor = self.cfg.horizonte;
        let mut gam = self.cfg.gamma;
        let mut lam = self.cfg.gae_lambda;
        let mut rho_c = if self.cfg.vtrace { self.cfg.vtrace_rho_clip } else { 1.0 };
        let mut c_c = if self.cfg.vtrace { self.cfg.vtrace_c_clip } else { 1.0 };
        let mut gd = base + self.off.guarda as u64;
        let mut pg: [*mut c_void; 13] = [
            (&raw mut rew).cast(), (&raw mut val).cast(), (&raw mut term).cast(), (&raw mut imp_null).cast(),
            (&raw mut adv).cast(), (&raw mut ret).cast(), (&raw mut ne).cast(), (&raw mut hor).cast(),
            (&raw mut gam).cast(), (&raw mut lam).cast(), (&raw mut rho_c).cast(), (&raw mut c_c).cast(),
            (&raw mut gd).cast(),
        ];
        unsafe { self.drv.lancar_kernel(self.fn_vtrace_gae, (ne.div_ceil(256), 1, 1), (256, 1, 1), 0, self.stream, &mut pg)?; }

        let mut st_ptr = base + self.off.stats_adv as u64;
        let mut total_b = self.cfg.num_envs * self.cfg.horizonte;
        let mut ps: [*mut c_void; 4] = [(&raw mut adv).cast(), (&raw mut rew).cast(), (&raw mut st_ptr).cast(), (&raw mut total_b).cast()];
        unsafe { self.drv.lancar_kernel(self.fn_stats_adv, (1, 1, 1), (256, 1, 1), 0, self.stream, &mut ps)?; }
        let mut pn: [*mut c_void; 3] = [(&raw mut adv).cast(), (&raw mut st_ptr).cast(), (&raw mut total_b).cast()];
        unsafe { self.drv.lancar_kernel(self.fn_norm_adv, (total_b.div_ceil(256), 1, 1), (256, 1, 1), 0, self.stream, &mut pn)?; }
        Ok(())
    }

    /// Forward + Backward TBPTT MinGRU + Side-Stream `dW // dX` Overlap!
    fn enfileirar_epoca_gradiente(&self, ent_coef_atual: f32) -> Result<()> {
        let base = self.bloco.ptr();
        let n = self.cfg.num_envs as usize;
        let t_hor = self.cfg.horizonte as usize;
        let b = n * t_hor;
        let h = self.cfg.hidden as usize;
        let wf16 = base + self.off.w_f16 as u64;
        let wf32 = base + self.off.w_f32 as u64;
        let gf32 = base + self.off.g_f32 as u64;

        // Zera metricas e grad_fp32
        let mut met = base + self.off.metricas as u64;
        let mut met_n = 8u32;
        let mut pzm: [*mut c_void; 2] = [(&raw mut met).cast(), (&raw mut met_n).cast()];
        unsafe { self.drv.lancar_kernel(self.fn_zerar_f32, (1, 1, 1), (32, 1, 1), 0, self.stream, &mut pzm)?; }

        let mut g_z = gf32;
        let mut np_z = self.n_params as u32;
        let mut pzg: [*mut c_void; 2] = [(&raw mut g_z).cast(), (&raw mut np_z).cast()];
        unsafe { self.drv.lancar_kernel(self.fn_zerar_f32, (np_z.div_ceil(256), 1, 1), (256, 1, 1), 0, self.stream, &mut pzg)?; }

        // 1. FORWARD EM LOTE GIGANTE M = B*T! (Encoder + Projeção MinGRU 3*H em 2 GEMMs!)
        self.gemm_nt(self.stream, base + self.off.obs_f16 as u64, wf16 + (self.o_we * 2) as u64, wf32 + (self.o_be * 4) as u64, base + self.off.enc_f16 as u64, 0, b as i32, h as i32, self.obs_dim as i32, h as i32, 1)?;
        self.gemm_nt(self.stream, base + self.off.enc_f16 as u64, wf16 + (self.o_wm * 2) as u64, wf32 + (self.o_bm * 4) as u64, base + self.off.comb_f16 as u64, 0, b as i32, (3 * h) as i32, h as i32, (3 * h) as i32, 0)?;

        // Scan temporal MinGRU forward (100% coalescido!)
        let mut comb_p = base + self.off.comb_f16 as u64;
        let mut enc_p = base + self.off.enc_f16 as u64;
        let mut h0_p = base + self.off.h0_f32 as u64;
        let mut term_p = base + self.off.terminou as u64;
        let mut sc_p = base + self.off.scan_h_f32 as u64;
        let mut mg_p = base + self.off.mg_out_f16 as u64;
        let mut bi = n as i32;
        let mut ti = t_hor as i32;
        let mut hi = h as i32;
        let mut pf: [*mut c_void; 9] = [
            (&raw mut comb_p).cast(), (&raw mut enc_p).cast(), (&raw mut h0_p).cast(),
            (&raw mut term_p).cast(), (&raw mut sc_p).cast(), (&raw mut mg_p).cast(),
            (&raw mut bi).cast(), (&raw mut ti).cast(), (&raw mut hi).cast(),
        ];
        unsafe { self.drv.lancar_kernel(self.fn_mg_fwd, (((n * h) as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, self.stream, &mut pf)?; }

        // Decoder em lote gigante M = B*T
        self.gemm_nt(self.stream, base + self.off.mg_out_f16 as u64, wf16 + (self.o_wd * 2) as u64, wf32 + (self.o_bd * 4) as u64, 0, base + self.off.lg_f32 as u64, b as i32, self.n_pad as i32, h as i32, self.n_valid as i32, 0)?;

        // 2. PPO LOSS + VF CLIPPING + GRADIENTE EM FP32 -> dlg_f16
        let mut lg_p = base + self.off.lg_f32 as u64;
        let mut ac_p = base + self.off.acoes as u64;
        let mut lp_p = base + self.off.logp_old as u64;
        let mut vo_p = base + self.off.valores_old as u64;
        let mut ad_p = base + self.off.vantagens as u64;
        let mut rt_p = base + self.off.retornos as u64;
        let mut dl_p = base + self.off.dlg_f16 as u64;
        let mut mt_p = base + self.off.metricas as u64;
        let mut gd_p = base + self.off.guarda as u64;
        let mut mi = b as i32;
        let mut na = self.n_acoes as i32;
        let mut nv = self.n_valid as i32;
        let mut npad = self.n_pad as i32;
        let mut ce = self.cfg.clip_eps;
        let mut vfc = self.cfg.vf_clip_eps;
        let mut cv = self.cfg.vf_coef;
        let mut cent = ent_coef_atual;
        let mut pl: [*mut c_void; 17] = [
            (&raw mut lg_p).cast(), (&raw mut ac_p).cast(), (&raw mut lp_p).cast(), (&raw mut vo_p).cast(),
            (&raw mut ad_p).cast(), (&raw mut rt_p).cast(), (&raw mut dl_p).cast(), (&raw mut mt_p).cast(),
            (&raw mut gd_p).cast(), (&raw mut mi).cast(), (&raw mut na).cast(), (&raw mut nv).cast(),
            (&raw mut npad).cast(), (&raw mut ce).cast(), (&raw mut vfc).cast(), (&raw mut cv).cast(),
            (&raw mut cent).cast(),
        ];
        unsafe { self.drv.lancar_kernel(self.fn_ppo_dlg, ((b as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, self.stream, &mut pl)?; }

        // 3. BACKWARD COM SIDE-STREAM dW // dX OVERLAP (disjuntos em VRAM, capturado no CUDA Graph!)
        let inv_b = 1.0f32 / b as f32;
        let sp_dec = if b >= 4096 { 14 } else { 1 };
        let sp_mg = if b >= 4096 { 4 } else { 1 };
        let sp_enc = if b >= 4096 { 8 } else { 1 };

        // Fork -> stream_dw faz dW_dec ENQUANTO stream faz dX_dec!
        self.drv.registrar_evento(self.ev_main_ready, self.stream)?;
        self.drv.esperar_evento_stream(self.stream_dw, self.ev_main_ready)?;
        self.gemm_dw(self.stream_dw, base + self.off.dlg_f16 as u64, base + self.off.mg_out_f16 as u64, gf32 + (self.o_wd * 4) as u64, gf32 + (self.o_bd * 4) as u64, b as i32, self.n_pad as i32, h as i32, inv_b, sp_dec)?;
        self.gemm_dx(self.stream, base + self.off.dlg_f16 as u64, wf16 + (self.o_wd * 2) as u64, 0, base + self.off.dmg_out_f16 as u64, b as i32, self.n_pad as i32, h as i32)?;

        // MinGRU reverse scan na main stream
        let mut go_p = base + self.off.dmg_out_f16 as u64;
        let mut dc_p = base + self.off.dcomb_f16 as u64;
        let mut dx_hw_p = base + self.off.dx_hw_f16 as u64;
        let mut pb: [*mut c_void; 10] = [
            (&raw mut go_p).cast(), (&raw mut comb_p).cast(), (&raw mut enc_p).cast(),
            (&raw mut sc_p).cast(), (&raw mut term_p).cast(), (&raw mut dc_p).cast(),
            (&raw mut dx_hw_p).cast(), (&raw mut bi).cast(), (&raw mut ti).cast(), (&raw mut hi).cast(),
        ];
        unsafe { self.drv.lancar_kernel(self.fn_mg_bwd, (((n * h) as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, self.stream, &mut pb)?; }

        // Fork -> stream_dw faz dW_mg ENQUANTO stream faz dX_mg + soma highway + dW_enc!
        self.drv.registrar_evento(self.ev_main_ready, self.stream)?;
        self.drv.esperar_evento_stream(self.stream_dw, self.ev_main_ready)?;
        self.gemm_dw(self.stream_dw, base + self.off.dcomb_f16 as u64, base + self.off.enc_f16 as u64, gf32 + (self.o_wm * 4) as u64, gf32 + (self.o_bm * 4) as u64, b as i32, (3 * h) as i32, h as i32, inv_b, sp_mg)?;
        self.gemm_dx(self.stream, base + self.off.dcomb_f16 as u64, wf16 + (self.o_wm * 2) as u64, 0, base + self.off.denc_f16 as u64, b as i32, (3 * h) as i32, h as i32)?;

        // d_enc_pre = (d_enc_proj + d_enc_highway) * (1 - enc^2)
        let mut de_p = base + self.off.denc_f16 as u64;
        let mut dhw_p = base + self.off.dx_hw_f16 as u64;
        let mut act_p = base + self.off.enc_f16 as u64;
        let mut n_bh = (b * h) as u32;
        let mut psx: [*mut c_void; 4] = [(&raw mut de_p).cast(), (&raw mut dhw_p).cast(), (&raw mut act_p).cast(), (&raw mut n_bh).cast()];
        unsafe { self.drv.lancar_kernel(self.fn_somar_dx, ((n_bh / 2).div_ceil(256), 1, 1), (256, 1, 1), 0, self.stream, &mut psx)?; }

        self.gemm_dw(self.stream, base + self.off.denc_f16 as u64, base + self.off.obs_f16 as u64, gf32 + (self.o_we * 4) as u64, gf32 + (self.o_be * 4) as u64, b as i32, h as i32, self.obs_dim as i32, inv_b, sp_enc)?;

        // Join da side-stream antes do otimizador!
        self.drv.registrar_evento(self.ev_dw_done, self.stream_dw)?;
        self.drv.esperar_evento_stream(self.stream, self.ev_dw_done)?;
        Ok(())
    }

    fn enfileirar_muon_ortho_matriz(&self, off_elems: usize, r: i32, c: i32) -> Result<()> {
        let base = self.bloco.ptr();
        let u_ptr = base + self.off.muon_u as u64 + (off_elems * 4) as u64;
        let x_ptr = base + self.off.muon_x as u64;
        let g_ptr = base + self.off.muon_g as u64;
        let b_ptr = base + self.off.muon_b as u64;
        let mut ne = (r * c) as u32;
        let tall = i32::from(r > c);
        let m = r.min(c);

        // 1. L2 normalize u -> x_ptr
        let mut s_p = u_ptr;
        let mut d_p = x_ptr;
        let mut pn: [*mut c_void; 3] = [(&raw mut s_p).cast(), (&raw mut d_p).cast(), (&raw mut ne).cast()];
        unsafe { self.drv.lancar_kernel(self.fn_muon_norm, (1, 1, 1), (256, 1, 1), 0, self.stream, &mut pn)?; }

        let grid_m = ((m as u32).div_ceil(16), (m as u32).div_ceil(16), 1);
        let grid_rc = ((c as u32).div_ceil(16), (r as u32).div_ceil(16), 1);
        let final_scale = ((r as f32 / c as f32).max(1.0)).sqrt();

        // 2. 5 passos Newton-Schulz: começa em x_ptr -> termina em u_ptr (passo 4 aplica scale)!
        for (s, coeff) in MUON_NS_COEFFS.iter().enumerate() {
            let mut src = if s % 2 == 0 { x_ptr } else { u_ptr };
            let mut dst = if s % 2 == 0 { u_ptr } else { x_ptr };
            let mut gp = g_ptr;
            let mut bp = b_ptr;
            let mut ri = r;
            let mut ci = c;
            let mut ti = tall;
            let mut mi = m;
            let mut ca = coeff[0];
            let mut cb = coeff[1];
            let mut cc = coeff[2];
            let mut sc = if s == 4 { final_scale } else { 1.0f32 };

            let mut pg: [*mut c_void; 5] = [(&raw mut src).cast(), (&raw mut gp).cast(), (&raw mut ri).cast(), (&raw mut ci).cast(), (&raw mut ti).cast()];
            unsafe { self.drv.lancar_kernel(self.fn_muon_gram, grid_m, (16, 16, 1), 0, self.stream, &mut pg)?; }

            let mut pp: [*mut c_void; 6] = [(&raw mut gp).cast(), (&raw mut bp).cast(), (&raw mut mi).cast(), (&raw mut ca).cast(), (&raw mut cb).cast(), (&raw mut cc).cast()];
            unsafe { self.drv.lancar_kernel(self.fn_muon_poly, grid_m, (16, 16, 1), 0, self.stream, &mut pp)?; }

            let mut pa: [*mut c_void; 7] = [(&raw mut src).cast(), (&raw mut bp).cast(), (&raw mut dst).cast(), (&raw mut ri).cast(), (&raw mut ci).cast(), (&raw mut ti).cast(), (&raw mut sc).cast()];
            unsafe { self.drv.lancar_kernel(self.fn_muon_apply, grid_rc, (16, 16, 1), 0, self.stream, &mut pa)?; }
        }
        Ok(())
    }

    fn enfileirar_passo_otimizador(&mut self, lr_atual: f32) -> Result<()> {
        let base = self.bloco.ptr();
        let mut g_ptr = base + self.off.g_f32 as u64;
        let mut met = base + self.off.metricas as u64;
        let mut total_p = self.n_params as u32;
        let mut max_gn = self.cfg.max_grad_norm;
        let mut gd = base + self.off.guarda as u64;

        let mut png: [*mut c_void; 5] = [(&raw mut g_ptr).cast(), (&raw mut met).cast(), (&raw mut total_p).cast(), (&raw mut max_gn).cast(), (&raw mut gd).cast()];
        unsafe { self.drv.lancar_kernel(self.fn_norma_grad, (1, 1, 1), (256, 1, 1), 0, self.stream, &mut png)?; }

        self.passo_opt += 1;
        let grid_p = (total_p.div_ceil(256), 1, 1);

        match self.cfg.otimizador {
            Otimizador::AdamW => {
                let mut peg: [*mut c_void; 3] = [(&raw mut g_ptr).cast(), (&raw mut met).cast(), (&raw mut total_p).cast()];
                unsafe { self.drv.lancar_kernel(self.fn_escalar_grad, grid_p, (256, 1, 1), 0, self.stream, &mut peg)?; }

                let mut w_ptr = base + self.off.w_f32 as u64;
                let mut m_ptr = base + self.off.opt_m as u64;
                let mut v_ptr = base + self.off.opt_v as u64;
                let mut lr = lr_atual;
                let mut b1 = 0.9f32;
                let mut b2 = 0.999f32;
                let mut eps = 1e-5f32;
                let mut wd = 1e-4f32;
                let mut ib1 = 1.0f32 / (1.0f32 - b1.powi(self.passo_opt as i32));
                let mut ib2 = 1.0f32 / (1.0f32 - b2.powi(self.passo_opt as i32));
                let mut pa: [*mut c_void; 13] = [
                    (&raw mut w_ptr).cast(), (&raw mut g_ptr).cast(), (&raw mut m_ptr).cast(), (&raw mut v_ptr).cast(),
                    (&raw mut total_p).cast(), (&raw mut lr).cast(), (&raw mut b1).cast(), (&raw mut b2).cast(),
                    (&raw mut eps).cast(), (&raw mut wd).cast(), (&raw mut ib1).cast(), (&raw mut ib2).cast(), (&raw mut gd).cast(),
                ];
                unsafe { self.drv.lancar_kernel(self.fn_adamw, grid_p, (256, 1, 1), 0, self.stream, &mut pa)?; }
            }
            Otimizador::Muon => {
                let mut mb_ptr = base + self.off.opt_m as u64;
                let mut u_ptr = base + self.off.muon_u as u64;
                let mut mu = self.cfg.muon_momentum;
                let mut pn: [*mut c_void; 7] = [
                    (&raw mut mb_ptr).cast(), (&raw mut g_ptr).cast(), (&raw mut u_ptr).cast(),
                    (&raw mut met).cast(), (&raw mut mu).cast(), (&raw mut total_p).cast(), (&raw mut gd).cast(),
                ];
                unsafe { self.drv.lancar_kernel(self.fn_muon_nest, grid_p, (256, 1, 1), 0, self.stream, &mut pn)?; }

                // Ortogonaliza as 3 matrizes 2D (Encoder, MinGRU, Decoder) via Newton-Schulz FP32; biases 1D ficam em Nesterov!
                let h = self.cfg.hidden as i32;
                self.enfileirar_muon_ortho_matriz(self.o_we, h, self.obs_dim as i32)?;
                self.enfileirar_muon_ortho_matriz(self.o_wm, 3 * h, h)?;
                self.enfileirar_muon_ortho_matriz(self.o_wd, self.n_valid as i32, h)?;

                let mut w_ptr = base + self.off.w_f32 as u64;
                let mut lr = lr_atual;
                let mut wd = 0.0f32; // PufferLib 5.0: Muon sem weight decay em RL!
                let mut pu: [*mut c_void; 7] = [
                    (&raw mut w_ptr).cast(), (&raw mut g_ptr).cast(), (&raw mut u_ptr).cast(),
                    (&raw mut total_p).cast(), (&raw mut lr).cast(), (&raw mut wd).cast(), (&raw mut gd).cast(),
                ];
                unsafe { self.drv.lancar_kernel(self.fn_muon_upd, grid_p, (256, 1, 1), 0, self.stream, &mut pu)?; }
            }
        }
        self.enfileirar_cast_pesos(self.stream)
    }

    /// Executa 1 atualização completa (`rollout Ocean + V-trace/GAE + epocas PPO MinGRU + Muon/AdamW`).
    pub fn executar_atualizacao(&mut self, lr_atual: f32, ent_atual: f32) -> Result<MetricasAtualizacao> {
        let ev0 = self.drv.criar_evento()?;
        let ev1 = self.drv.criar_evento()?;
        self.drv.registrar_evento(ev0, self.stream)?;

        let tick_ini = self.tick_atual;
        self.enfileirar_rollout_e_gae(tick_ini)?;
        self.tick_atual = self.tick_atual.wrapping_add(self.cfg.horizonte);

        for _ in 0..self.cfg.epocas_ppo {
            self.enfileirar_epoca_gradiente(ent_atual)?;
            self.enfileirar_passo_otimizador(lr_atual)?;
        }

        // Move obs[T] -> obs[0] SOMENTE APÓS as épocas PPO (preserva obs[0] durante todo o treino!)
        {
            let base = self.bloco.ptr();
            let n = self.cfg.num_envs as usize;
            let t_hor = self.cfg.horizonte as usize;
            let mut src_o = base + self.off.obs_f16 as u64 + (t_hor * n * self.obs_dim * 2) as u64;
            let mut dst_o = base + self.off.obs_f16 as u64;
            let mut nf32 = ((n * self.obs_dim) / 2) as u32;
            let mut st = nf32;
            let mut nc = 1u32;
            let mut esc = 1.0f32;
            let mut pc: [*mut c_void; 6] = [(&raw mut src_o).cast(), (&raw mut dst_o).cast(), (&raw mut nf32).cast(), (&raw mut st).cast(), (&raw mut nc).cast(), (&raw mut esc).cast()];
            unsafe { self.drv.lancar_kernel(self.fn_copiar_f32, (nf32.div_ceil(256), 1, 1), (256, 1, 1), 0, self.stream, &mut pc)?; }
        }

        self.drv.registrar_evento(ev1, self.stream)?;
        let ms = f64::from(self.drv.tempo_entre_eventos_ms(ev0, ev1)?);
        self.drv.destruir_evento(ev0);
        self.drv.destruir_evento(ev1);

        let mut g_flag = 0u32;
        self.drv.copiar_dtoh(bytemuck::bytes_of_mut(&mut g_flag), self.bloco.ptr() + self.off.guarda as u64)?;
        ensure!(g_flag == CodigoGuarda::Ok as u32, "Treino Ocean abortado pela guarda: flag={g_flag}");

        let mut met = [0.0f32; 8];
        let mut st_adv = [0.0f32; 4];
        self.drv.copiar_dtoh(bytemuck::cast_slice_mut(&mut met), self.bloco.ptr() + self.off.metricas as u64)?;
        self.drv.copiar_dtoh(bytemuck::cast_slice_mut(&mut st_adv), self.bloco.ptr() + self.off.stats_adv as u64)?;

        self.atualizacao += 1;
        let b = (self.cfg.num_envs * self.cfg.horizonte) as f32;
        let passos_totais = u64::from(self.atualizacao) * u64::from(self.cfg.num_envs) * u64::from(self.cfg.horizonte);
        Ok(MetricasAtualizacao {
            atualizacao: self.atualizacao,
            passos_totais,
            tempo_ms: ms,
            passos_por_segundo: f64::from(b) / (ms / 1000.0).max(1e-9),
            recompensa_media_passo: st_adv[2],
            loss_pi: met[0] / b,
            loss_v: met[1] / b,
            entropia: met[2] / b,
            kl_media: met[3] / b,
            mse_curiosidade: met[4] / b, // clipfrac para Ocean
            grad_norm: met[6],
        })
    }

    /// **Prova matemática de correção do MinGRU + Side-Stream `dW // dX`:**
    /// compara gradientes Tensor Core vs diferenças finitas centrais em `FP32` estrito!
    pub fn verificar_gradientes_mingru(ordinal: i32) -> Result<RelatorioGradCheck> {
        let cfg = ConfigTreinoOcean {
            ambiente: AmbienteOcean::Breakout,
            num_envs: 64,
            horizonte: 4,
            hidden: 128,
            epocas_ppo: 1,
            ..ConfigTreinoOcean::default()
        };
        let tr = Self::criar(ordinal, cfg, 9009)?;
        tr.enfileirar_rollout_e_gae(0)?;
        tr.drv.sincronizar_stream(tr.stream)?;

        // Perturba levemente pesos para que ratio != 1
        let mut pesos = vec![0.0f32; tr.n_params];
        tr.drv.copiar_dtoh(bytemuck::cast_slice_mut(&mut pesos), tr.bloco.ptr() + tr.off.w_f32 as u64)?;
        for (i, w) in pesos.iter_mut().enumerate() {
            if i % 11 == 0 {
                *w += 0.01;
            }
        }
        tr.drv.copiar_htod(tr.bloco.ptr() + tr.off.w_f32 as u64, cast_slice(&pesos))?;
        tr.drv.sincronizar_contexto()?;
        tr.enfileirar_cast_pesos(tr.stream)?;
        tr.enfileirar_epoca_gradiente(cfg.ent_coef)?;
        tr.drv.sincronizar_stream(tr.stream)?;

        let mut grad_ana = vec![0.0f32; tr.n_params];
        tr.drv.copiar_dtoh(bytemuck::cast_slice_mut(&mut grad_ana), tr.bloco.ptr() + tr.off.g_f32 as u64)?;

        let perda_buf = BlocoVram::alocar_zerado(Arc::clone(&tr.drv), cfg.num_envs as usize * 4)?;
        let avaliar = |pesos_cur: &[f32]| -> Result<f64> {
            tr.drv.copiar_htod(tr.bloco.ptr() + tr.off.w_f32 as u64, cast_slice(pesos_cur))?;
            tr.drv.sincronizar_contexto()?;
            let base = tr.bloco.ptr();
            let mut p_w = base + tr.off.w_f32 as u64;
            let mut p_obs = base + tr.off.obs_f16 as u64;
            let mut p_h0 = base + tr.off.h0_f32 as u64;
            let mut p_act = base + tr.off.acoes as u64;
            let mut p_lp = base + tr.off.logp_old as u64;
            let mut p_vo = base + tr.off.valores_old as u64;
            let mut p_adv = base + tr.off.vantagens as u64;
            let mut p_ret = base + tr.off.retornos as u64;
            let mut p_trm = base + tr.off.terminou as u64;
            let mut p_out = perda_buf.ptr();
            let mut bi = cfg.num_envs as i32;
            let mut ti = cfg.horizonte as i32;
            let mut od = tr.obs_dim as i32;
            let mut hi = cfg.hidden as i32;
            let mut na = tr.n_acoes as i32;
            let mut npad = tr.n_pad as i32;
            let mut ce = cfg.clip_eps;
            let mut vfc = cfg.vf_clip_eps;
            let mut cv = cfg.vf_coef;
            let mut cent = cfg.ent_coef;
            let mut args: [*mut c_void; 20] = [
                (&raw mut p_w).cast(), (&raw mut p_obs).cast(), (&raw mut p_h0).cast(),
                (&raw mut p_act).cast(), (&raw mut p_lp).cast(), (&raw mut p_vo).cast(),
                (&raw mut p_adv).cast(), (&raw mut p_ret).cast(), (&raw mut p_trm).cast(),
                (&raw mut p_out).cast(), (&raw mut bi).cast(), (&raw mut ti).cast(),
                (&raw mut od).cast(), (&raw mut hi).cast(), (&raw mut na).cast(),
                (&raw mut npad).cast(), (&raw mut ce).cast(), (&raw mut vfc).cast(),
                (&raw mut cv).cast(), (&raw mut cent).cast(),
            ];
            unsafe { tr.drv.lancar_kernel(tr.fn_avaliar_perda, (1, 1, 1), (cfg.num_envs, 1, 1), 0, tr.stream, &mut args)?; }
            tr.drv.sincronizar_stream(tr.stream)?;
            let mut perdas = vec![0.0f32; cfg.num_envs as usize];
            tr.drv.copiar_dtoh(bytemuck::cast_slice_mut(&mut perdas), perda_buf.ptr())?;
            Ok(perdas.iter().map(|&x| f64::from(x)).sum())
        };

        let h = cfg.hidden as usize;
        let grupos: [(&str, &[usize]); 3] = [
            ("MinGRU_Enc", &[tr.o_we + 1, tr.o_we + 128 * 9 + 5, tr.o_be + 7, tr.o_be + 63]),
            ("MinGRU_Rec", &[tr.o_wm + 3, tr.o_wm + h * h + 19, tr.o_wm + 2 * h * h + 31, tr.o_bm + h + 11, tr.o_bm + 2 * h + 5]),
            ("MinGRU_Dec", &[tr.o_wd + 5, tr.o_wd + h + 17, tr.o_wd + 3 * h + 23, tr.o_bd + 1, tr.o_bd + 3]),
        ];

        let eps = 2e-3f32;
        let (mut da, mut na_s, mut nb_s, mut s_rel) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut max_abs = 0.0f32;
        let mut total_n = 0usize;
        let mut por_comp = Vec::new();
        for (nome, indices) in grupos {
            let (mut d, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            let mut merr = 0.0f32;
            for &idx in indices {
                let orig = pesos[idx];
                pesos[idx] = orig + eps;
                let lp = avaliar(&pesos)?;
                pesos[idx] = orig - eps;
                let lm = avaliar(&pesos)?;
                pesos[idx] = orig;
                let g_num = ((lp - lm) / f64::from(2.0 * eps)) as f32;
                let g_ana = grad_ana[idx];
                let err = (g_ana - g_num).abs();
                let rel = f64::from(err) / f64::from(g_num.abs().max(1e-3));
                d += f64::from(g_ana) * f64::from(g_num);
                na += f64::from(g_ana) * f64::from(g_ana);
                nb += f64::from(g_num) * f64::from(g_num);
                merr = merr.max(err);
                da += f64::from(g_ana) * f64::from(g_num);
                na_s += f64::from(g_ana) * f64::from(g_ana);
                nb_s += f64::from(g_num) * f64::from(g_num);
                s_rel += rel;
                max_abs = max_abs.max(err);
                total_n += 1;
            }
            por_comp.push((nome.to_owned(), d / (na.sqrt() * nb.sqrt()).max(1e-12), merr));
        }
        let cos_global = da / (na_s.sqrt() * nb_s.sqrt()).max(1e-12);
        let aprovado = cos_global > 0.995 && por_comp.iter().all(|(_, c, _)| *c > 0.99);
        Ok(RelatorioGradCheck {
            params_testados: total_n,
            cosseno_global: cos_global,
            erro_relativo_medio: s_rel / total_n.max(1) as f64,
            max_abs_erro: max_abs,
            por_componente: por_comp,
            aprovado,
        })
    }

    /// Benchmark completo em CUDA Graph (incluindo side-stream `dW // dX`, Muon/AdamW e física Ocean real!).
    pub fn benchmark_cuda_graph(
        ordinal: i32,
        cfg: ConfigTreinoOcean,
        atualizacoes_medidas: u32,
    ) -> Result<(f64, f64, usize, u32)> {
        let mut tr = Self::criar(ordinal, cfg, 73)?;
        let _ = tr.executar_atualizacao(cfg.lr, cfg.ent_coef)?;

        tr.drv.iniciar_captura_grafo(tr.stream)?;
        for _ in 0..atualizacoes_medidas {
            let tk = tr.tick_atual;
            tr.enfileirar_rollout_e_gae(tk)?;
            tr.tick_atual = tr.tick_atual.wrapping_add(cfg.horizonte);
            for _ in 0..cfg.epocas_ppo {
                tr.enfileirar_epoca_gradiente(cfg.ent_coef)?;
                tr.enfileirar_passo_otimizador(cfg.lr)?;
            }
            let base = tr.bloco.ptr();
            let n = cfg.num_envs as usize;
            let t_hor = cfg.horizonte as usize;
            let mut src_o = base + tr.off.obs_f16 as u64 + (t_hor * n * tr.obs_dim * 2) as u64;
            let mut dst_o = base + tr.off.obs_f16 as u64;
            let mut nf32 = ((n * tr.obs_dim) / 2) as u32;
            let mut st = nf32;
            let mut nc = 1u32;
            let mut esc = 1.0f32;
            let mut pc: [*mut c_void; 6] = [(&raw mut src_o).cast(), (&raw mut dst_o).cast(), (&raw mut nf32).cast(), (&raw mut st).cast(), (&raw mut nc).cast(), (&raw mut esc).cast()];
            unsafe { tr.drv.lancar_kernel(tr.fn_copiar_f32, (nf32.div_ceil(256), 1, 1), (256, 1, 1), 0, tr.stream, &mut pc)?; }
        }
        let grafo = tr.drv.finalizar_e_instanciar_grafo(tr.stream)?;

        let ev0 = tr.drv.criar_evento()?;
        let ev1 = tr.drv.criar_evento()?;
        tr.drv.registrar_evento(ev0, tr.stream)?;
        tr.drv.lancar_grafo(grafo, tr.stream)?;
        tr.drv.registrar_evento(ev1, tr.stream)?;
        let ms = f64::from(tr.drv.tempo_entre_eventos_ms(ev0, ev1)?);
        tr.drv.destruir_evento(ev0);
        tr.drv.destruir_evento(ev1);
        tr.drv.destruir_grafo_exec(grafo);

        let mut g_flag = 0u32;
        tr.drv.copiar_dtoh(bytemuck::bytes_of_mut(&mut g_flag), tr.bloco.ptr() + tr.off.guarda as u64)?;
        ensure!(g_flag == 0, "Benchmark Ocean abortado pela guarda: {g_flag}");

        let total_passos = f64::from(atualizacoes_medidas) * f64::from(cfg.num_envs) * f64::from(cfg.horizonte);
        let sps = total_passos / (ms / 1000.0).max(1e-9);
        let h = cfg.hidden as f64;
        let od = tr.obs_dim as f64;
        let np = tr.n_pad as f64;
        let fwd_flops = 2.0 * (od * h + 3.0 * h * h + h * np);
        let bwd_flops = 2.0 * (2.0 * h * np + 2.0 * 3.0 * h * h + od * h);
        let flops_passo = fwd_flops + f64::from(cfg.epocas_ppo) * (fwd_flops + bwd_flops);
        let tflops = (sps * flops_passo) / 1e12;
        Ok((sps, tflops, tr.n_params, tr.spill_max))
    }

    /// Treino real ponta-a-ponta de um ambiente Ocean GPU com cosine annealing LR/entropia!
    pub fn treinar_ocean(
        ordinal: i32,
        cfg: ConfigTreinoOcean,
        num_atualizacoes: u32,
        semente: u64,
    ) -> Result<RelatorioTreinoReal> {
        let mut tr = Self::criar(ordinal, cfg, semente)?;
        let mut hist = Vec::with_capacity(num_atualizacoes as usize);
        let mut total_ms = 0.0f64;

        for u in 0..num_atualizacoes {
            let prog = u as f32 / num_atualizacoes.max(1) as f32;
            let cos_f = 0.5 * (1.0 + (std::f32::consts::PI * prog).cos());
            let lr_u = if cfg.anneal_lr { cfg.lr * (0.1 + 0.9 * cos_f) } else { cfg.lr };
            let ent_u = if cfg.anneal_ent { cfg.ent_coef * (0.1 + 0.9 * cos_f) } else { cfg.ent_coef };
            let m = tr.executar_atualizacao(lr_u, ent_u)?;
            total_ms += m.tempo_ms;
            hist.push(m);
        }

        let k = (hist.len() / 10).clamp(1, 5);
        let r_ini = hist[..k].iter().map(|m| m.recompensa_media_passo).sum::<f32>() / k as f32;
        let r_fim = hist[hist.len() - k..].iter().map(|m| m.recompensa_media_passo).sum::<f32>() / k as f32;
        let ganho = r_fim - r_ini;
        let passos = hist.last().map_or(0, |m| m.passos_totais);
        let segs = total_ms / 1000.0;
        let aprendeu = ganho > 0.01 && r_fim > r_ini;

        Ok(RelatorioTreinoReal {
            recompensa_inicial: r_ini,
            recompensa_final: r_fim,
            ganho_recompensa: ganho,
            mse_cur_inicial: 0.0,
            mse_cur_final: 0.0,
            passos_totais: passos,
            segundos_totais: segs,
            sps_medio: passos as f64 / segs.max(1e-9),
            historico: hist,
            aprendeu,
        })
    }
}

impl Drop for TreinadorOceanCuda {
    fn drop(&mut self) {
        self.drv.destruir_evento(self.ev_main_ready);
        self.drv.destruir_evento(self.ev_dw_done);
        self.drv.destruir_stream(self.stream_dw);
        self.drv.destruir_stream(self.stream);
        self.drv.descarregar_modulo(self.mod_oc);
        self.drv.descarregar_modulo(self.mod_ppo);
        self.drv.liberar_contexto(self.dev);
    }
}
