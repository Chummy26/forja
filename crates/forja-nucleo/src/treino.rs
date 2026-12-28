//! Treinador ponta-a-ponta em GPU da Forja: Rollout + GAE + TBPTT/PPO em Tensor Cores + AdamW FP32.
//!
//! Executa 100% residente na VRAM (zero alocação no *hot loop*, zero sync CPU<->GPU entre épocas,
//! acumulação determinística de gradientes sem `atomicAdd` nos pesos, e gate rígido de `0 bytes spill`).

use std::ffi::c_void;
use std::sync::Arc;

use anyhow::{Result, ensure};
use bytemuck::{bytes_of, cast_slice, cast_slice_mut};
use forja_abi::{
    CodigoGuarda, ForjaMegakernelArgs, ForjaTrajetoriaArgs, ModoPrecisao, regua_historica,
};
use forja_silicio::cuda_ffi::{
    CUdevice, CUfunction, CUmodule, CUstream, DriverCuda, EstatisticasKernel, InfoDispositivoCuda,
};
use forja_silicio::nvrtc_ffi::CompiladorNvrtc;

use crate::arena::{ArenaVram, BlocoVram, Fatiador128};
use crate::motor::{FONTE_MEGAKERNEL_REGUA, FONTE_PPO_UPDATE, FONTE_TREINO_TBPTT, HEADERS_CUDA};
use crate::philox::{philox4x32_10, u32_para_uniform01};

/// Hiperparâmetros do treino PPO + TBPTT + Curiosidade.
#[derive(Debug, Clone, Copy)]
pub struct ConfigTreinoPpo {
    /// Ambientes paralelos simultâneos (múltiplo de 64).
    pub num_envs: u32,
    /// Horizonte `T` do rollout e da janela TBPTT.
    pub horizonte: u32,
    /// Quantidade de épocas PPO/TBPTT por rollout (padrão: 3).
    pub epocas_ppo: u32,
    /// Taxa de aprendizado do AdamW FP32.
    pub lr: f32,
    /// Fator de desconto `gamma`.
    pub gamma: f32,
    /// Fator `lambda` do GAE.
    pub gae_lambda: f32,
    /// Clipping PPO `epsilon`.
    pub clip_eps: f32,
    /// Peso da perda do crítico `c_v`.
    pub coef_valor: f32,
    /// Peso do bônus de entropia `c_ent`.
    pub coef_entropia: f32,
    /// Peso da perda MSE das 4 previsoras de curiosidade.
    pub coef_curiosidade_loss: f32,
    /// Escala da recompensa intrínseca adicionada à recompensa extrínseca no rollout.
    pub peso_curiosidade_rew: f32,
    /// Limite global de norma L2 do gradiente.
    pub max_grad_norm: f32,
    /// Limiar de aborto automático por explosão de KL.
    pub kl_max: f32,
    /// Weight decay do AdamW.
    pub weight_decay: f32,
    /// Se `true`, executa backward das 4 previsoras em todas as épocas; se `false`, apenas na 1ª época.
    pub previsoras_todas_epocas: bool,
}

impl Default for ConfigTreinoPpo {
    fn default() -> Self {
        Self {
            num_envs: 4096,
            horizonte: 16,
            epocas_ppo: 3,
            lr: 1.5e-3,
            gamma: 0.99,
            gae_lambda: 0.95,
            clip_eps: 0.2,
            coef_valor: 0.5,
            coef_entropia: 0.015,
            coef_curiosidade_loss: 1.0,
            peso_curiosidade_rew: 0.02,
            max_grad_norm: 1.0,
            kl_max: 0.35,
            weight_decay: 1e-4,
            previsoras_todas_epocas: true,
        }
    }
}

/// Métricas reais de uma atualização completa (rollout + GAE + épocas PPO/TBPTT + AdamW).
#[derive(Debug, Clone, Copy)]
pub struct MetricasAtualizacao {
    /// Índice 1-based da atualização.
    pub atualizacao: u32,
    /// Passos acumulados até agora.
    pub passos_totais: u64,
    /// Tempo GPU desta atualização em milissegundos.
    pub tempo_ms: f64,
    /// Vazão do ciclo completo (passos/s).
    pub passos_por_segundo: f64,
    /// Recompensa média por passo no rollout.
    pub recompensa_media_passo: f32,
    /// Perda PPO média da última época.
    pub loss_pi: f32,
    /// Perda do crítico média da última época.
    pub loss_v: f32,
    /// Entropia média da política.
    pub entropia: f32,
    /// Divergência KL aproximada média.
    pub kl_media: f32,
    /// MSE médio das 4 previsoras de curiosidade.
    pub mse_curiosidade: f32,
    /// Norma L2 global do gradiente antes do clipping.
    pub grad_norm: f32,
}

/// Relatório do benchmark de ciclo completo (`rollout + GAE + 3 épocas TBPTT/PPO + AdamW`).
#[derive(Debug, Clone)]
pub struct RelatorioBenchTreino {
    /// Nome da GPU.
    pub gpu_nome: String,
    /// Arquitetura SM.
    pub sm_tag: String,
    /// Ambientes paralelos.
    pub num_envs: u32,
    /// Horizonte `T`.
    pub horizonte: u32,
    /// Épocas PPO por rollout.
    pub epocas_ppo: u32,
    /// Se incluiu backward completo das 4 previsoras em todas as épocas.
    pub previsoras_todas_epocas: bool,
    /// Total de passos treinados na medição.
    pub total_passos: u64,
    /// Tempo total medido via CUDA Events (segundos).
    pub segundos: f64,
    /// Vazão do ciclo completo de treino (passos/s).
    pub passos_por_segundo: f64,
    /// TFLOP/s efetivos de treino (`fwd + epocas * (fwd + bwd)`).
    pub tflops_efetivos: f64,
    /// FLOPs totais por passo no ciclo completo.
    pub flops_por_passo_treino: f64,
    /// Bytes de spill nos 3 kernels de produção (obrigatório = 0).
    pub spill_bytes_max: u32,
    /// Registradores do kernel TBPTT.
    pub regs_tbptt: u32,
    /// Registradores do kernel das previsoras.
    pub regs_previsoras: u32,
    /// VRAM total alocada (arena + trajetória + scratch) em MiB.
    pub vram_total_mib: f64,
    /// KL média observada.
    pub kl_media: f32,
    /// Guarda final limpa.
    pub guarda_limpa: bool,
}

/// Resultado da verificação de gradientes analíticos (Tensor Cores) vs diferenças finitas (FP32).
#[derive(Debug, Clone)]
pub struct RelatorioGradCheck {
    /// Quantidade de parâmetros conferidos em todos os módulos (Encoder, GRU, AC, Previsoras).
    pub params_testados: usize,
    /// Similaridade de cosseno entre gradiente Tensor Core e diferenças finitas FP32.
    pub cosseno_global: f64,
    /// Erro relativo médio (`|g_ana - g_num| / max(|g_num|, 1e-4)`).
    pub erro_relativo_medio: f64,
    /// Erro absoluto máximo encontrado.
    pub max_abs_erro: f32,
    /// Detalhes por componente (`nome, cos, max_err`).
    pub por_componente: Vec<(String, f64, f32)>,
    /// Se passou no gate rigoroso (`cos > 0.995`).
    pub aprovado: bool,
}

/// Resultado de uma corrida completa de aprendizado real (`--treinar`).
#[derive(Debug, Clone)]
pub struct RelatorioTreinoReal {
    /// Recompensa média inicial (primeiras atualizações, política aleatória).
    pub recompensa_inicial: f32,
    /// Recompensa média final (últimas atualizações, política treinada).
    pub recompensa_final: f32,
    /// Ganho absoluto de recompensa por passo.
    pub ganho_recompensa: f32,
    /// MSE inicial das 4 previsoras de curiosidade.
    pub mse_cur_inicial: f32,
    /// MSE final das 4 previsoras de curiosidade.
    pub mse_cur_final: f32,
    /// Passos totais treinados.
    pub passos_totais: u64,
    /// Tempo total de treino em segundos.
    pub segundos_totais: f64,
    /// Vazão média de treino (passos/s).
    pub sps_medio: f64,
    /// Histórico amostrado de métricas.
    pub historico: Vec<MetricasAtualizacao>,
    /// Se a recompensa subiu de verdade e a curiosidade caiu.
    pub aprendeu: bool,
}

struct OffsetsTreino {
    obs_f16: usize,
    h_all_f16: usize,
    h0_fp32: usize,
    acoes: usize,
    logp_old: usize,
    valores_old: usize,
    recompensas: usize,
    terminou: usize,
    vantagens: usize,
    retornos: usize,
    pesos_bwd_t: usize,
    w_prev_rm_f16: usize,
    prev_xin: usize,
    prev_h1: usize,
    prev_h2: usize,
    prev_pred: usize,
    prev_dh2: usize,
    prev_dh1: usize,
    grad_parcial: usize,
    scratch_tbptt: usize,
    metricas_out: usize,
    stats_adv: usize,
    traj_args_dev: usize,
    total_bytes: usize,
}

/// Treinador ponta-a-ponta PPO + TBPTT + Curiosidade 100% residente na VRAM.
pub struct TreinadorPpoCuda {
    drv: Arc<DriverCuda>,
    dev: CUdevice,
    info: InfoDispositivoCuda,
    stream: CUstream,
    mod_mega: CUmodule,
    mod_tbptt: CUmodule,
    mod_ppo: CUmodule,
    fn_rollout_traj: CUfunction,
    fn_sync_fwd: CUfunction,
    fn_pack_bwd_t: CUfunction,
    fn_tbptt_gru_ac: CUfunction,
    fn_gemm_nt: CUfunction,
    fn_gemm_dx: CUfunction,
    fn_gemm_dw: CUfunction,
    fn_f32_to_f16: CUfunction,
    fn_prev_xin: CUfunction,
    fn_prev_dpred: CUfunction,
    fn_avaliar_perda: CUfunction,
    fn_gae: CUfunction,
    fn_stats_adv: CUfunction,
    fn_norm_adv: CUfunction,
    fn_reduzir_grad: CUfunction,
    fn_norma_grad: CUfunction,
    fn_escalar_grad: CUfunction,
    fn_checar_kl: CUfunction,
    fn_adamw: CUfunction,
    fn_zerar_f32: CUfunction,
    stats_rollout: EstatisticasKernel,
    stats_tbptt: EstatisticasKernel,
    stats_prev: EstatisticasKernel,
    arena: ArenaVram,
    bloco_treino: BlocoVram,
    off_tr: OffsetsTreino,
    grid_tbptt: u32,
    cfg: ConfigTreinoPpo,
    semente: u64,
    lado_mundo: f32,
    tick_atual: u32,
    passo_adam: u32,
    atualizacao_atual: u32,
}

impl TreinadorPpoCuda {
    /// Cria o treinador completo na GPU `ordinal`, valida `0 bytes spill` em todos os kernels
    /// e aloca todos os buffers de trajetória e TBPTT de uma única vez na VRAM.
    pub fn criar(ordinal: i32, cfg: ConfigTreinoPpo, semente: u64) -> Result<Self> {
        ensure!(cfg.num_envs >= 64 && cfg.num_envs.is_multiple_of(64), "num_envs deve ser múltiplo de 64");
        ensure!(cfg.horizonte >= 1, "horizonte deve ser >= 1");

        let drv = Arc::new(DriverCuda::carregar()?);
        let info = drv.inspecionar(ordinal)?;
        let (dev, _ctx) = drv.reter_contexto(ordinal)?;
        let stream = drv.criar_stream()?;

        let nvrtc = CompiladorNvrtc::carregar()?;
        let art_mega = nvrtc.compilar("megakernel_regua.cu", FONTE_MEGAKERNEL_REGUA, HEADERS_CUDA, info.sm, false, &[])?;
        let art_tbptt = nvrtc.compilar("treino_tbptt.cu", FONTE_TREINO_TBPTT, HEADERS_CUDA, info.sm, false, &[])?;
        let art_ppo = nvrtc.compilar("ppo_update.cu", FONTE_PPO_UPDATE, HEADERS_CUDA, info.sm, false, &[])?;

        let (mod_mega, log_mega) = drv.carregar_modulo(&art_mega.bytes)?;
        let (mod_tbptt, log_tbptt) = drv.carregar_modulo(&art_tbptt.bytes)?;
        let (mod_ppo, log_ppo) = drv.carregar_modulo(&art_ppo.bytes)?;

        let (fn_rollout_traj, stats_rollout) =
            drv.obter_funcao(mod_mega, "forja_megakernel_rollout_traj_fp16", &log_mega)?;
        let (fn_sync_fwd, _) = drv.obter_funcao(mod_mega, "forja_sincronizar_espelho_pesos", &log_mega)?;
        let (fn_pack_bwd_t, _) = drv.obter_funcao(mod_mega, "forja_empacotar_pesos_bwd_t", &log_mega)?;

        let (fn_tbptt_gru_ac, stats_tbptt) =
            drv.obter_funcao(mod_tbptt, "forja_tbptt_gru_ac_grad_fp32", &log_tbptt)?;
        let (fn_gemm_nt, stats_gemm_nt) =
            drv.obter_funcao(mod_tbptt, "forja_gemm_nt_f16_tc", &log_tbptt)?;
        let (fn_gemm_dx, stats_gemm_dx) =
            drv.obter_funcao(mod_tbptt, "forja_gemm_dx_nn_f16_tc", &log_tbptt)?;
        let (fn_gemm_dw, stats_prev) =
            drv.obter_funcao(mod_tbptt, "forja_gemm_dw_tn_f16_tc", &log_tbptt)?;
        let (fn_f32_to_f16, stats_f16) =
            drv.obter_funcao(mod_tbptt, "forja_f32_para_f16", &log_tbptt)?;
        let (fn_prev_xin, stats_xin) =
            drv.obter_funcao(mod_tbptt, "forja_prev_montar_xin", &log_tbptt)?;
        let (fn_prev_dpred, stats_dpred) =
            drv.obter_funcao(mod_tbptt, "forja_prev_dpred_mse", &log_tbptt)?;
        let (fn_avaliar_perda, _) =
            drv.obter_funcao(mod_tbptt, "forja_avaliar_perda_fp32", &log_tbptt)?;

        let (fn_gae, _) = drv.obter_funcao(mod_ppo, "forja_gae_fp32", &log_ppo)?;
        let (fn_stats_adv, _) = drv.obter_funcao(mod_ppo, "forja_stats_vantagens_fp32", &log_ppo)?;
        let (fn_norm_adv, _) = drv.obter_funcao(mod_ppo, "forja_normalizar_vantagens_fp32", &log_ppo)?;
        let (fn_reduzir_grad, _) = drv.obter_funcao(mod_ppo, "forja_reduzir_grad_parcial_fp32", &log_ppo)?;
        let (fn_norma_grad, _) = drv.obter_funcao(mod_ppo, "forja_norma_grad_fp32", &log_ppo)?;
        let (fn_escalar_grad, _) = drv.obter_funcao(mod_ppo, "forja_escalar_grad_fp32", &log_ppo)?;
        let (fn_checar_kl, _) = drv.obter_funcao(mod_ppo, "forja_checar_kl_fp32", &log_ppo)?;
        let (fn_adamw, _) = drv.obter_funcao(mod_ppo, "forja_adamw_fp32", &log_ppo)?;
        let (fn_zerar_f32, _) = drv.obter_funcao(mod_ppo, "forja_zerar_f32", &log_ppo)?;

        for f in [fn_rollout_traj, fn_tbptt_gru_ac] {
            let _ = drv.configurar_smem_dinamica(f, 49_152);
        }

        // GATE INVIOLÁVEL: 0 bytes register spilling em TODOS os kernels quentes de treino!
        for (nome, st) in [
            ("forja_megakernel_rollout_traj_fp16", &stats_rollout),
            ("forja_tbptt_gru_ac_grad_fp32", &stats_tbptt),
            ("forja_gemm_nt_f16_tc", &stats_gemm_nt),
            ("forja_gemm_dx_nn_f16_tc", &stats_gemm_dx),
            ("forja_gemm_dw_tn_f16_tc", &stats_prev),
            ("forja_f32_para_f16", &stats_f16),
            ("forja_prev_montar_xin", &stats_xin),
            ("forja_prev_dpred_mse", &stats_dpred),
        ] {
            ensure!(
                st.total_spill_bytes() == 0,
                "GATE DE SPILLING VIOLADO em {nome}: local={}B, stores={}B, loads={}B, regs={}\nLog:\n{}",
                st.local_bytes,
                st.spill_stores,
                st.spill_loads,
                st.registradores,
                st.jit_log
            );
        }

        let blocos_sm = drv.ocupacao_blocos_por_sm(fn_tbptt_gru_ac, 256, 49_152)?.max(1);
        let max_persistentes = (info.sms * blocos_sm).max(1);
        let tiles_env = cfg.num_envs / 64;
        let grid_tbptt = tiles_env.min(max_persistentes).max(1);

        let arena = ArenaVram::nova(Arc::clone(&drv), cfg.num_envs, 64)?;
        let _ = drv.pinar_janela_l2(
            stream,
            arena.ptr_pesos_misto(),
            arena.bytes_pesos_misto(),
            info.max_l2_persistente_bytes,
            info.max_janela_l2_bytes,
            1.0,
        );

        let n = cfg.num_envs as usize;
        let t = cfg.horizonte as usize;
        let b_total = n * t;
        let bytes_sc_cta = t * 40_960 + (t + 2) * 16_384;
        let bytes_grad_parcial = grid_tbptt as usize * regua_historica::OFF_PREVISORAS * 4;

        let mut f = Fatiador128::default();
        let off_tr = OffsetsTreino {
            obs_f16: f.reservar(b_total * 64 * 2),
            h_all_f16: f.reservar(b_total * 64 * 2),
            h0_fp32: f.reservar(n * 64 * 4),
            acoes: f.reservar(b_total * 4),
            logp_old: f.reservar(b_total * 4),
            valores_old: f.reservar((t + 1) * n * 4),
            recompensas: f.reservar(b_total * 4),
            terminou: f.reservar(b_total),
            vantagens: f.reservar(b_total * 4),
            retornos: f.reservar(b_total * 4),
            pesos_bwd_t: f.reservar(regua_historica::TOTAL_PARAMETROS * 2),
            w_prev_rm_f16: f.reservar(4 * regua_historica::PARAMS_POR_PREVISORA * 2),
            prev_xin: f.reservar(b_total * 64 * 2),
            prev_h1: f.reservar(b_total * 256 * 2),
            prev_h2: f.reservar(b_total * 192 * 2),
            prev_pred: f.reservar(b_total * 64 * 2),
            prev_dh2: f.reservar(b_total * 192 * 2),
            prev_dh1: f.reservar(b_total * 256 * 2),
            grad_parcial: f.reservar(bytes_grad_parcial),
            scratch_tbptt: f.reservar(grid_tbptt as usize * bytes_sc_cta),
            metricas_out: f.reservar(8 * 4),
            stats_adv: f.reservar(4 * 4),
            traj_args_dev: f.reservar(size_of::<ForjaTrajetoriaArgs>()),
            total_bytes: 0,
        };
        let off_tr = OffsetsTreino { total_bytes: f.total(), ..off_tr };
        let bloco_treino = BlocoVram::alocar_zerado(Arc::clone(&drv), off_tr.total_bytes)?;

        let mut tr = Self {
            drv,
            dev,
            info,
            stream,
            mod_mega,
            mod_tbptt,
            mod_ppo,
            fn_rollout_traj,
            fn_sync_fwd,
            fn_pack_bwd_t,
            fn_tbptt_gru_ac,
            fn_gemm_nt,
            fn_gemm_dx,
            fn_gemm_dw,
            fn_f32_to_f16,
            fn_prev_xin,
            fn_prev_dpred,
            fn_avaliar_perda,
            fn_gae,
            fn_stats_adv,
            fn_norm_adv,
            fn_reduzir_grad,
            fn_norma_grad,
            fn_escalar_grad,
            fn_checar_kl,
            fn_adamw,
            fn_zerar_f32,
            stats_rollout,
            stats_tbptt,
            stats_prev,
            arena,
            bloco_treino,
            off_tr,
            grid_tbptt,
            cfg,
            semente,
            lado_mundo: 120.0,
            tick_atual: 0,
            passo_adam: 0,
            atualizacao_atual: 0,
        };
        tr.inicializar(semente)?;
        Ok(tr)
    }

    fn traj_args(&self, treinar_prev: bool) -> ForjaTrajetoriaArgs {
        let tb = self.bloco_treino.ptr();
        let pb = self.arena.bloco_pesos.ptr();
        let eb = self.arena.bloco_estado.ptr();
        ForjaTrajetoriaArgs {
            obs_f16: tb + self.off_tr.obs_f16 as u64,
            h_all_f16: tb + self.off_tr.h_all_f16 as u64,
            h0_fp32: tb + self.off_tr.h0_fp32 as u64,
            acoes: tb + self.off_tr.acoes as u64,
            logp_old: tb + self.off_tr.logp_old as u64,
            valores_old: tb + self.off_tr.valores_old as u64,
            recompensas: tb + self.off_tr.recompensas as u64,
            terminou: tb + self.off_tr.terminou as u64,
            vantagens: tb + self.off_tr.vantagens as u64,
            retornos: tb + self.off_tr.retornos as u64,
            pesos_fp32: self.arena.ptr_pesos_fp32(),
            pesos_fwd: self.arena.ptr_pesos_misto(),
            pesos_bwd_t: tb + self.off_tr.pesos_bwd_t as u64,
            grad_fp32: pb + self.arena.off_pesos.grad_fp32 as u64,
            grad_parcial: tb + self.off_tr.grad_parcial as u64,
            scratch_tbptt: tb + self.off_tr.scratch_tbptt as u64,
            metricas_out: tb + self.off_tr.metricas_out as u64,
            guarda_flag: eb + self.arena.off_estado.guarda_flag as u64,
            num_envs: self.cfg.num_envs,
            horizonte: self.cfg.horizonte,
            clip_eps: self.cfg.clip_eps,
            coef_valor: self.cfg.coef_valor,
            coef_entropia: self.cfg.coef_entropia,
            coef_curiosidade_loss: self.cfg.coef_curiosidade_loss,
            kl_max: self.cfg.kl_max,
            treinar_previsoras: u32::from(treinar_prev),
        }
    }

    fn mega_args(&self, tick_base: u32) -> ForjaMegakernelArgs {
        let eb = self.arena.bloco_estado.ptr();
        let oe = &self.arena.off_estado;
        ForjaMegakernelArgs {
            pos_x: eb + oe.pos_x as u64,
            pos_z: eb + oe.pos_z as u64,
            vel_x: eb + oe.vel_x as u64,
            vel_z: eb + oe.vel_z as u64,
            rumo: eb + oe.rumo as u64,
            energia: eb + oe.energia as u64,
            alvo_x: eb + oe.alvo_x as u64,
            alvo_z: eb + oe.alvo_z as u64,
            gru_h: eb + oe.gru_h as u64,
            pesos_fp32: self.arena.ptr_pesos_fp32(),
            pesos_misto: self.arena.ptr_pesos_misto(),
            acao_out: eb + oe.acao_out as u64,
            recompensa_out: eb + oe.recompensa_out as u64,
            valor_out: eb + oe.valor_out as u64,
            logp_out: eb + oe.logp_out as u64,
            curiosidade_out: eb + oe.curiosidade_out as u64,
            guarda_flag: eb + oe.guarda_flag as u64,
            trajetoria_ptr: self.bloco_treino.ptr() + self.off_tr.traj_args_dev as u64,
            ativacoes_obs_ptr: 0,
            morton_out: 0,
            num_envs: self.cfg.num_envs,
            passos_por_onda: self.cfg.horizonte,
            tick_base,
            semente_lo: self.semente as u32,
            semente_hi: (self.semente >> 32) as u32,
            modo_precisao: ModoPrecisao::HibridoFp16Previsoras as u32,
            intervencao_tipo: 0,
            num_observados: 0,
            lado_mundo: self.lado_mundo,
            peso_curiosidade: self.cfg.peso_curiosidade_rew,
            _pad: [0; 2],
        }
    }

    /// Inicializa pesos com escala ortogonal/Xavier limpa por camada (cabeça de ação com ganho 0.01 -> política uniforme inicial!).
    pub fn inicializar(&mut self, semente: u64) -> Result<()> {
        self.semente = semente;
        self.tick_atual = 0;
        self.passo_adam = 0;
        self.atualizacao_atual = 0;

        let np = regua_historica::TOTAL_PARAMETROS;
        let mut pesos = vec![0.0f32; np];

        let preencher = |buf: &mut [f32], off: usize, len: usize, escala: f32, tag: u32| {
            for k in 0..len {
                let r = philox4x32_10(semente ^ 0x51A7_900D_1234_5678, (off + k) as u32, tag, 11);
                let u = u32_para_uniform01(r[0]) * 2.0 - 1.0;
                buf[off + k] = u * escala;
            }
        };

        // Escala Xavier/Kaiming realista por camada (biases = 0, saída de política pequena -> entropia inicial alta!)
        preencher(&mut pesos, regua_historica::OFF_ENC_W, 64 * 64, (2.0f32 / 128.0).sqrt(), 1);
        preencher(&mut pesos, regua_historica::OFF_GRU_WIH, 192 * 64, (1.5f32 / 128.0).sqrt(), 2);
        preencher(&mut pesos, regua_historica::OFF_GRU_WHH, 192 * 64, (1.5f32 / 128.0).sqrt(), 3);
        preencher(&mut pesos, regua_historica::OFF_AC_W1, 128 * 64, (2.0f32 / 192.0).sqrt(), 4);
        preencher(&mut pesos, regua_historica::OFF_AC_W2, 128 * 128, (2.0f32 / 256.0).sqrt(), 5);
        // Cabeça Actor (15 linhas): escala 0.02; Crítico (linha 15): escala 0.10
        preencher(&mut pesos, regua_historica::OFF_AC_W3, 15 * 128, 0.02, 6);
        preencher(&mut pesos, regua_historica::OFF_AC_W3 + 15 * 128, 128, 0.10, 7);

        for p in 0..4 {
            let off_p = regua_historica::OFF_PREVISORAS + p * regua_historica::PARAMS_POR_PREVISORA;
            let off_w1 = off_p;
            let off_w2 = off_w1 + 256 * 64 + 256;
            let off_w3 = off_w2 + 192 * 256 + 192;
            preencher(&mut pesos, off_w1, 256 * 64, (2.0f32 / 320.0).sqrt(), 10 + p as u32);
            preencher(&mut pesos, off_w2, 192 * 256, (2.0f32 / 448.0).sqrt(), 20 + p as u32);
            preencher(&mut pesos, off_w3, 64 * 192, (1.0f32 / 256.0).sqrt(), 30 + p as u32);
        }

        // Zera momentos Adam e gradientes
        let pb = self.arena.bloco_pesos.ptr();
        self.drv.preencher_u8(pb, 0, self.arena.bloco_pesos.bytes())?;
        self.drv.copiar_htod(self.arena.ptr_pesos_fp32(), cast_slice(&pesos))?;

        // Inicializa estado físico dos agentes
        let n = self.cfg.num_envs as usize;
        let mut px = vec![0.0f32; n];
        let mut pz = vec![0.0f32; n];
        let mut vx = vec![0.0f32; n];
        let mut vz = vec![0.0f32; n];
        let mut rumo = vec![0.0f32; n];
        let mut ene = vec![1.0f32; n];
        let mut ax = vec![0.0f32; n];
        let mut az = vec![0.0f32; n];
        let raio = self.lado_mundo * 0.35;
        for i in 0..n {
            let r0 = philox4x32_10(semente, i as u32, 0, 200);
            let r1 = philox4x32_10(semente, i as u32, 0, 201);
            px[i] = (u32_para_uniform01(r0[0]) - 0.5) * 2.0 * raio;
            pz[i] = (u32_para_uniform01(r0[1]) - 0.5) * 2.0 * raio;
            vx[i] = (u32_para_uniform01(r0[2]) - 0.5) * 0.2;
            vz[i] = (u32_para_uniform01(r0[3]) - 0.5) * 0.2;
            rumo[i] = (u32_para_uniform01(r1[0]) - 0.5) * std::f32::consts::TAU;
            ene[i] = 0.70 + 0.30 * u32_para_uniform01(r1[1]);
            ax[i] = (u32_para_uniform01(r1[2]) - 0.5) * 2.0 * raio;
            az[i] = (u32_para_uniform01(r1[3]) - 0.5) * 2.0 * raio;
        }
        let eb = self.arena.bloco_estado.ptr();
        let oe = &self.arena.off_estado;
        self.drv.preencher_u8(eb, 0, self.arena.bloco_estado.bytes())?;
        self.drv.copiar_htod(eb + oe.pos_x as u64, cast_slice(&px))?;
        self.drv.copiar_htod(eb + oe.pos_z as u64, cast_slice(&pz))?;
        self.drv.copiar_htod(eb + oe.vel_x as u64, cast_slice(&vx))?;
        self.drv.copiar_htod(eb + oe.vel_z as u64, cast_slice(&vz))?;
        self.drv.copiar_htod(eb + oe.rumo as u64, cast_slice(&rumo))?;
        self.drv.copiar_htod(eb + oe.energia as u64, cast_slice(&ene))?;
        self.drv.copiar_htod(eb + oe.alvo_x as u64, cast_slice(&ax))?;
        self.drv.copiar_htod(eb + oe.alvo_z as u64, cast_slice(&az))?;

        // Copia o descritor `ForjaTrajetoriaArgs` para a VRAM (para uso direto do rollout)
        let ta = self.traj_args(true);
        self.drv.copiar_htod(self.bloco_treino.ptr() + self.off_tr.traj_args_dev as u64, bytes_of(&ta))?;
        self.drv.sincronizar_contexto()?;
        self.enfileirar_repack_pesos()?;
        self.drv.sincronizar_stream(self.stream)?;
        Ok(())
    }

    fn enfileirar_repack_pesos(&self) -> Result<()> {
        let mut p_f32 = self.arena.ptr_pesos_fp32();
        let mut p_fwd = self.arena.ptr_pesos_misto();
        let mut p_bwd = self.bloco_treino.ptr() + self.off_tr.pesos_bwd_t as u64;
        let mut total = regua_historica::TOTAL_PARAMETROS as u32;
        let mut usar_bf16 = 0u32;
        let grid = total.div_ceil(256);

        let mut p1: [*mut c_void; 4] = [
            (&raw mut p_f32).cast(),
            (&raw mut p_fwd).cast(),
            (&raw mut total).cast(),
            (&raw mut usar_bf16).cast(),
        ];
        unsafe {
            self.drv.lancar_kernel(self.fn_sync_fwd, (grid, 1, 1), (256, 1, 1), 0, self.stream, &mut p1)?;
        }

        let mut p2: [*mut c_void; 3] = [
            (&raw mut p_f32).cast(),
            (&raw mut p_bwd).cast(),
            (&raw mut usar_bf16).cast(),
        ];
        unsafe {
            self.drv.lancar_kernel(self.fn_pack_bwd_t, (grid, 1, 1), (256, 1, 1), 0, self.stream, &mut p2)?;
        }

        // Espelho row-major FP16 das 4 previsoras para os GEMMs Large-M (20+ TFLOP/s)
        let mut src_prev = p_f32 + (regua_historica::OFF_PREVISORAS as u64) * 4;
        let mut dst_prev = self.bloco_treino.ptr() + self.off_tr.w_prev_rm_f16 as u64;
        let mut n_prev = (4 * regua_historica::PARAMS_POR_PREVISORA) as u32;
        let mut p3: [*mut c_void; 3] = [
            (&raw mut src_prev).cast(),
            (&raw mut dst_prev).cast(),
            (&raw mut n_prev).cast(),
        ];
        unsafe {
            self.drv.lancar_kernel(
                self.fn_f32_to_f16,
                (n_prev.div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                self.stream,
                &mut p3,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn prev_gemm_nt(
        &self,
        mut x: u64,
        mut w: u64,
        mut b: u64,
        mut y_f16: u64,
        mut m: i32,
        mut n: i32,
        mut k: i32,
        mut act_tanh: i32,
    ) -> Result<()> {
        let mut y_f32 = 0u64;
        let mut n_valid = n;
        let gx = (n as u32).div_ceil(64);
        let gy = (m as u32).div_ceil(128);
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
            self.drv.lancar_kernel(self.fn_gemm_nt, (gx, gy, 1), (256, 1, 1), 0, self.stream, &mut args)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn prev_gemm_dx(
        &self,
        mut dy: u64,
        mut w: u64,
        mut act_in: u64,
        mut dx: u64,
        mut m: i32,
        mut n: i32,
        mut k: i32,
    ) -> Result<()> {
        let gx = (k as u32).div_ceil(64);
        let gy = (m as u32).div_ceil(128);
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
            self.drv.lancar_kernel(self.fn_gemm_dx, (gx, gy, 1), (256, 1, 1), 0, self.stream, &mut args)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn prev_gemm_dw(
        &self,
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
        let gx = (k as u32).div_ceil(64);
        let gy = (n as u32).div_ceil(64);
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
                (gx, gy, split_m as u32),
                (256, 1, 1),
                0,
                self.stream,
                &mut args,
            )?;
        }
        Ok(())
    }

    fn enfileirar_rollout_e_gae(&self, tick_base: u32) -> Result<()> {
        // 1. Rollout persistente gravando trajetória completa + bootstrap V(s_T)
        let mut m_args = self.mega_args(tick_base);
        let mut pm: [*mut c_void; 1] = [(&raw mut m_args).cast()];
        unsafe {
            self.drv.lancar_kernel(
                self.fn_rollout_traj,
                (self.grid_tbptt, 1, 1),
                (256, 1, 1),
                49_152,
                self.stream,
                &mut pm,
            )?;
        }

        // 2. GAE em FP32 estrito
        let tb = self.bloco_treino.ptr();
        let mut rew = tb + self.off_tr.recompensas as u64;
        let mut val = tb + self.off_tr.valores_old as u64;
        let mut term = tb + self.off_tr.terminou as u64;
        let mut adv = tb + self.off_tr.vantagens as u64;
        let mut ret = tb + self.off_tr.retornos as u64;
        let mut n_envs = self.cfg.num_envs;
        let mut horiz = self.cfg.horizonte;
        let mut gamma = self.cfg.gamma;
        let mut gae_lam = self.cfg.gae_lambda;
        let mut guarda = self.arena.bloco_estado.ptr() + self.arena.off_estado.guarda_flag as u64;
        let mut pg: [*mut c_void; 10] = [
            (&raw mut rew).cast(),
            (&raw mut val).cast(),
            (&raw mut term).cast(),
            (&raw mut adv).cast(),
            (&raw mut ret).cast(),
            (&raw mut n_envs).cast(),
            (&raw mut horiz).cast(),
            (&raw mut gamma).cast(),
            (&raw mut gae_lam).cast(),
            (&raw mut guarda).cast(),
        ];
        unsafe {
            self.drv.lancar_kernel(
                self.fn_gae,
                (n_envs.div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                self.stream,
                &mut pg,
            )?;
        }

        // 3. Estatísticas e normalização de vantagens em FP32
        let mut stats_ptr = tb + self.off_tr.stats_adv as u64;
        let mut total_b = self.cfg.num_envs * self.cfg.horizonte;
        let mut ps: [*mut c_void; 4] = [
            (&raw mut adv).cast(),
            (&raw mut rew).cast(),
            (&raw mut stats_ptr).cast(),
            (&raw mut total_b).cast(),
        ];
        unsafe {
            self.drv.lancar_kernel(self.fn_stats_adv, (1, 1, 1), (256, 1, 1), 0, self.stream, &mut ps)?;
        }
        let mut pn: [*mut c_void; 3] = [
            (&raw mut adv).cast(),
            (&raw mut stats_ptr).cast(),
            (&raw mut total_b).cast(),
        ];
        unsafe {
            self.drv.lancar_kernel(
                self.fn_norm_adv,
                (total_b.div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                self.stream,
                &mut pn,
            )?;
        }
        Ok(())
    }

    fn enfileirar_gradiente_epoca(&self, treinar_prev: bool) -> Result<()> {
        let tb = self.bloco_treino.ptr();
        let pb = self.arena.bloco_pesos.ptr();
        let mut met_ptr = tb + self.off_tr.metricas_out as u64;
        // Preserva metricas_out[4] (MSE de curiosidade da época 0) quando previsoras rodam 1x/rollout
        let mut met_len = if treinar_prev { 8u32 } else { 4u32 };
        let mut pz: [*mut c_void; 2] = [(&raw mut met_ptr).cast(), (&raw mut met_len).cast()];
        unsafe {
            self.drv.lancar_kernel(self.fn_zerar_f32, (1, 1, 1), (32, 1, 1), 0, self.stream, &mut pz)?;
        }

        // 1. TBPTT (Encoder + GRU + Actor/Critic) em Tensor Cores -> grad_parcial (0 atomics!)
        let mut t_args = self.traj_args(treinar_prev);
        let mut pt: [*mut c_void; 1] = [(&raw mut t_args).cast()];
        unsafe {
            self.drv.lancar_kernel(
                self.fn_tbptt_gru_ac,
                (self.grid_tbptt, 1, 1),
                (256, 1, 1),
                49_152,
                self.stream,
                &mut pt,
            )?;
        }

        // 2. Redução determinística dos 56.016 parâmetros (Encoder + GRU + AC) com escala 1 / B em FP32
        let b_total = (self.cfg.num_envs * self.cfg.horizonte) as f32;
        let mut g_par = tb + self.off_tr.grad_parcial as u64;
        let mut g_dst = pb + self.arena.off_pesos.grad_fp32 as u64;
        let mut n_pol = regua_historica::OFF_PREVISORAS as u32;
        let mut stride_pol = regua_historica::OFF_PREVISORAS as u32;
        let mut n_ctas = self.grid_tbptt;
        let mut inv_b = 1.0f32 / b_total;
        let mut pr: [*mut c_void; 6] = [
            (&raw mut g_par).cast(),
            (&raw mut g_dst).cast(),
            (&raw mut n_pol).cast(),
            (&raw mut stride_pol).cast(),
            (&raw mut n_ctas).cast(),
            (&raw mut inv_b).cast(),
        ];
        unsafe {
            self.drv.lancar_kernel(
                self.fn_reduzir_grad,
                (n_pol.div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                self.stream,
                &mut pr,
            )?;
        }

        // 3. 4x Previsoras MLP via Large-M Tensor Core GEMMs (>1000 FLOP/byte, 0 bytes spill!)
        let mut g_prev_base = (pb + self.arena.off_pesos.grad_fp32 as u64)
            + (regua_historica::OFF_PREVISORAS as u64) * 4;
        let mut n_prev_total = (4 * regua_historica::PARAMS_POR_PREVISORA) as u32;
        let mut pzp: [*mut c_void; 2] = [(&raw mut g_prev_base).cast(), (&raw mut n_prev_total).cast()];
        unsafe {
            self.drv.lancar_kernel(
                self.fn_zerar_f32,
                (n_prev_total.div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                self.stream,
                &mut pzp,
            )?;
        }

        if treinar_prev {
            let b_u32 = self.cfg.num_envs * self.cfg.horizonte;
            let b_i32 = b_u32 as i32;
            let mut h_all = tb + self.off_tr.h_all_f16 as u64;
            let mut acoes_ptr = tb + self.off_tr.acoes as u64;
            let mut xin_ptr = tb + self.off_tr.prev_xin as u64;
            let mut b_arg = b_u32;
            let mut pxin: [*mut c_void; 4] = [
                (&raw mut h_all).cast(),
                (&raw mut acoes_ptr).cast(),
                (&raw mut xin_ptr).cast(),
                (&raw mut b_arg).cast(),
            ];
            unsafe {
                self.drv.lancar_kernel(
                    self.fn_prev_xin,
                    ((b_u32 * 32).div_ceil(256), 1, 1),
                    (256, 1, 1),
                    0,
                    self.stream,
                    &mut pxin,
                )?;
            }

            let h1_ptr = tb + self.off_tr.prev_h1 as u64;
            let h2_ptr = tb + self.off_tr.prev_h2 as u64;
            let pred_ptr = tb + self.off_tr.prev_pred as u64;
            let dh2_ptr = tb + self.off_tr.prev_dh2 as u64;
            let dh1_ptr = tb + self.off_tr.prev_dh1 as u64;
            let w_prev_f16 = tb + self.off_tr.w_prev_rm_f16 as u64;
            let w_f32_base = self.arena.ptr_pesos_fp32();
            let g_f32_base = pb + self.arena.off_pesos.grad_fp32 as u64;
            let escala_prev = (2.0f32 * self.cfg.coef_curiosidade_loss) / (256.0f32 * b_total);
            let split_16 = if b_u32 >= 4096 { 16 } else { 1 };
            let split_8 = if b_u32 >= 4096 { 8 } else { 1 };
            let grid_dpred = (b_u32 * 32).div_ceil(256).min(128);

            const L_W1: u64 = 0;
            const L_B1: u64 = 256 * 64;
            const L_W2: u64 = L_B1 + 256;
            const L_B2: u64 = L_W2 + 192 * 256;
            const L_W3: u64 = L_B2 + 192;
            const L_B3: u64 = L_W3 + 64 * 192;

            for p in 0u64..4u64 {
                let off_f16 = p * (regua_historica::PARAMS_POR_PREVISORA as u64);
                let off_f32 = (regua_historica::OFF_PREVISORAS as u64) + off_f16;

                let w1_f16 = w_prev_f16 + (off_f16 + L_W1) * 2;
                let w2_f16 = w_prev_f16 + (off_f16 + L_W2) * 2;
                let w3_f16 = w_prev_f16 + (off_f16 + L_W3) * 2;
                let b1_f32 = w_f32_base + (off_f32 + L_B1) * 4;
                let b2_f32 = w_f32_base + (off_f32 + L_B2) * 4;
                let b3_f32 = w_f32_base + (off_f32 + L_B3) * 4;

                let gw1 = g_f32_base + (off_f32 + L_W1) * 4;
                let gb1 = g_f32_base + (off_f32 + L_B1) * 4;
                let gw2 = g_f32_base + (off_f32 + L_W2) * 4;
                let gb2 = g_f32_base + (off_f32 + L_B2) * 4;
                let gw3 = g_f32_base + (off_f32 + L_W3) * 4;
                let gb3 = g_f32_base + (off_f32 + L_B3) * 4;

                // Forward: x_in[B,64] -> h1[B,256] -> h2[B,192] -> pred[B,64]
                self.prev_gemm_nt(xin_ptr, w1_f16, b1_f32, h1_ptr, b_i32, 256, 64, 1)?;
                self.prev_gemm_nt(h1_ptr, w2_f16, b2_f32, h2_ptr, b_i32, 192, 256, 1)?;
                self.prev_gemm_nt(h2_ptr, w3_f16, b3_f32, pred_ptr, b_i32, 64, 192, 0)?;

                // d_pred = (pred - alvo_h) in-place + acumula MSE em metricas_out[4]
                let mut pred_a = pred_ptr;
                let mut alvo_a = h_all;
                let mut mse_a = (tb + self.off_tr.metricas_out as u64) + 16;
                let mut b_a = b_u32;
                let mut pdp: [*mut c_void; 4] = [
                    (&raw mut pred_a).cast(),
                    (&raw mut alvo_a).cast(),
                    (&raw mut mse_a).cast(),
                    (&raw mut b_a).cast(),
                ];
                unsafe {
                    self.drv.lancar_kernel(
                        self.fn_prev_dpred,
                        (grid_dpred, 1, 1),
                        (256, 1, 1),
                        0,
                        self.stream,
                        &mut pdp,
                    )?;
                }

                // Backward Large-M (dW3, dX3->dh2, dW2, dX2->dh1, dW1)
                self.prev_gemm_dw(pred_ptr, h2_ptr, gw3, gb3, b_i32, 64, 192, escala_prev, split_16)?;
                self.prev_gemm_dx(pred_ptr, w3_f16, h2_ptr, dh2_ptr, b_i32, 64, 192)?;
                self.prev_gemm_dw(dh2_ptr, h1_ptr, gw2, gb2, b_i32, 192, 256, escala_prev, split_8)?;
                self.prev_gemm_dx(dh2_ptr, w2_f16, h1_ptr, dh1_ptr, b_i32, 192, 256)?;
                self.prev_gemm_dw(dh1_ptr, xin_ptr, gw1, gb1, b_i32, 256, 64, escala_prev, split_16)?;
            }
        }
        Ok(())
    }

    fn enfileirar_adamw_e_clip(&mut self, lr_atual: f32) -> Result<()> {
        let tb = self.bloco_treino.ptr();
        let pb = self.arena.bloco_pesos.ptr();
        let eb = self.arena.bloco_estado.ptr();

        // Checa KL média contra kl_max
        let mut met_ptr = tb + self.off_tr.metricas_out as u64;
        let mut b_f32 = (self.cfg.num_envs * self.cfg.horizonte) as f32;
        let mut kl_max = self.cfg.kl_max;
        let mut guarda = eb + self.arena.off_estado.guarda_flag as u64;
        let mut pkl: [*mut c_void; 4] = [
            (&raw mut met_ptr).cast(),
            (&raw mut b_f32).cast(),
            (&raw mut kl_max).cast(),
            (&raw mut guarda).cast(),
        ];
        unsafe {
            self.drv.lancar_kernel(self.fn_checar_kl, (1, 1, 1), (32, 1, 1), 0, self.stream, &mut pkl)?;
        }

        // Norma L2 global + clipping
        let mut g_ptr = pb + self.arena.off_pesos.grad_fp32 as u64;
        let mut total_p = regua_historica::TOTAL_PARAMETROS as u32;
        let mut max_gn = self.cfg.max_grad_norm;
        let mut png: [*mut c_void; 5] = [
            (&raw mut g_ptr).cast(),
            (&raw mut met_ptr).cast(),
            (&raw mut total_p).cast(),
            (&raw mut max_gn).cast(),
            (&raw mut guarda).cast(),
        ];
        unsafe {
            self.drv.lancar_kernel(self.fn_norma_grad, (1, 1, 1), (256, 1, 1), 0, self.stream, &mut png)?;
        }
        let mut peg: [*mut c_void; 3] = [
            (&raw mut g_ptr).cast(),
            (&raw mut met_ptr).cast(),
            (&raw mut total_p).cast(),
        ];
        unsafe {
            self.drv.lancar_kernel(
                self.fn_escalar_grad,
                (total_p.div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                self.stream,
                &mut peg,
            )?;
        }

        // AdamW FP32
        self.passo_adam += 1;
        let beta1 = 0.9f32;
        let beta2 = 0.999f32;
        let mut inv_bc1 = 1.0f32 / (1.0f32 - beta1.powi(self.passo_adam as i32));
        let mut inv_bc2 = 1.0f32 / (1.0f32 - beta2.powi(self.passo_adam as i32));
        let mut w_ptr = self.arena.ptr_pesos_fp32();
        let mut m_ptr = pb + self.arena.off_pesos.adam_m as u64;
        let mut v_ptr = pb + self.arena.off_pesos.adam_v as u64;
        let mut lr = lr_atual;
        let mut b1 = beta1;
        let mut b2 = beta2;
        let mut eps = 1e-5f32;
        let mut wd = self.cfg.weight_decay;
        let mut pa: [*mut c_void; 13] = [
            (&raw mut w_ptr).cast(),
            (&raw mut g_ptr).cast(),
            (&raw mut m_ptr).cast(),
            (&raw mut v_ptr).cast(),
            (&raw mut total_p).cast(),
            (&raw mut lr).cast(),
            (&raw mut b1).cast(),
            (&raw mut b2).cast(),
            (&raw mut eps).cast(),
            (&raw mut wd).cast(),
            (&raw mut inv_bc1).cast(),
            (&raw mut inv_bc2).cast(),
            (&raw mut guarda).cast(),
        ];
        unsafe {
            self.drv.lancar_kernel(
                self.fn_adamw,
                (total_p.div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                self.stream,
                &mut pa,
            )?;
        }

        // Repack pesos FP32 -> fwd e bwd_t na GPU
        self.enfileirar_repack_pesos()
    }

    /// Executa 1 atualização completa (`rollout + GAE + epocas_ppo * (TBPTT + AdamW + repack)`) e devolve métricas reais.
    pub fn executar_atualizacao(&mut self, lr_atual: f32) -> Result<MetricasAtualizacao> {
        let ev_ini = self.drv.criar_evento()?;
        let ev_fim = self.drv.criar_evento()?;
        self.drv.registrar_evento(ev_ini, self.stream)?;

        let tick_ini = self.tick_atual;
        self.enfileirar_rollout_e_gae(tick_ini)?;
        self.tick_atual = self.tick_atual.wrapping_add(self.cfg.horizonte);

        for ep in 0..self.cfg.epocas_ppo {
            let rodar_prev = self.cfg.previsoras_todas_epocas || ep == 0;
            self.enfileirar_gradiente_epoca(rodar_prev)?;
            self.enfileirar_adamw_e_clip(lr_atual)?;
        }

        self.drv.registrar_evento(ev_fim, self.stream)?;
        let ms = f64::from(self.drv.tempo_entre_eventos_ms(ev_ini, ev_fim)?);
        self.drv.destruir_evento(ev_ini);
        self.drv.destruir_evento(ev_fim);

        let guarda = self.verificar_guarda()?;
        if guarda != CodigoGuarda::Ok {
            let mut met = [0.0f32; 8];
            let mut st_adv = [0.0f32; 4];
            let _ = self.drv.copiar_dtoh(cast_slice_mut(&mut met), self.bloco_treino.ptr() + self.off_tr.metricas_out as u64);
            let _ = self.drv.copiar_dtoh(cast_slice_mut(&mut st_adv), self.bloco_treino.ptr() + self.off_tr.stats_adv as u64);
            let mut g_all = vec![0.0f32; regua_historica::TOTAL_PARAMETROS];
            let _ = self.drv.copiar_dtoh(cast_slice_mut(&mut g_all), self.arena.bloco_pesos.ptr() + self.arena.off_pesos.grad_fp32 as u64);
            let slices: [(&str, usize, usize); 10] = [
                ("ENC_W", regua_historica::OFF_ENC_W, 4096),
                ("ENC_B", regua_historica::OFF_ENC_B, 64),
                ("GRU_WIH", regua_historica::OFF_GRU_WIH, 12288),
                ("GRU_WHH", regua_historica::OFF_GRU_WHH, 12288),
                ("GRU_B", regua_historica::OFF_GRU_BIH, 384),
                ("AC_W1", regua_historica::OFF_AC_W1, 8192),
                ("AC_W2", regua_historica::OFF_AC_W2, 16384),
                ("AC_W3", regua_historica::OFF_AC_W3, 2048),
                ("AC_B3", regua_historica::OFF_AC_B3, 16),
                ("PREV", regua_historica::OFF_PREVISORAS, 4 * regua_historica::PARAMS_POR_PREVISORA),
            ];
            let nans: Vec<String> = slices
                .iter()
                .map(|(n, o, l)| format!("{n}={}", g_all[*o..*o + *l].iter().filter(|x| !x.is_finite()).count()))
                .collect();
            anyhow::bail!(
                "Treino abortado pela guarda: {guarda:?} (upd={}, met={met:?}, st_adv={st_adv:?}, nans=[{}])",
                self.atualizacao_atual,
                nans.join(", ")
            );
        }

        let mut met = [0.0f32; 8];
        let mut st_adv = [0.0f32; 4];
        self.drv.copiar_dtoh(cast_slice_mut(&mut met), self.bloco_treino.ptr() + self.off_tr.metricas_out as u64)?;
        self.drv.copiar_dtoh(cast_slice_mut(&mut st_adv), self.bloco_treino.ptr() + self.off_tr.stats_adv as u64)?;

        self.atualizacao_atual += 1;
        let b = (self.cfg.num_envs * self.cfg.horizonte) as f32;
        let passos_totais = u64::from(self.atualizacao_atual) * u64::from(self.cfg.num_envs) * u64::from(self.cfg.horizonte);
        let pps = f64::from(b) / (ms / 1000.0).max(1e-9);

        Ok(MetricasAtualizacao {
            atualizacao: self.atualizacao_atual,
            passos_totais,
            tempo_ms: ms,
            passos_por_segundo: pps,
            recompensa_media_passo: st_adv[2],
            loss_pi: met[0] / b,
            loss_v: met[1] / b,
            entropia: met[2] / b,
            kl_media: met[3] / b,
            mse_curiosidade: met[4] / b,
            grad_norm: met[6],
        })
    }

    /// Verifica a flag atômica da guarda NaN/Inf/KL na VRAM.
    pub fn verificar_guarda(&self) -> Result<CodigoGuarda> {
        self.drv.sincronizar_stream(self.stream)?;
        let mut flag = 0u32;
        self.drv.copiar_dtoh(
            bytes_of_mut_u32(&mut flag),
            self.arena.bloco_estado.ptr() + self.arena.off_estado.guarda_flag as u64,
        )?;
        Ok(match flag {
            0 => CodigoGuarda::Ok,
            1 => CodigoGuarda::NanOuInf,
            2 => CodigoGuarda::ExplosaoKl,
            _ => CodigoGuarda::ErroAbi,
        })
    }

    /// **Prova matemática de correção do backward Tensor Core:**
    /// compara gradientes analíticos (`forja_tbptt_gru_ac_grad_fp32` + `forja_previsoras_grad_fp32`)
    /// contra diferenças finitas centrais em `FP32` estrito em todos os módulos da rede!
    pub fn verificar_gradientes_tbptt(ordinal: i32) -> Result<RelatorioGradCheck> {
        let cfg = ConfigTreinoPpo {
            num_envs: 64,
            horizonte: 4,
            epocas_ppo: 1,
            coef_curiosidade_loss: 50.0,
            kl_max: 5.0,
            ..ConfigTreinoPpo::default()
        };
        let tr = Self::criar(ordinal, cfg, 202604)?;

        // Coleta 1 trajetória real + GAE + vantagens normalizadas
        tr.enfileirar_rollout_e_gae(0)?;
        // Perturba levemente os pesos após o rollout para que ratio != 1 (testa PPO ratio real + GRU + AC + Previsoras!)
        tr.drv.sincronizar_stream(tr.stream)?;
        let mut pesos = vec![0.0f32; regua_historica::TOTAL_PARAMETROS];
        tr.drv.copiar_dtoh(cast_slice_mut(&mut pesos), tr.arena.ptr_pesos_fp32())?;
        for (i, w) in pesos.iter_mut().enumerate() {
            if i % 7 == 0 {
                *w += 0.008;
            }
        }
        tr.drv.copiar_htod(tr.arena.ptr_pesos_fp32(), cast_slice(&pesos))?;
        tr.drv.sincronizar_contexto()?;
        tr.enfileirar_repack_pesos()?;

        // Calcula gradiente analítico completo em Tensor Cores!
        tr.enfileirar_gradiente_epoca(true)?;
        tr.drv.sincronizar_stream(tr.stream)?;

        let mut grad_ana = vec![0.0f32; regua_historica::TOTAL_PARAMETROS];
        tr.drv.copiar_dtoh(
            cast_slice_mut(&mut grad_ana),
            tr.arena.bloco_pesos.ptr() + tr.arena.off_pesos.grad_fp32 as u64,
        )?;

        // Aloca buffer temporário de saída de perda [num_envs] para diferenças finitas
        let perda_buf = BlocoVram::alocar_zerado(Arc::clone(&tr.drv), cfg.num_envs as usize * 4)?;
        let avaliar_perda = |tr_ref: &Self, pesos_cur: &[f32], incluir_prev: bool| -> Result<f64> {
            tr_ref.drv.copiar_htod(tr_ref.arena.ptr_pesos_fp32(), cast_slice(pesos_cur))?;
            tr_ref.drv.sincronizar_contexto()?;
            let mut ta = tr_ref.traj_args(incluir_prev);
            let mut p_out = perda_buf.ptr();
            let mut params: [*mut c_void; 2] = [(&raw mut ta).cast(), (&raw mut p_out).cast()];
            unsafe {
                tr_ref.drv.lancar_kernel(
                    tr_ref.fn_avaliar_perda,
                    (1, 1, 1),
                    (cfg.num_envs, 1, 1),
                    0,
                    tr_ref.stream,
                    &mut params,
                )?;
            }
            tr_ref.drv.sincronizar_stream(tr_ref.stream)?;
            let mut perdas = vec![0.0f32; cfg.num_envs as usize];
            tr_ref.drv.copiar_dtoh(cast_slice_mut(&mut perdas), perda_buf.ptr())?;
            Ok(perdas.iter().map(|&x| f64::from(x)).sum())
        };

        let p0 = regua_historica::OFF_PREVISORAS;
        let pp = regua_historica::PARAMS_POR_PREVISORA;
        let grupos: [(&str, bool, &[usize]); 7] = [
            ("Encoder", false, &[
                regua_historica::OFF_ENC_W + 3,
                regua_historica::OFF_ENC_W + 64 * 17 + 11,
                regua_historica::OFF_ENC_B + 5,
                regua_historica::OFF_ENC_B + 42,
            ]),
            ("GRU_Wih", false, &[
                regua_historica::OFF_GRU_WIH + 7,
                regua_historica::OFF_GRU_WIH + 64 * 64 + 19,
                regua_historica::OFF_GRU_WIH + 128 * 64 + 31,
                regua_historica::OFF_GRU_BIH + 130,
            ]),
            ("GRU_Whh", false, &[
                regua_historica::OFF_GRU_WHH + 13,
                regua_historica::OFF_GRU_WHH + 64 * 64 + 27,
                regua_historica::OFF_GRU_WHH + 128 * 64 + 5,
                regua_historica::OFF_GRU_BHH + 140,
            ]),
            ("AC_W1_W2", false, &[
                regua_historica::OFF_AC_W1 + 9,
                regua_historica::OFF_AC_B1 + 33,
                regua_historica::OFF_AC_W2 + 128 * 19 + 41,
                regua_historica::OFF_AC_B2 + 77,
            ]),
            ("AC_W3_Head", false, &[
                regua_historica::OFF_AC_W3 + 128 * 2 + 5,
                regua_historica::OFF_AC_W3 + 128 * 15 + 17,
                regua_historica::OFF_AC_B3 + 4,
                regua_historica::OFF_AC_B3 + 15,
            ]),
            ("Previsora_0", true, &[
                p0 + 19,
                p0 + 256 * 64 + 256 + 256 * 11 + 17,
                p0 + 256 * 64 + 256 + 256 * 11 + 145,
                p0 + 256 * 64 + 256 + 192 * 256 + 192 + 192 * 7 + 23,
            ]),
            ("Previsora_3", true, &[
                p0 + 3 * pp + 128 * 64 + 13,
                p0 + 3 * pp + 256 * 64 + 140,
                p0 + 3 * pp + 256 * 64 + 256 + 192 * 256 + 192 + 64 * 192 + 9,
            ]),
        ];

        let eps = 2e-3f32;
        let mut dot_all = 0.0f64;
        let mut na_all = 0.0f64;
        let mut nb_all = 0.0f64;
        let mut soma_rel = 0.0f64;
        let mut max_abs = 0.0f32;
        let mut total_n = 0usize;
        let mut por_componente = Vec::new();

        for (nome, eh_prev, indices) in grupos {
            let (mut d, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            let mut m_err = 0.0f32;
            for &idx in indices {
                let orig = pesos[idx];
                pesos[idx] = orig + eps;
                let lp = avaliar_perda(&tr, &pesos, eh_prev)?;
                pesos[idx] = orig - eps;
                let lm = avaliar_perda(&tr, &pesos, eh_prev)?;
                pesos[idx] = orig;

                let g_num = ((lp - lm) / f64::from(2.0 * eps)) as f32;
                let g_ana = grad_ana[idx];
                if !g_ana.is_finite() || (g_ana - g_num).abs() > 0.05 {
                    eprintln!("  [gradcheck] {nome}[{idx}]: ana={g_ana:.6} num={g_num:.6}");
                }
                let err = (g_ana - g_num).abs();
                let rel = f64::from(err) / f64::from(g_num.abs().max(1e-3));
                d += f64::from(g_ana) * f64::from(g_num);
                na += f64::from(g_ana) * f64::from(g_ana);
                nb += f64::from(g_num) * f64::from(g_num);
                m_err = m_err.max(err);
                dot_all += f64::from(g_ana) * f64::from(g_num);
                na_all += f64::from(g_ana) * f64::from(g_ana);
                nb_all += f64::from(g_num) * f64::from(g_num);
                soma_rel += rel;
                max_abs = max_abs.max(err);
                total_n += 1;
            }
            let cos_g = d / (na.sqrt() * nb.sqrt()).max(1e-12);
            por_componente.push((nome.to_owned(), cos_g, m_err));
        }

        let cos_global = dot_all / (na_all.sqrt() * nb_all.sqrt()).max(1e-12);
        let erro_rel_medio = soma_rel / total_n.max(1) as f64;
        let aprovado = cos_global > 0.995 && por_componente.iter().all(|(_, c, _)| *c > 0.99);

        Ok(RelatorioGradCheck {
            params_testados: total_n,
            cosseno_global: cos_global,
            erro_relativo_medio: erro_rel_medio,
            max_abs_erro: max_abs,
            por_componente,
            aprovado,
        })
    }

    /// Benchmark rigoroso do **ciclo completo de treino** (`rollout + GAE + 3 épocas TBPTT/PPO + AdamW`),
    /// capturado em **CUDA Graph** para medir o tempo real de silício sem overhead de fila do sistema operacional.
    pub fn rodar_benchmark_ciclo_completo(
        ordinal: i32,
        cfg: ConfigTreinoPpo,
        atualizacoes_medidas: u32,
    ) -> Result<RelatorioBenchTreino> {
        let mut tr = Self::criar(ordinal, cfg, 4242)?;
        // 1 atualização de aquecimento
        let _ = tr.executar_atualizacao(cfg.lr)?;

        // Captura `atualizacoes_medidas` atualizações completas (rollout + GAE + 3 épocas TBPTT/PPO + AdamW) em CUDA Graph!
        tr.drv.iniciar_captura_grafo(tr.stream)?;
        for _ in 0..atualizacoes_medidas {
            let tick_ini = tr.tick_atual;
            tr.enfileirar_rollout_e_gae(tick_ini)?;
            tr.tick_atual = tr.tick_atual.wrapping_add(cfg.horizonte);
            for ep in 0..cfg.epocas_ppo {
                let rodar_prev = cfg.previsoras_todas_epocas || ep == 0;
                tr.enfileirar_gradiente_epoca(rodar_prev)?;
                tr.enfileirar_adamw_e_clip(cfg.lr)?;
            }
        }
        let grafo = tr.drv.finalizar_e_instanciar_grafo(tr.stream)?;

        let ev0 = tr.drv.criar_evento()?;
        let ev1 = tr.drv.criar_evento()?;
        tr.drv.registrar_evento(ev0, tr.stream)?;
        tr.drv.lancar_grafo(grafo, tr.stream)?;
        tr.drv.registrar_evento(ev1, tr.stream)?;
        let total_ms = f64::from(tr.drv.tempo_entre_eventos_ms(ev0, ev1)?);
        tr.drv.destruir_evento(ev0);
        tr.drv.destruir_evento(ev1);
        tr.drv.destruir_grafo_exec(grafo);

        let guarda = tr.verificar_guarda()?;
        ensure!(guarda == CodigoGuarda::Ok, "Benchmark de treino abortado pela guarda: {guarda:?}");

        let mut met = [0.0f32; 8];
        tr.drv.copiar_dtoh(cast_slice_mut(&mut met), tr.bloco_treino.ptr() + tr.off_tr.metricas_out as u64)?;
        let ult_kl = met[3] / (cfg.num_envs * cfg.horizonte) as f32;

        let segundos = total_ms / 1000.0;
        let total_passos = u64::from(atualizacoes_medidas) * u64::from(cfg.num_envs) * u64::from(cfg.horizonte);
        let pps = total_passos as f64 / segundos.max(1e-9);

        // FLOPs reais executados por passo (sem recompute extra, Large-M Tensor Core GEMM):
        //   Rollout: 741.12 kFLOPs
        //   Cada época de política+GRU (115.2 kFLOPs fwd + 230.4 kFLOPs bwd = 345.6 kFLOPs)
        //   Cada época de 4 previsoras (622.6 kFLOPs fwd + 1114.1 kFLOPs bwd = 1736.7 kFLOPs)
        let ep_prev = if cfg.previsoras_todas_epocas { cfg.epocas_ppo } else { 1 };
        let flops_por_passo = regua_historica::FLOPS_POR_PASSO_REAL
            + f64::from(cfg.epocas_ppo) * 345_600.0
            + f64::from(ep_prev) * 1_736_704.0;
        let tflops = (pps * flops_por_passo) / 1e12;
        let spill_max = tr
            .stats_rollout
            .total_spill_bytes()
            .max(tr.stats_tbptt.total_spill_bytes())
            .max(tr.stats_prev.total_spill_bytes());
        let vram_mib = (tr.arena.total_bytes() + tr.bloco_treino.bytes()) as f64 / (1024.0 * 1024.0);

        Ok(RelatorioBenchTreino {
            gpu_nome: tr.info.nome.clone(),
            sm_tag: tr.info.sm.tag_cuda().to_owned(),
            num_envs: cfg.num_envs,
            horizonte: cfg.horizonte,
            epocas_ppo: cfg.epocas_ppo,
            previsoras_todas_epocas: cfg.previsoras_todas_epocas,
            total_passos,
            segundos,
            passos_por_segundo: pps,
            tflops_efetivos: tflops,
            flops_por_passo_treino: flops_por_passo,
            spill_bytes_max: spill_max,
            regs_tbptt: tr.stats_tbptt.registradores,
            regs_previsoras: tr.stats_prev.registradores,
            vram_total_mib: vram_mib,
            kl_media: ult_kl,
            guarda_limpa: true,
        })
    }

    /// Treino real ponta-a-ponta até a recompensa subir de verdade e a curiosidade cair!
    pub fn treinar_ate_aprender(
        ordinal: i32,
        cfg: ConfigTreinoPpo,
        num_atualizacoes: u32,
        semente: u64,
    ) -> Result<RelatorioTreinoReal> {
        let mut tr = Self::criar(ordinal, cfg, semente)?;
        let mut historico = Vec::with_capacity(num_atualizacoes as usize);
        let mut total_ms = 0.0f64;

        for u in 0..num_atualizacoes {
            let frac = 1.0f32 - (u as f32 / num_atualizacoes.max(1) as f32) * 0.7f32;
            let lr_u = cfg.lr * frac;
            let m = tr.executar_atualizacao(lr_u)?;
            total_ms += m.tempo_ms;
            historico.push(m);
        }

        let k = (historico.len() / 10).clamp(1, 5);
        let rew_ini = historico[..k].iter().map(|m| m.recompensa_media_passo).sum::<f32>() / k as f32;
        let rew_fim = historico[historico.len() - k..]
            .iter()
            .map(|m| m.recompensa_media_passo)
            .sum::<f32>()
            / k as f32;
        let mse_ini = historico.first().map_or(0.0, |m| m.mse_curiosidade);
        let mse_fim = historico.last().map_or(0.0, |m| m.mse_curiosidade);
        let passos_totais = historico.last().map_or(0, |m| m.passos_totais);
        let segs = total_ms / 1000.0;
        let sps = passos_totais as f64 / segs.max(1e-9);
        let ganho = rew_fim - rew_ini;
        let aprendeu = ganho > 0.06 && rew_fim > 0.08 && mse_fim < mse_ini * 0.75;

        Ok(RelatorioTreinoReal {
            recompensa_inicial: rew_ini,
            recompensa_final: rew_fim,
            ganho_recompensa: ganho,
            mse_cur_inicial: mse_ini,
            mse_cur_final: mse_fim,
            passos_totais,
            segundos_totais: segs,
            sps_medio: sps,
            historico,
            aprendeu,
        })
    }
}

fn bytes_of_mut_u32(v: &mut u32) -> &mut [u8] {
    bytemuck::bytes_of_mut(v)
}

impl Drop for TreinadorPpoCuda {
    fn drop(&mut self) {
        self.drv.destruir_stream(self.stream);
        self.drv.descarregar_modulo(self.mod_mega);
        self.drv.descarregar_modulo(self.mod_tbptt);
        self.drv.descarregar_modulo(self.mod_ppo);
        self.drv.liberar_contexto(self.dev);
    }
}
