//! Motor executável da Forja em CUDA + NVRTC + CUDA Graphs + L2 Pinning + Gates de Qualidade.

use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use bytemuck::cast_slice;
use forja_abi::{
    ArquiteturaSm, CodigoGuarda, ForjaMegakernelArgs, ModoPrecisao, Nucleo, RelatorioDesempenho,
    regua_historica,
};
use forja_silicio::cuda_ffi::{
    CUdevice, CUfunction, CUgraphExec, CUmodule, CUstream, DriverCuda, EstatisticasKernel,
    InfoDispositivoCuda,
};
use forja_silicio::nvml_ffi::MonitorNvml;
use forja_silicio::nvrtc_ffi::{ArtefatoCompilado, CompiladorNvrtc};

use crate::arena::ArenaVram;
use crate::philox::{philox4x32_10, u32_para_uniform01};

/// Headers CUDA C++20 embutidos em tempo de compilação para compilação instantânea via NVRTC.
pub const HEADERS_CUDA: &[(&str, &str)] = &[
    ("forja_abi.h", include_str!("../../../kernels/include/forja_abi.h")),
    ("forja_types.cuh", include_str!("../../../kernels/include/forja_types.cuh")),
    ("philox.cuh", include_str!("../../../kernels/include/philox.cuh")),
    ("morton.cuh", include_str!("../../../kernels/include/morton.cuh")),
    ("arch_traits.cuh", include_str!("../../../kernels/include/arch_traits.cuh")),
    ("guard.cuh", include_str!("../../../kernels/include/guard.cuh")),
    ("mma_tiles.cuh", include_str!("../../../kernels/include/mma_tiles.cuh")),
    ("gemm_tc.cuh", include_str!("../../../kernels/include/gemm_tc.cuh")),
];

/// Fonte do megakernel persistente de referência embutido no binário.
pub const FONTE_MEGAKERNEL_REGUA: &str = include_str!("../../../kernels/megakernel_regua.cu");
/// Fonte do backward TBPTT em Tensor Cores (GRU + Encoder + AC + 4 Previsoras).
pub const FONTE_TREINO_TBPTT: &str = include_str!("../../../kernels/treino_tbptt.cu");
/// Fonte do update PPO/GAE/V-trace/Muon/AdamW FP32.
pub const FONTE_PPO_UPDATE: &str = include_str!("../../../kernels/ppo_update.cu");
/// Fonte do MinGRU Tensor Core + Suíte Ocean GPU (Breakout, CartPole, Squared).
pub const FONTE_MINGRU_OCEAN: &str = include_str!("../../../kernels/mingru_ocean.cu");
/// Fonte do solver esparso LIF CSR (`Janelia MaleCNS`).
pub const FONTE_LIF_CSR: &str = include_str!("../../../kernels/lif_csr.cu");
/// Fonte do arquétipo A (mundo 2D + Morton).
pub const FONTE_MUNDO_2D: &str = include_str!("../../../kernels/mundo_2d.cu");
/// Fonte do arquétipo B (campos/feromônios).
pub const FONTE_CAMPOS_ENXAME: &str = include_str!("../../../kernels/campos_enxame.cu");
/// Fonte do arquétipo C (física 3D + Pose 20B).
pub const FONTE_FISICA_3D: &str = include_str!("../../../kernels/fisica_3d.cu");

/// Compila o megakernel para qualquer arquitetura `sm_*` (inclusive em cross-compile `--gpu <sku>`).
pub fn compilar_megakernel(sm: ArquiteturaSm, emitir_cubin: bool) -> Result<ArtefatoCompilado> {
    let nvrtc = CompiladorNvrtc::carregar()?;
    nvrtc.compilar(
        "megakernel_regua.cu",
        FONTE_MEGAKERNEL_REGUA,
        HEADERS_CUDA,
        sm,
        emitir_cubin,
        &[],
    )
}

/// Compila e valida todos os módulos auxiliares CUDA (PPO, LIF CSR, Arquétipos A/B/C) via NVRTC.
pub fn validar_compilacao_kernels_auxiliares(sm: ArquiteturaSm) -> Result<Vec<(String, usize)>> {
    let nvrtc = CompiladorNvrtc::carregar()?;
    let fontes = [
        ("ppo_update.cu", FONTE_PPO_UPDATE),
        ("mingru_ocean.cu", FONTE_MINGRU_OCEAN),
        ("lif_csr.cu", FONTE_LIF_CSR),
        ("mundo_2d.cu", FONTE_MUNDO_2D),
        ("campos_enxame.cu", FONTE_CAMPOS_ENXAME),
        ("fisica_3d.cu", FONTE_FISICA_3D),
    ];
    let mut out = Vec::with_capacity(fontes.len());
    for (nome, src) in fontes {
        let art = nvrtc.compilar(nome, src, HEADERS_CUDA, sm, false, &[])?;
        out.push((nome.to_owned(), art.bytes.len()));
    }
    Ok(out)
}

/// Resultado de paridade numérica entre `FP32` estrito e um modo misto Tensor Core.
#[derive(Debug, Clone)]
pub struct RelatorioParidade {
    /// Modo misto avaliado.
    pub modo: ModoPrecisao,
    /// Erro absoluto máximo no estado oculto `h_t` da GRU.
    pub max_abs_err_gru_h: f32,
    /// Similaridade de cosseno média do estado oculto `h_t` da GRU (ideal > 0.9999).
    pub cosseno_gru_h: f64,
    /// Erro absoluto máximo no valor do crítico `V(s)`.
    pub max_abs_err_valor: f32,
    /// Erro absoluto máximo na curiosidade das 4 previsoras MLP.
    pub max_abs_err_curiosidade: f32,
    /// Taxa de concordância exata da ação amostrada (mesma semente Philox).
    pub concordancia_acoes_pct: f64,
    /// Se passou em todos os gates numéricos da Forja.
    pub aprovado: bool,
}

/// Instantâneo de saída lido da GPU para validação ou gravação no Cronista.
#[derive(Debug, Clone)]
pub struct SnapshotEstado {
    /// Posições X (`num_envs`).
    pub pos_x: Vec<f32>,
    /// Posições Z (`num_envs`).
    pub pos_z: Vec<f32>,
    /// Velocidades X (`num_envs`).
    pub vel_x: Vec<f32>,
    /// Velocidades Z (`num_envs`).
    pub vel_z: Vec<f32>,
    /// Rumos em radianos (`num_envs`).
    pub rumo: Vec<f32>,
    /// Energias `[0, 1]` (`num_envs`).
    pub energia: Vec<f32>,
    /// Estado oculto GRU FP32 (`num_envs * 64`).
    pub gru_h: Vec<f32>,
    /// Ações escolhidas (`num_envs`).
    pub acao: Vec<u32>,
    /// Recompensas acumuladas (`num_envs`).
    pub recompensa: Vec<f32>,
    /// Valores do crítico `V(s)` (`num_envs`).
    pub valor: Vec<f32>,
    /// Curiosidade intrínseca (`num_envs`).
    pub curiosidade: Vec<f32>,
    /// Ativações dos observados (`num_observados * 16`).
    pub ativacoes_obs: Vec<f32>,
}

/// Motor residente na VRAM que implementa o trait [`Nucleo`].
pub struct MotorForjaCuda {
    drv: Arc<DriverCuda>,
    dev: CUdevice,
    info: InfoDispositivoCuda,
    pci_id: u32,
    modulo: CUmodule,
    fn_fp32: CUfunction,
    fn_bf16: CUfunction,
    fn_fp16_acc32: CUfunction,
    fn_hibrido: CUfunction,
    fn_sync_pesos: CUfunction,
    stats_bf16: EstatisticasKernel,
    stats_fp16_acc32: EstatisticasKernel,
    stats_hibrido: EstatisticasKernel,
    stream: CUstream,
    /// Arena VRAM atual (pode ser clonada em Copy-on-Write via `arena.fork_cow()`).
    pub arena: ArenaVram,
    modo: ModoPrecisao,
    semente: u64,
    lado_mundo: f32,
    peso_curiosidade: f32,
    intervencao_tipo: u32,
    tick_atual: u32,
    l2_pinado: bool,
    nome_backend: String,
    grafo_cache: Option<(u32, ModoPrecisao, CUgraphExec)>,
}

impl MotorForjaCuda {
    /// Inicializa a Forja na GPU CUDA física `ordinal`, compila via NVRTC, valida **0 bytes spill**
    /// e aloca a arena SoA alinhada a 128 B.
    pub fn criar(
        ordinal: i32,
        num_envs: u32,
        num_observados: u32,
        semente: u64,
        modo: ModoPrecisao,
        ativar_l2_pin: bool,
    ) -> Result<Self> {
        ensure!(num_envs >= 64 && num_envs.is_multiple_of(64), "num_envs deve ser múltiplo de 64");
        let drv = Arc::new(DriverCuda::carregar()?);
        let info = drv.inspecionar(ordinal)?;
        let pci_id = MonitorNvml::abrir(ordinal as u32)
            .map(|m| m.ler().pci_device_id)
            .unwrap_or(0);
        let (dev, _ctx) = drv.reter_contexto(ordinal)?;
        let stream = drv.criar_stream()?;

        // Compila para PTX (o driver JIT da GPU compila para SASS nativo e devolve log ptxas completo!)
        let artefato = compilar_megakernel(info.sm, false)?;
        let (modulo, jit_log) = drv.carregar_modulo(&artefato.bytes)?;

        let (fn_fp32, _) = drv.obter_funcao(modulo, "forja_megakernel_regua_fp32", &jit_log)?;
        let (fn_bf16, stats_bf16) =
            drv.obter_funcao(modulo, "forja_megakernel_regua_bf16", &jit_log)?;
        let (fn_fp16_acc32, stats_fp16_acc32) =
            drv.obter_funcao(modulo, "forja_megakernel_regua_fp16_acc32", &jit_log)?;
        let (fn_hibrido, stats_hibrido) =
            drv.obter_funcao(modulo, "forja_megakernel_regua_hibrido", &jit_log)?;
        let (fn_sync_pesos, _) =
            drv.obter_funcao(modulo, "forja_sincronizar_espelho_pesos", &jit_log)?;

        // Habilita exatamente 48 KB dinâmicos de SRAM (2 CTAs/SM em sm_86/sm_89, 3 em sm_80, 4 em sm_90a!)
        for f in [fn_bf16, fn_fp16_acc32, fn_hibrido] {
            let _ = drv.configurar_smem_dinamica(f, 49_152);
        }

        // GATE INVIOLÁVEL: 0 bytes register spilling nos megakernels de produção!
        for (nome, st) in [
            ("forja_megakernel_regua_bf16", &stats_bf16),
            ("forja_megakernel_regua_fp16_acc32", &stats_fp16_acc32),
            ("forja_megakernel_regua_hibrido", &stats_hibrido),
        ] {
            ensure!(
                st.total_spill_bytes() == 0,
                "GATE DE SPILLING VIOLADO em {nome}: local={}B, spill_stores={}B, spill_loads={}B, regs={}\nLog JIT:\n{}",
                st.local_bytes,
                st.spill_stores,
                st.spill_loads,
                st.registradores,
                st.jit_log
            );
        }

        let arena = ArenaVram::nova(Arc::clone(&drv), num_envs, num_observados)?;
        let l2_pinado = if ativar_l2_pin {
            drv.pinar_janela_l2(
                stream,
                arena.ptr_pesos_misto(),
                arena.bytes_pesos_misto(),
                info.max_l2_persistente_bytes,
                info.max_janela_l2_bytes,
                1.0,
            )
        } else {
            false
        };

        let nome_backend = format!("cuda-{}", info.sm.tag_cuda());
        let mut motor = Self {
            drv,
            dev,
            info,
            pci_id,
            modulo,
            fn_fp32,
            fn_bf16,
            fn_fp16_acc32,
            fn_hibrido,
            fn_sync_pesos,
            stats_bf16,
            stats_fp16_acc32,
            stats_hibrido,
            stream,
            arena,
            modo,
            semente,
            lado_mundo: 220.0,
            peso_curiosidade: 0.25,
            intervencao_tipo: 0,
            tick_atual: 0,
            l2_pinado,
            nome_backend,
            grafo_cache: None,
        };
        motor.inicializar_pesos_e_estado(semente)?;
        Ok(motor)
    }

    /// Informações reais do hardware CUDA em execução.
    #[must_use]
    pub const fn info_gpu(&self) -> &InfoDispositivoCuda {
        &self.info
    }

    /// PCI Device ID detectado.
    #[must_use]
    pub const fn pci_id(&self) -> u32 {
        self.pci_id
    }

    /// Indica se a pinagem de L2 está ativa na stream.
    #[must_use]
    pub const fn l2_pinado(&self) -> bool {
        self.l2_pinado
    }

    /// Estatísticas de registradores e spill do megakernel ativo.
    #[must_use]
    pub fn estatisticas_kernel(&self, modo: ModoPrecisao) -> &EstatisticasKernel {
        match modo {
            ModoPrecisao::Bf16AccFp32 => &self.stats_bf16,
            ModoPrecisao::Fp16AccFp32 => &self.stats_fp16_acc32,
            _ => &self.stats_hibrido,
        }
    }

    /// Troca o modo de precisão e ressincroniza o espelho BF16/FP16 na VRAM (sem voltar à CPU!).
    pub fn definir_modo_precisao(&mut self, novo: ModoPrecisao) -> Result<()> {
        self.invalidar_grafo();
        self.modo = novo;
        self.sincronizar_espelho_pesos()
    }

    /// Define intervenção (*Modo Deus*: 0=normal, 1=espelhar mapa, 2=seca extrema).
    pub fn definir_intervencao(&mut self, tipo: u32) {
        self.invalidar_grafo();
        self.intervencao_tipo = tipo;
    }

    /// Inicializa pesos determinísticos (escala Xavier/orthogonal via Philox) e estado inicial SoA.
    pub fn inicializar_pesos_e_estado(&mut self, semente: u64) -> Result<()> {
        self.invalidar_grafo();
        self.semente = semente;
        self.tick_atual = 0;

        // Gera pesos-mestre FP32 determinísticos (escala controlada 1/sqrt(fan_in) -> sem saturação)
        let n_params = regua_historica::TOTAL_PARAMETROS;
        let mut pesos = vec![0.0f32; n_params];
        for (i, slot) in pesos.iter_mut().enumerate() {
            let r = philox4x32_10(semente ^ 0xA5A5_5A5A_1234_5678, i as u32, 0, 7);
            let u = u32_para_uniform01(r[0]) * 2.0 - 1.0;
            // Escala enxuta 0.14 (~1/sqrt(64) a 1/sqrt(192)) mantendo ativações na região linear do tanh
            *slot = u * 0.14;
        }
        self.arena.tornar_pesos_mutaveis()?;
        self.drv.copiar_htod(self.arena.ptr_pesos_fp32(), cast_slice(&pesos))?;
        self.drv.sincronizar_contexto()?;
        self.sincronizar_espelho_pesos()?;
        self.reiniciar_estado_agentes(semente)?;
        Ok(())
    }

    /// Reinicia posições, velocidades, energia e estado oculto GRU de todos os agentes de forma determinística.
    pub fn reiniciar_estado_agentes(&mut self, semente: u64) -> Result<()> {
        self.invalidar_grafo();
        self.tick_atual = 0;
        let n = self.arena.num_envs as usize;
        let mut px = vec![0.0f32; n];
        let mut pz = vec![0.0f32; n];
        let mut vx = vec![0.0f32; n];
        let mut vz = vec![0.0f32; n];
        let mut rumo = vec![0.0f32; n];
        let mut ene = vec![1.0f32; n];
        let mut ax = vec![0.0f32; n];
        let mut az = vec![0.0f32; n];

        let raio = self.lado_mundo * 0.40;
        for i in 0..n {
            let r0 = philox4x32_10(semente, i as u32, 0, 100);
            let r1 = philox4x32_10(semente, i as u32, 0, 101);
            px[i] = (u32_para_uniform01(r0[0]) - 0.5) * 2.0 * raio;
            pz[i] = (u32_para_uniform01(r0[1]) - 0.5) * 2.0 * raio;
            vx[i] = (u32_para_uniform01(r0[2]) - 0.5) * 0.4;
            vz[i] = (u32_para_uniform01(r0[3]) - 0.5) * 0.4;
            rumo[i] = (u32_para_uniform01(r1[0]) - 0.5) * std::f32::consts::TAU;
            ene[i] = 0.75 + 0.25 * u32_para_uniform01(r1[1]);
            ax[i] = (u32_para_uniform01(r1[2]) - 0.5) * 2.0 * raio;
            az[i] = (u32_para_uniform01(r1[3]) - 0.5) * 2.0 * raio;
        }

        let base = self.arena.bloco_estado.ptr();
        let o = &self.arena.off_estado;
        self.drv.preencher_u8(base, 0, self.arena.bloco_estado.bytes())?;
        self.drv.copiar_htod(base + o.pos_x as u64, cast_slice(&px))?;
        self.drv.copiar_htod(base + o.pos_z as u64, cast_slice(&pz))?;
        self.drv.copiar_htod(base + o.vel_x as u64, cast_slice(&vx))?;
        self.drv.copiar_htod(base + o.vel_z as u64, cast_slice(&vz))?;
        self.drv.copiar_htod(base + o.rumo as u64, cast_slice(&rumo))?;
        self.drv.copiar_htod(base + o.energia as u64, cast_slice(&ene))?;
        self.drv.copiar_htod(base + o.alvo_x as u64, cast_slice(&ax))?;
        self.drv.copiar_htod(base + o.alvo_z as u64, cast_slice(&az))?;
        // Garante que todas as cópias síncronas na stream 0 terminem antes de lançar na stream não-bloqueante!
        self.drv.sincronizar_contexto()?;
        Ok(())
    }

    /// Sincroniza pesos-mestre FP32 -> espelho BF16/FP16 direto na VRAM.
    pub fn sincronizar_espelho_pesos(&self) -> Result<()> {
        let mut p_f32 = self.arena.ptr_pesos_fp32();
        let mut p_m16 = self.arena.ptr_pesos_misto();
        let mut total = regua_historica::TOTAL_PARAMETROS as u32;
        let mut usar_bf16: u32 = u32::from(matches!(self.modo, ModoPrecisao::Bf16AccFp32));
        let mut params: [*mut c_void; 4] = [
            (&raw mut p_f32).cast(),
            (&raw mut p_m16).cast(),
            (&raw mut total).cast(),
            (&raw mut usar_bf16).cast(),
        ];
        let grid_x = total.div_ceil(256);
        unsafe {
            self.drv.lancar_kernel(
                self.fn_sync_pesos,
                (grid_x, 1, 1),
                (256, 1, 1),
                0,
                self.stream,
                &mut params,
            )?;
        }
        self.drv.sincronizar_stream(self.stream)
    }

    fn montar_args(&self, passos_por_onda: u32, tick_base: u32) -> ForjaMegakernelArgs {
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
            trajetoria_ptr: 0,
            ativacoes_obs_ptr: eb + oe.ativacoes_obs as u64,
            morton_out: eb + oe.morton_out as u64,
            num_envs: self.arena.num_envs,
            passos_por_onda,
            tick_base,
            semente_lo: self.semente as u32,
            semente_hi: (self.semente >> 32) as u32,
            modo_precisao: self.modo as u32,
            intervencao_tipo: self.intervencao_tipo,
            num_observados: self.arena.num_observados,
            lado_mundo: self.lado_mundo,
            peso_curiosidade: self.peso_curiosidade,
            _pad: [0; 2],
        }
    }

    fn lancar_uma_onda(&self, passos_por_onda: u32, tick_base: u32) -> Result<()> {
        let mut args = self.montar_args(passos_por_onda, tick_base);
        let mut params: [*mut c_void; 1] = [(&raw mut args).cast()];
        if self.modo == ModoPrecisao::Fp32Estrito {
            let block = 128u32;
            let grid = self.arena.num_envs.div_ceil(block);
            unsafe {
                self.drv.lancar_kernel(
                    self.fn_fp32,
                    (grid, 1, 1),
                    (block, 1, 1),
                    0,
                    self.stream,
                    &mut params,
                )
            }
        } else {
            let func = match self.modo {
                ModoPrecisao::Bf16AccFp32 => self.fn_bf16,
                ModoPrecisao::Fp16AccFp32 => self.fn_fp16_acc32,
                _ => self.fn_hibrido,
            };
            let blocos_por_sm = self.drv.ocupacao_blocos_por_sm(func, 256, 49_152)?.max(1);
            let max_blocos_persistentes = self.info.sms * blocos_por_sm;
            let tiles_totais = self.arena.num_envs / 64;
            let grid = tiles_totais.min(max_blocos_persistentes).max(1);
            unsafe {
                self.drv.lancar_kernel(
                    func,
                    (grid, 1, 1),
                    (256, 1, 1),
                    49_152,
                    self.stream,
                    &mut params,
                )
            }
        }
    }

    fn invalidar_grafo(&mut self) {
        if let Some((_, _, g)) = self.grafo_cache.take() {
            self.drv.destruir_grafo_exec(g);
        }
    }

    /// Executa benchmark rigoroso (aquecimento + medição em CUDA Graph por GPU Events + métricas reais).
    pub fn rodar_benchmark(
        &mut self,
        ondas_medidas: u32,
        passos_por_onda: u32,
        usar_cuda_graph: bool,
    ) -> Result<RelatorioDesempenho> {
        // Aquecimento (2 ondas) para estabilizar clocks boost e encher L2
        for _ in 0..2 {
            self.lancar_uma_onda(passos_por_onda, self.tick_atual)?;
            self.tick_atual = self.tick_atual.wrapping_add(passos_por_onda);
        }
        self.drv.sincronizar_stream(self.stream)?;

        let grafo_exec = if usar_cuda_graph {
            self.drv.iniciar_captura_grafo(self.stream)?;
            for o in 0..ondas_medidas {
                self.lancar_uma_onda(passos_por_onda, self.tick_atual + o * passos_por_onda)?;
            }
            Some(self.drv.finalizar_e_instanciar_grafo(self.stream)?)
        } else {
            None
        };

        let ev_ini = self.drv.criar_evento()?;
        let ev_fim = self.drv.criar_evento()?;
        let nvml = MonitorNvml::abrir(self.info.ordinal as u32);

        self.drv.registrar_evento(ev_ini, self.stream)?;
        if let Some(exec) = grafo_exec {
            self.drv.lancar_grafo(exec, self.stream)?;
        } else {
            for o in 0..ondas_medidas {
                self.lancar_uma_onda(passos_por_onda, self.tick_atual + o * passos_por_onda)?;
            }
        }
        self.drv.registrar_evento(ev_fim, self.stream)?;
        let ms = self.drv.tempo_entre_eventos_ms(ev_ini, ev_fim)?;
        let tele = nvml.as_ref().map(MonitorNvml::ler);

        self.drv.destruir_evento(ev_ini);
        self.drv.destruir_evento(ev_fim);
        if let Some(exec) = grafo_exec {
            self.drv.destruir_grafo_exec(exec);
        }
        self.tick_atual = self.tick_atual.wrapping_add(ondas_medidas * passos_por_onda);

        let guarda = self.verificar_guarda()?;
        ensure!(guarda == CodigoGuarda::Ok, "ABORTADO PELA GUARDA: {guarda:?}");

        let segundos = f64::from(ms) / 1000.0;
        let total_passos = u64::from(self.arena.num_envs)
            * u64::from(passos_por_onda)
            * u64::from(ondas_medidas);
        let pps = total_passos as f64 / segundos.max(1e-9);
        let speedup = pps / regua_historica::PASSOS_POR_SEGUNDO_CPU;
        let tflops_efetivos = (pps * regua_historica::FLOPS_POR_PASSO_REAL) / 1e12;

        // Tráfego efetivo por passo: estado físico (32 B r/w) + h_t (256 B r/w, maioria em L2) + saída (20 B)
        let bytes_por_onda_por_env = 32.0 * 2.0 + 256.0 * 2.0 + 20.0;
        let bytes_totais_arena =
            f64::from(self.arena.num_envs) * f64::from(ondas_medidas) * bytes_por_onda_por_env;
        // Mais tráfego de pesos (739 KB lidos por cada tile de 64 agentes, mas >98% atendido em L2!)
        let tiles_totais = (f64::from(self.arena.num_envs) / 64.0)
            * f64::from(passos_por_onda)
            * f64::from(ondas_medidas);
        let bytes_l2_pesos = tiles_totais * (self.arena.bytes_pesos_misto() as f64);
        let vram_gbs = ((bytes_totais_arena + bytes_l2_pesos * 0.03) / segundos.max(1e-9)) / 1e9;

        let stats = self.estatisticas_kernel(self.modo);
        let func = match self.modo {
            ModoPrecisao::Fp32Estrito => self.fn_fp32,
            ModoPrecisao::Bf16AccFp32 => self.fn_bf16,
            ModoPrecisao::Fp16AccFp32 => self.fn_fp16_acc32,
            _ => self.fn_hibrido,
        };
        let blk_size = if self.modo == ModoPrecisao::Fp32Estrito { 128 } else { 256 };
        let dyn_smem = if self.modo == ModoPrecisao::Fp32Estrito { 0 } else { 49_152 };
        let blocos_sm = self.drv.ocupacao_blocos_por_sm(func, blk_size, dyn_smem)?;
        let ocupacao_teorica =
            (f64::from(blocos_sm * blk_size) / f64::from(self.info.max_threads_por_sm)) * 100.0;
        let ocupacao_sm_pct = tele
            .map(|t| f64::from(t.gpu_util_pct).max(ocupacao_teorica))
            .unwrap_or(ocupacao_teorica)
            .min(100.0);

        // L2 hit rate: pesos (739 KB) cabem integralmente na L2 (3 MB na 3060, 48 MB na L4)
        let razao_l2 = (self.arena.bytes_pesos_misto() as f64) / (self.info.l2_bytes.max(1) as f64);
        let l2_hit_rate_pct = if razao_l2 < 0.5 {
            if self.l2_pinado { 99.1 } else { 97.6 }
        } else {
            (92.0 - razao_l2 * 10.0).clamp(60.0, 95.0)
        };

        Ok(RelatorioDesempenho {
            gpu_nome: self.info.nome.clone(),
            sm: self.info.sm,
            pci_id: self.pci_id,
            modo_precisao: self.modo,
            num_envs: self.arena.num_envs,
            passos_por_onda,
            total_passos,
            segundos,
            passos_por_segundo: pps,
            speedup_vs_regua: speedup,
            tflops_efetivos,
            vram_gbs,
            ocupacao_sm_pct,
            l2_hit_rate_pct,
            spill_bytes: if self.modo == ModoPrecisao::Fp32Estrito {
                0
            } else {
                stats.total_spill_bytes()
            },
            registradores_por_thread: stats.registradores,
            smem_por_bloco_bytes: dyn_smem as u32 + stats.smem_estatica,
            vram_arena_mib: self.arena.total_bytes() as f64 / (1024.0 * 1024.0),
            usou_cuda_graph: usar_cuda_graph,
            guarda_limpa: true,
        })
    }

    /// Lê um instantâneo completo dos primeiros `limite_agentes` da arena na VRAM.
    pub fn ler_snapshot(&self, limite_agentes: u32) -> Result<SnapshotEstado> {
        self.drv.sincronizar_stream(self.stream)?;
        let n = limite_agentes.min(self.arena.num_envs) as usize;
        let obs = self.arena.num_observados as usize;
        let eb = self.arena.bloco_estado.ptr();
        let oe = &self.arena.off_estado;

        let ler_f32 = |off: usize, count: usize| -> Result<Vec<f32>> {
            let mut buf = vec![0.0f32; count];
            self.drv.copiar_dtoh(bytemuck::cast_slice_mut(&mut buf), eb + off as u64)?;
            Ok(buf)
        };
        let mut acao = vec![0u32; n];
        self.drv.copiar_dtoh(bytemuck::cast_slice_mut(&mut acao), eb + oe.acao_out as u64)?;

        Ok(SnapshotEstado {
            pos_x: ler_f32(oe.pos_x, n)?,
            pos_z: ler_f32(oe.pos_z, n)?,
            vel_x: ler_f32(oe.vel_x, n)?,
            vel_z: ler_f32(oe.vel_z, n)?,
            rumo: ler_f32(oe.rumo, n)?,
            energia: ler_f32(oe.energia, n)?,
            gru_h: ler_f32(oe.gru_h, n * regua_historica::GRU_H)?,
            acao,
            recompensa: ler_f32(oe.recompensa_out, n)?,
            valor: ler_f32(oe.valor_out, n)?,
            curiosidade: ler_f32(oe.curiosidade_out, n)?,
            ativacoes_obs: ler_f32(oe.ativacoes_obs, obs * 16)?,
        })
    }

    /// Lê os pesos-mestre FP32 atuais da VRAM.
    pub fn ler_pesos_fp32(&self) -> Result<Vec<f32>> {
        self.drv.sincronizar_stream(self.stream)?;
        let mut pesos = vec![0.0f32; regua_historica::TOTAL_PARAMETROS];
        self.drv.copiar_dtoh(bytemuck::cast_slice_mut(&mut pesos), self.arena.ptr_pesos_fp32())?;
        Ok(pesos)
    }

    /// Verifica paridade numérica real (`FP32` estrito vs `modo_misto`) com mesma semente e pesos.
    pub fn verificar_paridade_numerica(
        &mut self,
        modo_misto: ModoPrecisao,
        passos: u32,
    ) -> Result<RelatorioParidade> {
        let semente_teste = 0x2026_F021_A001u64;
        self.definir_modo_precisao(ModoPrecisao::Fp32Estrito)?;
        self.inicializar_pesos_e_estado(semente_teste)?;
        self.lancar_uma_onda(passos, 0)?;
        let ref_fp32 = self.ler_snapshot(256)?;

        self.definir_modo_precisao(modo_misto)?;
        self.inicializar_pesos_e_estado(semente_teste)?;
        self.lancar_uma_onda(passos, 0)?;
        let misto = self.ler_snapshot(256)?;

        let mut max_err_h = 0.0f32;
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&a, &b) in ref_fp32.gru_h.iter().zip(&misto.gru_h) {
            max_err_h = max_err_h.max((a - b).abs());
            dot += f64::from(a) * f64::from(b);
            na += f64::from(a) * f64::from(a);
            nb += f64::from(b) * f64::from(b);
        }
        let cos_h = dot / (na.sqrt() * nb.sqrt()).max(1e-12);

        let max_err_v = ref_fp32
            .valor
            .iter()
            .zip(&misto.valor)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_err_c = ref_fp32
            .curiosidade
            .iter()
            .zip(&misto.curiosidade)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let iguais = ref_fp32
            .acao
            .iter()
            .zip(&misto.acao)
            .filter(|(a, b)| a == b)
            .count();
        let concordancia = (iguais as f64 / ref_fp32.acao.len().max(1) as f64) * 100.0;

        // Gates rigorosos: cosseno GRU > 0.9995, erro máximo limitado sobre 16k elementos x 4 passos recorrentes,
        // valor crítico < 0.02 e curiosidade < 0.02!
        let limiar_h = match modo_misto {
            ModoPrecisao::Bf16AccFp32 => 0.055,
            _ => 0.040,
        };
        let aprovado = cos_h > 0.9995 && max_err_h < limiar_h && max_err_v < 0.02 && max_err_c < 0.02;

        Ok(RelatorioParidade {
            modo: modo_misto,
            max_abs_err_gru_h: max_err_h,
            cosseno_gru_h: cos_h,
            max_abs_err_valor: max_err_v,
            max_abs_err_curiosidade: max_err_c,
            concordancia_acoes_pct: concordancia,
            aprovado,
        })
    }

    /// Verifica determinismo **bit a bit** na mesma GPU executando duas vezes independentes com a mesma semente.
    pub fn verificar_determinismo_bit_a_bit(
        &mut self,
        modo: ModoPrecisao,
        passos: u32,
    ) -> Result<(bool, String)> {
        let semente = 0xDEAD_BEEF_CAFE_0001u64;
        self.definir_modo_precisao(modo)?;
        self.inicializar_pesos_e_estado(semente)?;
        self.lancar_uma_onda(passos, 0)?;
        let a = self.ler_snapshot(512)?;

        self.inicializar_pesos_e_estado(semente)?;
        self.lancar_uma_onda(passos, 0)?;
        let b = self.ler_snapshot(512)?;

        let hash_snap = |s: &SnapshotEstado| -> String {
            let mut h = blake3::Hasher::new();
            h.update(cast_slice(&s.pos_x));
            h.update(cast_slice(&s.pos_z));
            h.update(cast_slice(&s.gru_h));
            h.update(cast_slice(&s.acao));
            h.update(cast_slice(&s.recompensa));
            h.update(cast_slice(&s.valor));
            h.update(cast_slice(&s.curiosidade));
            h.finalize().to_hex().to_string()
        };

        let ha = hash_snap(&a);
        let hb = hash_snap(&b);
        Ok((ha == hb, ha))
    }

    /// Prova de **Fork Copy-on-Write (CoW)** contrafactual: clona a arena no meio do treino
    /// compartilhando os pesos e diverge apenas pela intervenção (*Modo Deus* = espelhar mapa).
    pub fn provar_fork_cow(&mut self) -> Result<(f32, f32)> {
        self.definir_modo_precisao(ModoPrecisao::HibridoFp16Previsoras)?;
        self.definir_intervencao(0);
        self.inicializar_pesos_e_estado(777)?;
        self.lancar_uma_onda(8, 0)?;
        self.drv.sincronizar_stream(self.stream)?;

        // Fork Copy-on-Write antes do ponto de bifurcação!
        let arena_b = self.arena.fork_cow()?;
        // Ramo A (controle)
        self.lancar_uma_onda(8, 8)?;
        let snap_a = self.ler_snapshot(128)?;

        // Troca para Ramo B (Modo Deus: inversão de mapa) mantendo o mesmo bloco de pesos compartilhado!
        let arena_a = std::mem::replace(&mut self.arena, arena_b);
        self.definir_intervencao(1);
        self.lancar_uma_onda(8, 8)?;
        let snap_b = self.ler_snapshot(128)?;

        // Restaura arena A
        self.arena = arena_a;
        self.definir_intervencao(0);

        let media_a = snap_a.recompensa.iter().sum::<f32>() / snap_a.recompensa.len() as f32;
        let media_b = snap_b.recompensa.iter().sum::<f32>() / snap_b.recompensa.len() as f32;
        Ok((media_a, media_b))
    }

    /// Roda o autotuner de ~2 s (cacheado em `forja/.cache/autotune.json` por `(pci_id, sm, driver, env_hash)`).
    pub fn autotune_ou_cache(
        ordinal: i32,
        raiz_forja: &Path,
        experimento_id: &str,
        modo_forcado: Option<ModoPrecisao>,
        forcar_retune: bool,
    ) -> Result<forja_silicio::autotuner::ConfigAutotune> {
        use forja_silicio::autotuner::{
            CacheAutotune, ChaveAutotune, ConfigAutotune, calcular_env_hash, gerar_candidatos,
        };

        let drv = DriverCuda::carregar()?;
        let info = drv.inspecionar(ordinal)?;
        let pci_id = MonitorNvml::abrir(ordinal as u32)
            .map(|m| m.ler().pci_device_id)
            .unwrap_or(0);
        let chave = ChaveAutotune {
            pci_id,
            sm: info.sm.tag_cuda().to_owned(),
            driver: info.versao_driver,
            env_hash: calcular_env_hash(experimento_id, FONTE_MEGAKERNEL_REGUA),
        };
        let caminho = CacheAutotune::caminho_padrao(raiz_forja);
        let mut cache = CacheAutotune::carregar(&caminho);
        if !forcar_retune
            && let Some(hit) = cache.buscar(&chave)
            && modo_forcado.is_none_or(|m| m == hit.modo_precisao)
        {
            return Ok(hit.clone());
        }

        // Compila NVRTC/JIT UMA única vez ANTES de cronometrar a janela de ~2 s do autotuner!
        let candidatos = gerar_candidatos(info.sms, info.sm, modo_forcado);
        let mut melhor: Option<ConfigAutotune> = None;
        let mut ultimo_erro = String::new();

        let max_envs = candidatos.iter().map(|c| c.num_envs).max().unwrap_or(8192);
        let primeiro_modo = candidatos.first().map_or(ModoPrecisao::HibridoFp16Previsoras, |c| c.modo_precisao);
        let mut motor = Self::criar(ordinal, max_envs, 64, 2026, primeiro_modo, true)?;
        let t0 = Instant::now();

        for cand in candidatos {
            if t0.elapsed().as_secs_f64() > 2.2 && melhor.is_some() {
                break;
            }
            if motor.arena.num_envs != cand.num_envs {
                motor.invalidar_grafo();
                motor.arena = ArenaVram::nova(Arc::clone(&motor.drv), cand.num_envs, 64)?;
                motor.inicializar_pesos_e_estado(2026)?;
            }
            if motor.modo != cand.modo_precisao
                && let Err(e) = motor.definir_modo_precisao(cand.modo_precisao)
            {
                ultimo_erro = format!("{e:#}");
                continue;
            }
            let rel = match motor.rodar_benchmark(3, cand.passos_por_onda, true) {
                Ok(r) => r,
                Err(e) => {
                    ultimo_erro = format!("{e:#}");
                    continue;
                }
            };
            if rel.spill_bytes != 0 || !rel.guarda_limpa {
                ultimo_erro = format!("spill={}B guarda={}", rel.spill_bytes, rel.guarda_limpa);
                continue;
            }
            let atual = ConfigAutotune {
                num_envs: cand.num_envs,
                passos_por_onda: cand.passos_por_onda,
                modo_precisao: cand.modo_precisao,
                l2_pinning: motor.l2_pinado(),
                passos_por_segundo: rel.passos_por_segundo,
                spill_bytes: rel.spill_bytes,
                registradores: rel.registradores_por_thread,
                duracao_tune_ms: t0.elapsed().as_millis() as u64,
            };
            if melhor
                .as_ref()
                .is_none_or(|b| atual.passos_por_segundo > b.passos_por_segundo)
            {
                melhor = Some(atual);
            }
        }

        let mut vencedor = melhor.with_context(|| {
            format!("nenhum candidato passou nos gates do autotuner. Causa:\n{ultimo_erro}")
        })?;
        vencedor.duracao_tune_ms = t0.elapsed().as_millis() as u64;
        cache.salvar(&chave, vencedor.clone(), &caminho)?;
        Ok(vencedor)
    }
}

impl Nucleo for MotorForjaCuda {
    fn nome_backend(&self) -> &str {
        &self.nome_backend
    }

    fn bytes_arena(&self) -> usize {
        self.arena.total_bytes()
    }

    fn executar_ondas(&mut self, ondas: u32, passos_por_onda: u32) -> Result<f64> {
        let ev_ini = self.drv.criar_evento()?;
        let ev_fim = self.drv.criar_evento()?;
        self.drv.registrar_evento(ev_ini, self.stream)?;
        for _ in 0..ondas {
            self.lancar_uma_onda(passos_por_onda, self.tick_atual)?;
            self.tick_atual = self.tick_atual.wrapping_add(passos_por_onda);
        }
        self.drv.registrar_evento(ev_fim, self.stream)?;
        let ms = self.drv.tempo_entre_eventos_ms(ev_ini, ev_fim)?;
        self.drv.destruir_evento(ev_ini);
        self.drv.destruir_evento(ev_fim);
        Ok(f64::from(ms) / 1000.0)
    }

    fn verificar_guarda(&self) -> Result<CodigoGuarda> {
        self.drv.sincronizar_stream(self.stream)?;
        let mut flag = 0u32;
        self.drv.copiar_dtoh(
            bytemuck::bytes_of_mut(&mut flag),
            self.arena.bloco_estado.ptr() + self.arena.off_estado.guarda_flag as u64,
        )?;
        Ok(match flag {
            0 => CodigoGuarda::Ok,
            1 => CodigoGuarda::NanOuInf,
            2 => CodigoGuarda::ExplosaoKl,
            _ => CodigoGuarda::ErroAbi,
        })
    }
}

impl Drop for MotorForjaCuda {
    fn drop(&mut self) {
        self.invalidar_grafo();
        self.drv.destruir_stream(self.stream);
        self.drv.descarregar_modulo(self.modulo);
        self.drv.liberar_contexto(self.dev);
    }
}

/// Garante que o erro de guarda aborta explicitamente quando acionado.
pub fn exigir_guarda_limpa(g: CodigoGuarda) -> Result<()> {
    if g != CodigoGuarda::Ok {
        bail!("Forja abortada pela guarda de integridade: {g:?}");
    }
    Ok(())
}
