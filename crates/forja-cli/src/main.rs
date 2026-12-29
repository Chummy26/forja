//! CLI oficial da **Forja** (`forja --bench`, `--gpu`, `--planejar`, `--verificar`, `--gravar`).

use std::path::{Path, PathBuf};

use anyhow::{Result, bail, ensure};
use clap::Parser;
use forja_abi::{ArquiteturaSm, Experimento, ModoPrecisao, Otimizador, RelatorioDesempenho, regua_historica};
use forja_experimento::ReguaHistorica;
use forja_gravacao::simular_e_gravar_cronista;
use forja_nucleo::checkpoint::{CabecalhoCheckpoint, CheckpointForja};
use forja_nucleo::comparacao::{ExecutorComparacaoCuda, formatar_tabela_comparacao};
use forja_nucleo::motor::{
    MotorForjaCuda, compilar_megakernel, validar_compilacao_kernels_auxiliares,
};
use forja_nucleo::ocean::{AmbienteOcean, ConfigTreinoOcean, TreinadorOceanCuda};
use forja_nucleo::treino::{ConfigTreinoPpo, RelatorioBenchTreino, TreinadorPpoCuda};
use forja_nucleo::wgpu_rascunho::inspecionar_wgpu;
use forja_protein::OtimizadorProtein;
use forja_protein::config_ini::ConfigIniForja;
use forja_silicio::autotuner::{CacheAutotune, ChaveAutotune, calcular_env_hash};
use forja_silicio::planejador::{formatar_tabela_plano, planejar_frota};
use forja_silicio::resolver_alvo_gpu;

#[derive(Debug, Parser)]
#[command(
    name = "forja",
    about = "Forja — Universal GPU-resident massive simulation & RL training engine (Rust 2024 + CUDA/PTX)"
)]
struct Args {
    /// GPU alvo: `auto` (detecção real), `wgpu` (rascunho portátil) ou uma SKU do catálogo (`rtx-3060`, `l4`, `h100-sxm`, `rtx-5090`, `b200`, ...).
    #[arg(long, default_value = "auto")]
    gpu: String,

    /// Índice ordinal da GPU local quando múltiplas placas estão instaladas.
    #[arg(long, default_value_t = 0)]
    ordinal: i32,

    /// Executa o benchmark de rollout persistente + ciclo completo de treino (baseline CPU 180k passos/s, ~741 kFLOPs/passo).
    #[arg(long)]
    bench: bool,

    /// Ranqueia todas as 23 SKUs por $/hora ÷ passos/s e recomenda quando dividir em 2+ GPUs.
    #[arg(long)]
    planejar: bool,

    /// Executa a suíte completa de provas: (a) 100x+ real, (b) paridade FP32 vs mista, (c) determinismo bit a bit + CoW + checkpoint, (d) gravação Cronista.
    #[arg(long)]
    verificar: bool,

    /// Executa apenas a verificação matemática de gradientes TBPTT/PPO/Previsoras (Tensor Core vs Diferenças Finitas FP32).
    #[arg(long)]
    gradcheck: bool,

    /// Executa a suíte controlada de comparação direta contra PuffeRL, Madrona Engine e Craftax / PureJaxRL.
    #[arg(long)]
    comparar: bool,

    /// Executa treino real ponta-a-ponta até a recompensa subir de verdade (`--env regua|breakout|cartpole|squared`).
    #[arg(long)]
    treinar: bool,

    /// Ambiente para `--treinar` / `--sweep`: `regua` (GRU H=64 + 4x Curiosidade), `breakout`, `cartpole` ou `squared` (Ocean GPU + MinGRU).
    #[arg(long, default_value = "regua")]
    env: String,

    /// Otimizador para ambientes Ocean/MinGRU: `muon` (Newton-Schulz FP32) ou `adamw`.
    #[arg(long, default_value = "muon")]
    opt: String,

    /// Ativa V-trace (`puff_advantage` com `rho_clip`/`c_clip`) no treino.
    #[arg(long)]
    vtrace: bool,

    /// Carrega configuração `.ini` compatível com PufferLib 5.0 (ex.: `configs/breakout.ini`).
    #[arg(long)]
    config: Option<PathBuf>,

    /// Executa auto-tuning Bayesiano **Protein** (Matérn-3/2 GP + Pareto) sobre corridas reais de treino GPU!
    #[arg(long)]
    sweep: bool,

    /// Número de corridas avaliadas pelo `--sweep` (Protein).
    #[arg(long, default_value_t = 8)]
    runs: usize,

    /// Quantidade de atualizações PPO no modo `--treinar` / `--sweep`.
    #[arg(long, default_value_t = 120)]
    atualizacoes: u32,

    /// Simula na GPU e exporta gravação nativa do Cronista nesta pasta (16 B/agente/tick + 20 B/corpo/tick + Rede).
    #[arg(long)]
    gravar: Option<PathBuf>,

    /// Modo de precisão forçado: `auto`, `fp32`, `bf16`, `fp16-acc32`, `hibrido`.
    #[arg(long, default_value = "auto")]
    precisao: String,

    /// Quantidade de ambientes paralelos (múltiplo de 64; 0 = decidido pelo autotuner).
    #[arg(long, default_value_t = 0)]
    envs: u32,

    /// Passos fundidos por onda do megakernel persistente (0 = decidido pelo autotuner).
    #[arg(long, default_value_t = 0)]
    passos: u32,

    /// Quantidade de ondas capturadas no CUDA Graph durante o benchmark.
    #[arg(long, default_value_t = 8)]
    ondas: u32,

    /// Força re-execução do autotuner de ~2 s ignorando o cache salvo.
    #[arg(long)]
    retune: bool,

    /// Alvo de passos usado no cálculo de tempo e recomendação multi-GPU do `--planejar` (padrão: 1B passos).
    #[arg(long, default_value_t = 1_000_000_000)]
    alvo_passos: u64,

    /// Quantidade de agentes gravados ao usar `--gravar`.
    #[arg(long, default_value_t = 1024)]
    agentes: usize,

    /// Quantidade de ticks gravados ao usar `--gravar`.
    #[arg(long, default_value_t = 120)]
    ticks: usize,

    /// Emite relatório em JSON além da tabela humana.
    #[arg(long)]
    json: bool,
}

fn raiz_forja() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
}

fn parse_precisao(s: &str) -> Result<Option<ModoPrecisao>> {
    match s.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(None),
        "fp32" => Ok(Some(ModoPrecisao::Fp32Estrito)),
        "bf16" | "bf16-fp32acc" => Ok(Some(ModoPrecisao::Bf16AccFp32)),
        "fp16" | "fp16-acc32" | "fp16-fp32acc" => Ok(Some(ModoPrecisao::Fp16AccFp32)),
        "hibrido" | "fast" | "fp16-prev" => Ok(Some(ModoPrecisao::HibridoFp16Previsoras)),
        outro => bail!("precisão desconhecida '{outro}'. Use: auto, fp32, bf16, fp16-acc32, hibrido"),
    }
}

fn imprimir_relatorio_bench(r: &RelatorioDesempenho) {
    let tempo_corrida_s = regua_historica::PASSOS_CORRIDA_COMPLETA as f64 / r.passos_por_segundo;
    let status_100x = if r.speedup_vs_regua >= 100.0 { "APROVADO (100x+)" } else { "ABAIXO DE 100x" };
    println!("\n=== FORJA --bench ({}) ===", r.modo_precisao.nome());
    println!("  GPU / SM         : {} ({}, PCI 0x{:08X})", r.gpu_nome, r.sm.tag_cuda(), r.pci_id);
    println!("  Configuração     : {} envs x {} passos/onda | Total {:.2}M passos em {:.3} s (CUDA Graph: {})",
        r.num_envs, r.passos_por_onda, r.total_passos as f64 / 1e6, r.segundos, r.usou_cuda_graph);
    println!("  Vazão REAL       : {:.2}M passos/s  -->  {:.1}x sobre baseline CPU (180k/s) [{}]",
        r.passos_por_segundo / 1e6, r.speedup_vs_regua, status_100x);
    println!("  Corrida 157,3M   : {:.2} s (baseline CPU 180k/s: ~14,6 min)", tempo_corrida_s);
    println!("  Cálculo Efetivo  : {:.2} TFLOP/s (carga real {:.2} kFLOPs/passo >= 736 kFLOPs/passo)",
        r.tflops_efetivos, regua_historica::FLOPS_POR_PASSO_REAL / 1e3);
    println!("  Memória / Cache  : {:.1} GB/s VRAM efetivos | L2 hit {:.1}% (est. analítica, não ncu) | Arena {:.2} MiB",
        r.vram_gbs, r.l2_hit_rate_pct, r.vram_arena_mib);
    println!("  Silício / Spill  : SM ~{:.1}% | {} regs/thread | SRAM {} B/bloco | spill = {} B | guarda = {}",
        r.ocupacao_sm_pct, r.registradores_por_thread, r.smem_por_bloco_bytes, r.spill_bytes,
        if r.guarda_limpa { "OK" } else { "ERRO" });
}

fn imprimir_relatorio_bench_treino(r: &RelatorioBenchTreino) {
    let modo_prev = if r.previsoras_todas_epocas { "4 previsoras em todas as épocas" } else { "4 previsoras 1x/rollout" };
    println!("\n=== FORJA --bench CICLO COMPLETO (Rollout + GAE + {} épocas TBPTT/PPO + AdamW) ===", r.epocas_ppo);
    println!("  GPU / SM         : {} ({})", r.gpu_nome, r.sm_tag);
    println!("  Configuração     : {} envs x T={} ({}) | Total {:.2}M passos em {:.3} s",
        r.num_envs, r.horizonte, modo_prev, r.total_passos as f64 / 1e6, r.segundos);
    println!("  Vazão TREINO REAL: {:.2}M passos/s ({:.2} TFLOP/s | {:.2} MFLOPs/passo completos)",
        r.passos_por_segundo / 1e6, r.tflops_efetivos, r.flops_por_passo_treino / 1e6);
    println!("  Silício / Spill  : regs(tbptt={}, prev={}) | spill_max = {} B | VRAM {:.1} MiB | KL={:.5} | guarda = {}",
        r.regs_tbptt, r.regs_previsoras, r.spill_bytes_max, r.vram_total_mib, r.kl_media,
        if r.guarda_limpa { "OK" } else { "ERRO" });
}

fn main() -> Result<()> {
    let args = Args::parse();
    let raiz = raiz_forja();
    let exp = ReguaHistorica::default();
    let precisao_forcada = parse_precisao(&args.precisao)?;

    let alvo = resolver_alvo_gpu(&args.gpu, args.ordinal)?;
    println!("=== FORJA — Motor Universal de Simulação & Treino IA (Rust 2024 + CUDA/PTX) ===");
    println!("  Alvo selecionado : {} ({}, PCI 0x{:08X})", alvo.nome, alvo.sm.tag_cuda(), alvo.pci_id);
    if let Some(sku) = alvo.sku {
        println!("  Cubin dedicado   : {} | Estratégia: {}", sku.nome_cubin(), sku.estrategia_silicio);
    }

    if alvo.sm == ArquiteturaSm::WgpuRascunho {
        let info = inspecionar_wgpu()?;
        println!("  Backend rascunho : {} ({})", info.nome, info.backend);
        if args.planejar {
            let plano = planejar_frota(None, None, args.alvo_passos);
            println!("\n{}", formatar_tabela_plano(&plano, args.alvo_passos));
        }
        return Ok(());
    }

    // Modo cross-compile / planejamento para outra GPU antes de alugar
    if alvo.modo_planejamento {
        println!("  Modo             : CROSS-COMPILE / PLANEJAMENTO (GPU alvo não instalada localmente)");
        let art = compilar_megakernel(alvo.sm, true)?;
        println!(
            "  Compilação NVRTC : v{}.{} -> {} ({} bytes, cubin={})",
            art.versao_nvrtc.0,
            art.versao_nvrtc.1,
            art.tag_emitida,
            art.bytes.len(),
            art.eh_cubin
        );
        // Se houver medição local no cache de autotune, calibra `--planejar` com ela!
        let mut sku_local: Option<&str> = None;
        let mut pps_local: Option<f64> = None;
        if let Ok(local) = resolver_alvo_gpu("auto", args.ordinal)
            && let Some(info) = &local.dispositivo_local
        {
            let chave = ChaveAutotune {
                pci_id: local.pci_id,
                sm: info.sm.tag_cuda().to_owned(),
                driver: info.versao_driver,
                env_hash: calcular_env_hash(exp.id(), exp.fonte_cuda_passo()),
            };
            let cache = CacheAutotune::carregar(&CacheAutotune::caminho_padrao(&raiz));
            if let Some(hit) = cache.buscar(&chave) {
                sku_local = local.sku.map(|s| s.id);
                pps_local = Some(hit.passos_por_segundo);
            }
        }
        if args.planejar || (!args.bench && !args.verificar && args.gravar.is_none()) {
            let plano = planejar_frota(sku_local, pps_local, args.alvo_passos);
            println!("\n{}", formatar_tabela_plano(&plano, args.alvo_passos));
        }
        return Ok(());
    }

    // Execução local real em GPU CUDA física
    let info = alvo.dispositivo_local.as_ref().expect("dispositivo local presente");
    println!(
        "  Hardware real    : {} SMs | {:.1} GiB VRAM | {:.1} MiB L2 (persistente max {:.1} MiB) | driver {}.{}",
        info.sms,
        info.vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        info.l2_bytes as f64 / (1024.0 * 1024.0),
        info.max_l2_persistente_bytes as f64 / (1024.0 * 1024.0),
        info.versao_driver / 1000,
        (info.versao_driver % 1000) / 10,
    );

    let executar_bench = args.bench
        || args.verificar
        || (!args.planejar
            && !args.treinar
            && !args.sweep
            && !args.gradcheck
            && !args.comparar
            && args.gravar.is_none());
    let mut pps_medido: Option<f64> = None;

    if executar_bench {
        let cfg = MotorForjaCuda::autotune_ou_cache(
            args.ordinal,
            &raiz,
            exp.id(),
            precisao_forcada,
            args.retune,
        )?;
        let num_envs = if args.envs > 0 { args.envs } else { cfg.num_envs };
        let passos_onda = if args.passos > 0 { args.passos } else { cfg.passos_por_onda };
        let modo = precisao_forcada.unwrap_or(cfg.modo_precisao);

        println!(
            "  Autotuner (cache): {} envs | {} passos/onda | modo={} | L2_pin={} | spill={}B | tune={}ms",
            cfg.num_envs,
            cfg.passos_por_onda,
            cfg.modo_precisao.nome(),
            cfg.l2_pinning,
            cfg.spill_bytes,
            cfg.duracao_tune_ms
        );

        let mut motor = MotorForjaCuda::criar(
            args.ordinal,
            num_envs,
            64,
            2026,
            modo,
            cfg.l2_pinning,
        )?;

        let rel_principal = motor.rodar_benchmark(args.ondas, passos_onda, true)?;
        imprimir_relatorio_bench(&rel_principal);
        pps_medido = Some(rel_principal.passos_por_segundo);

        if args.json {
            println!("{}", serde_json::to_string_pretty(&rel_principal)?);
        }

        // Também mostra o modo BF16+FP32acc puro lado a lado quando o principal foi híbrido
        if modo == ModoPrecisao::HibridoFp16Previsoras {
            motor.definir_modo_precisao(ModoPrecisao::Bf16AccFp32)?;
            let rel_bf16 = motor.rodar_benchmark(args.ondas.min(4), passos_onda, true)?;
            imprimir_relatorio_bench(&rel_bf16);
            motor.definir_modo_precisao(modo)?;
        }

        // Mede também o CICLO COMPLETO DE TREINO (Rollout + GAE + 3 épocas TBPTT/PPO + AdamW)!
        let cfg_tr_full = ConfigTreinoPpo {
            num_envs: if args.envs > 0 { args.envs } else { 4096 },
            horizonte: 16,
            epocas_ppo: 3,
            previsoras_todas_epocas: true,
            ..ConfigTreinoPpo::default()
        };
        let rel_treino_full = TreinadorPpoCuda::rodar_benchmark_ciclo_completo(args.ordinal, cfg_tr_full, 6)?;
        imprimir_relatorio_bench_treino(&rel_treino_full);

        let cfg_tr_padrao = ConfigTreinoPpo { previsoras_todas_epocas: false, ..cfg_tr_full };
        let rel_treino_padrao = TreinadorPpoCuda::rodar_benchmark_ciclo_completo(args.ordinal, cfg_tr_padrao, 6)?;
        imprimir_relatorio_bench_treino(&rel_treino_padrao);

        if args.verificar {
            println!("\n=== FORJA --verificar (4 Portões Obrigatórios) ===");

            // (a) 100x+ real + 0 bytes spill + compilação de todas as arquiteturas e módulos auxiliares
            ensure!(
                rel_principal.speedup_vs_regua >= 100.0,
                "FALHA (a): speedup {:.1}x abaixo de 100x",
                rel_principal.speedup_vs_regua
            );
            ensure!(rel_principal.spill_bytes == 0, "FALHA (a): spill {} B != 0", rel_principal.spill_bytes);
            println!(
                "  [OK] (a) Velocidade 100x+ REAL: {:.2}M passos/s ({:.1}x sobre 180k/s) | 0 bytes spill | {} regs",
                rel_principal.passos_por_segundo / 1e6,
                rel_principal.speedup_vs_regua,
                rel_principal.registradores_por_thread
            );

            let aux = validar_compilacao_kernels_auxiliares(info.sm)?;
            println!(
                "  [OK] (a.2) Kernels auxiliares NVRTC ({}): {}",
                info.sm.tag_cuda(),
                aux.iter()
                    .map(|(n, b)| format!("{n} ({:.1} KB)", *b as f64 / 1024.0))
                    .collect::<Vec<_>>()
                    .join(", ")
            );

            // Cross-compile das 7 arquiteturas (sm_100a e sm_120 separados!)
            let mut resumo_sms = Vec::new();
            for sm in [
                ArquiteturaSm::Sm75,
                ArquiteturaSm::Sm80,
                ArquiteturaSm::Sm86,
                ArquiteturaSm::Sm89,
                ArquiteturaSm::Sm90a,
                ArquiteturaSm::Sm100a,
                ArquiteturaSm::Sm120,
            ] {
                let art = compilar_megakernel(sm, false)?;
                resumo_sms.push(format!("{}->{} ({:.0}KB)", sm.tag_cuda(), art.tag_emitida, art.bytes.len() as f64 / 1024.0));
            }
            println!("  [OK] (a.3) Backends sm_* validados: {}", resumo_sms.join(" | "));

            // (b) Paridade numérica (FP32 estrito vs BF16-FP32acc, FP16-FP32acc e Híbrido FP16-Previsoras)
            let mut motor_val = MotorForjaCuda::criar(args.ordinal, 512, 64, 2026, ModoPrecisao::Bf16AccFp32, true)?;
            for m in [
                ModoPrecisao::Bf16AccFp32,
                ModoPrecisao::Fp16AccFp32,
                ModoPrecisao::HibridoFp16Previsoras,
            ] {
                let p = motor_val.verificar_paridade_numerica(m, 4)?;
                println!(
                    "  [{}] (b) Paridade FP32 vs {:<18}: cos(h)={:.6} | max|dh|={:.5} | max|dV|={:.5} | max|dCur|={:.5} | ações={:.1}%",
                    if p.aprovado { "OK" } else { "FALHA" },
                    p.modo.nome(),
                    p.cosseno_gru_h,
                    p.max_abs_err_gru_h,
                    p.max_abs_err_valor,
                    p.max_abs_err_curiosidade,
                    p.concordancia_acoes_pct
                );
                ensure!(p.aprovado, "FALHA (b): gate de paridade numérica reprovado para {}", p.modo.nome());
            }

            // (b.2) Verificação matemática de gradientes TBPTT/PPO/Previsoras + MinGRU Side-Stream (Tensor Core vs FP32 FD)
            let gc = TreinadorPpoCuda::verificar_gradientes_tbptt(args.ordinal)?;
            println!(
                "  [{}] (b.2) GradCheck TBPTT GRU+4MLP ({} params): cos_global={:.6} | rel_err={:.4} | max_abs={:.5}",
                if gc.aprovado { "OK" } else { "FALHA" },
                gc.params_testados,
                gc.cosseno_global,
                gc.erro_relativo_medio,
                gc.max_abs_erro
            );
            for (comp, cos_c, merr) in &gc.por_componente {
                println!("         - {comp:<12}: cos={cos_c:.6} | max|dg|={merr:.5}");
            }
            ensure!(gc.aprovado, "FALHA (b.2): verificação de gradientes TBPTT reprovada!");

            let gc_mg = TreinadorOceanCuda::verificar_gradientes_mingru(args.ordinal)?;
            println!(
                "  [{}] (b.3) GradCheck MinGRU+SideStream ({} params): cos_global={:.6} | rel_err={:.4} | max_abs={:.5}",
                if gc_mg.aprovado { "OK" } else { "FALHA" },
                gc_mg.params_testados,
                gc_mg.cosseno_global,
                gc_mg.erro_relativo_medio,
                gc_mg.max_abs_erro
            );
            for (comp, cos_c, merr) in &gc_mg.por_componente {
                println!("         - {comp:<12}: cos={cos_c:.6} | max|dg|={merr:.5}");
            }
            ensure!(gc_mg.aprovado, "FALHA (b.3): verificação de gradientes MinGRU reprovada!");

            // (c) Determinismo bit a bit + CoW fork + Checkpoint retomável BLAKE3
            let (det_ok, hash_det) =
                motor_val.verificar_determinismo_bit_a_bit(ModoPrecisao::HibridoFp16Previsoras, 16)?;
            ensure!(det_ok, "FALHA (c): não determinístico bit a bit!");
            println!("  [OK] (c.1) Determinismo bit a bit confirmado (BLAKE3={})", &hash_det[..24]);

            let (media_a, media_b) = motor_val.provar_fork_cow()?;
            ensure!(media_a.is_finite() && media_b.is_finite(), "FALHA (c.2): CoW fork inválido");
            println!("  [OK] (c.2) Fork Copy-on-Write contrafactual (controle={media_a:.4} vs Modo Deus={media_b:.4})");

            let ckpt_path = std::env::temp_dir().join("forja_teste_retomada.ckpt");
            let pesos_f32 = motor_val.ler_pesos_fp32()?;
            let ckpt = CheckpointForja {
                cabecalho: CabecalhoCheckpoint {
                    versao_abi: forja_abi::VERSAO_ABI,
                    experimento: exp.id().to_owned(),
                    passo_global: rel_principal.total_passos,
                    atualizacao: 1,
                    semente: 2026,
                    num_parametros: pesos_f32.len(),
                    blake3_hex: String::new(),
                },
                adam_m: vec![0.0; pesos_f32.len()],
                adam_v: vec![0.0; pesos_f32.len()],
                pesos_fp32: pesos_f32,
            };
            ckpt.salvar(&ckpt_path)?;
            let lido = CheckpointForja::carregar(&ckpt_path)?;
            let _ = std::fs::remove_file(&ckpt_path);
            ensure!(lido.pesos_fp32 == ckpt.pesos_fp32, "FALHA (c.3): checkpoint diverge");
            println!("  [OK] (c.3) Checkpoint retomável validado (BLAKE3={})", &lido.cabecalho.blake3_hex[..24]);

            // (d) Gravação nativa abrindo direto no Cronista
            let pasta_grav = args
                .gravar
                .clone()
                .unwrap_or_else(|| raiz.join("saida").join("prova_cronista"));
            let res_g = simular_e_gravar_cronista(&mut motor_val, &pasta_grav, 512, 60, true)?;
            ensure!(res_g.validada_pelo_cronista, "FALHA (d): Cronista rejeitou a gravação");
            println!(
                "  [OK] (d) Gravação nativa Cronista validada: {} agentes x {} ticks + {} sólidos + Rede -> {} ({} B ticks.bin)",
                res_g.agentes, res_g.ticks, res_g.solidos, res_g.pasta, res_g.bytes_ticks
            );
        }
    }

    if args.gradcheck {
        let gc = TreinadorPpoCuda::verificar_gradientes_tbptt(args.ordinal)?;
        println!(
            "\n=== FORJA --gradcheck GRU+4MLP ({} params): cos_global={:.6} | rel_err={:.4} | max_abs={:.5} | [{}] ===",
            gc.params_testados, gc.cosseno_global, gc.erro_relativo_medio, gc.max_abs_erro,
            if gc.aprovado { "OK" } else { "FALHA" }
        );
        for (comp, cos_c, merr) in &gc.por_componente {
            println!("  - {comp:<12}: cos={cos_c:.6} | max|dg|={merr:.5}");
        }
        ensure!(gc.aprovado, "GradCheck GRU+4MLP reprovado");

        let gc_mg = TreinadorOceanCuda::verificar_gradientes_mingru(args.ordinal)?;
        println!(
            "\n=== FORJA --gradcheck MinGRU+SideStream ({} params): cos_global={:.6} | rel_err={:.4} | max_abs={:.5} | [{}] ===",
            gc_mg.params_testados, gc_mg.cosseno_global, gc_mg.erro_relativo_medio, gc_mg.max_abs_erro,
            if gc_mg.aprovado { "OK" } else { "FALHA" }
        );
        for (comp, cos_c, merr) in &gc_mg.por_componente {
            println!("  - {comp:<12}: cos={cos_c:.6} | max|dg|={merr:.5}");
        }
        ensure!(gc_mg.aprovado, "GradCheck MinGRU reprovado");
    }

    if args.comparar {
        let exec = ExecutorComparacaoCuda::criar(args.ordinal)?;
        let rel = exec.executar_todas()?;
        println!("\n{}", formatar_tabela_comparacao(&rel));
        if args.json {
            println!("{}", serde_json::to_string_pretty(&rel)?);
        }
    }

    let ini_cfg = match &args.config {
        Some(p) => Some(ConfigIniForja::carregar(p)?),
        None => None,
    };
    let env_escolhido = ini_cfg
        .as_ref()
        .and_then(|c| c.str("base", "env_name"))
        .filter(|s| *s != "None" && args.env == "regua")
        .unwrap_or(args.env.as_str())
        .to_ascii_lowercase();
    let opt_escolhido = match ini_cfg
        .as_ref()
        .and_then(|c| c.str("train", "optimizer"))
        .unwrap_or(args.opt.as_str())
        .to_ascii_lowercase()
        .as_str()
    {
        "adamw" | "adam" => Otimizador::AdamW,
        _ => Otimizador::Muon,
    };

    if args.treinar {
        let ocean_opt = match env_escolhido.as_str() {
            "breakout" => Some(AmbienteOcean::Breakout),
            "cartpole" => Some(AmbienteOcean::CartPole),
            "squared" => Some(AmbienteOcean::Squared),
            _ => None,
        };
        if let Some(amb) = ocean_opt {
            let mut cfg_oc = ConfigTreinoOcean {
                ambiente: amb,
                num_envs: if args.envs > 0 { args.envs } else { ini_cfg.as_ref().and_then(|c| c.u32("vec", "total_agents")).unwrap_or(4096) },
                horizonte: ini_cfg.as_ref().and_then(|c| c.u32("train", "horizon")).unwrap_or(16),
                hidden: ini_cfg.as_ref().and_then(|c| c.u32("policy", "hidden_size")).unwrap_or(128),
                otimizador: opt_escolhido,
                vtrace: args.vtrace || ini_cfg.as_ref().and_then(|c| c.bool("train", "vtrace")).unwrap_or(true),
                ..ConfigTreinoOcean::default()
            };
            if let Some(c) = &ini_cfg {
                if let Some(v) = c.f64("train", "learning_rate") { cfg_oc.lr = v as f32; }
                if let Some(v) = c.f64("train", "ent_coef") { cfg_oc.ent_coef = v as f32; }
                if let Some(v) = c.f64("train", "clip_coef") { cfg_oc.clip_eps = v as f32; }
                if let Some(v) = c.f64("train", "vf_clip_coef") { cfg_oc.vf_clip_eps = v as f32; }
                if let Some(v) = c.f64("train", "gamma") { cfg_oc.gamma = v as f32; }
                if let Some(v) = c.f64("train", "gae_lambda") { cfg_oc.gae_lambda = v as f32; }
                if let Some(v) = c.f64("train", "momentum") { cfg_oc.muon_momentum = v as f32; }
                if let Some(v) = c.bool("train", "anneal_lr") { cfg_oc.anneal_lr = v; }
                if let Some(v) = c.bool("train", "anneal_ent_coef") { cfg_oc.anneal_ent = v; }
            }
            if cfg_oc.otimizador == Otimizador::AdamW && cfg_oc.lr > 0.005 && ini_cfg.is_none() {
                cfg_oc.lr = 2.0e-3;
            }
            println!(
                "\n=== FORJA --treinar OCEAN [{}] (MinGRU H={} | {:?} | V-trace={} | {} upds x {} envs x T={}) ===",
                amb.nome(), cfg_oc.hidden, cfg_oc.otimizador, cfg_oc.vtrace, args.atualizacoes, cfg_oc.num_envs, cfg_oc.horizonte
            );
            let rel = TreinadorOceanCuda::treinar_ocean(args.ordinal, cfg_oc, args.atualizacoes, 73)?;
            let passo_log = (rel.historico.len() / 12).max(1);
            for (idx, m) in rel.historico.iter().enumerate() {
                if idx == 0 || (idx + 1).is_multiple_of(passo_log) || idx + 1 == rel.historico.len() {
                    println!(
                        "  upd {:>3} | {:>6.2}M passos | {:>5.2}M/s | rew={:>+7.4} | clip={:.3} | loss_v={:.4} | ent={:.3} | kl={:.5} | |g|={:.3}",
                        m.atualizacao, m.passos_totais as f64 / 1e6, m.passos_por_segundo / 1e6,
                        m.recompensa_media_passo, m.mse_curiosidade, m.loss_v, m.entropia, m.kl_media, m.grad_norm
                    );
                }
            }
            println!(
                "  RESUMO OCEAN [{}]: recompensa {:+.4} -> {:+.4} (ganho {:+.4}) | {:.2}M passos em {:.2} s ({:.2}M passos/s) | [{}]",
                amb.nome(), rel.recompensa_inicial, rel.recompensa_final, rel.ganho_recompensa,
                rel.passos_totais as f64 / 1e6, rel.segundos_totais, rel.sps_medio / 1e6,
                if rel.aprendeu { "APRENDEU DE VERDADE" } else { "CONVERGÊNCIA INSUFICIENTE" }
            );
            ensure!(rel.aprendeu, "treino Ocean não atingiu ganho positivo de recompensa!");
        } else {
            let mut cfg_tr = ConfigTreinoPpo {
                num_envs: if args.envs > 0 { args.envs } else { 4096 },
                horizonte: 16,
                epocas_ppo: 3,
                previsoras_todas_epocas: false,
                ..ConfigTreinoPpo::default()
            };
            if let Some(c) = &ini_cfg {
                if let Some(v) = c.f64("train", "learning_rate") { cfg_tr.lr = v as f32; }
                if let Some(v) = c.f64("train", "ent_coef") { cfg_tr.coef_entropia = v as f32; }
                if let Some(v) = c.f64("train", "clip_coef") { cfg_tr.clip_eps = v as f32; }
                if let Some(v) = c.f64("train", "vf_coef") { cfg_tr.coef_valor = v as f32; }
                if let Some(v) = c.f64("train", "gamma") { cfg_tr.gamma = v as f32; }
                if let Some(v) = c.f64("train", "gae_lambda") { cfg_tr.gae_lambda = v as f32; }
            }
            println!(
                "\n=== FORJA --treinar (PPO + TBPTT GRU H=64 + 4 Previsoras | {} atualizações x {} envs x T={}) ===",
                args.atualizacoes, cfg_tr.num_envs, cfg_tr.horizonte
            );
            let rel = TreinadorPpoCuda::treinar_ate_aprender(args.ordinal, cfg_tr, args.atualizacoes, 2026)?;
            let passo_log = (rel.historico.len() / 12).max(1);
            for (idx, m) in rel.historico.iter().enumerate() {
                if idx == 0 || (idx + 1).is_multiple_of(passo_log) || idx + 1 == rel.historico.len() {
                    println!(
                        "  upd {:>3} | {:>6.2}M passos | {:>5.2}M/s | rew={:>+7.4} | cur_mse={:.5} | loss_v={:.4} | ent={:.3} | kl={:.5} | |g|={:.3}",
                        m.atualizacao, m.passos_totais as f64 / 1e6, m.passos_por_segundo / 1e6,
                        m.recompensa_media_passo, m.mse_curiosidade, m.loss_v, m.entropia, m.kl_media, m.grad_norm
                    );
                }
            }
            println!(
                "  RESUMO: recompensa {:+.4} -> {:+.4} (ganho {:+.4}) | curiosidade MSE {:.5} -> {:.5} | {:.2}M passos em {:.2} s ({:.2}M passos/s) | [{}]",
                rel.recompensa_inicial, rel.recompensa_final, rel.ganho_recompensa,
                rel.mse_cur_inicial, rel.mse_cur_final, rel.passos_totais as f64 / 1e6,
                rel.segundos_totais, rel.sps_medio / 1e6,
                if rel.aprendeu { "APRENDEU DE VERDADE" } else { "CONVERGÊNCIA INSUFICIENTE" }
            );
            ensure!(rel.aprendeu, "treino não atingiu ganho mínimo de aprendizado real!");
        }
    }

    if args.sweep {
        let espacos = ini_cfg
            .as_ref()
            .map(ConfigIniForja::extrair_espaco_sweep)
            .filter(|v| !v.is_empty())
            .unwrap_or_else(OtimizadorProtein::espaco_padrao_forja);
        let mut protein = OtimizadorProtein::novo(espacos, true, 2026);
        let upds_run = args.atualizacoes.clamp(20, 60);
        println!(
            "\n=== FORJA --sweep PROTEIN (Matérn-3/2 GP + Pareto | env={} | {} corridas x {} upds) ===",
            env_escolhido, args.runs, upds_run
        );
        for r in 0..args.runs {
            let sug = protein.sugerir();
            let t0 = std::time::Instant::now();
            let res_score = match env_escolhido.as_str() {
                "breakout" | "cartpole" | "squared" => {
                    let amb = match env_escolhido.as_str() {
                        "breakout" => AmbienteOcean::Breakout,
                        "cartpole" => AmbienteOcean::CartPole,
                        _ => AmbienteOcean::Squared,
                    };
                    let mut cfg_oc = ConfigTreinoOcean { ambiente: amb, otimizador: opt_escolhido, ..ConfigTreinoOcean::default() };
                    if let Some(&v) = sug.params.get("train.learning_rate") { cfg_oc.lr = v as f32; }
                    if let Some(&v) = sug.params.get("train.ent_coef") { cfg_oc.ent_coef = v as f32; }
                    if let Some(&v) = sug.params.get("train.clip_coef") { cfg_oc.clip_eps = v as f32; }
                    if let Some(&v) = sug.params.get("train.gamma") { cfg_oc.gamma = v as f32; }
                    if let Some(&v) = sug.params.get("train.gae_lambda") { cfg_oc.gae_lambda = v as f32; }
                    if let Some(&v) = sug.params.get("train.momentum") { cfg_oc.muon_momentum = v as f32; }
                    TreinadorOceanCuda::treinar_ocean(args.ordinal, cfg_oc, upds_run, 1000 + r as u64)
                        .map(|rep| (f64::from(rep.recompensa_final), rep.sps_medio))
                }
                _ => {
                    let mut cfg_tr = ConfigTreinoPpo { previsoras_todas_epocas: false, ..ConfigTreinoPpo::default() };
                    if let Some(&v) = sug.params.get("train.learning_rate") { cfg_tr.lr = v as f32; }
                    if let Some(&v) = sug.params.get("train.ent_coef") { cfg_tr.coef_entropia = v as f32; }
                    if let Some(&v) = sug.params.get("train.clip_coef") { cfg_tr.clip_eps = v as f32; }
                    if let Some(&v) = sug.params.get("train.vf_coef") { cfg_tr.coef_valor = v as f32; }
                    if let Some(&v) = sug.params.get("train.gamma") { cfg_tr.gamma = v as f32; }
                    if let Some(&v) = sug.params.get("train.gae_lambda") { cfg_tr.gae_lambda = v as f32; }
                    TreinadorPpoCuda::treinar_ate_aprender(args.ordinal, cfg_tr, upds_run, 1000 + r as u64)
                        .map(|rep| (f64::from(rep.recompensa_final), rep.sps_medio))
                }
            };
            let custo_s = t0.elapsed().as_secs_f64();
            match res_score {
                Ok((score, sps)) => {
                    let lr_show = sug.params.get("train.learning_rate").copied().unwrap_or(0.0);
                    let ent_show = sug.params.get("train.ent_coef").copied().unwrap_or(0.0);
                    println!(
                        "  run {:>2}/{} [{}] | score={:>+7.4} | {:.2}M/s | {:.2}s | lr={:.5} ent={:.4}",
                        r + 1, args.runs, sug.origem, score, sps / 1e6, custo_s, lr_show, ent_show
                    );
                    protein.observar(sug.params, score, custo_s, false);
                }
                Err(e) => {
                    println!("  run {:>2}/{} [{}] | FALHOU ({e})", r + 1, args.runs, sug.origem);
                    protein.observar(sug.params, f64::NEG_INFINITY, custo_s, true);
                }
            }
        }
        if let Some(best) = protein.melhor() {
            println!(
                "  MELHOR PROTEIN (rodada {} | {} pontos Pareto): score={:+.4} em {:.2}s -> {:?}",
                best.rodada,
                protein.fronteira_pareto().len(),
                best.score,
                best.custo_s,
                best.params
            );
        }
    }

    if let Some(pasta) = &args.gravar
        && !args.verificar
    {
        let envs = (args.agentes as u32).next_multiple_of(128).max(128);
        let mut motor = MotorForjaCuda::criar(
            args.ordinal,
            envs,
            64,
            2026,
            ModoPrecisao::HibridoFp16Previsoras,
            true,
        )?;
        let res = simular_e_gravar_cronista(&mut motor, pasta, args.agentes, args.ticks, true)?;
        println!(
            "\nGravação nativa Cronista concluída e validada: {} agentes x {} ticks + {} sólidos + Rede -> {}",
            res.agentes, res.ticks, res.solidos, res.pasta
        );
    }

    if args.planejar {
        // Se não rodou bench agora, tenta carregar última medição do cache para calibrar
        if pps_medido.is_none() {
            let chave = ChaveAutotune {
                pci_id: alvo.pci_id,
                sm: info.sm.tag_cuda().to_owned(),
                driver: info.versao_driver,
                env_hash: calcular_env_hash(exp.id(), exp.fonte_cuda_passo()),
            };
            let cache = CacheAutotune::carregar(&CacheAutotune::caminho_padrao(&raiz));
            if let Some(hit) = cache.buscar(&chave) {
                pps_medido = Some(hit.passos_por_segundo);
            }
        }
        let plano = planejar_frota(alvo.sku.map(|s| s.id), pps_medido, args.alvo_passos);
        println!("\n{}", formatar_tabela_plano(&plano, args.alvo_passos));
    }

    Ok(())
}
