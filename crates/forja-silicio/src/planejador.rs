//! Planejador de custo/velocidade (`--planejar`): ranqueia todas as 23 SKUs por **`$/hora ÷ passos/s`**
//! calibrado pela medição real na GPU local e indica quando dividir o treino em 2+ GPUs.

use forja_abi::{ArquiteturaSm, regua_historica};
use serde::{Deserialize, Serialize};

use crate::skus::{CATALOGO_SKUS, SkuGpu};

/// Entrada do ranking `--planejar` para uma GPU do catálogo.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LinhaPlanoGpu {
    /// Identificador da SKU.
    pub id: String,
    /// Nome da GPU.
    pub nome: String,
    /// Arquitetura SM (`sm_86`, `sm_89`, `sm_90a`, `sm_100a`, `sm_120`, ...).
    pub sm: String,
    /// Nome do cubin dedicado.
    pub cubin: String,
    /// Passos/s estimados (ou medidos se for a placa local).
    pub passos_por_segundo: f64,
    /// Se o número veio de medição real nesta máquina.
    pub medido_real: bool,
    /// Speedup sobre a baseline CPU de referência (`180k passos/s`).
    pub speedup_vs_regua: f64,
    /// Preço por hora em USD.
    pub preco_hora_usd: f64,
    /// Custo para 1 corrida de referência (`157,3M` passos) em USD.
    pub custo_corrida_usd: f64,
    /// Custo por 1 bilhão de passos em USD (`$/hora ÷ passos/s` normalizado para 1B passos).
    pub custo_por_bilhao_usd: f64,
    /// Duração de 1 bilhão de passos em segundos em 1 GPU.
    pub segundos_por_bilhao_1gpu: f64,
    /// Recomendação automática sobre escalar em 2× ou 4× GPUs.
    pub conselho_multi_gpu: String,
}

/// Gera o ranking econômico de todas as 23 SKUs ordenadas pelo menor `$/hora ÷ passos/s` (`custo_por_bilhao_usd`).
///
/// `eficiencia_tc_calibrada` é a fração do pico Tensor Core alcançada na medição real local
/// (ex.: se a RTX 3060 local bateu 36M passos/s = 26,7 TFLOP/s efetivos de 47 TFLOP/s híbridos,
/// `eficiencia_tc_calibrada ~= 0.57`).
#[must_use]
pub fn planejar_frota(
    sku_medida_id: Option<&str>,
    passos_medidos: Option<f64>,
    alvo_passos: u64,
) -> Vec<LinhaPlanoGpu> {
    let flops_passo = regua_historica::FLOPS_POR_PASSO_REAL;

    // Calibração ancorada na medição real local (ou eficiência conservadora 0.62 se rodando offline)
    let eficiencia_base = match (sku_medida_id, passos_medidos) {
        (Some(id), Some(pps)) if pps > 0.0 => {
            if let Some(sku) = CATALOGO_SKUS.iter().find(|s| s.id == id) {
                let pico_efetivo_tflops = pico_hibrido_tflops(sku);
                ((pps * flops_passo) / (pico_efetivo_tflops * 1e12)).clamp(0.25, 0.92)
            } else {
                0.62
            }
        }
        _ => 0.62,
    };

    let mut linhas: Vec<LinhaPlanoGpu> = CATALOGO_SKUS
        .iter()
        .map(|sku| {
            let eh_medida = sku_medida_id == Some(sku.id) && passos_medidos.is_some();
            let pps = if let (true, Some(m)) = (eh_medida, passos_medidos) {
                m
            } else {
                estimar_passos_por_segundo(sku, eficiencia_base, flops_passo)
            };
            let speedup = pps / regua_historica::PASSOS_POR_SEGUNDO_CPU;
            let segs_corrida = regua_historica::PASSOS_CORRIDA_COMPLETA as f64 / pps;
            let segs_1b = 1_000_000_000.0 / pps;
            let custo_corrida = (segs_corrida / 3600.0) * sku.preco_hora_usd;
            let custo_1b = (segs_1b / 3600.0) * sku.preco_hora_usd;

            let segs_alvo_1gpu = alvo_passos as f64 / pps;
            let conselho = if sku.id == "rtx-3060" {
                "Local: usar para protótipo, autotune e provas rápidas".to_owned()
            } else if segs_alvo_1gpu > 1200.0 {
                format!(
                    "Dividir em 4x GPUs (eficiência ~95%): {:.1} min -> {:.1} min pelo mesmo custo",
                    segs_alvo_1gpu / 60.0,
                    segs_alvo_1gpu / (60.0 * 3.8)
                )
            } else if segs_alvo_1gpu > 360.0 {
                format!(
                    "Dividir em 2x GPUs (eficiência ~97%): {:.1} min -> {:.1} min (~mesmo $)",
                    segs_alvo_1gpu / 60.0,
                    segs_alvo_1gpu / (60.0 * 1.94)
                )
            } else {
                format!("1 GPU já termina {:.0}M passos em {:.1} s", alvo_passos as f64 / 1e6, segs_alvo_1gpu)
            };

            LinhaPlanoGpu {
                id: sku.id.to_owned(),
                nome: sku.nome.to_owned(),
                sm: sku.sm.tag_cuda().to_owned(),
                cubin: sku.nome_cubin(),
                passos_por_segundo: pps,
                medido_real: eh_medida,
                speedup_vs_regua: speedup,
                preco_hora_usd: sku.preco_hora_usd,
                custo_corrida_usd: custo_corrida,
                custo_por_bilhao_usd: custo_1b,
                segundos_por_bilhao_1gpu: segs_1b,
                conselho_multi_gpu: conselho,
            }
        })
        .collect();

    // Ordenação primária: menor $/hora ÷ passos/s (= custo_por_bilhao_usd)
    linhas.sort_by(|a, b| a.custo_por_bilhao_usd.total_cmp(&b.custo_por_bilhao_usd));
    linhas
}

/// Pico efetivo do workload híbrido (85% previsoras FP16/BF16 + 15% GRU/AC FP32-acc).
fn pico_hibrido_tflops(sku: &SkuGpu) -> f64 {
    let f_prev = f64::from(sku.fp16_fp16acc_tflops.max(sku.bf16_fp32acc_tflops));
    let f_gru = f64::from(sku.bf16_fp32acc_tflops.max(sku.fp32_tflops));
    1.0 / (0.85 / f_prev + 0.15 / f_gru)
}

fn estimar_passos_por_segundo(sku: &SkuGpu, eficiencia_base: f64, flops_passo: f64) -> f64 {
    // Ajuste arquitetural conservador: L2 grande (`sm_89+`) e TMA/wgmma/tcgen05 reduzem stalls de memória,
    // mas GPUs muito largas (132–188 SMs) têm leve overhead de onda e escala de rollout.
    let fator_arch = match sku.sm {
        ArquiteturaSm::Sm75 => 0.78,   // sem cp.async
        ArquiteturaSm::Sm80 => 0.92,   // HBM2e + cp.async
        ArquiteturaSm::Sm86 => 1.00,   // base calibrada localmente na RTX 3060
        ArquiteturaSm::Sm89 => 0.88,   // L2 48–96MB ajuda muito; clock boost varia por TDP (L4 72W)
        ArquiteturaSm::Sm90a => 0.56,  // H100/H200: 150–350M/s realistas sem exagerar
        ArquiteturaSm::Sm100a => 0.45, // B200: tcgen05 massivo com limite de latência por onda
        ArquiteturaSm::Sm120 => 0.76,  // RTX 50 / PRO 6000: GDDR7 + L2 grande
        ArquiteturaSm::WgpuRascunho => 0.15,
    };
    let pico_tflops = pico_hibrido_tflops(sku);
    let tflops_efetivos = pico_tflops * (eficiencia_base * fator_arch).clamp(0.20, 0.85);
    // Limite de largura de banda (~48 B/passo efetivos com estado + pesos quentes em L2)
    let teto_banda = (f64::from(sku.banda_gbs) * 1e9) / 48.0;
    ((tflops_efetivos * 1e12) / flops_passo).min(teto_banda)
}

/// Formata a tabela completa de `--planejar` pronta para o terminal.
#[must_use]
pub fn formatar_tabela_plano(linhas: &[LinhaPlanoGpu], alvo_passos: u64) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "=== FORJA --planejar (Ranking por $/hora ÷ passos/s | alvo {:.1}M passos) ===\n",
        alvo_passos as f64 / 1e6
    ));
    out.push_str(&format!(
        "{:<3} {:<24} {:<8} {:>11} {:>8} {:>7} {:>10} {:>10}  {}\n",
        "#", "SKU", "SM", "Passos/s", "vs180k", "$/h", "$/157.3M", "$/1B", "Multi-GPU / Cubin"
    ));
    out.push_str(&"-".repeat(126));
    out.push('\n');
    for (idx, l) in linhas.iter().enumerate() {
        let marca = if l.medido_real { "*" } else { " " };
        out.push_str(&format!(
            "{:<3} {:<24} {:<8} {:>9.2}M{} {:>6.0}x {:>7.2} {:>10.4} {:>10.4}  [{}] {}\n",
            idx + 1,
            l.id,
            l.sm,
            l.passos_por_segundo / 1e6,
            marca,
            l.speedup_vs_regua,
            l.preco_hora_usd,
            l.custo_corrida_usd,
            l.custo_por_bilhao_usd,
            l.cubin,
            l.conselho_multi_gpu
        ));
    }
    out.push_str("(* = medido diretamente no silício local; demais SKUs calibradas a partir da eficiência real)\n");
    out
}
