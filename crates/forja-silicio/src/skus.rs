//! Tabela estática de 23 SKUs de GPU e perfis paramétricos de arquitetura (`sm_75`..`sm_120`).
//!
//! Mantém artefatos/cubins estritamente separados para `sm_100a` (Blackwell datacenter com `tcgen05`)
//! e `sm_120` (Blackwell GeForce/Workstation sem `tcgen05` datacenter).

use forja_abi::{ArquiteturaSm, ModoPrecisao};
use serde::{Deserialize, Serialize};

/// Especificação técnica e econômica de uma GPU suportada pela Forja.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SkuGpu {
    /// Identificador curto para `--gpu <id>` (ex.: `rtx-3060`, `l4`, `h100-sxm`, `rtx-5090`, `b200`).
    pub id: &'static str,
    /// Nome comercial completo.
    pub nome: &'static str,
    /// PCI Device ID NVIDIA conhecido (ou 0 quando variante múltipla).
    pub pci_device_id: u32,
    /// Arquitetura SM alvo (cubin próprio).
    pub sm: ArquiteturaSm,
    /// Quantidade de Streaming Multiprocessors (SMs).
    pub sms: u32,
    /// VRAM total em GiB.
    pub vram_gib: u32,
    /// Cache L2 total em MiB.
    pub l2_mib: f32,
    /// Largura de banda de memória VRAM em GB/s.
    pub banda_gbs: f32,
    /// Pico denso FP32 (CUDA cores) em TFLOP/s.
    pub fp32_tflops: f32,
    /// Pico denso BF16/FP16 Tensor Core com acumulação FP32 em TFLOP/s.
    pub bf16_fp32acc_tflops: f32,
    /// Pico denso FP16 Tensor Core com acumulação FP16 em TFLOP/s.
    pub fp16_fp16acc_tflops: f32,
    /// Pico denso FP8 / MXFP8 em TFLOP/s (0 quando não suportado em hardware).
    pub fp8_tflops: f32,
    /// Preço médio de aluguel na nuvem (RunPod/Colab equivalente) em USD/hora (`0.0` se local).
    pub preco_hora_usd: f64,
    /// Indica se é recomendada para treino ou também tem encoder/RT para `cronista nuvem`.
    pub boa_para_render_cronista: bool,
    /// Resumo da especialização de silício aplicada pelo backend.
    pub estrategia_silicio: &'static str,
}

impl SkuGpu {
    /// Nome do artefato cubin dedicado desta GPU (`sm_100a` e `sm_120` sempre separados).
    #[must_use]
    pub fn nome_cubin(&self) -> String {
        format!("forja_megakernel_{}.cubin", self.sm.tag_cuda())
    }

    /// Modo de precisão padrão recomendado (respeitando proibições em GRU/PPO).
    #[must_use]
    pub const fn modo_padrao(&self) -> ModoPrecisao {
        match self.sm {
            ArquiteturaSm::Sm75 => ModoPrecisao::HibridoFp16Previsoras,
            ArquiteturaSm::Sm80 => ModoPrecisao::Bf16AccFp32,
            ArquiteturaSm::Sm86 => ModoPrecisao::HibridoFp16Previsoras,
            ArquiteturaSm::Sm89 => ModoPrecisao::HibridoFp16Previsoras,
            ArquiteturaSm::Sm90a => ModoPrecisao::Bf16AccFp32,
            ArquiteturaSm::Sm100a | ArquiteturaSm::Sm120 => ModoPrecisao::Bf16AccFp32,
            ArquiteturaSm::WgpuRascunho => ModoPrecisao::Fp32Estrito,
        }
    }
}

/// Catálogo estático de **23 SKUs** (local, consumidor, workstation e datacenter).
pub const CATALOGO_SKUS: &[SkuGpu] = &[
    // --- Consumer / Workstation Ampere (sm_86) ---
    SkuGpu {
        id: "rtx-3060",
        nome: "NVIDIA GeForce RTX 3060 12GB",
        pci_device_id: 0x2504_10DE,
        sm: ArquiteturaSm::Sm86,
        sms: 28,
        vram_gib: 12,
        l2_mib: 3.0,
        banda_gbs: 360.0,
        fp32_tflops: 12.74,
        bf16_fp32acc_tflops: 25.5,
        fp16_fp16acc_tflops: 51.0,
        fp8_tflops: 0.0,
        preco_hora_usd: 0.05, // custo de energia local equivalente (~170W)
        boa_para_render_cronista: true,
        estrategia_silicio: "cp.async + BF16/FP16 mma.sync.m16n8k16 + pesos pinados em SRAM/L2 + 0 spill",
    },
    SkuGpu {
        id: "rtx-3080",
        nome: "NVIDIA GeForce RTX 3080 10GB",
        pci_device_id: 0x2206_10DE,
        sm: ArquiteturaSm::Sm86,
        sms: 68,
        vram_gib: 10,
        l2_mib: 5.0,
        banda_gbs: 760.0,
        fp32_tflops: 29.77,
        bf16_fp32acc_tflops: 59.5,
        fp16_fp16acc_tflops: 119.1,
        fp8_tflops: 0.0,
        preco_hora_usd: 0.22,
        boa_para_render_cronista: true,
        estrategia_silicio: "cp.async + BF16/FP16 mma.sync + SRAM 44KB 2 CTAs/SM",
    },
    SkuGpu {
        id: "rtx-3090",
        nome: "NVIDIA GeForce RTX 3090 24GB",
        pci_device_id: 0x2204_10DE,
        sm: ArquiteturaSm::Sm86,
        sms: 82,
        vram_gib: 24,
        l2_mib: 6.0,
        banda_gbs: 936.0,
        fp32_tflops: 35.58,
        bf16_fp32acc_tflops: 71.0,
        fp16_fp16acc_tflops: 142.0,
        fp8_tflops: 0.0,
        preco_hora_usd: 0.34,
        boa_para_render_cronista: true,
        estrategia_silicio: "cp.async + BF16/FP16 mma.sync + 6MB L2 + ondas 82 SMs",
    },
    SkuGpu {
        id: "a10g",
        nome: "NVIDIA A10G 24GB",
        pci_device_id: 0x2237_10DE,
        sm: ArquiteturaSm::Sm86,
        sms: 80,
        vram_gib: 24,
        l2_mib: 6.0,
        banda_gbs: 600.0,
        fp32_tflops: 31.2,
        bf16_fp32acc_tflops: 62.5,
        fp16_fp16acc_tflops: 125.0,
        fp8_tflops: 0.0,
        preco_hora_usd: 0.45,
        boa_para_render_cronista: true,
        estrategia_silicio: "cp.async + mma.sync.m16n8k16 + 0 spill",
    },
    SkuGpu {
        id: "a40",
        nome: "NVIDIA A40 48GB",
        pci_device_id: 0x2235_10DE,
        sm: ArquiteturaSm::Sm86,
        sms: 84,
        vram_gib: 48,
        l2_mib: 6.0,
        banda_gbs: 696.0,
        fp32_tflops: 37.4,
        bf16_fp32acc_tflops: 74.8,
        fp16_fp16acc_tflops: 149.7,
        fp8_tflops: 0.0,
        preco_hora_usd: 0.40,
        boa_para_render_cronista: true,
        estrategia_silicio: "cp.async + mma.sync + 48GB VRAM para enxames gigantes",
    },
    // --- Ada Lovelace Consumer / Workstation / Datacenter (sm_89) ---
    SkuGpu {
        id: "rtx-4070",
        nome: "NVIDIA GeForce RTX 4070 12GB",
        pci_device_id: 0x2786_10DE,
        sm: ArquiteturaSm::Sm89,
        sms: 46,
        vram_gib: 12,
        l2_mib: 36.0,
        banda_gbs: 504.0,
        fp32_tflops: 29.15,
        bf16_fp32acc_tflops: 58.3,
        fp16_fp16acc_tflops: 116.6,
        fp8_tflops: 233.2,
        preco_hora_usd: 0.25,
        boa_para_render_cronista: true,
        estrategia_silicio: "L2 residency pinning (36MB) + cp.async + FP8 validado só nas previsoras",
    },
    SkuGpu {
        id: "rtx-4080",
        nome: "NVIDIA GeForce RTX 4080 16GB",
        pci_device_id: 0x2704_10DE,
        sm: ArquiteturaSm::Sm89,
        sms: 76,
        vram_gib: 16,
        l2_mib: 64.0,
        banda_gbs: 717.0,
        fp32_tflops: 48.74,
        bf16_fp32acc_tflops: 97.5,
        fp16_fp16acc_tflops: 195.0,
        fp8_tflops: 390.0,
        preco_hora_usd: 0.38,
        boa_para_render_cronista: true,
        estrategia_silicio: "L2 residency pinning (64MB) + mma.sync + FP8 validado só nas previsoras",
    },
    SkuGpu {
        id: "rtx-4090",
        nome: "NVIDIA GeForce RTX 4090 24GB",
        pci_device_id: 0x2684_10DE,
        sm: ArquiteturaSm::Sm89,
        sms: 128,
        vram_gib: 24,
        l2_mib: 72.0,
        banda_gbs: 1008.0,
        fp32_tflops: 82.58,
        bf16_fp32acc_tflops: 165.2,
        fp16_fp16acc_tflops: 330.3,
        fp8_tflops: 660.6,
        preco_hora_usd: 0.59,
        boa_para_render_cronista: true,
        estrategia_silicio: "L2 residency pinning (72MB) + 128 SMs persistentes + FP8 validado nas previsoras",
    },
    SkuGpu {
        id: "rtx-6000-ada",
        nome: "NVIDIA RTX 6000 Ada 48GB",
        pci_device_id: 0x26B1_10DE,
        sm: ArquiteturaSm::Sm89,
        sms: 142,
        vram_gib: 48,
        l2_mib: 96.0,
        banda_gbs: 960.0,
        fp32_tflops: 91.1,
        bf16_fp32acc_tflops: 182.2,
        fp16_fp16acc_tflops: 364.2,
        fp8_tflops: 728.5,
        preco_hora_usd: 0.77,
        boa_para_render_cronista: true,
        estrategia_silicio: "L2 residency pinning (96MB!) travando pesos+mapas quentes + FP8 validado",
    },
    SkuGpu {
        id: "l4",
        nome: "NVIDIA L4 24GB (Colab / RunPod)",
        pci_device_id: 0x27B8_10DE,
        sm: ArquiteturaSm::Sm89,
        sms: 58,
        vram_gib: 24,
        l2_mib: 48.0,
        banda_gbs: 300.0,
        fp32_tflops: 30.3,
        bf16_fp32acc_tflops: 121.0,
        fp16_fp16acc_tflops: 242.0,
        fp8_tflops: 485.0,
        preco_hora_usd: 0.39,
        boa_para_render_cronista: true,
        estrategia_silicio: "L2 pinning 48MB (pesos 65x menores que L2!) compensando 300 GB/s + FP8 validado",
    },
    SkuGpu {
        id: "l40",
        nome: "NVIDIA L40 48GB",
        pci_device_id: 0x26B5_10DE,
        sm: ArquiteturaSm::Sm89,
        sms: 142,
        vram_gib: 48,
        l2_mib: 96.0,
        banda_gbs: 864.0,
        fp32_tflops: 90.5,
        bf16_fp32acc_tflops: 181.0,
        fp16_fp16acc_tflops: 362.0,
        fp8_tflops: 724.0,
        preco_hora_usd: 0.74,
        boa_para_render_cronista: true,
        estrategia_silicio: "L2 residency pinning 96MB + 142 SMs + FP8 validado",
    },
    SkuGpu {
        id: "l40s",
        nome: "NVIDIA L40S 48GB",
        pci_device_id: 0x26B9_10DE,
        sm: ArquiteturaSm::Sm89,
        sms: 142,
        vram_gib: 48,
        l2_mib: 96.0,
        banda_gbs: 864.0,
        fp32_tflops: 91.6,
        bf16_fp32acc_tflops: 362.0,
        fp16_fp16acc_tflops: 362.0,
        fp8_tflops: 733.0,
        preco_hora_usd: 0.86,
        boa_para_render_cronista: true,
        estrategia_silicio: "L2 pinning 96MB + Tensor Cores FP16/BF16 full-rate datacenter + FP8 validado",
    },
    // --- Turing Datacenter (sm_75) ---
    SkuGpu {
        id: "t4",
        nome: "NVIDIA Tesla T4 16GB",
        pci_device_id: 0x1EB8_10DE,
        sm: ArquiteturaSm::Sm75,
        sms: 40,
        vram_gib: 16,
        l2_mib: 4.0,
        banda_gbs: 320.0,
        fp32_tflops: 8.1,
        bf16_fp32acc_tflops: 32.5,
        fp16_fp16acc_tflops: 65.0,
        fp8_tflops: 0.0,
        preco_hora_usd: 0.22,
        boa_para_render_cronista: true,
        estrategia_silicio: "FP16 mma.sync enxuto (sem cp.async) + arena compacta de baixa VRAM",
    },
    // --- Ampere Datacenter (sm_80) ---
    SkuGpu {
        id: "a100-40gb",
        nome: "NVIDIA A100 40GB SXM/PCIe",
        pci_device_id: 0x20F1_10DE,
        sm: ArquiteturaSm::Sm80,
        sms: 108,
        vram_gib: 40,
        l2_mib: 40.0,
        banda_gbs: 1555.0,
        fp32_tflops: 19.5,
        bf16_fp32acc_tflops: 312.0,
        fp16_fp16acc_tflops: 312.0,
        fp8_tflops: 0.0,
        preco_hora_usd: 1.19,
        boa_para_render_cronista: false,
        estrategia_silicio: "saturação HBM2e (1,55 TB/s) + cp.async 4 estágios + ondas persistentes gigantes",
    },
    SkuGpu {
        id: "a100-80gb",
        nome: "NVIDIA A100 80GB SXM",
        pci_device_id: 0x20B2_10DE,
        sm: ArquiteturaSm::Sm80,
        sms: 108,
        vram_gib: 80,
        l2_mib: 40.0,
        banda_gbs: 2039.0,
        fp32_tflops: 19.5,
        bf16_fp32acc_tflops: 312.0,
        fp16_fp16acc_tflops: 312.0,
        fp8_tflops: 0.0,
        preco_hora_usd: 1.49,
        boa_para_render_cronista: false,
        estrategia_silicio: "saturação HBM2e (2,04 TB/s) + 80GB para MaleCNS 1000+ cópias + ondas gigantes",
    },
    // --- Hopper Datacenter (sm_90a) ---
    SkuGpu {
        id: "h100-pcie",
        nome: "NVIDIA H100 80GB PCIe",
        pci_device_id: 0x2331_10DE,
        sm: ArquiteturaSm::Sm90a,
        sms: 114,
        vram_gib: 80,
        l2_mib: 50.0,
        banda_gbs: 2039.0,
        fp32_tflops: 51.0,
        bf16_fp32acc_tflops: 756.0,
        fp16_fp16acc_tflops: 756.0,
        fp8_tflops: 1513.0,
        preco_hora_usd: 2.19,
        boa_para_render_cronista: false,
        estrategia_silicio: "TMA + wgmma (M>=64) + warp specialization produtor/consumidor/controle + Clusters/DSMEM",
    },
    SkuGpu {
        id: "h100-sxm",
        nome: "NVIDIA H100 80GB SXM5",
        pci_device_id: 0x2330_10DE,
        sm: ArquiteturaSm::Sm90a,
        sms: 132,
        vram_gib: 80,
        l2_mib: 50.0,
        banda_gbs: 3350.0,
        fp32_tflops: 67.0,
        bf16_fp32acc_tflops: 989.0,
        fp16_fp16acc_tflops: 989.0,
        fp8_tflops: 1979.0,
        preco_hora_usd: 2.69,
        boa_para_render_cronista: false,
        estrategia_silicio: "TMA + wgmma (M>=64) + warp specialization + Thread Block Clusters/DSMEM (3,35 TB/s)",
    },
    SkuGpu {
        id: "h200",
        nome: "NVIDIA H200 141GB SXM",
        pci_device_id: 0x2335_10DE,
        sm: ArquiteturaSm::Sm90a,
        sms: 132,
        vram_gib: 141,
        l2_mib: 50.0,
        banda_gbs: 4800.0,
        fp32_tflops: 67.0,
        bf16_fp32acc_tflops: 989.0,
        fp16_fp16acc_tflops: 989.0,
        fp8_tflops: 1979.0,
        preco_hora_usd: 3.59,
        boa_para_render_cronista: false,
        estrategia_silicio: "TMA + wgmma (M>=64) + Clusters/DSMEM + 4,8 TB/s HBM3e (141GB)",
    },
    // --- Blackwell Datacenter (sm_100a — cubin separado) ---
    SkuGpu {
        id: "b200",
        nome: "NVIDIA B200 180GB SXM (Blackwell Datacenter)",
        pci_device_id: 0x2901_10DE,
        sm: ArquiteturaSm::Sm100a,
        sms: 148,
        vram_gib: 180,
        l2_mib: 128.0,
        banda_gbs: 8000.0,
        fp32_tflops: 80.0,
        bf16_fp32acc_tflops: 2250.0,
        fp16_fp16acc_tflops: 2250.0,
        fp8_tflops: 4500.0,
        preco_hora_usd: 5.49,
        boa_para_render_cronista: false,
        estrategia_silicio: "cubin sm_100a dedicado: tcgen05 (M>=64) + TMEM + MXFP8/NVFP4 estritamente sob gate",
    },
    // --- Blackwell Consumer / Workstation (sm_120 — cubin separado) ---
    SkuGpu {
        id: "rtx-5070",
        nome: "NVIDIA GeForce RTX 5070 12GB",
        pci_device_id: 0x2F04_10DE,
        sm: ArquiteturaSm::Sm120,
        sms: 48,
        vram_gib: 12,
        l2_mib: 48.0,
        banda_gbs: 672.0,
        fp32_tflops: 30.9,
        bf16_fp32acc_tflops: 61.8,
        fp16_fp16acc_tflops: 123.6,
        fp8_tflops: 247.0,
        preco_hora_usd: 0.32,
        boa_para_render_cronista: true,
        estrategia_silicio: "cubin sm_120 dedicado: L2 pinning 48MB + mma.sync Blackwell + MXFP8/NVFP4 sob gate",
    },
    SkuGpu {
        id: "rtx-5080",
        nome: "NVIDIA GeForce RTX 5080 16GB",
        pci_device_id: 0x2C02_10DE,
        sm: ArquiteturaSm::Sm120,
        sms: 84,
        vram_gib: 16,
        l2_mib: 64.0,
        banda_gbs: 960.0,
        fp32_tflops: 56.3,
        bf16_fp32acc_tflops: 112.6,
        fp16_fp16acc_tflops: 225.2,
        fp8_tflops: 450.0,
        preco_hora_usd: 0.49,
        boa_para_render_cronista: true,
        estrategia_silicio: "cubin sm_120 dedicado: L2 pinning 64MB + GDDR7 960GB/s + MXFP8/NVFP4 sob gate",
    },
    SkuGpu {
        id: "rtx-5090",
        nome: "NVIDIA GeForce RTX 5090 32GB",
        pci_device_id: 0x2B85_10DE,
        sm: ArquiteturaSm::Sm120,
        sms: 170,
        vram_gib: 32,
        l2_mib: 96.0,
        banda_gbs: 1792.0,
        fp32_tflops: 104.8,
        bf16_fp32acc_tflops: 209.5,
        fp16_fp16acc_tflops: 419.1,
        fp8_tflops: 838.0,
        preco_hora_usd: 0.89,
        boa_para_render_cronista: true,
        estrategia_silicio: "cubin sm_120 dedicado: 170 SMs + L2 96MB pinada + GDDR7 1,79TB/s + MXFP8/NVFP4 sob gate",
    },
    SkuGpu {
        id: "rtx-pro-6000-blackwell",
        nome: "NVIDIA RTX PRO 6000 Blackwell 96GB",
        pci_device_id: 0x2BB1_10DE,
        sm: ArquiteturaSm::Sm120,
        sms: 188,
        vram_gib: 96,
        l2_mib: 128.0,
        banda_gbs: 1792.0,
        fp32_tflops: 125.0,
        bf16_fp32acc_tflops: 250.0,
        fp16_fp16acc_tflops: 500.0,
        fp8_tflops: 1000.0,
        preco_hora_usd: 1.59,
        boa_para_render_cronista: true,
        estrategia_silicio: "cubin sm_120 dedicado: 188 SMs + 96GB VRAM + 128MB L2 pinada + MXFP8/NVFP4 sob gate",
    },
];

/// Normaliza apelidos do usuário (`"3060"`, `"RTX 5090"`, `"h100"`, `"pro6000"`, etc.) para uma SKU do catálogo.
#[must_use]
pub fn buscar_sku(consulta: &str) -> Option<&'static SkuGpu> {
    let q: String = consulta
        .to_ascii_lowercase()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect();
    // 1. Correspondência exata normalizada
    if let Some(sku) = CATALOGO_SKUS.iter().find(|s| {
        let id_norm: String = s.id.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
        id_norm == q
    }) {
        return Some(sku);
    }
    // 2. Apelidos comuns
    let alias = match q.as_str() {
        "3060" => "rtx-3060",
        "3080" => "rtx-3080",
        "3090" => "rtx-3090",
        "4070" => "rtx-4070",
        "4080" => "rtx-4080",
        "4090" => "rtx-4090",
        "6000ada" | "rtx6000ada" => "rtx-6000-ada",
        "5070" => "rtx-5070",
        "5080" => "rtx-5080",
        "5090" => "rtx-5090",
        "pro6000" | "rtxpro6000" | "pro6000blackwell" | "6000blackwell" => "rtx-pro-6000-blackwell",
        "a100" | "a10080" => "a100-80gb",
        "a10040" => "a100-40gb",
        "h100" => "h100-sxm",
        _ => "",
    };
    if !alias.is_empty() {
        return CATALOGO_SKUS.iter().find(|s| s.id == alias);
    }
    // 3. Substring no nome comercial
    CATALOGO_SKUS.iter().find(|s| {
        let nome_norm: String = s
            .nome
            .to_ascii_lowercase()
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .collect();
        nome_norm.contains(&q)
    })
}

/// Busca SKU pelo PCI Device ID exato (`0x250410DE` -> RTX 3060) ou pelo nome reportado pelo driver.
#[must_use]
pub fn identificar_sku(pci_device_id: u32, nome_driver: &str) -> Option<&'static SkuGpu> {
    if pci_device_id != 0
        && let Some(sku) = CATALOGO_SKUS.iter().find(|s| s.pci_device_id == pci_device_id)
    {
        return Some(sku);
    }
    let norm: String = nome_driver
        .to_ascii_lowercase()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect();
    // Ordem do mais específico para o mais genérico (ex.: L40S antes de L40 e L4; RTX 6000 Blackwell antes de 6000 Ada)
    for sku in CATALOGO_SKUS.iter().rev() {
        let id_norm: String = sku.id.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
        if norm.contains(&id_norm) {
            return Some(sku);
        }
    }
    None
}

#[cfg(test)]
mod testes {
    use super::*;

    #[test]
    fn catalogo_tem_pelo_menos_20_skus_e_cubins_separados_blackwell() {
        assert!(CATALOGO_SKUS.len() >= 20, "apenas {} SKUs", CATALOGO_SKUS.len());
        let b200 = buscar_sku("b200").expect("b200");
        let rtx5090 = buscar_sku("rtx-5090").expect("rtx-5090");
        assert_eq!(b200.sm, ArquiteturaSm::Sm100a);
        assert_eq!(rtx5090.sm, ArquiteturaSm::Sm120);
        assert_ne!(b200.nome_cubin(), rtx5090.nome_cubin());
    }
}
