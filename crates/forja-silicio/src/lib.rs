//! Especialização real de silício da **Forja** (`--gpu`, `--planejar`, autotuner, CUDA/NVRTC/NVML).
#![deny(missing_docs)]

pub mod autotuner;
pub mod cuda_ffi;
pub mod nvml_ffi;
pub mod nvrtc_ffi;
pub mod planejador;
pub mod skus;

use anyhow::{Result, bail};
use forja_abi::ArquiteturaSm;

use crate::cuda_ffi::{DriverCuda, InfoDispositivoCuda};
use crate::nvml_ffi::MonitorNvml;
use crate::skus::{SkuGpu, buscar_sku, identificar_sku};

/// Resultado da resolução de `--gpu auto` ou `--gpu <sku>`.
#[derive(Debug, Clone)]
pub struct AlvoSilicio {
    /// Arquitetura SM alvo para compilação de kernels.
    pub sm: ArquiteturaSm,
    /// SKU catalogada (se reconhecida).
    pub sku: Option<&'static SkuGpu>,
    /// Dispositivo CUDA físico (presente quando executando localmente com `--gpu auto`).
    pub dispositivo_local: Option<InfoDispositivoCuda>,
    /// PCI Device ID real (NVML ou tabela de SKUs).
    pub pci_id: u32,
    /// Nome exibido ao usuário.
    pub nome: String,
    /// `true` quando estamos em modo cross-compile/planejamento para outra placa.
    pub modo_planejamento: bool,
}

/// Resolve `--gpu auto` (detecção real) ou `--gpu <sku>` (cross-compile / planejamento).
pub fn resolver_alvo_gpu(spec: &str, ordinal: i32) -> Result<AlvoSilicio> {
    let limpo = spec.trim();
    if limpo.eq_ignore_ascii_case("auto") {
        let drv = DriverCuda::carregar()?;
        let info = drv.inspecionar(ordinal)?;
        let pci_id = MonitorNvml::abrir(ordinal as u32)
            .map(|m| m.ler().pci_device_id)
            .unwrap_or(0);
        let sku = identificar_sku(pci_id, &info.nome);
        let pci_final = if pci_id != 0 {
            pci_id
        } else {
            sku.map_or(0, |s| s.pci_device_id)
        };
        return Ok(AlvoSilicio {
            sm: info.sm,
            sku,
            nome: info.nome.clone(),
            dispositivo_local: Some(info),
            pci_id: pci_final,
            modo_planejamento: false,
        });
    }

    if limpo.eq_ignore_ascii_case("wgpu") {
        return Ok(AlvoSilicio {
            sm: ArquiteturaSm::WgpuRascunho,
            sku: None,
            dispositivo_local: None,
            pci_id: 0,
            nome: "Backend wgpu (rascunho portátil)".into(),
            modo_planejamento: false,
        });
    }

    let Some(sku) = buscar_sku(limpo) else {
        let disponiveis: Vec<&str> = skus::CATALOGO_SKUS.iter().map(|s| s.id).collect();
        bail!("GPU '{limpo}' desconhecida. SKUs disponíveis: {}", disponiveis.join(", "));
    };

    // Verifica se a SKU pedida coincide com a placa local para saber se é execução real ou cross-compile
    let local_info = DriverCuda::carregar().ok().and_then(|d| d.inspecionar(ordinal).ok());
    let local_pci = MonitorNvml::abrir(ordinal as u32).map_or(0, |m| m.ler().pci_device_id);
    let mesma_local = local_info.as_ref().is_some_and(|i| {
        (local_pci != 0 && local_pci == sku.pci_device_id)
            || identificar_sku(local_pci, &i.nome).is_some_and(|s| s.id == sku.id)
    });

    Ok(AlvoSilicio {
        sm: sku.sm,
        sku: Some(sku),
        dispositivo_local: if mesma_local { local_info } else { None },
        pci_id: sku.pci_device_id,
        nome: sku.nome.to_owned(),
        modo_planejamento: !mesma_local,
    })
}
