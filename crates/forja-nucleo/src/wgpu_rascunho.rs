//! Backend `wgpu` opcional **exclusivamente para rascunho local portátil** sem GPU NVIDIA CUDA.

use anyhow::{Context, Result};

/// Relatório leve do adaptador `wgpu` disponível para rascunho.
#[derive(Debug, Clone)]
pub struct InfoWgpuRascunho {
    /// Nome do adaptador reportado pelo `wgpu`.
    pub nome: String,
    /// Backend gráfico (`Vulkan`, `Dx12`, `Metal`).
    pub backend: String,
}

/// Detecta o adaptador `wgpu` disponível (apenas rascunho; treino real usa CUDA/PTX).
pub fn inspecionar_wgpu() -> Result<InfoWgpuRascunho> {
    let inst = wgpu::Instance::default();
    let adapter = pollster::block_on(inst.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
    }))
    .context("nenhum adaptador wgpu encontrado")?;
    let info = adapter.get_info();
    Ok(InfoWgpuRascunho {
        nome: info.name,
        backend: format!("{:?}", info.backend),
    })
}
