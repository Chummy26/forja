//! Autotuner de 2 s cacheado por `(pci_id, sm, driver, env_hash)`.
//!
//! Seleciona automaticamente a combinação ótima de `(num_envs, passos_por_onda, modo_precisao, l2_pinning)`
//! rejeitando qualquer candidato com register spilling (`spill > 0`) ou falha de paridade numérica.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::Result;
use forja_abi::{ArquiteturaSm, ModoPrecisao};
use serde::{Deserialize, Serialize};

/// Chave única de cache do autotuner por silício, driver e experimento.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ChaveAutotune {
    /// PCI Device ID (ex.: `0x250410DE`).
    pub pci_id: u32,
    /// Tag SM (`sm_86`, `sm_89`, ...).
    pub sm: String,
    /// Versão numérica do driver CUDA.
    pub driver: i32,
    /// Hash BLAKE3 do experimento + versão da ABI.
    pub env_hash: String,
}

impl ChaveAutotune {
    /// Serializa a chave em formato legível determinístico para o mapa JSON.
    #[must_use]
    pub fn como_string(&self) -> String {
        format!("0x{:08X}:{}:{}:{}", self.pci_id, self.sm, self.driver, self.env_hash)
    }
}

/// Configuração ótima escolhida pelo autotuner.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConfigAutotune {
    /// Quantidade de ambientes paralelos simultâneos na VRAM.
    pub num_envs: u32,
    /// Passos fundidos por onda do megakernel persistente.
    pub passos_por_onda: u32,
    /// Modo de precisão validado por gate numérico.
    pub modo_precisao: ModoPrecisao,
    /// Se pinagem de L2 foi ativada.
    pub l2_pinning: bool,
    /// Vazão medida durante o autotune (passos/s).
    pub passos_por_segundo: f64,
    /// Bytes de spill verificados (sempre 0).
    pub spill_bytes: u32,
    /// Registradores por thread.
    pub registradores: u32,
    /// Tempo gasto na varredura em milissegundos.
    pub duracao_tune_ms: u64,
}

/// Candidato testado durante a varredura de ~2 s.
#[derive(Debug, Clone, Copy)]
pub struct CandidatoTune {
    /// Quantidade de ambientes paralelos (múltiplo de 64).
    pub num_envs: u32,
    /// Passos fundidos por onda.
    pub passos_por_onda: u32,
    /// Modo de precisão.
    pub modo_precisao: ModoPrecisao,
    /// Solicitar pinagem em L2.
    pub l2_pinning: bool,
}

/// Gera a grade enxuta de candidatos adaptada ao número de SMs e arquitetura da GPU.
#[must_use]
pub fn gerar_candidatos(sms: u32, sm: ArquiteturaSm, modo_forcado: Option<ModoPrecisao>) -> Vec<CandidatoTune> {
    // M = 64 agentes por CTA, 2 CTAs/SM -> onda cheia exata = sms * 128 (zero tail quantization!)
    let onda = (sms * 128).next_multiple_of(64).max(2048);
    let envs_1x = onda;
    let envs_2x = onda * 2;
    let envs_4x = onda * 4;
    let envs_8x = onda * 8;

    let modos: Vec<ModoPrecisao> = if let Some(m) = modo_forcado {
        vec![m]
    } else {
        match sm {
            ArquiteturaSm::Sm75 => vec![ModoPrecisao::HibridoFp16Previsoras, ModoPrecisao::Fp16AccFp32],
            ArquiteturaSm::Sm80 => vec![ModoPrecisao::Bf16AccFp32, ModoPrecisao::HibridoFp16Previsoras],
            ArquiteturaSm::Sm86 => vec![ModoPrecisao::HibridoFp16Previsoras, ModoPrecisao::Bf16AccFp32],
            ArquiteturaSm::Sm89 => vec![ModoPrecisao::HibridoFp16Previsoras, ModoPrecisao::Bf16AccFp32],
            ArquiteturaSm::Sm90a | ArquiteturaSm::Sm100a | ArquiteturaSm::Sm120 => {
                vec![ModoPrecisao::Bf16AccFp32, ModoPrecisao::HibridoFp16Previsoras]
            }
            ArquiteturaSm::WgpuRascunho => vec![ModoPrecisao::Fp32Estrito],
        }
    };

    let mut lista = Vec::new();
    let pin = sm.tem_l2_pinning_forte() || sm == ArquiteturaSm::Sm86;
    for &modo in &modos {
        for &(envs, passos) in &[
            (envs_1x, 64),
            (envs_2x, 64),
            (envs_4x, 64),
            (envs_4x, 128),
            (envs_8x, 64),
        ] {
            lista.push(CandidatoTune {
                num_envs: envs,
                passos_por_onda: passos,
                modo_precisao: modo,
                l2_pinning: pin,
            });
        }
    }
    lista
}

/// Calcula `env_hash` determinístico (BLAKE3 truncado em 16 hex) a partir do experimento + ABI + fonte.
#[must_use]
pub fn calcular_env_hash(experimento_id: &str, fonte_cuda: &str) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(experimento_id.as_bytes());
    hasher.update(&forja_abi::VERSAO_ABI.to_le_bytes());
    hasher.update(fonte_cuda.as_bytes());
    let hex = hasher.finalize().to_hex();
    hex[..16].to_owned()
}

/// Repositório persistente do cache de autotune em JSON.
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct CacheAutotune {
    entradas: BTreeMap<String, ConfigAutotune>,
}

impl CacheAutotune {
    /// Caminho padrão do arquivo de cache dentro de `forja/.cache/autotune.json`.
    #[must_use]
    pub fn caminho_padrao(raiz_forja: &Path) -> PathBuf {
        raiz_forja.join(".cache").join("autotune.json")
    }

    /// Carrega cache existente ou cria vazio se ainda não houver.
    #[must_use]
    pub fn carregar(caminho: &Path) -> Self {
        fs::read(caminho)
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default()
    }

    /// Consulta entrada para `(pci_id, sm, driver, env_hash)`.
    #[must_use]
    pub fn buscar(&self, chave: &ChaveAutotune) -> Option<&ConfigAutotune> {
        self.entradas.get(&chave.como_string())
    }

    /// Atualiza e persiste o cache em disco.
    pub fn salvar(&mut self, chave: &ChaveAutotune, cfg: ConfigAutotune, caminho: &Path) -> Result<()> {
        self.entradas.insert(chave.como_string(), cfg);
        if let Some(pai) = caminho.parent() {
            fs::create_dir_all(pai)?;
        }
        fs::write(caminho, serde_json::to_vec_pretty(self)?)?;
        Ok(())
    }
}
