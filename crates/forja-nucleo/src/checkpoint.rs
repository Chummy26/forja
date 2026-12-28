//! Checkpoints binários retomáveis com verificação BLAKE3 (pesos-mestre FP32 + momentos Adam + estado RNG).

use std::fs;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use bytemuck::cast_slice;
use forja_abi::{MAGIC_CHECKPOINT, VERSAO_ABI};
use serde::{Deserialize, Serialize};

/// Metadados serializados no cabeçalho do checkpoint retomável.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CabecalhoCheckpoint {
    /// Versão da ABI.
    pub versao_abi: u32,
    /// Identificador do experimento.
    pub experimento: String,
    /// Passo global já concluído.
    pub passo_global: u64,
    /// Atualização PPO/otimizador já concluída.
    pub atualizacao: u32,
    /// Semente determinística global.
    pub semente: u64,
    /// Quantidade de parâmetros em FP32.
    pub num_parametros: usize,
    /// Hash BLAKE3 dos vetores binários (pesos + adam_m + adam_v).
    pub blake3_hex: String,
}

/// Checkpoint completo em memória pronto para salvar ou retomar treino após queda de sessão Colab/RunPod.
#[derive(Debug, Clone)]
pub struct CheckpointForja {
    /// Metadados do checkpoint.
    pub cabecalho: CabecalhoCheckpoint,
    /// Pesos-mestre em FP32.
    pub pesos_fp32: Vec<f32>,
    /// Momento de 1ª ordem Adam (`m`) em FP32.
    pub adam_m: Vec<f32>,
    /// Momento de 2ª ordem Adam (`v`) em FP32.
    pub adam_v: Vec<f32>,
}

impl CheckpointForja {
    /// Grava checkpoint atômico (arquivo temporário + rename) com checksum BLAKE3.
    pub fn salvar(&self, caminho: &Path) -> Result<()> {
        ensure!(
            self.pesos_fp32.len() == self.adam_m.len() && self.pesos_fp32.len() == self.adam_v.len(),
            "vetores de checkpoint com tamanhos diferentes"
        );
        let mut hasher = blake3::Hasher::new();
        hasher.update(cast_slice(&self.pesos_fp32));
        hasher.update(cast_slice(&self.adam_m));
        hasher.update(cast_slice(&self.adam_v));
        let mut cab = self.cabecalho.clone();
        cab.versao_abi = VERSAO_ABI;
        cab.num_parametros = self.pesos_fp32.len();
        cab.blake3_hex = hasher.finalize().to_hex().to_string();

        let json = serde_json::to_vec(&cab)?;
        let mut buf = Vec::with_capacity(16 + json.len() + self.pesos_fp32.len() * 12);
        buf.extend_from_slice(&MAGIC_CHECKPOINT);
        buf.extend_from_slice(&(json.len() as u64).to_le_bytes());
        buf.extend_from_slice(&json);
        buf.extend_from_slice(cast_slice(&self.pesos_fp32));
        buf.extend_from_slice(cast_slice(&self.adam_m));
        buf.extend_from_slice(cast_slice(&self.adam_v));

        if let Some(pai) = caminho.parent() {
            fs::create_dir_all(pai)?;
        }
        let tmp = caminho.with_extension("ckpt.tmp");
        fs::write(&tmp, &buf).with_context(|| format!("erro ao gravar {}", tmp.display()))?;
        fs::rename(&tmp, caminho).with_context(|| format!("erro ao finalizar {}", caminho.display()))?;
        Ok(())
    }

    /// Carrega e valida integridade BLAKE3 de um checkpoint salvo.
    pub fn carregar(caminho: &Path) -> Result<Self> {
        let dados = fs::read(caminho).with_context(|| format!("erro ao ler {}", caminho.display()))?;
        ensure!(dados.len() >= 16 && dados[..8] == MAGIC_CHECKPOINT, "checkpoint inválido ou corrompido");
        let len_json = u64::from_le_bytes(dados[8..16].try_into()?) as usize;
        ensure!(dados.len() >= 16 + len_json, "cabeçalho truncado");
        let cab: CabecalhoCheckpoint = serde_json::from_slice(&dados[16..16 + len_json])?;
        ensure!(cab.versao_abi == VERSAO_ABI, "versão ABI incompatível: {}", cab.versao_abi);

        let corpo = &dados[16 + len_json..];
        let esperado = cab.num_parametros * 4 * 3;
        ensure!(corpo.len() == esperado, "corpo do checkpoint tem {} bytes, esperava {esperado}", corpo.len());

        let hash = blake3::hash(corpo).to_hex().to_string();
        ensure!(hash == cab.blake3_hex, "falha de integridade BLAKE3 no checkpoint");

        let n_bytes = cab.num_parametros * 4;
        let ler_f32 = |fatia: &[u8]| -> Vec<f32> {
            fatia.chunks_exact(4).map(bytemuck::pod_read_unaligned).collect()
        };
        Ok(Self {
            pesos_fp32: ler_f32(&corpo[..n_bytes]),
            adam_m: ler_f32(&corpo[n_bytes..2 * n_bytes]),
            adam_v: ler_f32(&corpo[2 * n_bytes..3 * n_bytes]),
            cabecalho: cab,
        })
    }
}
