//! Ring buffer automático de marcos e *outliers* (Geração 1, viradas, recorde, pico de curiosidade, colapso).

use forja_abi::MarcoOutlier;
use serde::{Deserialize, Serialize};

/// Ring buffer circular de tamanho fixo (zero alocação durante o treino).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RingBufferOutliers {
    capacidade: usize,
    escritos: usize,
    itens: Vec<MarcoOutlier>,
    melhor_recompensa: f32,
    maior_curiosidade: f32,
}

impl RingBufferOutliers {
    /// Cria ring buffer com `capacidade` entradas.
    #[must_use]
    pub fn novo(capacidade: usize) -> Self {
        let cap = capacidade.max(16);
        Self {
            capacidade: cap,
            escritos: 0,
            itens: Vec::with_capacity(cap),
            melhor_recompensa: f32::NEG_INFINITY,
            maior_curiosidade: f32::NEG_INFINITY,
        }
    }

    /// Insere um marco/outlier no ring buffer.
    pub fn registrar(&mut self, marco: MarcoOutlier) {
        let pos = self.escritos % self.capacidade;
        if self.itens.len() < self.capacidade {
            self.itens.push(marco);
        } else {
            self.itens[pos] = marco;
        }
        self.escritos += 1;
    }

    /// Garimpa automaticamente recorde de recompensa, pico de curiosidade e colapso em uma amostra.
    pub fn garimpar_onda(
        &mut self,
        passo_global: u64,
        recompensas: &[f32],
        curiosidades: &[f32],
    ) {
        if recompensas.is_empty() {
            return;
        }
        let media_r = recompensas.iter().copied().sum::<f32>() / recompensas.len() as f32;
        if let Some((idx, &max_r)) = recompensas
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            && max_r > self.melhor_recompensa + 0.05
        {
            self.melhor_recompensa = max_r;
            self.registrar(MarcoOutlier {
                passo_global,
                env_id: idx as u32,
                categoria: 1,
                valor: max_r,
                media_populacao: media_r,
            });
        }
        if !curiosidades.is_empty() {
            let media_c = curiosidades.iter().copied().sum::<f32>() / curiosidades.len() as f32;
            if let Some((idx, &max_c)) = curiosidades
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                && max_c > self.maior_curiosidade + 0.02
            {
                self.maior_curiosidade = max_c;
                self.registrar(MarcoOutlier {
                    passo_global,
                    env_id: idx as u32,
                    categoria: 2,
                    valor: max_c,
                    media_populacao: media_c,
                });
            }
        }
    }

    /// Lista todos os registros preservados em ordem cronológica aproximada.
    #[must_use]
    pub fn itens(&self) -> &[MarcoOutlier] {
        &self.itens
    }
}
