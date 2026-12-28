//! Algoritmos plugáveis da **Forja**:
//! - **PPO + TBPTT / GAE fundido** (estritamente FP32 nas vantagens, valor e AdamW)
//! - **Núcleos recorrentes:** GRU, LSTM e SSM (diagonal estilo S4D/Mamba)
//! - **Curiosidade intrínseca:** Ensemble de 4 previsoras MLP e RND
//! - **Populações:** Self-Play / PBT / ELO e ES / MAP-Elites
//! - **Conectoma biológico esparso:** Solver **LIF CSR** com deltas por instância (`Janelia MaleCNS`, 165k neurônios)
#![deny(missing_docs)]

use std::collections::BTreeMap;

use forja_abi::{Algoritmo, regua_historica};
use serde::{Deserialize, Serialize};

/// Núcleo recorrente selecionável no algoritmo.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NucleoRecorrente {
    /// Gated Recurrent Unit (padrão de referência, portões sempre em FP32).
    Gru {
        /// Dimensão oculta `H`.
        oculto: usize,
    },
    /// Long Short-Term Memory (portões i/f/g/o + célula `c_t` sempre em FP32).
    Lstm {
        /// Dimensão oculta `H`.
        oculto: usize,
    },
    /// State Space Model diagonal (`h_t = A * h_{t-1} + B * x_t`, estável em FP32).
    Ssm {
        /// Dimensão de estado `D`.
        estado: usize,
    },
}

/// Módulo de curiosidade intrínseca plugável.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum CuriosidadeIntrinseca {
    /// Ensemble de `N` previsoras MLP (padrão: 4 previsoras de curiosidade).
    EnsembleMlp {
        /// Quantidade de redes no ensemble.
        redes: usize,
        /// Peso da recompensa intrínseca.
        peso: f32,
    },
    /// Random Network Distillation (rede alvo congelada + preditora treinável).
    Rnd {
        /// Dimensão da projeção aleatória.
        dim_saida: usize,
        /// Peso da recompensa intrínseca.
        peso: f32,
    },
}

/// Hiperparâmetros do PPO + TBPTT / GAE (sempre acumulados e atualizados em FP32).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConfigPpo {
    /// Fator de desconto `gamma`.
    pub gamma: f32,
    /// Parâmetro `lambda` do GAE.
    pub gae_lambda: f32,
    /// Faixa de clipping da razão de importância (`epsilon`).
    pub clip_eps: f32,
    /// Coeficiente de perda do crítico.
    pub coef_valor: f32,
    /// Coeficiente de bônus de entropia.
    pub coef_entropia: f32,
    /// Taxa de aprendizado do AdamW FP32.
    pub lr: f32,
    /// Limiar de divergência KL que aciona aborto automático (`CodigoGuarda::ExplosaoKl`).
    pub kl_max_aborto: f32,
    /// Janela de Truncated BPTT (passos).
    pub janela_tbptt: u32,
    /// Núcleo recorrente escolhido.
    pub recorrente: NucleoRecorrente,
    /// Curiosidade intrínseca opcional.
    pub curiosidade: Option<CuriosidadeIntrinseca>,
}

impl Default for ConfigPpo {
    fn default() -> Self {
        Self {
            gamma: 0.99,
            gae_lambda: 0.95,
            clip_eps: 0.20,
            coef_valor: 0.5,
            coef_entropia: 0.01,
            lr: 3e-4,
            kl_max_aborto: 0.15,
            janela_tbptt: 32,
            recorrente: NucleoRecorrente::Gru { oculto: regua_historica::GRU_H },
            curiosidade: Some(CuriosidadeIntrinseca::EnsembleMlp {
                redes: regua_historica::NUM_PREVISORAS,
                peso: 0.25,
            }),
        }
    }
}

/// Algoritmo PPO + TBPTT + GRU(`H=64`) + 4 Previsoras MLP de curiosidade intrínseca.
#[derive(Debug, Clone, Default)]
pub struct PpoGruCuriosidade {
    /// Configuração PPO/TBPTT/GAE.
    pub cfg: ConfigPpo,
}

impl Algoritmo for PpoGruCuriosidade {
    fn nome(&self) -> &'static str {
        "ppo-tbptt-gru64-curiosidade4mlp"
    }

    fn num_parametros(&self) -> usize {
        regua_historica::TOTAL_PARAMETROS
    }

    fn flops_por_passo(&self) -> f64 {
        regua_historica::FLOPS_POR_PASSO_REAL
    }
}

/// Liga de **Self-Play / PBT (Population-Based Training)** com ranking **ELO**.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LigaSelfPlayPbt {
    /// Rating ELO de cada política (`id -> elo`).
    pub elo: Vec<f64>,
    /// Taxas de aprendizado por política (mutadas no PBT).
    pub lrs: Vec<f32>,
    /// Fator K do ELO.
    pub k_elo: f64,
}

impl LigaSelfPlayPbt {
    /// Cria liga com `n` políticas inicializadas em ELO 1000.
    #[must_use]
    pub fn nova(n: usize, lr_inicial: f32) -> Self {
        Self {
            elo: vec![1000.0; n.max(2)],
            lrs: vec![lr_inicial; n.max(2)],
            k_elo: 32.0,
        }
    }

    /// Atualiza o ranking ELO após uma partida (`score_a`: 1.0 vitória, 0.5 empate, 0.0 derrota).
    pub fn registrar_duelo(&mut self, a: usize, b: usize, score_a: f64) {
        if a >= self.elo.len() || b >= self.elo.len() || a == b {
            return;
        }
        let exp_a = 1.0 / (1.0 + 10f64.powf((self.elo[b] - self.elo[a]) / 400.0));
        let delta = self.k_elo * (score_a - exp_a);
        self.elo[a] += delta;
        self.elo[b] -= delta;
    }

    /// Passo de exploração/aproveitamento PBT: retorna pares `(destino_pior, origem_melhor)` para copiar pesos.
    #[must_use]
    pub fn pares_pbt(&self, fracao: f32) -> Vec<(usize, usize)> {
        let mut ordem: Vec<usize> = (0..self.elo.len()).collect();
        ordem.sort_by(|&i, &j| self.elo[j].total_cmp(&self.elo[i]));
        let k = ((self.elo.len() as f32 * fracao).round() as usize).clamp(1, self.elo.len() / 2);
        (0..k)
            .map(|i| (ordem[self.elo.len() - 1 - i], ordem[i]))
            .collect()
    }
}

/// Entrada do arquivo **ES / MAP-Elites** (diversidade comportamental + evolução sem gradiente).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EliteMapa {
    /// Aptidão medida.
    pub aptidao: f32,
    /// Identificador do genoma/checkpoint associado.
    pub genoma_id: u64,
}

/// Arquivo **MAP-Elites** sobre descritor comportamental 2D discretizado.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ArquivoMapElites {
    /// Células preenchidas `(bx, by) -> EliteMapa`.
    pub celulas: BTreeMap<(i32, i32), EliteMapa>,
}

impl ArquivoMapElites {
    /// Insere um candidato se a célula estiver vazia ou se ele superar a elite atual.
    pub fn tentar_inserir(&mut self, descritor: (i32, i32), aptidao: f32, genoma_id: u64) -> bool {
        match self.celulas.get(&descritor) {
            Some(atual) if atual.aptidao >= aptidao => false,
            _ => {
                self.celulas.insert(descritor, EliteMapa { aptidao, genoma_id });
                true
            }
        }
    }
}

/// Conectoma biológico esparso em formato **CSR** com suporte a deltas por instância e lesões (`Janelia MaleCNS`).
#[derive(Debug, Clone)]
pub struct ConectomaCsrLif {
    /// Quantidade de neurônios (`~165_000` no `Janelia MaleCNS`).
    pub num_neuronios: u32,
    /// Ponteiros de linha CSR (`num_neuronios + 1`).
    pub row_ptr: Vec<u32>,
    /// Índices pré-sinápticos (`nnz`).
    pub col_idx: Vec<u32>,
    /// Pesos sinápticos base (`nnz`), imutáveis e compartilhados entre todas as instâncias na VRAM.
    pub w_base: Vec<f32>,
}

impl ConectomaCsrLif {
    /// Constrói um mini-conectoma sintético determinístico para testes rápidos de kernel LIF CSR.
    #[must_use]
    pub fn sintetico(num_neuronios: u32, grau_medio: u32) -> Self {
        let mut row_ptr = Vec::with_capacity(num_neuronios as usize + 1);
        let mut col_idx = Vec::with_capacity((num_neuronios * grau_medio) as usize);
        let mut w_base = Vec::with_capacity((num_neuronios * grau_medio) as usize);
        row_ptr.push(0);
        let mut estado = 0x51A9_5E01u64;
        for n in 0..num_neuronios {
            for k in 0..grau_medio {
                estado = estado.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let pre = ((estado >> 32) as u32) % num_neuronios;
                let sinal = if (n + k) % 5 == 0 { -1.2 } else { 0.35 };
                col_idx.push(pre);
                w_base.push(sinal);
            }
            row_ptr.push(col_idx.len() as u32);
        }
        Self { num_neuronios, row_ptr, col_idx, w_base }
    }

    /// Estima a VRAM necessária para `num_instancias` cópias do `Janelia MaleCNS` (165k neurônios, ~30M sinapses),
    /// compartilhando 1 grafo CSR base + estado (`v`, `ref`, `spikes_prev/next`, máscara) por instância.
    #[must_use]
    pub fn estimar_vram_malecns_mib(num_instancias: u32, deltas_por_instancia: u32) -> f64 {
        let neuronios = 165_000u64;
        let nnz_base = 30_000_000u64;
        let bytes_base_csr = (neuronios + 1) * 4 + nnz_base * (4 + 4); // ~240 MB compartilhados!
        let bytes_estado_por_inst = neuronios * (4 + 1 + 1 + 1 + 1);   // 8 B/neurônio = ~1,32 MB/mosca!
        let bytes_deltas = u64::from(deltas_por_instancia) * 8;
        let total = bytes_base_csr + u64::from(num_instancias) * (bytes_estado_por_inst + bytes_deltas);
        total as f64 / (1024.0 * 1024.0)
    }
}

impl Algoritmo for ConectomaCsrLif {
    fn nome(&self) -> &'static str {
        "lif-csr-esparso-deltas"
    }

    fn num_parametros(&self) -> usize {
        self.w_base.len()
    }

    fn flops_por_passo(&self) -> f64 {
        // ~2 ops por sinapse ativa (taxa média de disparo ~5%) + integração LIF
        (self.w_base.len() as f64) * 0.10 + f64::from(self.num_neuronios) * 8.0
    }
}

#[cfg(test)]
mod testes {
    use super::*;

    #[test]
    fn elo_e_map_elites_funcionam() {
        let mut liga = LigaSelfPlayPbt::nova(4, 3e-4);
        liga.registrar_duelo(0, 1, 1.0);
        assert!(liga.elo[0] > 1000.0 && liga.elo[1] < 1000.0);
        assert!(!liga.pares_pbt(0.25).is_empty());

        let mut mapa = ArquivoMapElites::default();
        assert!(mapa.tentar_inserir((1, 2), 10.0, 1));
        assert!(!mapa.tentar_inserir((1, 2), 9.0, 2));
        assert!(mapa.tentar_inserir((1, 2), 12.0, 3));
    }

    #[test]
    fn malecns_1000_moscas_cabe_folgado_em_12gb_vram() {
        let mib = ConectomaCsrLif::estimar_vram_malecns_mib(1000, 4096);
        assert!(mib < 2_500.0, "1000 moscas ocuparam {mib:.1} MiB");
    }
}
