use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use super::Erro;

/// Tipo de leitura sensorial de um grupo de entradas da rede.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Leitura {
    /// Escalar único.
    Valor,
    /// Direção `(sin, cos, proximidade)` até `alcance`.
    Direcao {
        /// Alcance máximo.
        alcance: f32,
    },
    /// Conjunto de raios sensoriais.
    Raios {
        /// Ângulos relativos ao rumo em radianos.
        angulos: Vec<f32>,
        /// Alcance máximo de cada raio.
        alcance: f32,
    },
}

/// Grupo nomeado de entradas sensoriais da rede.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Entrada {
    /// Rótulo curto do sensor.
    pub nome: String,
    /// Formato de leitura.
    pub leitura: Leitura,
}

impl Entrada {
    /// Quantidade de neurônios de entrada do grupo.
    #[must_use]
    pub fn tamanho(&self) -> usize {
        match &self.leitura {
            Leitura::Valor => 1,
            Leitura::Direcao { .. } => 3,
            Leitura::Raios { angulos, .. } => angulos.len(),
        }
    }
}

/// Metadados da rede neural gravada (`pesos.f32` + `ativacoes.i8`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Rede {
    /// Neurônios por camada, da entrada à saída.
    pub camadas: Vec<usize>,
    /// Grupos sensoriais de entrada.
    pub entradas: Vec<Entrada>,
    /// Rótulo de cada saída.
    pub saidas: Vec<String>,
    /// Índices dos agentes com ativações gravadas.
    pub observados: Vec<usize>,
    /// Curva de desempenho ao longo das atualizações.
    pub curva: Vec<f32>,
    /// Atualização correspondente a cada snapshot de pesos.
    pub versoes: Vec<u32>,
    /// Índice do snapshot de pesos ativo em cada tick.
    pub em_uso: Vec<u16>,
}

impl Rede {
    /// Total de neurônios em todas as camadas.
    #[must_use]
    pub fn neuronios(&self) -> usize {
        self.camadas.iter().sum()
    }

    /// Total de parâmetros (pesos + vieses) por snapshot.
    #[must_use]
    pub fn pesos(&self) -> usize {
        self.camadas.windows(2).map(|c| (c[0] + 1) * c[1]).sum()
    }

    pub(crate) fn conferir(&self, agentes: usize) -> Result<(), Erro> {
        let entrada: usize = self.entradas.iter().map(Entrada::tamanho).sum();
        let certo = self.camadas.len() >= 2
            && self.camadas.first() == Some(&entrada)
            && self.camadas.last() == Some(&self.saidas.len())
            && self.observados.iter().all(|&i| i < agentes);
        if certo {
            Ok(())
        } else {
            Err(Erro::Tamanho(format!(
                "rede com camadas {:?}, {entrada} entradas e {} saídas",
                self.camadas,
                self.saidas.len()
            )))
        }
    }
}

/// Pesos e ativações carregados da gravação.
pub struct Memoria {
    pesos: Vec<f32>,
    ativacoes: Vec<i8>,
    por_foto: usize,
    por_agente: usize,
    por_tick: usize,
}

impl Memoria {
    pub(crate) fn abrir(pasta: &Path, r: &Rede, ticks: usize, agentes: usize) -> Result<Self, Erro> {
        r.conferir(agentes)?;
        let ler = |nome: &str| {
            let c = pasta.join(nome);
            fs::read(&c).map_err(|e| Erro::Arquivo(c, e))
        };
        let pesos: Vec<f32> = ler("pesos.f32")?
            .chunks_exact(4)
            .map(bytemuck::pod_read_unaligned)
            .collect();
        let ativacoes: Vec<i8> = bytemuck::cast_slice(&ler("ativacoes.i8")?).to_vec();
        let m = Self {
            pesos,
            ativacoes,
            por_foto: r.pesos(),
            por_agente: r.neuronios(),
            por_tick: r.neuronios() * r.observados.len(),
        };
        let fotos = r.versoes.len();
        let certo = fotos > 0
            && m.pesos.len() == fotos * m.por_foto
            && m.ativacoes.len() == ticks * m.por_tick
            && r.em_uso.len() == ticks
            && r.em_uso.iter().all(|&v| usize::from(v) < fotos);
        if certo {
            Ok(m)
        } else {
            Err(Erro::Tamanho(format!(
                "rede com {} pesos e {} ativações",
                m.pesos.len(),
                m.ativacoes.len()
            )))
        }
    }

    /// Pesos de um snapshot.
    #[must_use]
    pub fn pesos(&self, foto: usize) -> &[f32] {
        &self.pesos[foto * self.por_foto..(foto + 1) * self.por_foto]
    }

    /// Ativações quantizadas (`i8`) de um observado em um tick.
    #[must_use]
    pub fn ativacoes(&self, tick: usize, observado: usize) -> &[i8] {
        let ini = tick * self.por_tick + observado * self.por_agente;
        &self.ativacoes[ini..ini + self.por_agente]
    }
}
