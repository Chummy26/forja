//! Corpos rígidos 3D e poses compactas (`20 B/corpo/tick`).

use std::fs::File;
use std::path::Path;

use bytemuck::{Pod, Zeroable};
use memmap2::Mmap;
use serde::{Deserialize, Serialize};

use super::Erro;

/// Geometria primitiva de uma peça rígida.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Feitio {
    /// Caixa (`medida` = semi-eixos).
    Caixa,
    /// Esfera (`medida[0]` = raio).
    Bola,
    /// Cápsula (`medida[0]` = raio, `medida[1]` = semi-altura reta).
    Capsula,
    /// Cilindro (`medida[0]` = raio, `medida[1]` = semi-altura).
    Cilindro,
    /// Poliedro irregular.
    Lasca,
}

/// Material visual da peça.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Material {
    /// Orgânico.
    Pele,
    /// Madeira.
    Madeira,
    /// Pedra.
    Pedra,
    /// Tijolo.
    Tijolo,
    /// Metal.
    Metal,
    /// Liso.
    Liso,
    /// Fundo fosco.
    Fundo,
    /// Emissivo.
    Luz,
    /// Tela emissiva.
    Tela,
    /// Céu.
    Ceu,
}

/// Peça vinculada a um corpo rígido.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Solido {
    /// Índice do corpo pai.
    pub corpo: u32,
    /// Geometria primitiva.
    pub feitio: Feitio,
    /// Dimensões.
    pub medida: [f32; 3],
    /// Material visual.
    pub material: Material,
    /// Cor em `#RRGGBB`.
    pub cor: String,
    /// Deslocamento local relativo ao corpo.
    #[serde(default)]
    pub lugar: [f32; 3],
    /// Quatérnio local `[x, y, z, w]`.
    #[serde(default = "sem_giro")]
    pub giro: [f32; 4],
}

fn sem_giro() -> [f32; 4] {
    [0.0, 0.0, 0.0, 1.0]
}

/// Conjunto de corpos rígidos de uma gravação.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Solidos {
    /// Quantidade de corpos móveis.
    pub corpos: usize,
    /// Peças visuais vinculadas.
    pub pecas: Vec<Solido>,
}

impl Solidos {
    pub(crate) fn conferir(&self) -> Result<(), Erro> {
        let bom = |p: &Solido| {
            (p.corpo as usize) < self.corpos && p.medida.iter().all(|m| m.is_finite() && *m > 0.0)
        };
        match self.pecas.iter().position(|p| !bom(p)) {
            None => Ok(()),
            Some(i) => Err(Erro::Tamanho(format!(
                "peça {i} com corpo ou medida inválida, em {} corpos",
                self.corpos
            ))),
        }
    }
}

/// Pose compacta de 20 bytes por corpo por tick (`solidos.bin`).
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct Pose {
    /// Centro `[x, y, z]` em unidades do mundo.
    pub lugar: [f32; 3],
    /// Quatérnio unitário `[x, y, z, w]` normalizado em `i16`.
    pub giro: [i16; 4],
}

impl Pose {
    /// Constrói uma [`Pose`] compacta a partir de posição e quatérnio unitário.
    #[must_use]
    pub fn nova(lugar: [f32; 3], giro: [f32; 4]) -> Self {
        Self {
            lugar,
            giro: giro.map(|v| (v.clamp(-1.0, 1.0) * 32767.0).round() as i16),
        }
    }

    /// Recupera o quatérnio `[x, y, z, w]` aproximado.
    #[must_use]
    pub fn giro(&self) -> [f32; 4] {
        self.giro.map(|v| f32::from(v) / 32767.0)
    }
}

/// Leitor mmap das poses 3D gravadas em `solidos.bin`.
pub struct Movimento {
    dados: Mmap,
    corpos: usize,
}

impl Movimento {
    pub(crate) fn abrir(pasta: &Path, s: &Solidos, ticks: usize) -> Result<Self, Erro> {
        s.conferir()?;
        let caminho = pasta.join("solidos.bin");
        let arquivo = File::open(&caminho).map_err(|e| Erro::Arquivo(caminho.clone(), e))?;
        // SAFETY: gravação finalizada e imutável durante a leitura.
        let dados = unsafe { Mmap::map(&arquivo) }.map_err(|e| Erro::Arquivo(caminho, e))?;
        if dados.len() != ticks * s.corpos * size_of::<Pose>() {
            return Err(Erro::Tamanho(format!(
                "solidos.bin tem {} bytes para {} corpos",
                dados.len(),
                s.corpos
            )));
        }
        Ok(Self {
            dados,
            corpos: s.corpos,
        })
    }

    /// Pose de um corpo no tick `tick`.
    #[must_use]
    pub fn pose(&self, tick: usize, corpo: usize) -> Pose {
        let n = size_of::<Pose>();
        let ticks = self.dados.len() / (n * self.corpos);
        let i = (tick.min(ticks - 1) * self.corpos + corpo) * n;
        bytemuck::pod_read_unaligned(&self.dados[i..i + n])
    }
}

/// Vértices do poliedro irregular de referência.
pub const LASCA: [[f32; 3]; 12] = [
    [-0.52, 0.86, 0.10], [0.60, 0.78, -0.12], [-0.44, -0.80, 0.06], [0.48, -0.90, 0.02],
    [0.06, -0.50, 0.92], [-0.08, 0.58, 0.80], [0.10, -0.46, -0.86], [0.02, 0.50, -0.94],
    [0.94, 0.06, -0.50], [0.80, -0.08, 0.58], [-0.90, 0.04, -0.44], [-0.84, -0.06, 0.54],
];

/// Faces triangulares de [`LASCA`].
pub const FACES_LASCA: [[u32; 3]; 20] = [
    [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
    [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
];
