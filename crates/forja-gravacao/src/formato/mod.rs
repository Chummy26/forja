//! Formato binário compacto de gravação de simulações da Forja (compatível bit-a-bit com o Cronista).
//!
//! Uma gravação é uma pasta com `meta.json`, `terreno.f32` e `ticks.bin`; com rede treinada,
//! também `pesos.f32` e `ativacoes.i8`; com corpos rígidos, `solidos.bin`. Cada tick guarda
//! um [`Registro`] de 16 bytes por agente, pronto para upload direto em GPU sem conversão.

mod leitor;
mod rede;
mod solidos;
mod terreno;

use std::f32::consts::{PI, TAU};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

pub use leitor::Gravacao;
pub use rede::{Entrada, Leitura, Memoria, Rede};
pub use solidos::{FACES_LASCA, Feitio, LASCA, Material, Movimento, Pose, Solido, Solidos};
pub use terreno::Terreno;

/// Altura que corresponde ao maior valor gravável de y.
pub const ALTURA_MAX: f32 = 128.0;

/// Falhas ao gravar ou ler uma gravação binária.
#[derive(Debug, thiserror::Error)]
pub enum Erro {
    /// Falha de leitura ou escrita em disco.
    #[error("arquivo {0}: {1}")]
    Arquivo(PathBuf, std::io::Error),
    /// O `meta.json` não pôde ser lido ou escrito.
    #[error("meta.json: {0}")]
    Meta(#[from] serde_json::Error),
    /// Os dados não batem com o que o `meta.json` declara.
    #[error("gravação inconsistente: {0}")]
    Tamanho(String),
}

/// Estado discreto de ação do agente para visualização e telemetria.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Acao {
    /// Parado.
    Parado = 0,
    /// Andando.
    Andar = 1,
    /// Coletando recurso.
    Coletar = 2,
    /// Carregando item.
    Carregar = 3,
    /// Atacando.
    Atacar = 4,
    /// Inativo / abatido.
    Morto = 5,
    /// Comemorando.
    Comemorar = 6,
    /// Remando.
    Remar = 7,
    /// Sentado.
    Sentar = 8,
}

/// Registro compacto de 16 bytes por agente por tick (`ticks.bin`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
#[repr(C)]
pub struct Registro {
    /// x, y, z e rumo normalizados em `i16`.
    pub mov: [i16; 4],
    /// Índice em [`Meta::grupos`].
    pub grupo: u8,
    /// Valor de [`Acao`].
    pub acao: u8,
    /// Energia de 0 a 255.
    pub energia: u8,
    /// Tamanho, onde 255 equivale a 2.
    pub tamanho: u8,
    /// Distância percorrida acumulada em 1/256 de unidade.
    pub passo: u16,
    /// Reservado.
    pub livre: u16,
}

/// Estado de um agente em unidades do mundo.
#[derive(Debug, Clone, Copy)]
pub struct Agente {
    /// Posição leste-oeste.
    pub x: f32,
    /// Posição norte-sul.
    pub z: f32,
    /// Altura; `None` posiciona sobre o terreno.
    pub y: Option<f32>,
    /// Direção em radianos.
    pub rumo: f32,
    /// Índice do grupo.
    pub grupo: u8,
    /// Ação corrente.
    pub acao: Acao,
    /// Energia normalizada `[0, 1]`.
    pub energia: f32,
    /// Escala visual (`1.0` = padrão).
    pub tamanho: f32,
}

/// Definição de um grupo/facção com nome e cor `#RRGGBB`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Grupo {
    /// Nome exibido.
    pub nome: String,
    /// Cor em `#RRGGBB`.
    pub cor: String,
}

/// Tipo de objeto estático de cenário.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Tipo {
    /// Árvore.
    Arvore,
    /// Pedra.
    Pedra,
}

/// Objeto estático de cenário.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Objeto {
    /// Tipo do objeto.
    pub tipo: Tipo,
    /// Posição x.
    pub x: f32,
    /// Posição z.
    pub z: f32,
    /// Escala.
    pub escala: f32,
}

/// Base de um grupo.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Base {
    /// Posição x.
    pub x: f32,
    /// Posição z.
    pub z: f32,
    /// Índice do grupo dono.
    pub grupo: u8,
}

/// Evento marcante / outlier registrado durante a simulação.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Evento {
    /// Tick do evento.
    pub tick: usize,
    /// Rótulo do evento.
    pub tipo: String,
    /// Agente principal.
    pub agente: usize,
    /// Agente alvo (ou 0).
    pub alvo: usize,
}

/// Cabeçalho serializado em `meta.json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Meta {
    /// Quantidade de agentes.
    pub agentes: usize,
    /// Lado do mundo quadrado.
    pub mundo: f32,
    /// Ticks por segundo.
    pub tps: f32,
    /// Quantidade total de ticks.
    pub ticks: usize,
    /// Lado da grade do terreno.
    pub terreno: usize,
    /// Lado da grade de território (0 se ausente).
    pub territorio: usize,
    /// Grupos.
    pub grupos: Vec<Grupo>,
    /// Posições `(x, z)` de pontos de recurso.
    pub recursos: Vec<[f32; 2]>,
    /// Objetos estáticos de cenário.
    pub objetos: Vec<Objeto>,
    /// Flag opcional de estilo de terreno.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub aparado: bool,
    /// Bases.
    pub bases: Vec<Base>,
    /// Eventos e outliers.
    pub eventos: Vec<Evento>,
    /// Corpos rígidos 3D, quando houver.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solidos: Option<Solidos>,
    /// Metadados da rede neural, quando houver.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rede: Option<Rede>,
}

impl Meta {
    /// Bytes ocupados por um tick em `ticks.bin`.
    #[must_use]
    pub fn bytes_por_tick(&self) -> usize {
        self.agentes * size_of::<Registro>() + self.recursos.len() + self.territorio * self.territorio
    }
}

/// Gravador sequencial de ticks, poses 3D e telemetria neural.
pub struct Gravador {
    pasta: PathBuf,
    meta: Meta,
    terreno: Terreno,
    saida: BufWriter<File>,
    poses: Option<BufWriter<File>>,
    ticks_mexidos: usize,
    anterior: Vec<[f32; 2]>,
    passo: Vec<f32>,
    pesos: Vec<f32>,
    ativacoes: Vec<i8>,
}

fn normalizar(v: f32) -> i16 {
    (v.clamp(-1.0, 1.0) * 32767.0) as i16
}

fn byte(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

impl Gravador {
    /// Cria a pasta de saída e grava `terreno.f32`.
    pub fn novo(pasta: impl AsRef<Path>, mut meta: Meta, terreno: Terreno) -> Result<Self, Erro> {
        let pasta = pasta.as_ref().to_path_buf();
        fs::create_dir_all(&pasta).map_err(|e| Erro::Arquivo(pasta.clone(), e))?;
        let caminho = pasta.join("terreno.f32");
        fs::write(&caminho, bytemuck::cast_slice(terreno.alturas())).map_err(|e| Erro::Arquivo(caminho, e))?;
        let caminho = pasta.join("ticks.bin");
        let arquivo = File::create(&caminho).map_err(|e| Erro::Arquivo(caminho, e))?;
        meta.terreno = terreno.lado();
        let poses = match &meta.solidos {
            None => None,
            Some(s) => {
                s.conferir()?;
                let caminho = pasta.join("solidos.bin");
                Some(BufWriter::with_capacity(
                    1 << 20,
                    File::create(&caminho).map_err(|e| Erro::Arquivo(caminho, e))?,
                ))
            }
        };
        meta.ticks = 0;
        if let Some(r) = &mut meta.rede {
            r.conferir(meta.agentes)?;
            r.versoes.clear();
            r.em_uso.clear();
        }
        Ok(Self {
            poses,
            ticks_mexidos: 0,
            pasta,
            passo: vec![0.0; meta.agentes],
            pesos: Vec::new(),
            ativacoes: Vec::new(),
            anterior: Vec::new(),
            saida: BufWriter::with_capacity(1 << 20, arquivo),
            meta,
            terreno,
        })
    }

    /// Grava um tick de agentes, recursos e território.
    pub fn tick(&mut self, agentes: &[Agente], recursos: &[f32], territorio: &[u8]) -> Result<(), Erro> {
        let lado = self.meta.territorio;
        if agentes.len() != self.meta.agentes
            || recursos.len() != self.meta.recursos.len()
            || territorio.len() != lado * lado
        {
            return Err(Erro::Tamanho(format!(
                "tick {} com {} agentes, {} recursos e {} células",
                self.meta.ticks,
                agentes.len(),
                recursos.len(),
                territorio.len()
            )));
        }
        let meio = self.meta.mundo / 2.0;
        let mut linha = Vec::with_capacity(self.meta.bytes_por_tick());
        for (i, a) in agentes.iter().enumerate() {
            if let Some(ant) = self.anterior.get(i) {
                let d = (a.x - ant[0]).hypot(a.z - ant[1]);
                if d < 8.0 {
                    self.passo[i] = (self.passo[i] + d) % 256.0;
                }
            }
            let y = a.y.unwrap_or_else(|| self.terreno.altura(a.x, a.z));
            let rumo = (a.rumo + PI).rem_euclid(TAU) - PI;
            let r = Registro {
                mov: [
                    normalizar(a.x / meio),
                    normalizar(y / ALTURA_MAX),
                    normalizar(a.z / meio),
                    normalizar(rumo / PI),
                ],
                grupo: a.grupo,
                acao: a.acao as u8,
                energia: byte(a.energia),
                tamanho: byte(a.tamanho / 2.0),
                passo: (self.passo[i] * 256.0) as u16,
                livre: 0,
            };
            linha.extend_from_slice(bytemuck::bytes_of(&r));
        }
        linha.extend(recursos.iter().map(|&q| byte(q)));
        linha.extend_from_slice(territorio);
        self.saida
            .write_all(&linha)
            .map_err(|e| Erro::Arquivo(self.pasta.join("ticks.bin"), e))?;
        self.anterior.clear();
        self.anterior.extend(agentes.iter().map(|a| [a.x, a.z]));
        self.meta.ticks += 1;
        Ok(())
    }

    /// Salva um snapshot de pesos da rede neural e retorna seu índice.
    pub fn foto(&mut self, atualizacao: u32, pesos: &[f32]) -> Result<u16, Erro> {
        let r = self.meta.rede.as_mut().filter(|r| r.pesos() == pesos.len());
        let r = r.ok_or_else(|| Erro::Tamanho(format!("foto com {} pesos", pesos.len())))?;
        r.versoes.push(atualizacao);
        self.pesos.extend_from_slice(pesos);
        Ok((r.versoes.len() - 1) as u16)
    }

    /// Salva ativações quantizadas (`i8`) dos agentes observados no tick atual.
    pub fn pensar(&mut self, foto: u16, ativacoes: &[f32]) -> Result<(), Erro> {
        let r = self
            .meta
            .rede
            .as_mut()
            .filter(|r| r.neuronios() * r.observados.len() == ativacoes.len());
        let r = r.ok_or_else(|| Erro::Tamanho(format!("tick com {} ativações", ativacoes.len())))?;
        r.em_uso.push(foto);
        self.ativacoes
            .extend(ativacoes.iter().map(|&a| (a.clamp(-1.0, 1.0) * 127.0).round() as i8));
        Ok(())
    }

    /// Grava as poses 3D (`20 B/corpo`) do tick atual em `solidos.bin`.
    pub fn mexer(&mut self, poses: &[Pose]) -> Result<(), Erro> {
        let certo = self.meta.solidos.as_ref().is_some_and(|s| s.corpos == poses.len());
        let saida = self
            .poses
            .as_mut()
            .filter(|_| certo)
            .ok_or_else(|| Erro::Tamanho(format!("tick com {} poses", poses.len())))?;
        saida
            .write_all(bytemuck::cast_slice(poses))
            .map_err(|e| Erro::Arquivo(self.pasta.join("solidos.bin"), e))?;
        self.ticks_mexidos += 1;
        Ok(())
    }

    /// Registra um evento/outlier no tick atual.
    pub fn evento(&mut self, tipo: &str, agente: usize, alvo: usize) {
        self.meta.eventos.push(Evento {
            tick: self.meta.ticks,
            tipo: tipo.to_owned(),
            agente,
            alvo,
        });
    }

    /// Finaliza os arquivos binários e grava `meta.json`.
    pub fn terminar(mut self) -> Result<Meta, Erro> {
        self.saida
            .flush()
            .map_err(|e| Erro::Arquivo(self.pasta.join("ticks.bin"), e))?;
        if let Some(p) = &mut self.poses {
            p.flush()
                .map_err(|e| Erro::Arquivo(self.pasta.join("solidos.bin"), e))?;
            if self.ticks_mexidos != self.meta.ticks {
                return Err(Erro::Tamanho(format!(
                    "corpos soltos em {} ticks de {}",
                    self.ticks_mexidos, self.meta.ticks
                )));
            }
        }
        if let Some(r) = &self.meta.rede {
            if r.em_uso.len() != self.meta.ticks || r.versoes.is_empty() {
                return Err(Erro::Tamanho(format!(
                    "rede com {} ticks pensados de {}",
                    r.em_uso.len(),
                    self.meta.ticks
                )));
            }
            for (nome, dados) in [
                ("pesos.f32", bytemuck::cast_slice(&self.pesos)),
                ("ativacoes.i8", bytemuck::cast_slice::<i8, u8>(&self.ativacoes)),
            ] {
                let caminho = self.pasta.join(nome);
                fs::write(&caminho, dados).map_err(|e| Erro::Arquivo(caminho, e))?;
            }
        }
        let caminho = self.pasta.join("meta.json");
        fs::write(&caminho, serde_json::to_vec(&self.meta)?).map_err(|e| Erro::Arquivo(caminho, e))?;
        Ok(self.meta)
    }
}
