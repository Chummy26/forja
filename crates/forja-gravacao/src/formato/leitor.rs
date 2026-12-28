use std::f32::consts::PI;
use std::fs::{self, File};
use std::path::Path;

use memmap2::Mmap;

use super::{ALTURA_MAX, Erro, Memoria, Meta, Movimento, Registro, Terreno};

/// Gravação aberta para leitura via mmap (zero cópia em RAM).
pub struct Gravacao {
    /// Cabeçalho.
    pub meta: Meta,
    /// Mapa de alturas.
    pub terreno: Terreno,
    /// Poses de corpos rígidos 3D, quando presentes.
    pub movimento: Option<Movimento>,
    /// Pesos e ativações da rede neural, quando presentes.
    pub memoria: Option<Memoria>,
    ticks: Mmap,
}

impl Gravacao {
    /// Abre e valida a integridade de uma pasta de gravação.
    pub fn abrir(pasta: impl AsRef<Path>) -> Result<Self, Erro> {
        let pasta = pasta.as_ref();
        let ler = |nome: &str| {
            let c = pasta.join(nome);
            fs::read(&c).map_err(|e| Erro::Arquivo(c, e))
        };
        let meta: Meta = serde_json::from_slice(&ler("meta.json")?)?;
        let h: Vec<f32> = ler("terreno.f32")?
            .chunks_exact(4)
            .map(bytemuck::pod_read_unaligned)
            .collect();
        if meta.terreno < 2 || h.len() != meta.terreno * meta.terreno {
            return Err(Erro::Tamanho(format!("terreno.f32 tem {} alturas", h.len())));
        }
        let caminho = pasta.join("ticks.bin");
        let arquivo = File::open(&caminho).map_err(|e| Erro::Arquivo(caminho.clone(), e))?;
        // SAFETY: gravação finalizada e imutável durante a leitura.
        let ticks = unsafe { Mmap::map(&arquivo) }.map_err(|e| Erro::Arquivo(caminho, e))?;
        if meta.ticks == 0 || ticks.len() != meta.ticks * meta.bytes_por_tick() {
            return Err(Erro::Tamanho(format!(
                "ticks.bin tem {} bytes para {} ticks",
                ticks.len(),
                meta.ticks
            )));
        }
        let movimento = meta
            .solidos
            .as_ref()
            .map(|s| Movimento::abrir(pasta, s, meta.ticks))
            .transpose()?;
        let memoria = meta
            .rede
            .as_ref()
            .map(|r| Memoria::abrir(pasta, r, meta.ticks, meta.agentes))
            .transpose()?;
        Ok(Self {
            movimento,
            memoria,
            terreno: Terreno::novo(meta.mundo, meta.terreno, h),
            meta,
            ticks,
        })
    }

    fn tick(&self, t: usize) -> &[u8] {
        let n = self.meta.bytes_por_tick();
        let t = t.min(self.meta.ticks - 1);
        &self.ticks[t * n..(t + 1) * n]
    }

    /// Registro bruto de 16 bytes de um agente.
    #[must_use]
    pub fn registro(&self, t: usize, i: usize) -> Registro {
        let n = size_of::<Registro>();
        bytemuck::pod_read_unaligned(&self.tick(t)[i * n..(i + 1) * n])
    }

    /// Posição `[x, y, z]` de um agente em unidades do mundo.
    #[must_use]
    pub fn posicao(&self, t: usize, i: usize) -> [f32; 3] {
        self.no_mundo(&self.registro(t, i))
    }

    /// Converte um [`Registro`] para coordenadas do mundo.
    #[must_use]
    pub fn no_mundo(&self, r: &Registro) -> [f32; 3] {
        let (m, k) = (self.meta.mundo / 2.0, 1.0 / 32767.0);
        [
            f32::from(r.mov[0]) * k * m,
            f32::from(r.mov[1]) * k * ALTURA_MAX,
            f32::from(r.mov[2]) * k * m,
        ]
    }

    /// Rumo de um agente em radianos.
    #[must_use]
    pub fn rumo(&self, t: usize, i: usize) -> f32 {
        f32::from(self.registro(t, i).mov[3]) / 32767.0 * PI
    }
}
