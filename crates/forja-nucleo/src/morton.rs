//! Curva Z (Morton 2D/3D) e listas compactas para localidade espacial em L1/L2.

/// Intercala 16 bits em posições pares (idêntico a `espalhar_bits_2d` em `morton.cuh`).
#[must_use]
pub const fn espalhar_bits_2d(mut x: u32) -> u32 {
    x &= 0x0000_FFFF;
    x = (x | (x << 8)) & 0x00FF_00FF;
    x = (x | (x << 4)) & 0x0F0F_0F0F;
    x = (x | (x << 2)) & 0x3333_3333;
    x = (x | (x << 1)) & 0x5555_5555;
    x
}

/// Código de curva Z (Morton 2D).
#[must_use]
pub const fn morton_2d(ix: u32, iz: u32) -> u32 {
    espalhar_bits_2d(ix) | (espalhar_bits_2d(iz) << 1)
}

/// Intercala 10 bits em múltiplos de 3 (Morton 3D).
#[must_use]
pub const fn espalhar_bits_3d(mut x: u32) -> u32 {
    x &= 0x0000_03FF;
    x = (x | (x << 16)) & 0x0300_00FF;
    x = (x | (x << 8)) & 0x0300_F00F;
    x = (x | (x << 4)) & 0x030C_30C3;
    x = (x | (x << 2)) & 0x0924_9249;
    x
}

/// Código de curva Z (Morton 3D).
#[must_use]
pub const fn morton_3d(ix: u32, iy: u32, iz: u32) -> u32 {
    espalhar_bits_3d(ix) | (espalhar_bits_3d(iy) << 1) | (espalhar_bits_3d(iz) << 2)
}

/// Lista compacta de índices ativos ordenados por curva Z de Morton (para disparo indireto e cache espacial).
#[derive(Debug, Clone, Default)]
pub struct ListaCompacta {
    /// Índices dos elementos ativos.
    pub indices: Vec<u32>,
    /// Chaves Morton associadas.
    pub chaves: Vec<u32>,
}

impl ListaCompacta {
    /// Compacta e ordena elementos ativos segundo suas chaves Morton.
    #[must_use]
    pub fn construir(ativos: &[bool], chaves_morton: &[u32]) -> Self {
        let mut pares: Vec<(u32, u32)> = ativos
            .iter()
            .zip(chaves_morton)
            .enumerate()
            .filter_map(|(i, (&ok, &k))| ok.then_some((k, i as u32)))
            .collect();
        pares.sort_unstable_by_key(|&(k, _)| k);
        let (chaves, indices) = pares.into_iter().unzip();
        Self { indices, chaves }
    }
}
