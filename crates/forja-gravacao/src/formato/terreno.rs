/// Mapa de alturas quadrado com interpolação bilinear.
#[derive(Debug, Clone)]
pub struct Terreno {
    mundo: f32,
    lado: usize,
    h: Vec<f32>,
}

impl Terreno {
    /// Constrói um terreno a partir de `lado * lado` amostras de altura.
    ///
    /// # Panics
    /// Se `lado < 2` ou `h.len() != lado * lado`.
    #[must_use]
    pub fn novo(mundo: f32, lado: usize, h: Vec<f32>) -> Self {
        assert!(
            lado >= 2 && h.len() == lado * lado,
            "terreno {lado}x{lado} com {} alturas",
            h.len()
        );
        Self { mundo, lado, h }
    }

    /// Pontos por lado da grade.
    #[must_use]
    pub fn lado(&self) -> usize {
        self.lado
    }

    /// Todas as alturas em ordem linha-maior.
    #[must_use]
    pub fn alturas(&self) -> &[f32] {
        &self.h
    }

    /// Altura interpolada em `(x, z)`.
    #[must_use]
    pub fn altura(&self, x: f32, z: f32) -> f32 {
        let fim = (self.lado - 1) as f32;
        let u = ((x / self.mundo + 0.5) * fim).clamp(0.0, fim - 0.001);
        let v = ((z / self.mundo + 0.5) * fim).clamp(0.0, fim - 0.001);
        let (i, j) = (u as usize, v as usize);
        let (a, b) = (u - i as f32, v - j as f32);
        let p = |i: usize, j: usize| self.h[j * self.lado + i];
        let topo = p(i, j) * (1.0 - a) + p(i + 1, j) * a;
        let baixo = p(i, j + 1) * (1.0 - a) + p(i + 1, j + 1) * a;
        topo * (1.0 - b) + baixo * b
    }
}
