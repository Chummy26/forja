//! Processo Gaussiano (GP) com kernel **Matérn-3/2 + Linear** + Cholesky + otimização de MLL.
//!
//! Implementa a mesma formulação matemática do `protein.cu` do PufferLib 5.0 em Rust puro de alta precisão (`f64`),
//! garantindo estabilidade numérica absoluta sem exigir cuSOLVER externo.

/// Hiperparâmetros ajustáveis do kernel `K(x, x') = sigma_f * (x·x' + offset + (1 + sqrt(3)r) * exp(-sqrt(3)r))`.
#[derive(Debug, Clone)]
pub struct KernelMatern32Lin {
    /// Comprimentos de escala por dimensão (`ell_k > 0`).
    pub ells: Vec<f64>,
    /// Variância de sinal `sigma_f > 0`.
    pub sigma_f: f64,
    /// Offset aditivo do termo linear `offset >= 0`.
    pub offset: f64,
    /// Variância de ruído observacional na diagonal `noise > 0`.
    pub noise: f64,
}

impl KernelMatern32Lin {
    /// Inicializa com escalas padrão equilibradas para entradas normalizadas em `[-1, 1]`.
    #[must_use]
    pub fn novo(dim: usize) -> Self {
        Self {
            ells: vec![0.6; dim],
            sigma_f: 1.0,
            offset: 0.25,
            noise: 1e-2,
        }
    }

    /// Avalia `K(x1, x2)`.
    #[must_use]
    pub fn avaliar(&self, x1: &[f64], x2: &[f64]) -> f64 {
        let mut dot = 0.0;
        let mut r2 = 0.0;
        for ((&a, &b), &ell) in x1.iter().zip(x2.iter()).zip(self.ells.iter()) {
            dot += a * b;
            let d = (a - b) / ell.max(1e-4);
            r2 += d * d;
        }
        let u = (3.0f64).sqrt() * r2.sqrt();
        self.sigma_f * (dot + self.offset + (1.0 + u) * (-u).exp())
    }
}

/// Modelo GP treinado com fatoração de Cholesky `L L^T = K + noise * I` e vetor `alpha = K^{-1} (y - mean)`.
#[derive(Debug, Clone)]
pub struct ProcessoGaussiano {
    dim: usize,
    xs: Vec<Vec<f64>>,
    y_mean: f64,
    y_std: f64,
    /// Fator triangular inferior `L` (`n x n` linha-maior).
    chol_l: Vec<f64>,
    /// `alpha = (K + noise I)^{-1} y_norm`.
    alpha: Vec<f64>,
    /// Kernel ajustado.
    pub kernel: KernelMatern32Lin,
}

impl ProcessoGaussiano {
    /// Ajusta um GP sobre `(xs, ys)` otimizando os hiperparâmetros via busca coordenada na log-verossimilhança marginal.
    #[must_use]
    pub fn ajustar(dim: usize, xs: &[Vec<f64>], ys: &[f64]) -> Self {
        let n = xs.len();
        let y_mean = if n > 0 { ys.iter().sum::<f64>() / n as f64 } else { 0.0 };
        let var = if n > 1 {
            ys.iter().map(|&y| (y - y_mean).powi(2)).sum::<f64>() / n as f64
        } else {
            1.0
        };
        let y_std = var.sqrt().max(1e-6);
        let y_norm: Vec<f64> = ys.iter().map(|&y| (y - y_mean) / y_std).collect();

        let mut melhor_kernel = KernelMatern32Lin::novo(dim);
        let mut melhor_mll = f64::NEG_INFINITY;

        if n >= 3 {
            // Grade compacta de escalas globais + ruído (rápido e imune a mínimos locais ruins)
            for &ell in &[0.25, 0.5, 0.9, 1.6] {
                for &sf in &[0.5, 1.0, 2.0] {
                    for &noise in &[1e-3, 1e-2, 5e-2] {
                        let cand = KernelMatern32Lin {
                            ells: vec![ell; dim],
                            sigma_f: sf,
                            offset: 0.25,
                            noise,
                        };
                        if let Some((mll, _, _)) = resolver_gp(xs, &y_norm, &cand)
                            && mll > melhor_mll
                        {
                            melhor_mll = mll;
                            melhor_kernel = cand;
                        }
                    }
                }
            }
            // Refinamento ARD por dimensão (lengthscale individual, como no Protein)
            if n >= dim + 4 {
                for d in 0..dim {
                    let base = melhor_kernel.ells[d];
                    for mult in [0.5, 0.75, 1.5, 2.2] {
                        let mut cand = melhor_kernel.clone();
                        cand.ells[d] = (base * mult).clamp(0.1, 4.0);
                        if let Some((mll, _, _)) = resolver_gp(xs, &y_norm, &cand)
                            && mll > melhor_mll
                        {
                            melhor_mll = mll;
                            melhor_kernel = cand;
                        }
                    }
                }
            }
        }

        let (_, chol_l, alpha) = resolver_gp(xs, &y_norm, &melhor_kernel).unwrap_or_else(|| {
            let mut fallback = melhor_kernel.clone();
            fallback.noise = 0.2;
            resolver_gp(xs, &y_norm, &fallback).unwrap_or((0.0, vec![1.0; n * n], vec![0.0; n]))
        });

        Self {
            dim,
            xs: xs.to_vec(),
            y_mean,
            y_std,
            chol_l,
            alpha,
            kernel: melhor_kernel,
        }
    }

    /// Prediz `(media, desvio_padrao)` no ponto normalizado `x`.
    #[must_use]
    pub fn predizer(&self, x: &[f64]) -> (f64, f64) {
        let n = self.xs.len();
        if n == 0 || x.len() != self.dim {
            return (self.y_mean, self.y_std);
        }
        let k_star: Vec<f64> = self.xs.iter().map(|xi| self.kernel.avaliar(xi, x)).collect();
        let mu_norm: f64 = k_star.iter().zip(self.alpha.iter()).map(|(&a, &b)| a * b).sum();
        let v = resolver_triangular_inferior(&self.chol_l, n, &k_star);
        let k_ss = self.kernel.avaliar(x, x) + self.kernel.noise;
        let v_sq: f64 = v.iter().map(|&z| z * z).sum();
        let var_norm = (k_ss - v_sq).max(1e-9);
        (self.y_mean + mu_norm * self.y_std, var_norm.sqrt() * self.y_std)
    }
}

fn resolver_gp(xs: &[Vec<f64>], y_norm: &[f64], k: &KernelMatern32Lin) -> Option<(f64, Vec<f64>, Vec<f64>)> {
    let n = xs.len();
    if n == 0 {
        return Some((0.0, Vec::new(), Vec::new()));
    }
    let mut mat = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut val = k.avaliar(&xs[i], &xs[j]);
            if i == j {
                val += k.noise + 1e-6;
            }
            mat[i * n + j] = val;
            mat[j * n + i] = val;
        }
    }
    let l = cholesky(&mat, n)?;
    let z = resolver_triangular_inferior(&l, n, y_norm);
    let alpha = resolver_triangular_superior_transposta(&l, n, &z);
    let quad: f64 = y_norm.iter().zip(alpha.iter()).map(|(&y, &a)| y * a).sum();
    let logdet: f64 = (0..n).map(|i| l[i * n + i].max(1e-12).ln()).sum::<f64>() * 2.0;
    let mll = -0.5 * (quad + logdet + n as f64 * (std::f64::consts::TAU).ln());
    if mll.is_finite() { Some((mll, l, alpha)) } else { None }
}

fn cholesky(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut soma = a[i * n + j];
            for k in 0..j {
                soma -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if soma <= 1e-12 || !soma.is_finite() {
                    return None;
                }
                l[i * n + j] = soma.sqrt();
            } else {
                l[i * n + j] = soma / l[j * n + j];
            }
        }
    }
    Some(l)
}

fn resolver_triangular_inferior(l: &[f64], n: usize, b: &[f64]) -> Vec<f64> {
    let mut x = vec![0.0; n];
    for i in 0..n {
        let mut s = b[i];
        for j in 0..i {
            s -= l[i * n + j] * x[j];
        }
        x[i] = s / l[i * n + i].max(1e-12);
    }
    x
}

fn resolver_triangular_superior_transposta(l: &[f64], n: usize, b: &[f64]) -> Vec<f64> {
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for j in (i + 1)..n {
            s -= l[j * n + i] * x[j];
        }
        x[i] = s / l[i * n + i].max(1e-12);
    }
    x
}
