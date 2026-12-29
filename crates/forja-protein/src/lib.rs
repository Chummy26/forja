//! **Forja Protein** — otimizador Bayesiano de hiperparâmetros e recompensas (baseado em CARBS / PufferLib 5.0).
//!
//! Combina:
//! - Espaços paramétricos `Linear`, `Log`, `Pow2` e `Logit`
//! - Processo Gaussiano com kernel **Matérn-3/2 + Linear** (Cholesky + otimização MLL + ARD)
//! - Aquisição sensível a custo (`score / cost^beta`) + poda de fronteira de **Pareto**
//! - Parser nativo de arquivos `.ini` compatíveis com o PufferLib 5.0 (`[train]`, `[policy]`, `[sweep.*]`).
#![deny(missing_docs)]

pub mod config_ini;
pub mod gp;
pub mod space;

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::gp::ProcessoGaussiano;
use crate::space::{EspacoParametro, TipoEspaco};

/// Uma observação concluída pelo sweep Protein.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObservacaoProtein {
    /// Índice da rodada (1-based).
    pub rodada: usize,
    /// Mapa `nome_parametro -> valor_bruto`.
    pub params: BTreeMap<String, f64>,
    /// Vetor normalizado em `[-1, 1]`.
    pub x_norm: Vec<f64>,
    /// Métrica objetivo (ex.: recompensa final ou pontuação).
    pub score: f64,
    /// Custo medido em segundos de GPU.
    pub custo_s: f64,
    /// Se a rodada falhou (NaN/KL/aborto).
    pub falhou: bool,
}

/// Sugestão gerada pelo Protein para a próxima corrida de treino.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SugestaoProtein {
    /// Mapa `nome_parametro -> valor_bruto`.
    pub params: BTreeMap<String, f64>,
    /// Vetor normalizado em `[-1, 1]`.
    pub x_norm: Vec<f64>,
    /// Score previsto pelo GP (ou `NaN` na fase inicial de exploração).
    pub score_previsto: f64,
    /// Origem da sugestão (`"padrao"`, `"exploracao"`, `"pareto-gp"`).
    pub origem: String,
}

/// Otimizador Bayesiano **Protein** (CARBS / PufferLib 5.0) em Rust puro.
#[derive(Debug, Clone)]
pub struct OtimizadorProtein {
    /// Espaço de hiperparâmetros otimizados.
    pub espacos: Vec<EspacoParametro>,
    /// Histórico completo de rodadas observadas.
    pub historico: Vec<ObservacaoProtein>,
    /// Se `true`, maximiza o `score`; se `false`, minimiza.
    pub maximizar: bool,
    /// Quantidade de sugestões iniciais quasi-aleatórias antes de ativar o GP.
    pub rodadas_iniciais: usize,
    /// Estado PRNG determinístico (SplitMix64).
    rng_estado: u64,
}

impl OtimizadorProtein {
    /// Cria um novo otimizador Protein sobre `espacos` com semente determinística.
    #[must_use]
    pub fn novo(espacos: Vec<EspacoParametro>, maximizar: bool, semente: u64) -> Self {
        let rodadas_iniciais = (espacos.len() + 2).clamp(4, 8);
        Self {
            espacos,
            historico: Vec::new(),
            maximizar,
            rodadas_iniciais,
            rng_estado: semente ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    /// Espaço padrão de hiperparâmetros PPO/TBPTT da Forja (quando nenhum `.ini` customizado é passado).
    #[must_use]
    pub fn espaco_padrao_forja() -> Vec<EspacoParametro> {
        vec![
            EspacoParametro {
                nome: "train.learning_rate".into(),
                tipo: TipoEspaco::Log,
                min: 3e-4,
                max: 6e-3,
                padrao: 1.5e-3,
                escala: 0.5,
                inteiro: false,
                eixo_custo: false,
            },
            EspacoParametro {
                nome: "train.ent_coef".into(),
                tipo: TipoEspaco::Log,
                min: 1e-3,
                max: 5e-2,
                padrao: 1.5e-2,
                escala: 0.5,
                inteiro: false,
                eixo_custo: false,
            },
            EspacoParametro {
                nome: "train.clip_coef".into(),
                tipo: TipoEspaco::Linear,
                min: 0.10,
                max: 0.35,
                padrao: 0.20,
                escala: 0.5,
                inteiro: false,
                eixo_custo: false,
            },
            EspacoParametro {
                nome: "train.gamma".into(),
                tipo: TipoEspaco::Logit,
                min: 0.95,
                max: 0.997,
                padrao: 0.99,
                escala: 0.5,
                inteiro: false,
                eixo_custo: false,
            },
            EspacoParametro {
                nome: "train.gae_lambda".into(),
                tipo: TipoEspaco::Logit,
                min: 0.85,
                max: 0.98,
                padrao: 0.95,
                escala: 0.5,
                inteiro: false,
                eixo_custo: false,
            },
            EspacoParametro {
                nome: "train.vf_coef".into(),
                tipo: TipoEspaco::Linear,
                min: 0.25,
                max: 1.50,
                padrao: 0.50,
                escala: 0.5,
                inteiro: false,
                eixo_custo: false,
            },
        ]
    }

    fn prox_u01(&mut self) -> f64 {
        self.rng_estado = self.rng_estado.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng_estado;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    fn prox_normal(&mut self) -> f64 {
        let u1 = self.prox_u01().max(1e-12);
        let u2 = self.prox_u01();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    fn mapear_vetor(&self, x_norm: &[f64]) -> BTreeMap<String, f64> {
        self.espacos
            .iter()
            .zip(x_norm.iter())
            .map(|(e, &xn)| (e.nome.clone(), e.desnormalizar(xn)))
            .collect()
    }

    /// Registra o resultado observado de uma corrida de treino.
    pub fn observar(&mut self, params: BTreeMap<String, f64>, score: f64, custo_s: f64, falhou: bool) {
        let x_norm: Vec<f64> = self
            .espacos
            .iter()
            .map(|e| {
                let v = params.get(&e.nome).copied().unwrap_or(e.padrao);
                e.normalizar(v)
            })
            .collect();
        self.historico.push(ObservacaoProtein {
            rodada: self.historico.len() + 1,
            params,
            x_norm,
            score,
            custo_s: custo_s.max(1e-3),
            falhou,
        });
    }

    /// Retorna os índices da fronteira de Pareto `(score ótimo, menor custo)` entre as rodadas válidas.
    #[must_use]
    pub fn fronteira_pareto(&self) -> Vec<usize> {
        let validas: Vec<usize> = self
            .historico
            .iter()
            .enumerate()
            .filter(|(_, o)| !o.falhou && o.score.is_finite())
            .map(|(i, _)| i)
            .collect();
        let mut pareto = Vec::new();
        for &i in &validas {
            let oi = &self.historico[i];
            let si = if self.maximizar { oi.score } else { -oi.score };
            let dominado = validas.iter().any(|&j| {
                if i == j {
                    return false;
                }
                let oj = &self.historico[j];
                let sj = if self.maximizar { oj.score } else { -oj.score };
                sj >= si && oj.custo_s <= oi.custo_s && (sj > si || oj.custo_s < oi.custo_s)
            });
            if !dominado {
                pareto.push(i);
            }
        }
        pareto.sort_by(|&a, &b| {
            let sa = if self.maximizar { self.historico[a].score } else { -self.historico[a].score };
            let sb = if self.maximizar { self.historico[b].score } else { -self.historico[b].score };
            sb.total_cmp(&sa)
        });
        pareto
    }

    /// Retorna a melhor rodada observada até agora.
    #[must_use]
    pub fn melhor(&self) -> Option<&ObservacaoProtein> {
        self.historico
            .iter()
            .filter(|o| !o.falhou && o.score.is_finite())
            .max_by(|a, b| {
                let sa = if self.maximizar { a.score } else { -a.score };
                let sb = if self.maximizar { b.score } else { -b.score };
                sa.total_cmp(&sb)
            })
    }

    /// Sugere a próxima configuração de hiperparâmetros via GP Matérn-3/2 + aquisição Pareto/custo.
    pub fn sugerir(&mut self) -> SugestaoProtein {
        let dim = self.espacos.len();
        // 1ª rodada: testa exatamente o ponto padrão de referência!
        if self.historico.is_empty() {
            let x_norm: Vec<f64> = self.espacos.iter().map(|e| e.normalizar(e.padrao)).collect();
            return SugestaoProtein {
                params: self.mapear_vetor(&x_norm),
                x_norm,
                score_previsto: f64::NAN,
                origem: "padrao".into(),
            };
        }

        let validas: Vec<&ObservacaoProtein> = self
            .historico
            .iter()
            .filter(|o| !o.falhou && o.score.is_finite())
            .collect();

        // Fase inicial de exploração (perturbações espalhadas no hipercubo [-1, 1]^d)
        if validas.len() < self.rodadas_iniciais {
            let mut x_norm = Vec::with_capacity(dim);
            for _ in 0..dim {
                x_norm.push(self.prox_u01() * 2.0 - 1.0);
            }
            return SugestaoProtein {
                params: self.mapear_vetor(&x_norm),
                x_norm,
                score_previsto: f64::NAN,
                origem: "exploracao".into(),
            };
        }

        // Ajusta 2 GPs: score e log(custo), igual ao Protein!
        let xs: Vec<Vec<f64>> = validas.iter().map(|o| o.x_norm.clone()).collect();
        let ys_score: Vec<f64> = validas
            .iter()
            .map(|o| if self.maximizar { o.score } else { -o.score })
            .collect();
        let ys_cost: Vec<f64> = validas.iter().map(|o| o.custo_s.ln()).collect();

        let gp_score = ProcessoGaussiano::ajustar(dim, &xs, &ys_score);
        let gp_cost = ProcessoGaussiano::ajustar(dim, &xs, &ys_cost);

        let melhor_y = ys_score.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let pareto = self.fronteira_pareto();
        let centros: Vec<Vec<f64>> = if pareto.is_empty() {
            xs
        } else {
            pareto.iter().map(|&i| self.historico[i].x_norm.clone()).collect()
        };

        // Gera 1.024 candidatos (70% perturbação local da fronteira de Pareto + 30% globais)
        let mut melhor_cand = vec![0.0; dim];
        let mut melhor_acq = f64::NEG_INFINITY;
        let mut melhor_mu = melhor_y;
        let num_cands = 1024;
        let beta_ucb = 1.5;

        for c in 0..num_cands {
            let mut x = Vec::with_capacity(dim);
            if c < 720 && !centros.is_empty() {
                let base = &centros[c % centros.len()];
                let sigma = if c < 360 { 0.18 } else { 0.42 };
                for (d, &b) in base.iter().enumerate() {
                    let s = sigma * self.espacos[d].escala.clamp(0.15, 1.0);
                    x.push((b + self.prox_normal() * s).clamp(-1.0, 1.0));
                }
            } else {
                for _ in 0..dim {
                    x.push(self.prox_u01() * 2.0 - 1.0);
                }
            }
            let (mu, std) = gp_score.predizer(&x);
            let (log_c, _) = gp_cost.predizer(&x);
            let custo_est = log_c.exp().clamp(0.05, 1e6);
            // Expected Improvement + UCB ponderado pelo custo (evita explorar pontos lentos sem ganho)
            let z = (mu - melhor_y) / std.max(1e-6);
            let ei = if std > 1e-6 {
                (mu - melhor_y) * normal_cdf(z) + std * normal_pdf(z)
            } else {
                (mu - melhor_y).max(0.0)
            };
            let ucb = mu + beta_ucb * std;
            let acq = (ei + 0.15 * ucb) / custo_est.powf(0.15);
            if acq > melhor_acq {
                melhor_acq = acq;
                melhor_cand = x;
                melhor_mu = if self.maximizar { mu } else { -mu };
            }
        }

        SugestaoProtein {
            params: self.mapear_vetor(&melhor_cand),
            x_norm: melhor_cand,
            score_previsto: melhor_mu,
            origem: "pareto-gp".into(),
        }
    }
}

fn normal_pdf(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (std::f64::consts::TAU).sqrt()
}

fn normal_cdf(x: f64) -> f64 {
    // Aproximação Abramowitz & Stegun (erro < 7.5e-8)
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let z = x.abs() / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.3275911 * z);
    let poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let erf = sign * (1.0 - poly * (-z * z).exp());
    0.5 * (1.0 + erf)
}

#[cfg(test)]
mod testes {
    use super::*;
    use crate::config_ini::ConfigIniForja;

    #[test]
    fn espacos_round_trip_linear_log_pow2_logit() {
        let casos = [
            EspacoParametro { nome: "lin".into(), tipo: TipoEspaco::Linear, min: 0.1, max: 0.5, padrao: 0.2, escala: 0.5, inteiro: false, eixo_custo: false },
            EspacoParametro { nome: "log".into(), tipo: TipoEspaco::Log, min: 1e-4, max: 1e-1, padrao: 3e-3, escala: 0.5, inteiro: false, eixo_custo: false },
            EspacoParametro { nome: "pow2".into(), tipo: TipoEspaco::Pow2, min: 32.0, max: 512.0, padrao: 128.0, escala: 0.5, inteiro: true, eixo_custo: false },
            EspacoParametro { nome: "logit".into(), tipo: TipoEspaco::Logit, min: 0.8, max: 0.999, padrao: 0.99, escala: 0.5, inteiro: false, eixo_custo: false },
        ];
        for e in casos {
            let n = e.normalizar(e.padrao);
            let volta = e.desnormalizar(n);
            assert!((volta - e.padrao).abs() < 1e-3, "falhou roundtrip em {}: {} vs {}", e.nome, volta, e.padrao);
        }
    }

    #[test]
    fn protein_encontra_optimo_funcao_sintetica() {
        let espacos = vec![
            EspacoParametro { nome: "x".into(), tipo: TipoEspaco::Linear, min: -2.0, max: 2.0, padrao: -1.5, escala: 0.5, inteiro: false, eixo_custo: false },
            EspacoParametro { nome: "y".into(), tipo: TipoEspaco::Log, min: 1e-3, max: 1.0, padrao: 1e-2, escala: 0.5, inteiro: false, eixo_custo: false },
        ];
        let mut prot = OtimizadorProtein::novo(espacos, true, 42);
        for _ in 0..18 {
            let sug = prot.sugerir();
            let x = sug.params["x"];
            let y = sug.params["y"].log10();
            // Ótimo em x = 0.7, y = 0.1 (log10 = -1.0)
            let score = 1.0 - (x - 0.7).powi(2) - (y + 1.0).powi(2);
            prot.observar(sug.params, score, 1.0, false);
        }
        let best = prot.melhor().expect("tem melhor");
        assert!(best.score > 0.90, "Protein deveria achar score > 0.90, achou {:.4}", best.score);
        assert!(!prot.fronteira_pareto().is_empty());
    }

    #[test]
    fn parser_ini_pufferlib_extrai_sweep() {
        let ini = r#"
[train]
learning_rate = 0.015
total_timesteps = 10_000_000
anneal_lr = 1

[sweep.train.learning_rate]
distribution = log_normal
min = 0.0001
max = 1.0
scale = 0.5

[sweep.policy.hidden_size]
distribution = uniform_pow2
min = 32
max = 1024
scale = auto
"#;
        let cfg = ConfigIniForja::parse(ini);
        assert_eq!(cfg.u32("train", "total_timesteps"), Some(10_000_000));
        assert_eq!(cfg.bool("train", "anneal_lr"), Some(true));
        let esp = cfg.extrair_espaco_sweep();
        assert_eq!(esp.len(), 2);
        assert!(esp.iter().any(|e| e.nome == "train.learning_rate" && e.tipo == TipoEspaco::Log));
        assert!(esp.iter().any(|e| e.nome == "policy.hidden_size" && e.tipo == TipoEspaco::Pow2));
    }
}
