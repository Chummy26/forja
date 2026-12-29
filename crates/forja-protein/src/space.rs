//! Espaços de busca e transformações paramétricas do **Protein** (compatíveis com PufferLib 5.0).

use serde::{Deserialize, Serialize};

/// Distribuição / transformação do domínio de um hiperparâmetro.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TipoEspaco {
    /// Escala linear direta `[min, max]`.
    Linear,
    /// Escala logarítmica base 10 (`learning_rate`, `ent_coef`, `total_timesteps`).
    Log,
    /// Potências inteiras de 2 (`hidden_size`, `horizon`, `total_agents`, `minibatch_size`).
    Pow2,
    /// Escala logit `log10(1 - v)` (`gamma`, `gae_lambda`, `momentum`).
    Logit,
}

/// Definição de um hiperparâmetro varrido pelo Protein.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EspacoParametro {
    /// Nome completo (ex.: `"train.learning_rate"` ou `"policy.hidden_size"`).
    pub nome: String,
    /// Tipo de transformação de domínio.
    pub tipo: TipoEspaco,
    /// Limite inferior no domínio bruto.
    pub min: f64,
    /// Limite superior no domínio bruto.
    pub max: f64,
    /// Valor inicial / média padrão sugerida no ponto 0.
    pub padrao: f64,
    /// Escala relativa de busca (`0.5` padrão, `"auto"` -> `0.5`, `"time"` -> eixo de custo).
    pub escala: f64,
    /// Se o valor final deve ser arredondado para inteiro.
    pub inteiro: bool,
    /// Se este parâmetro controla o custo de tempo (ex.: `total_timesteps`).
    pub eixo_custo: bool,
}

impl EspacoParametro {
    /// Mapeia valor bruto para o domínio transformado (`id`, `log10`, `log2`, `log10(1-v)`).
    #[must_use]
    pub fn forward(&self, v: f64) -> f64 {
        let clamped = v.clamp(self.min, self.max);
        match self.tipo {
            TipoEspaco::Linear => clamped,
            TipoEspaco::Log => clamped.max(1e-12).log10(),
            TipoEspaco::Pow2 => clamped.max(1e-12).log2(),
            TipoEspaco::Logit => (1.0 - clamped).max(1e-9).log10(),
        }
    }

    /// Normaliza um valor bruto para `[-1.0, +1.0]`.
    #[must_use]
    pub fn normalizar(&self, v: f64) -> f64 {
        let lo = self.forward(self.min);
        let hi = self.forward(self.max);
        let denom = hi - lo;
        if denom.abs() < 1e-12 {
            return 0.0;
        }
        (2.0 * ((self.forward(v) - lo) / denom) - 1.0).clamp(-1.0, 1.0)
    }

    /// Desnormaliza de `[-1.0, +1.0]` para o valor bruto (respeitando `Pow2` e `inteiro`).
    #[must_use]
    pub fn desnormalizar(&self, norm: f64) -> f64 {
        let u = (norm.clamp(-1.0, 1.0) + 1.0) * 0.5;
        let lo = self.forward(self.min);
        let hi = self.forward(self.max);
        let mut t = u * (hi - lo) + lo;
        if self.tipo == TipoEspaco::Pow2 {
            t = t.round();
        }
        let mut val = match self.tipo {
            TipoEspaco::Linear => t,
            TipoEspaco::Log => 10.0f64.powf(t),
            TipoEspaco::Pow2 => 2.0f64.powf(t),
            TipoEspaco::Logit => 1.0 - 10.0f64.powf(t),
        };
        if self.inteiro || self.tipo == TipoEspaco::Pow2 {
            val = val.round();
        }
        val.clamp(self.min, self.max)
    }
}
