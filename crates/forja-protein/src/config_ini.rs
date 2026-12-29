//! Parser compatível com arquivos `.ini` do **PufferLib 5.0** (`[base]`, `[vec]`, `[policy]`, `[train]`, `[selfplay]`, `[sweep.*]`).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use anyhow::{Context, Result};

use crate::space::{EspacoParametro, TipoEspaco};

/// Configuração carregada de um `.ini` no padrão PufferLib 5.0 / Forja.
#[derive(Debug, Clone, Default)]
pub struct ConfigIniForja {
    /// Mapa `secao -> (chave -> valor_bruto)`.
    pub secoes: BTreeMap<String, BTreeMap<String, String>>,
}

impl ConfigIniForja {
    /// Carrega e faz parse de um arquivo `.ini`.
    pub fn carregar(caminho: &Path) -> Result<Self> {
        let txt = fs::read_to_string(caminho)
            .with_context(|| format!("falha ao ler config INI em {}", caminho.display()))?;
        Ok(Self::parse(&txt))
    }

    /// Faz parse de uma string `.ini` (suporta comentários `#` / `;` e separadores `_` em números).
    #[must_use]
    pub fn parse(texto: &str) -> Self {
        let mut secoes: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
        let mut secao_atual = "base".to_owned();
        for linha_raw in texto.lines() {
            let linha = linha_raw
                .split('#')
                .next()
                .unwrap_or("")
                .split(';')
                .next()
                .unwrap_or("")
                .trim();
            if linha.is_empty() {
                continue;
            }
            if linha.starts_with('[') && linha.ends_with(']') {
                secao_atual = linha[1..linha.len() - 1].trim().to_owned();
                secoes.entry(secao_atual.clone()).or_default();
            } else if let Some((k, v)) = linha.split_once('=') {
                let chave = k.trim().to_owned();
                let valor = v.trim().trim_matches('\'').trim_matches('"').to_owned();
                secoes.entry(secao_atual.clone()).or_default().insert(chave, valor);
            }
        }
        Self { secoes }
    }

    /// Lê string opcional de `secao.chave`.
    #[must_use]
    pub fn str(&self, secao: &str, chave: &str) -> Option<&str> {
        self.secoes.get(secao)?.get(chave).map(String::as_str)
    }

    /// Lê `f64` opcional (remove `_` como `10_000_000`).
    #[must_use]
    pub fn f64(&self, secao: &str, chave: &str) -> Option<f64> {
        self.str(secao, chave)?.replace('_', "").parse::<f64>().ok()
    }

    /// Lê `u32` opcional.
    #[must_use]
    pub fn u32(&self, secao: &str, chave: &str) -> Option<u32> {
        self.f64(secao, chave).map(|v| v.round().max(0.0) as u32)
    }

    /// Lê booleano (`1`/`true`/`yes` = true).
    #[must_use]
    pub fn bool(&self, secao: &str, chave: &str) -> Option<bool> {
        let s = self.str(secao, chave)?.to_ascii_lowercase();
        match s.as_str() {
            "1" | "true" | "yes" | "on" => Some(true),
            "0" | "false" | "no" | "off" => Some(false),
            _ => None,
        }
    }

    /// Extrai automaticamente todos os parâmetros `[sweep.<secao>.<chave>]` para o otimizador Protein!
    #[must_use]
    pub fn extrair_espaco_sweep(&self) -> Vec<EspacoParametro> {
        let mut out = Vec::new();
        for (nome_sec, mapa) in &self.secoes {
            let Some(alvo) = nome_sec.strip_prefix("sweep.") else {
                continue;
            };
            let dist = mapa.get("distribution").map(String::as_str).unwrap_or("uniform");
            let tipo = match dist {
                "log_normal" | "log" => TipoEspaco::Log,
                "uniform_pow2" | "pow2" => TipoEspaco::Pow2,
                "logit_normal" | "logit" => TipoEspaco::Logit,
                _ => TipoEspaco::Linear,
            };
            let min = mapa.get("min").and_then(|s| s.replace('_', "").parse::<f64>().ok()).unwrap_or(0.0);
            let max = mapa.get("max").and_then(|s| s.replace('_', "").parse::<f64>().ok()).unwrap_or(1.0);
            if max <= min {
                continue;
            }
            let scale_raw = mapa.get("scale").map(String::as_str).unwrap_or("auto");
            let eixo_custo = scale_raw == "time";
            let escala = scale_raw.parse::<f64>().unwrap_or(0.5);
            let inteiro = tipo == TipoEspaco::Pow2
                || alvo.contains("num_")
                || alvo.contains("hidden")
                || alvo.contains("horizon")
                || alvo.contains("agents")
                || alvo.contains("batch");
            let padrao = if let Some((sec_base, ch_base)) = alvo.split_once('.') {
                self.f64(sec_base, ch_base).unwrap_or((min + max) * 0.5)
            } else {
                (min + max) * 0.5
            };
            out.push(EspacoParametro {
                nome: alvo.to_owned(),
                tipo,
                min,
                max,
                padrao: padrao.clamp(min, max),
                escala,
                inteiro,
                eixo_custo,
            });
        }
        out
    }
}
