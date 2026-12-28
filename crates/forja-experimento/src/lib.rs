//! Experimentos plugáveis da **Forja** (compiláveis rápido via NVRTC) cobrindo os 4 arquétipos
//! universais de simulação + o benchmark recorrente de referência (`regua_historica`).
#![deny(missing_docs)]

use forja_abi::{ArquetipoExperimento, Experimento, Intervencao, regua_historica};
use forja_nucleo::motor::{
    FONTE_CAMPOS_ENXAME, FONTE_FISICA_3D, FONTE_LIF_CSR, FONTE_MEGAKERNEL_REGUA, FONTE_MUNDO_2D,
};

/// Benchmark sintético recorrente de referência (`~741,1 kFLOPs/passo`, GRU `H=64` + 4 previsoras MLP).
///
/// Serve como régua permanente de desempenho, eficiência aritmética e custo entre GPUs.
#[derive(Debug, Clone, Default)]
pub struct ReguaHistorica {
    /// Intervenção opcional (*Modo Deus*: inversão de mapa ou seca extrema).
    pub intervencao: Intervencao,
}

impl Experimento for ReguaHistorica {
    fn id(&self) -> &'static str {
        "regua_historica_gru64_4prev"
    }

    fn arquetipo(&self) -> ArquetipoExperimento {
        ArquetipoExperimento::Mundo2dMultiagente
    }

    fn lado_mundo(&self) -> f32 {
        220.0
    }

    fn dim_obs(&self) -> usize {
        regua_historica::OBS_DIM
    }

    fn dim_acao(&self) -> usize {
        regua_historica::ACOES_DISCRETAS
    }

    fn fonte_cuda_passo(&self) -> &'static str {
        FONTE_MEGAKERNEL_REGUA
    }

    fn intervencao(&self) -> Intervencao {
        self.intervencao
    }
}

/// Arquétipo A: Mundos 2D/2.5D multiagente com grid espacial Morton e intervenções em tempo real.
#[derive(Debug, Clone)]
pub struct Mundo2dMultiagente {
    /// Identificador do experimento.
    pub nome: &'static str,
    /// Lado da arena em metros.
    pub lado: f32,
    /// Intervenção *Modo Deus* configurada.
    pub intervencao: Intervencao,
}

impl Experimento for Mundo2dMultiagente {
    fn id(&self) -> &'static str {
        self.nome
    }

    fn arquetipo(&self) -> ArquetipoExperimento {
        ArquetipoExperimento::Mundo2dMultiagente
    }

    fn lado_mundo(&self) -> f32 {
        self.lado
    }

    fn dim_obs(&self) -> usize {
        64
    }

    fn dim_acao(&self) -> usize {
        15
    }

    fn fonte_cuda_passo(&self) -> &'static str {
        FONTE_MUNDO_2D
    }

    fn intervencao(&self) -> Intervencao {
        self.intervencao
    }
}

/// Arquétipo B: Campos granulares/feromônios (difusão + evaporação) e enxames massivos.
#[derive(Debug, Clone)]
pub struct CamposGranularesEnxame {
    /// Lado da grade de feromônio/terreno.
    pub lado_grade: u32,
}

impl Experimento for CamposGranularesEnxame {
    fn id(&self) -> &'static str {
        "arquetipo_b_campos_feromonio"
    }

    fn arquetipo(&self) -> ArquetipoExperimento {
        ArquetipoExperimento::CamposGranularesEnxame
    }

    fn lado_mundo(&self) -> f32 {
        self.lado_grade as f32
    }

    fn dim_obs(&self) -> usize {
        32
    }

    fn dim_acao(&self) -> usize {
        8
    }

    fn fonte_cuda_passo(&self) -> &'static str {
        FONTE_CAMPOS_ENXAME
    }
}

/// Arquétipo C: Física rígida/articulada 3D e criaturas modulares em lote na VRAM.
#[derive(Debug, Clone, Default)]
pub struct Fisica3dCriaturas;

impl Experimento for Fisica3dCriaturas {
    fn id(&self) -> &'static str {
        "arquetipo_c_fisica3d"
    }

    fn arquetipo(&self) -> ArquetipoExperimento {
        ArquetipoExperimento::Fisica3dArticulada
    }

    fn lado_mundo(&self) -> f32 {
        120.0
    }

    fn dim_obs(&self) -> usize {
        64
    }

    fn dim_acao(&self) -> usize {
        12
    }

    fn fonte_cuda_passo(&self) -> &'static str {
        FONTE_FISICA_3D
    }
}

/// Arquétipo D: Conectoma biológico esparso LIF CSR (`Janelia MaleCNS`, 165k+ neurônios, `CC BY 4.0`).
#[derive(Debug, Clone)]
pub struct ConectomaMaleCns {
    /// Fração de neurônios lesionados (`0.0` = intacto, `0.5` = metade apagada).
    pub fracao_lesao: f32,
}

impl Experimento for ConectomaMaleCns {
    fn id(&self) -> &'static str {
        "arquetipo_d_malecns_lif"
    }

    fn arquetipo(&self) -> ArquetipoExperimento {
        ArquetipoExperimento::ConectomaBiologicoLif
    }

    fn lado_mundo(&self) -> f32 {
        180.0
    }

    fn dim_obs(&self) -> usize {
        64
    }

    fn dim_acao(&self) -> usize {
        8
    }

    fn fonte_cuda_passo(&self) -> &'static str {
        FONTE_LIF_CSR
    }

    fn intervencao(&self) -> Intervencao {
        Intervencao {
            tipo: 3,
            tick_inicio: 0,
            intensidade: self.fracao_lesao,
            semente: 23,
        }
    }
}
