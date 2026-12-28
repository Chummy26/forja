//! Arena SoA/AoSoA alinhada a 128 B (`float4`) na VRAM + **Fork Copy-on-Write (CoW)** para provas contrafactuais.
//!
//! Zero `cuMemAlloc` no *hot loop*: toda a simulação é fatiada uma única vez em blocos contíguos alinhados a 128 B.
//! O fork Copy-on-Write compartilha buffers imutáveis (pesos-mestre, terreno, conectoma base CSR) via `Arc`
//! e aloca/copia somente o estado mutável da simulação na VRAM (`cuMemcpyDtoD`), permitindo rodar
//! cenários contrafactuais A vs. B (*Modo Deus* vs. controle) exatamente a partir do mesmo tick!

use std::sync::Arc;

use anyhow::Result;
use forja_abi::{ALINHAMENTO_ARENA, alinhar_cima, regua_historica};
use forja_silicio::cuda_ffi::{CUdeviceptr, DriverCuda};

/// Buffer VRAM gerenciado por contagem de referência (permite compartilhamento Copy-on-Write seguro).
pub struct BlocoVram {
    drv: Arc<DriverCuda>,
    ptr: CUdeviceptr,
    bytes: usize,
}

impl BlocoVram {
    /// Aloca `bytes` (alinhado a 128 B) na VRAM e zera o conteúdo.
    pub fn alocar_zerado(drv: Arc<DriverCuda>, bytes: usize) -> Result<Self> {
        let alinhado = alinhar_cima(bytes.max(ALINHAMENTO_ARENA), ALINHAMENTO_ARENA);
        let ptr = drv.alocar(alinhado)?;
        drv.preencher_u8(ptr, 0, alinhado)?;
        Ok(Self { drv, ptr, bytes: alinhado })
    }

    /// Ponteiro base na VRAM (alinhado a 128 B).
    #[must_use]
    pub const fn ptr(&self) -> CUdeviceptr {
        self.ptr
    }

    /// Tamanho alocado em bytes.
    #[must_use]
    pub const fn bytes(&self) -> usize {
        self.bytes
    }

    /// Cria cópia profunda na VRAM via `cuMemcpyDtoD` (usado na materialização de escrita CoW).
    pub fn clonar_na_vram(&self) -> Result<Self> {
        let novo = Self::alocar_zerado(Arc::clone(&self.drv), self.bytes)?;
        self.drv.copiar_dtod(novo.ptr, self.ptr, self.bytes)?;
        Ok(novo)
    }
}

impl Drop for BlocoVram {
    fn drop(&mut self) {
        self.drv.liberar(self.ptr);
    }
}

/// Fatiador linear de offsets alinhados a 128 B dentro de um [`BlocoVram`].
#[derive(Debug, Default, Clone, Copy)]
pub struct Fatiador128 {
    cursor: usize,
}

impl Fatiador128 {
    /// Reserva `bytes` alinhados a 128 B e devolve o deslocamento inicial.
    pub fn reservar(&mut self, bytes: usize) -> usize {
        let off = alinhar_cima(self.cursor, ALINHAMENTO_ARENA);
        self.cursor = off + alinhar_cima(bytes, ALINHAMENTO_ARENA);
        off
    }

    /// Total de bytes consumidos até agora.
    #[must_use]
    pub const fn total(&self) -> usize {
        self.cursor
    }
}

/// Offsets SoA alinhados a 128 B dentro do bloco de estado mutável da arena.
#[derive(Debug, Clone, Copy)]
pub struct OffsetsEstadoSoA {
    /// Posição X (`f32 * num_envs`).
    pub pos_x: usize,
    /// Posição Z (`f32 * num_envs`).
    pub pos_z: usize,
    /// Velocidade X (`f32 * num_envs`).
    pub vel_x: usize,
    /// Velocidade Z (`f32 * num_envs`).
    pub vel_z: usize,
    /// Rumo em radianos (`f32 * num_envs`).
    pub rumo: usize,
    /// Energia `[0, 1]` (`f32 * num_envs`).
    pub energia: usize,
    /// Alvo X (`f32 * num_envs`).
    pub alvo_x: usize,
    /// Alvo Z (`f32 * num_envs`).
    pub alvo_z: usize,
    /// Estado oculto GRU em FP32 (`f32 * 64 * num_envs`).
    pub gru_h: usize,
    /// Ação escolhida (`u32 * num_envs`).
    pub acao_out: usize,
    /// Recompensa acumulada (`f32 * num_envs`).
    pub recompensa_out: usize,
    /// Valor do crítico V(s) (`f32 * num_envs`).
    pub valor_out: usize,
    /// `log_prob(a|s)` (`f32 * num_envs`).
    pub logp_out: usize,
    /// Erro de curiosidade intrínseca (`f32 * num_envs`).
    pub curiosidade_out: usize,
    /// Códigos Morton 2D (`u32 * num_envs`).
    pub morton_out: usize,
    /// Ativações gravadas dos agentes observados (`f32 * 16 * num_observados`).
    pub ativacoes_obs: usize,
    /// Flag atômica de guarda NaN/Inf/KL (`u32`, 128 B alinhado).
    pub guarda_flag: usize,
    /// Total de bytes do bloco mutável.
    pub total_bytes: usize,
}

/// Offsets alinhados a 128 B dentro do bloco de parâmetros (compartilhável via CoW!).
#[derive(Debug, Clone, Copy)]
pub struct OffsetsPesos {
    /// Pesos-mestre FP32 (`TOTAL_PARAMETROS * 4 B`).
    pub pesos_fp32: usize,
    /// Espelho de pesos BF16/FP16 (`TOTAL_PARAMETROS * 2 B` — janela ideal de L2 pinning!).
    pub pesos_misto: usize,
    /// Momento Adam `m` FP32.
    pub adam_m: usize,
    /// Momento Adam `v` FP32.
    pub adam_v: usize,
    /// Gradiente acumulado FP32.
    pub grad_fp32: usize,
    /// Total de bytes do bloco de pesos.
    pub total_bytes: usize,
}

/// Arena imortal na VRAM com suporte nativo a **Copy-on-Write Fork**.
pub struct ArenaVram {
    /// Quantidade de ambientes paralelos (múltiplo de 64).
    pub num_envs: u32,
    /// Quantidade de agentes observados para exportação de ativações ao Cronista.
    pub num_observados: u32,
    /// Bloco de parâmetros (compartilhado via `Arc` entre forks CoW até escrita).
    pub bloco_pesos: Arc<BlocoVram>,
    /// Offsets do bloco de parâmetros.
    pub off_pesos: OffsetsPesos,
    /// Bloco de estado dinâmico SoA (clonado em `fork_cow` na VRAM sem tocar na CPU).
    pub bloco_estado: Arc<BlocoVram>,
    /// Offsets do bloco de estado SoA.
    pub off_estado: OffsetsEstadoSoA,
}

impl ArenaVram {
    /// Aloca a arena completa em 2 blocos contíguos alinhados a 128 B (zero alocações posteriores).
    pub fn nova(drv: Arc<DriverCuda>, num_envs: u32, num_observados: u32) -> Result<Self> {
        let n = num_envs as usize;
        let obs = num_observados.min(num_envs) as usize;
        let mut fs = Fatiador128::default();
        let off_estado = OffsetsEstadoSoA {
            pos_x: fs.reservar(n * 4),
            pos_z: fs.reservar(n * 4),
            vel_x: fs.reservar(n * 4),
            vel_z: fs.reservar(n * 4),
            rumo: fs.reservar(n * 4),
            energia: fs.reservar(n * 4),
            alvo_x: fs.reservar(n * 4),
            alvo_z: fs.reservar(n * 4),
            gru_h: fs.reservar(n * regua_historica::GRU_H * 4),
            acao_out: fs.reservar(n * 4),
            recompensa_out: fs.reservar(n * 4),
            valor_out: fs.reservar(n * 4),
            logp_out: fs.reservar(n * 4),
            curiosidade_out: fs.reservar(n * 4),
            morton_out: fs.reservar(n * 4),
            ativacoes_obs: fs.reservar(obs.max(1) * 16 * 4),
            guarda_flag: fs.reservar(4),
            total_bytes: 0,
        };
        let off_estado = OffsetsEstadoSoA { total_bytes: fs.total(), ..off_estado };

        let np = regua_historica::TOTAL_PARAMETROS;
        let mut fp = Fatiador128::default();
        let off_pesos = OffsetsPesos {
            pesos_misto: fp.reservar(np * 2), // primeiro da arena para janela L2 persisting limpa!
            pesos_fp32: fp.reservar(np * 4),
            adam_m: fp.reservar(np * 4),
            adam_v: fp.reservar(np * 4),
            grad_fp32: fp.reservar(np * 4),
            total_bytes: 0,
        };
        let off_pesos = OffsetsPesos { total_bytes: fp.total(), ..off_pesos };

        let bloco_pesos = Arc::new(BlocoVram::alocar_zerado(Arc::clone(&drv), off_pesos.total_bytes)?);
        let bloco_estado = Arc::new(BlocoVram::alocar_zerado(drv, off_estado.total_bytes)?);

        Ok(Self {
            num_envs,
            num_observados: obs as u32,
            bloco_pesos,
            off_pesos,
            bloco_estado,
            off_estado,
        })
    }

    /// **Fork Copy-on-Write** na VRAM: compartilha os pesos (`Arc::clone`, 0 bytes copiados) e
    /// duplica apenas o estado mutável diretamente GPU->GPU (`cuMemcpyDtoD`) para provas contrafactuais!
    pub fn fork_cow(&self) -> Result<Self> {
        let estado_fork = Arc::new(self.bloco_estado.clonar_na_vram()?);
        Ok(Self {
            num_envs: self.num_envs,
            num_observados: self.num_observados,
            bloco_pesos: Arc::clone(&self.bloco_pesos),
            off_pesos: self.off_pesos,
            bloco_estado: estado_fork,
            off_estado: self.off_estado,
        })
    }

    /// Garante propriedade exclusiva do bloco de pesos antes de uma escrita (semântica Copy-on-Write real).
    pub fn tornar_pesos_mutaveis(&mut self) -> Result<()> {
        if Arc::strong_count(&self.bloco_pesos) > 1 {
            self.bloco_pesos = Arc::new(self.bloco_pesos.clonar_na_vram()?);
        }
        Ok(())
    }

    /// Ponteiro VRAM para o espelho misto (`BF16`/`FP16`), início da janela de pinagem L2.
    #[must_use]
    pub fn ptr_pesos_misto(&self) -> CUdeviceptr {
        self.bloco_pesos.ptr() + self.off_pesos.pesos_misto as u64
    }

    /// Tamanho em bytes do espelho misto de pesos (`~739 KB`, cabe inteiro na L2!).
    #[must_use]
    pub const fn bytes_pesos_misto(&self) -> usize {
        alinhar_cima(regua_historica::TOTAL_PARAMETROS * 2, ALINHAMENTO_ARENA)
    }

    /// Ponteiro VRAM para os pesos-mestre FP32.
    #[must_use]
    pub fn ptr_pesos_fp32(&self) -> CUdeviceptr {
        self.bloco_pesos.ptr() + self.off_pesos.pesos_fp32 as u64
    }

    /// Total de VRAM alocada por esta arena em bytes.
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        self.bloco_pesos.bytes() + self.bloco_estado.bytes()
    }
}
