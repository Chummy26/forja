//! **Núcleo** imortal na VRAM da Forja: arena SoA/AoSoA 128B, megakernels persistentes,
//! CUDA Graphs, Philox4x32-10, curva Z de Morton, ring buffer de outliers, checkpoints e fork CoW.
#![deny(missing_docs)]

pub mod arena;
pub mod checkpoint;
pub mod comparacao;
pub mod morton;
pub mod motor;
pub mod ocean;
pub mod outliers;
pub mod philox;
pub mod treino;
pub mod wgpu_rascunho;
