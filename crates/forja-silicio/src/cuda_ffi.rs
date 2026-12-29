//! Loader dinâmico da CUDA Driver API (`nvcuda.dll` / `libcuda.so.1`) sem dependência de SDK em tempo de build.
//!
//! Suporta: detecção de hardware, arena VRAM, `cuModuleLoadDataEx` com captura completa de
//! log JIT (`ptxas` — registradores, spill stores/loads, shared mem), pinagem de L2
//! (`CU_ACCESS_PROPERTY_PERSISTING` na `sm_89+`), eventos de alta precisão e **CUDA Graphs**.

#![allow(non_camel_case_types, non_snake_case, dead_code, clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::ptr;

use anyhow::{Context, Result, bail, ensure};
use forja_abi::ArquiteturaSm;
use libloading::Library;

/// Código de retorno da CUDA Driver API (`0` = sucesso).
pub type CUresult = c_int;
/// Handle numérico de um dispositivo CUDA.
pub type CUdevice = c_int;
/// Endereço linear na memória VRAM do dispositivo.
pub type CUdeviceptr = u64;
/// Handle opaco de contexto CUDA.
pub type CUcontext = *mut c_void;
/// Handle opaco de módulo PTX/CUBIN carregado na GPU.
pub type CUmodule = *mut c_void;
/// Handle opaco de função kernel compilada.
pub type CUfunction = *mut c_void;
/// Handle opaco de stream assíncrona CUDA.
pub type CUstream = *mut c_void;
/// Handle opaco de evento CUDA para cronometragem em GPU.
pub type CUevent = *mut c_void;
/// Handle opaco de grafo de execução CUDA.
pub type CUgraph = *mut c_void;
/// Handle opaco de instância executável de CUDA Graph.
pub type CUgraphExec = *mut c_void;

/// Código de sucesso padrão da CUDA Driver API.
pub const CUDA_SUCCESS: CUresult = 0;

// CUdevice_attribute
const CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 1;
const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: c_int = 8;
const CU_DEVICE_ATTRIBUTE_CLOCK_RATE: c_int = 13;
const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
const CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE: c_int = 36;
const CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH: c_int = 37;
const CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: c_int = 38;
const CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR: c_int = 39;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR: c_int = 81;
const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: c_int = 97;
const CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE: c_int = 108;
const CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE: c_int = 109;

// CUjit_option
const CU_JIT_INFO_LOG_BUFFER: c_int = 3;
const CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES: c_int = 4;
const CU_JIT_ERROR_LOG_BUFFER: c_int = 5;
const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_int = 6;
const CU_JIT_OPTIMIZATION_LEVEL: c_int = 7;
const CU_JIT_LOG_VERBOSE: c_int = 12;
const CU_JIT_CACHE_MODE: c_int = 14;

// CUfunction_attribute
const CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: c_int = 1;
const CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES: c_int = 2;
const CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES: c_int = 3;
const CU_FUNC_ATTRIBUTE_NUM_REGS: c_int = 4;
const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;

// CUlimit / L2 persistence
const CU_LIMIT_PERSISTING_L2_CACHE_SIZE: c_int = 6;
const CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW: c_int = 1;
const CU_ACCESS_PROPERTY_NORMAL: c_int = 0;
const CU_ACCESS_PROPERTY_PERSISTING: c_int = 1;

// Stream & Graph capture
const CU_STREAM_NON_BLOCKING: c_uint = 1;
const CU_STREAM_CAPTURE_MODE_RELAXED: c_int = 2;

#[repr(C)]
#[derive(Clone, Copy)]
struct CUaccessPolicyWindow {
    base_ptr: *mut c_void,
    num_bytes: usize,
    hit_ratio: f32,
    hit_prop: c_int,
    miss_prop: c_int,
    _pad: c_int,
}

#[repr(C)]
#[derive(Clone, Copy)]
union CUstreamAttrValue {
    access_policy_window: CUaccessPolicyWindow,
    raw: [u64; 8],
}

/// Informações reais detectadas na GPU CUDA física.
#[derive(Debug, Clone)]
pub struct InfoDispositivoCuda {
    /// Índice ordinal do dispositivo.
    pub ordinal: i32,
    /// Nome oficial reportado pelo driver.
    pub nome: String,
    /// Versão do driver CUDA (ex.: `13000` para 13.0).
    pub versao_driver: i32,
    /// Compute capability major.
    pub cc_major: i32,
    /// Compute capability minor.
    pub cc_minor: i32,
    /// Arquitetura SM mapeada.
    pub sm: ArquiteturaSm,
    /// Quantidade de SMs físicos.
    pub sms: u32,
    /// VRAM total em bytes.
    pub vram_bytes: usize,
    /// Cache L2 total em bytes.
    pub l2_bytes: usize,
    /// Cache L2 máxima pinável (`CU_ACCESS_PROPERTY_PERSISTING`) em bytes.
    pub max_l2_persistente_bytes: usize,
    /// Tamanho máximo da janela de política de acesso L2 em bytes.
    pub max_janela_l2_bytes: usize,
    /// SRAM máxima opt-in por bloco em bytes.
    pub max_smem_por_bloco: usize,
    /// SRAM máxima por SM em bytes.
    pub max_smem_por_sm: usize,
    /// Máximo de threads residentes por SM.
    pub max_threads_por_sm: u32,
    /// Largura de banda teórica calculada pelo clock/barramento em GB/s.
    pub banda_teorica_gbs: f64,
    /// PCI Bus ID em string (`0000:01:00.0`).
    pub pci_bus_id: String,
}

/// Relatório de compilação JIT/`ptxas` de um kernel carregado.
#[derive(Debug, Clone, Default)]
pub struct EstatisticasKernel {
    /// Registradores alocados por thread.
    pub registradores: u32,
    /// Memória local por thread (inclui spill; deve ser 0!).
    pub local_bytes: u32,
    /// Bytes de spill stores extraídos do log `ptxas`/JIT.
    pub spill_stores: u32,
    /// Bytes de spill loads extraídos do log `ptxas`/JIT.
    pub spill_loads: u32,
    /// Memória compartilhada estática em bytes.
    pub smem_estatica: u32,
    /// Memória constante em bytes.
    pub cmem_bytes: u32,
    /// Log completo de info do JIT/`ptxas`.
    pub jit_log: String,
}

impl EstatisticasKernel {
    /// Total de bytes de register spilling (gate exige `0`).
    #[must_use]
    pub const fn total_spill_bytes(&self) -> u32 {
        self.spill_stores + self.spill_loads + self.local_bytes
    }
}

/// Wrapper dinâmico da CUDA Driver API.
pub struct DriverCuda {
    _lib: Library,
    cuInit: unsafe extern "C" fn(c_uint) -> CUresult,
    cuDriverGetVersion: unsafe extern "C" fn(*mut c_int) -> CUresult,
    cuDeviceGetCount: unsafe extern "C" fn(*mut c_int) -> CUresult,
    cuDeviceGet: unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult,
    cuDeviceGetName: unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult,
    cuDeviceGetAttribute: unsafe extern "C" fn(*mut c_int, c_int, CUdevice) -> CUresult,
    cuDeviceTotalMem_v2: unsafe extern "C" fn(*mut usize, CUdevice) -> CUresult,
    cuDeviceGetPCIBusId: unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult,
    cuDevicePrimaryCtxRetain: unsafe extern "C" fn(*mut CUcontext, CUdevice) -> CUresult,
    cuDevicePrimaryCtxRelease_v2: unsafe extern "C" fn(CUdevice) -> CUresult,
    cuCtxSetCurrent: unsafe extern "C" fn(CUcontext) -> CUresult,
    cuCtxSynchronize: unsafe extern "C" fn() -> CUresult,
    cuCtxSetLimit: unsafe extern "C" fn(c_int, usize) -> CUresult,
    cuMemAlloc_v2: unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult,
    cuMemFree_v2: unsafe extern "C" fn(CUdeviceptr) -> CUresult,
    cuMemsetD8_v2: unsafe extern "C" fn(CUdeviceptr, u8, usize) -> CUresult,
    cuMemcpyHtoD_v2: unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUresult,
    cuMemcpyDtoH_v2: unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult,
    cuMemcpyDtoD_v2: unsafe extern "C" fn(CUdeviceptr, CUdeviceptr, usize) -> CUresult,
    cuModuleLoadDataEx:
        unsafe extern "C" fn(*mut CUmodule, *const c_void, c_uint, *mut c_int, *mut *mut c_void) -> CUresult,
    cuModuleUnload: unsafe extern "C" fn(CUmodule) -> CUresult,
    cuModuleGetFunction: unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult,
    cuFuncGetAttribute: unsafe extern "C" fn(*mut c_int, c_int, CUfunction) -> CUresult,
    cuFuncSetAttribute: unsafe extern "C" fn(CUfunction, c_int, c_int) -> CUresult,
    cuOccupancyMaxActiveBlocksPerMultiprocessor:
        unsafe extern "C" fn(*mut c_int, CUfunction, c_int, usize) -> CUresult,
    cuLaunchKernel: unsafe extern "C" fn(
        CUfunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CUstream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CUresult,
    cuStreamCreate: unsafe extern "C" fn(*mut CUstream, c_uint) -> CUresult,
    cuStreamDestroy_v2: unsafe extern "C" fn(CUstream) -> CUresult,
    cuStreamSynchronize: unsafe extern "C" fn(CUstream) -> CUresult,
    cuStreamWaitEvent: unsafe extern "C" fn(CUstream, CUevent, c_uint) -> CUresult,
    cuStreamSetAttribute: Option<unsafe extern "C" fn(CUstream, c_int, *const CUstreamAttrValue) -> CUresult>,
    cuEventCreate: unsafe extern "C" fn(*mut CUevent, c_uint) -> CUresult,
    cuEventDestroy_v2: unsafe extern "C" fn(CUevent) -> CUresult,
    cuEventRecord: unsafe extern "C" fn(CUevent, CUstream) -> CUresult,
    cuEventSynchronize: unsafe extern "C" fn(CUevent) -> CUresult,
    cuEventElapsedTime: unsafe extern "C" fn(*mut f32, CUevent, CUevent) -> CUresult,
    cuStreamBeginCapture_v2: Option<unsafe extern "C" fn(CUstream, c_int) -> CUresult>,
    cuStreamEndCapture: Option<unsafe extern "C" fn(CUstream, *mut CUgraph) -> CUresult>,
    cuGraphInstantiateWithFlags: Option<unsafe extern "C" fn(*mut CUgraphExec, CUgraph, u64) -> CUresult>,
    cuGraphLaunch: Option<unsafe extern "C" fn(CUgraphExec, CUstream) -> CUresult>,
    cuGraphExecDestroy: Option<unsafe extern "C" fn(CUgraphExec) -> CUresult>,
    cuGraphDestroy: Option<unsafe extern "C" fn(CUgraph) -> CUresult>,
    cuGetErrorString: Option<unsafe extern "C" fn(CUresult, *mut *const c_char) -> CUresult>,
}

// SAFETY: funções do driver CUDA são thread-safe após `cuInit` com contexto atual configurado.
unsafe impl Send for DriverCuda {}
unsafe impl Sync for DriverCuda {}

impl DriverCuda {
    /// Carrega dinamicamente `nvcuda.dll` (Windows) ou `libcuda.so.1` (Linux) e chama `cuInit(0)`.
    pub fn carregar() -> Result<Self> {
        let nomes: &[&str] = if cfg!(windows) {
            &["nvcuda.dll", r"C:\Windows\System32\nvcuda.dll"]
        } else {
            &["libcuda.so.1", "libcuda.so", "/usr/lib64-nvidia/libcuda.so.1"]
        };
        let mut ultimo_erro = None;
        let mut lib_opt = None;
        for nome in nomes {
            match unsafe { Library::new(nome) } {
                Ok(lib) => {
                    lib_opt = Some(lib);
                    break;
                }
                Err(e) => ultimo_erro = Some(e),
            }
        }
        let lib = lib_opt.with_context(|| {
            format!("não consegui carregar o driver CUDA ({ultimo_erro:?})")
        })?;

        macro_rules! sym {
            ($name:literal) => {
                *unsafe { lib.get($name) }.with_context(|| format!("símbolo CUDA ausente: {}", String::from_utf8_lossy($name)))?
            };
        }
        macro_rules! sym_opt {
            ($name:literal) => {
                unsafe { lib.get($name) }.ok().map(|s| *s)
            };
        }

        let cuDevicePrimaryCtxRelease_v2 = match sym_opt!(b"cuDevicePrimaryCtxRelease_v2\0") {
            Some(f) => f,
            None => sym!(b"cuDevicePrimaryCtxRelease\0"),
        };

        let drv = Self {
            cuInit: sym!(b"cuInit\0"),
            cuDriverGetVersion: sym!(b"cuDriverGetVersion\0"),
            cuDeviceGetCount: sym!(b"cuDeviceGetCount\0"),
            cuDeviceGet: sym!(b"cuDeviceGet\0"),
            cuDeviceGetName: sym!(b"cuDeviceGetName\0"),
            cuDeviceGetAttribute: sym!(b"cuDeviceGetAttribute\0"),
            cuDeviceTotalMem_v2: sym!(b"cuDeviceTotalMem_v2\0"),
            cuDeviceGetPCIBusId: sym!(b"cuDeviceGetPCIBusId\0"),
            cuDevicePrimaryCtxRetain: sym!(b"cuDevicePrimaryCtxRetain\0"),
            cuDevicePrimaryCtxRelease_v2,
            cuCtxSetCurrent: sym!(b"cuCtxSetCurrent\0"),
            cuCtxSynchronize: sym!(b"cuCtxSynchronize\0"),
            cuCtxSetLimit: sym!(b"cuCtxSetLimit\0"),
            cuMemAlloc_v2: sym!(b"cuMemAlloc_v2\0"),
            cuMemFree_v2: sym!(b"cuMemFree_v2\0"),
            cuMemsetD8_v2: sym!(b"cuMemsetD8_v2\0"),
            cuMemcpyHtoD_v2: sym!(b"cuMemcpyHtoD_v2\0"),
            cuMemcpyDtoH_v2: sym!(b"cuMemcpyDtoH_v2\0"),
            cuMemcpyDtoD_v2: sym!(b"cuMemcpyDtoD_v2\0"),
            cuModuleLoadDataEx: sym!(b"cuModuleLoadDataEx\0"),
            cuModuleUnload: sym!(b"cuModuleUnload\0"),
            cuModuleGetFunction: sym!(b"cuModuleGetFunction\0"),
            cuFuncGetAttribute: sym!(b"cuFuncGetAttribute\0"),
            cuFuncSetAttribute: sym!(b"cuFuncSetAttribute\0"),
            cuOccupancyMaxActiveBlocksPerMultiprocessor: sym!(
                b"cuOccupancyMaxActiveBlocksPerMultiprocessor\0"
            ),
            cuLaunchKernel: sym!(b"cuLaunchKernel\0"),
            cuStreamCreate: sym!(b"cuStreamCreate\0"),
            cuStreamDestroy_v2: sym!(b"cuStreamDestroy_v2\0"),
            cuStreamSynchronize: sym!(b"cuStreamSynchronize\0"),
            cuStreamWaitEvent: sym!(b"cuStreamWaitEvent\0"),
            cuStreamSetAttribute: sym_opt!(b"cuStreamSetAttribute\0"),
            cuEventCreate: sym!(b"cuEventCreate\0"),
            cuEventDestroy_v2: sym!(b"cuEventDestroy_v2\0"),
            cuEventRecord: sym!(b"cuEventRecord\0"),
            cuEventSynchronize: sym!(b"cuEventSynchronize\0"),
            cuEventElapsedTime: sym!(b"cuEventElapsedTime\0"),
            cuStreamBeginCapture_v2: sym_opt!(b"cuStreamBeginCapture_v2\0"),
            cuStreamEndCapture: sym_opt!(b"cuStreamEndCapture\0"),
            cuGraphInstantiateWithFlags: sym_opt!(b"cuGraphInstantiateWithFlags\0"),
            cuGraphLaunch: sym_opt!(b"cuGraphLaunch\0"),
            cuGraphExecDestroy: sym_opt!(b"cuGraphExecDestroy\0"),
            cuGraphDestroy: sym_opt!(b"cuGraphDestroy\0"),
            cuGetErrorString: sym_opt!(b"cuGetErrorString\0"),
            _lib: lib,
        };
        drv.checar(unsafe { (drv.cuInit)(0) }, "cuInit")?;
        Ok(drv)
    }

    /// Converte um `CUresult` diferente de zero em `anyhow::Error` legível.
    pub fn checar(&self, res: CUresult, op: &str) -> Result<()> {
        if res == CUDA_SUCCESS {
            return Ok(());
        }
        let msg = self
            .cuGetErrorString
            .and_then(|f| {
                let mut ptr_s: *const c_char = ptr::null();
                if unsafe { f(res, &mut ptr_s) } == CUDA_SUCCESS && !ptr_s.is_null() {
                    Some(unsafe { CStr::from_ptr(ptr_s) }.to_string_lossy().into_owned())
                } else {
                    None
                }
            })
            .unwrap_or_else(|| format!("código {res}"));
        bail!("CUDA erro em {op}: {msg} ({res})")
    }

    /// Quantidade de GPUs CUDA visíveis no sistema.
    pub fn num_dispositivos(&self) -> Result<i32> {
        let mut n = 0;
        self.checar(unsafe { (self.cuDeviceGetCount)(&mut n) }, "cuDeviceGetCount")?;
        Ok(n)
    }

    /// Consulta os atributos reais de hardware do dispositivo `ordinal`.
    pub fn inspecionar(&self, ordinal: i32) -> Result<InfoDispositivoCuda> {
        let mut dev: CUdevice = 0;
        self.checar(unsafe { (self.cuDeviceGet)(&mut dev, ordinal) }, "cuDeviceGet")?;
        let mut drv_ver = 0;
        self.checar(unsafe { (self.cuDriverGetVersion)(&mut drv_ver) }, "cuDriverGetVersion")?;

        let mut buf = [0u8; 256];
        self.checar(
            unsafe { (self.cuDeviceGetName)(buf.as_mut_ptr().cast(), buf.len() as c_int, dev) },
            "cuDeviceGetName",
        )?;
        let nome = CStr::from_bytes_until_nul(&buf)
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|_| "NVIDIA GPU".into());

        let mut pci_buf = [0u8; 64];
        let pci_bus_id = if unsafe {
            (self.cuDeviceGetPCIBusId)(pci_buf.as_mut_ptr().cast(), pci_buf.len() as c_int, dev)
        } == CUDA_SUCCESS
        {
            CStr::from_bytes_until_nul(&pci_buf)
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default()
        } else {
            String::new()
        };

        let attr = |a: c_int| -> i32 {
            let mut v = 0;
            if unsafe { (self.cuDeviceGetAttribute)(&mut v, a, dev) } == CUDA_SUCCESS {
                v
            } else {
                0
            }
        };

        let mut vram_bytes = 0usize;
        self.checar(unsafe { (self.cuDeviceTotalMem_v2)(&mut vram_bytes, dev) }, "cuDeviceTotalMem")?;

        let cc_major = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR);
        let cc_minor = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR);
        let sms = attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT).max(1) as u32;
        let l2_bytes = attr(CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE).max(0) as usize;
        let max_l2_persistente_bytes =
            attr(CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE).max(0) as usize;
        let max_janela_l2_bytes =
            attr(CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE).max(0) as usize;
        let max_smem_optin = attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN);
        let max_smem_padrao = attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK);
        let max_smem_por_bloco = max_smem_optin.max(max_smem_padrao).max(49_152) as usize;
        let max_smem_por_sm = attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR)
            .max(max_smem_por_bloco as i32) as usize;
        let max_threads_por_sm =
            attr(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR).max(1024) as u32;

        let mem_clk_khz = f64::from(attr(CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE).max(0));
        let bus_bits = f64::from(attr(CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH).max(0));
        // DDR/GDDR6 = 2x taxa de transferência por ciclo de clock reportado pelo CUDA driver
        let banda_teorica_gbs = (mem_clk_khz * 1_000.0 * (bus_bits / 8.0) * 2.0) / 1e9;

        Ok(InfoDispositivoCuda {
            ordinal,
            nome,
            versao_driver: drv_ver,
            cc_major,
            cc_minor,
            sm: ArquiteturaSm::de_compute_cap(cc_major, cc_minor),
            sms,
            vram_bytes,
            l2_bytes,
            max_l2_persistente_bytes,
            max_janela_l2_bytes,
            max_smem_por_bloco,
            max_smem_por_sm,
            max_threads_por_sm,
            banda_teorica_gbs,
            pci_bus_id,
        })
    }

    /// Retém e ativa o contexto primário do dispositivo `ordinal`.
    pub fn reter_contexto(&self, ordinal: i32) -> Result<(CUdevice, CUcontext)> {
        let mut dev: CUdevice = 0;
        self.checar(unsafe { (self.cuDeviceGet)(&mut dev, ordinal) }, "cuDeviceGet")?;
        let mut ctx: CUcontext = ptr::null_mut();
        self.checar(
            unsafe { (self.cuDevicePrimaryCtxRetain)(&mut ctx, dev) },
            "cuDevicePrimaryCtxRetain",
        )?;
        self.checar(unsafe { (self.cuCtxSetCurrent)(ctx) }, "cuCtxSetCurrent")?;
        Ok((dev, ctx))
    }

    /// Libera o contexto primário do dispositivo.
    pub fn liberar_contexto(&self, dev: CUdevice) {
        let _ = unsafe { (self.cuDevicePrimaryCtxRelease_v2)(dev) };
    }

    /// Aloca um bloco contíguo de VRAM.
    pub fn alocar(&self, bytes: usize) -> Result<CUdeviceptr> {
        let mut ptr_d: CUdeviceptr = 0;
        self.checar(unsafe { (self.cuMemAlloc_v2)(&mut ptr_d, bytes.max(128)) }, "cuMemAlloc")?;
        Ok(ptr_d)
    }

    /// Libera VRAM alocada.
    pub fn liberar(&self, ptr_d: CUdeviceptr) {
        if ptr_d != 0 {
            let _ = unsafe { (self.cuMemFree_v2)(ptr_d) };
        }
    }

    /// Zera (ou preenche com `val`) uma região da VRAM.
    pub fn preencher_u8(&self, dst: CUdeviceptr, val: u8, bytes: usize) -> Result<()> {
        self.checar(unsafe { (self.cuMemsetD8_v2)(dst, val, bytes) }, "cuMemsetD8")
    }

    /// Copia bytes da RAM (host) para a VRAM (device).
    pub fn copiar_htod(&self, dst: CUdeviceptr, src: &[u8]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        self.checar(
            unsafe { (self.cuMemcpyHtoD_v2)(dst, src.as_ptr().cast(), src.len()) },
            "cuMemcpyHtoD",
        )
    }

    /// Copia bytes da VRAM (device) para a RAM (host).
    pub fn copiar_dtoh(&self, dst: &mut [u8], src: CUdeviceptr) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        self.checar(
            unsafe { (self.cuMemcpyDtoH_v2)(dst.as_mut_ptr().cast(), src, dst.len()) },
            "cuMemcpyDtoH",
        )
    }

    /// Copia bytes dentro da própria VRAM (usado em Copy-on-Write fork).
    pub fn copiar_dtod(&self, dst: CUdeviceptr, src: CUdeviceptr, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.checar(unsafe { (self.cuMemcpyDtoD_v2)(dst, src, bytes) }, "cuMemcpyDtoD")
    }

    /// Carrega PTX ou CUBIN na GPU capturando o log verboso de compilação JIT (`ptxas` embutido).
    pub fn carregar_modulo(&self, imagem: &[u8]) -> Result<(CUmodule, String)> {
        let mut info_buf = vec![0u8; 32 * 1024];
        let mut err_buf = vec![0u8; 32 * 1024];
        let mut info_sz: usize = info_buf.len();
        let mut err_sz: usize = err_buf.len();
        let opt_level: usize = 4;
        let verbose: usize = 1;

        let mut opts = [
            CU_JIT_INFO_LOG_BUFFER,
            CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
            CU_JIT_ERROR_LOG_BUFFER,
            CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
            CU_JIT_OPTIMIZATION_LEVEL,
            CU_JIT_LOG_VERBOSE,
            CU_JIT_CACHE_MODE,
        ];
        let mut vals: [*mut c_void; 7] = [
            info_buf.as_mut_ptr().cast(),
            info_sz as *mut c_void,
            err_buf.as_mut_ptr().cast(),
            err_sz as *mut c_void,
            opt_level as *mut c_void,
            ptr::without_provenance_mut(verbose),
            ptr::null_mut(), // CU_JIT_CACHE_OPTION_NONE = 0 -> sempre emite relatório ptxas completo
        ];

        let mut modulo: CUmodule = ptr::null_mut();
        let res = unsafe {
            (self.cuModuleLoadDataEx)(
                &mut modulo,
                imagem.as_ptr().cast(),
                opts.len() as c_uint,
                opts.as_mut_ptr(),
                vals.as_mut_ptr(),
            )
        };
        info_sz = (vals[1] as usize).min(info_buf.len());
        err_sz = (vals[3] as usize).min(err_buf.len());
        let info_log = String::from_utf8_lossy(&info_buf[..info_sz])
            .trim_end_matches('\0')
            .to_owned();
        let err_log = String::from_utf8_lossy(&err_buf[..err_sz])
            .trim_end_matches('\0')
            .to_owned();
        if res != CUDA_SUCCESS {
            bail!(
                "cuModuleLoadDataEx falhou (código {res}).\n--- JIT ERROR ---\n{err_log}\n--- JIT INFO ---\n{info_log}"
            );
        }
        Ok((modulo, info_log))
    }

    /// Descarrega um módulo CUDA.
    pub fn descarregar_modulo(&self, modulo: CUmodule) {
        if !modulo.is_null() {
            let _ = unsafe { (self.cuModuleUnload)(modulo) };
        }
    }

    /// Obtém função kernel e extrai estatísticas exatas de registradores, memória local e spill.
    pub fn obter_funcao(
        &self,
        modulo: CUmodule,
        nome: &str,
        jit_log: &str,
    ) -> Result<(CUfunction, EstatisticasKernel)> {
        let c_nome = CString::new(nome)?;
        let mut func: CUfunction = ptr::null_mut();
        self.checar(
            unsafe { (self.cuModuleGetFunction)(&mut func, modulo, c_nome.as_ptr()) },
            &format!("cuModuleGetFunction({nome})"),
        )?;

        let fattr = |a: c_int| -> u32 {
            let mut v = 0;
            if unsafe { (self.cuFuncGetAttribute)(&mut v, a, func) } == CUDA_SUCCESS {
                v.max(0) as u32
            } else {
                0
            }
        };

        let (spill_stores, spill_loads) = extrair_spill_do_log(jit_log, nome);
        let stats = EstatisticasKernel {
            registradores: fattr(CU_FUNC_ATTRIBUTE_NUM_REGS),
            local_bytes: fattr(CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES),
            spill_stores,
            spill_loads,
            smem_estatica: fattr(CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES),
            cmem_bytes: fattr(CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES),
            jit_log: jit_log.to_owned(),
        };
        Ok((func, stats))
    }

    /// Habilita memória compartilhada dinâmica acima de 48 KB (necessário para 64–164 KB em `sm_80+`).
    pub fn configurar_smem_dinamica(&self, func: CUfunction, bytes: usize) -> Result<()> {
        self.checar(
            unsafe {
                (self.cuFuncSetAttribute)(
                    func,
                    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    bytes as c_int,
                )
            },
            "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
        )
    }

    /// Consulta o número real de blocos ativos por SM calculado pelo driver para `(block_size, smem)`.
    pub fn ocupacao_blocos_por_sm(
        &self,
        func: CUfunction,
        block_size: u32,
        dynamic_smem: usize,
    ) -> Result<u32> {
        let mut blocos = 0;
        self.checar(
            unsafe {
                (self.cuOccupancyMaxActiveBlocksPerMultiprocessor)(
                    &mut blocos,
                    func,
                    block_size as c_int,
                    dynamic_smem,
                )
            },
            "cuOccupancyMaxActiveBlocksPerMultiprocessor",
        )?;
        Ok(blocos.max(0) as u32)
    }

    /// Dispara um kernel CUDA assincronamente na `stream`.
    ///
    /// # Safety
    /// Os ponteiros em `params` devem apontar para argumentos válidos com layout compatível com a assinatura do kernel `func`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lancar_kernel(
        &self,
        func: CUfunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem_bytes: u32,
        stream: CUstream,
        params: &mut [*mut c_void],
    ) -> Result<()> {
        let res = unsafe {
            (self.cuLaunchKernel)(
                func,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                smem_bytes,
                stream,
                params.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        self.checar(res, "cuLaunchKernel")
    }

    /// Cria uma stream CUDA não-bloqueante.
    pub fn criar_stream(&self) -> Result<CUstream> {
        let mut s: CUstream = ptr::null_mut();
        self.checar(unsafe { (self.cuStreamCreate)(&mut s, CU_STREAM_NON_BLOCKING) }, "cuStreamCreate")?;
        Ok(s)
    }

    /// Destrói uma stream CUDA.
    pub fn destruir_stream(&self, s: CUstream) {
        if !s.is_null() {
            let _ = unsafe { (self.cuStreamDestroy_v2)(s) };
        }
    }

    /// Sincroniza uma stream CUDA.
    pub fn sincronizar_stream(&self, s: CUstream) -> Result<()> {
        self.checar(unsafe { (self.cuStreamSynchronize)(s) }, "cuStreamSynchronize")
    }

    /// Sincroniza o contexto inteiro.
    pub fn sincronizar_contexto(&self) -> Result<()> {
        self.checar(unsafe { (self.cuCtxSynchronize)() }, "cuCtxSynchronize")
    }

    /// Configura **L2 Residency Pinning** (`CU_ACCESS_PROPERTY_PERSISTING` — essencial em `sm_89+`: L4/4090/6000 Ada).
    ///
    /// Retorna `true` se o hardware suportou e aplicou a janela persistente na L2.
    pub fn pinar_janela_l2(
        &self,
        stream: CUstream,
        base_ptr: CUdeviceptr,
        num_bytes: usize,
        max_l2_persistente: usize,
        max_janela_l2: usize,
        hit_ratio: f32,
    ) -> bool {
        let Some(set_attr) = self.cuStreamSetAttribute else {
            return false;
        };
        if max_l2_persistente == 0 || max_janela_l2 == 0 || num_bytes == 0 {
            return false;
        }
        let tamanho = num_bytes.min(max_l2_persistente).min(max_janela_l2);
        let _ = unsafe { (self.cuCtxSetLimit)(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, tamanho) };
        let val = CUstreamAttrValue {
            access_policy_window: CUaccessPolicyWindow {
                base_ptr: base_ptr as *mut c_void,
                num_bytes: tamanho,
                hit_ratio: hit_ratio.clamp(0.0, 1.0),
                hit_prop: CU_ACCESS_PROPERTY_PERSISTING,
                miss_prop: CU_ACCESS_PROPERTY_NORMAL,
                _pad: 0,
            },
        };
        unsafe { set_attr(stream, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, &val) == CUDA_SUCCESS }
    }

    /// Cria evento CUDA para medição exata de tempo em GPU.
    pub fn criar_evento(&self) -> Result<CUevent> {
        let mut e: CUevent = ptr::null_mut();
        self.checar(unsafe { (self.cuEventCreate)(&mut e, 0) }, "cuEventCreate")?;
        Ok(e)
    }

    /// Cria evento CUDA leve sem timing (`CU_EVENT_DISABLE_TIMING = 0x2`) para fork/join entre streams e CUDA Graphs.
    pub fn criar_evento_sem_timing(&self) -> Result<CUevent> {
        let mut e: CUevent = ptr::null_mut();
        self.checar(unsafe { (self.cuEventCreate)(&mut e, 0x2) }, "cuEventCreate(DISABLE_TIMING)")?;
        Ok(e)
    }

    /// Faz a `stream` aguardar assincronamente na GPU pelo evento `e` (suportado dentro de captura de CUDA Graph!).
    pub fn esperar_evento_stream(&self, stream: CUstream, e: CUevent) -> Result<()> {
        self.checar(unsafe { (self.cuStreamWaitEvent)(stream, e, 0) }, "cuStreamWaitEvent")
    }

    /// Destrói evento CUDA.
    pub fn destruir_evento(&self, e: CUevent) {
        if !e.is_null() {
            let _ = unsafe { (self.cuEventDestroy_v2)(e) };
        }
    }

    /// Registra evento na stream.
    pub fn registrar_evento(&self, e: CUevent, stream: CUstream) -> Result<()> {
        self.checar(unsafe { (self.cuEventRecord)(e, stream) }, "cuEventRecord")
    }

    /// Espera o evento completar e mede tempo decorrido entre dois eventos em milissegundos.
    pub fn tempo_entre_eventos_ms(&self, inicio: CUevent, fim: CUevent) -> Result<f32> {
        self.checar(unsafe { (self.cuEventSynchronize)(fim) }, "cuEventSynchronize")?;
        let mut ms = 0.0f32;
        self.checar(unsafe { (self.cuEventElapsedTime)(&mut ms, inicio, fim) }, "cuEventElapsedTime")?;
        Ok(ms)
    }

    /// Inicia captura de CUDA Graph na `stream`.
    pub fn iniciar_captura_grafo(&self, stream: CUstream) -> Result<()> {
        let f = self.cuStreamBeginCapture_v2.context("CUDA Graphs não suportado neste driver")?;
        self.checar(unsafe { f(stream, CU_STREAM_CAPTURE_MODE_RELAXED) }, "cuStreamBeginCapture")
    }

    /// Encerra captura e instancia um `CUgraphExec` pronto para disparos com overhead mínimo.
    pub fn finalizar_e_instanciar_grafo(&self, stream: CUstream) -> Result<CUgraphExec> {
        let f_end = self.cuStreamEndCapture.context("cuStreamEndCapture ausente")?;
        let f_inst =
            self.cuGraphInstantiateWithFlags.context("cuGraphInstantiateWithFlags ausente")?;
        let f_dest = self.cuGraphDestroy.context("cuGraphDestroy ausente")?;

        let mut graph: CUgraph = ptr::null_mut();
        self.checar(unsafe { f_end(stream, &mut graph) }, "cuStreamEndCapture")?;
        ensure!(!graph.is_null(), "captura de CUDA Graph retornou nulo");
        let mut exec: CUgraphExec = ptr::null_mut();
        let res = unsafe { f_inst(&mut exec, graph, 0) };
        let _ = unsafe { f_dest(graph) };
        self.checar(res, "cuGraphInstantiateWithFlags")?;
        Ok(exec)
    }

    /// Dispara o CUDA Graph instanciado na `stream`.
    pub fn lancar_grafo(&self, exec: CUgraphExec, stream: CUstream) -> Result<()> {
        let f = self.cuGraphLaunch.context("cuGraphLaunch ausente")?;
        self.checar(unsafe { f(exec, stream) }, "cuGraphLaunch")
    }

    /// Destrói um `CUgraphExec`.
    pub fn destruir_grafo_exec(&self, exec: CUgraphExec) {
        if !exec.is_null()
            && let Some(f) = self.cuGraphExecDestroy
        {
            let _ = unsafe { f(exec) };
        }
    }
}

/// Extrai `N bytes spill stores, M bytes spill loads` do log verboso do `ptxas`/JIT.
pub fn extrair_spill_do_log(log: &str, kernel_alvo: &str) -> (u32, u32) {
    let mut dentro = kernel_alvo.is_empty();
    let mut stores = 0u32;
    let mut loads = 0u32;
    for linha in log.lines() {
        if linha.contains("Compiling entry function") {
            dentro = linha.contains(kernel_alvo);
        }
        if !dentro {
            continue;
        }
        if let Some(pos) = linha.find("bytes spill stores") {
            let antes = linha[..pos].trim();
            if let Some(num) = antes.split_whitespace().last().and_then(|t| t.parse::<u32>().ok()) {
                stores = stores.max(num);
            }
        }
        if let Some(pos) = linha.find("bytes spill loads") {
            let antes = linha[..pos].trim();
            if let Some(num) = antes.split_whitespace().last().and_then(|t| t.parse::<u32>().ok()) {
                loads = loads.max(num);
            }
        }
    }
    (stores, loads)
}

#[cfg(test)]
mod testes {
    use super::*;

    #[test]
    fn parser_spill_detecta_zero_e_nao_zero() {
        let log_ok = "ptxas info    : Compiling entry function 'forja_megakernel_regua' for 'sm_86'\nptxas info    : Function properties for forja_megakernel_regua\n    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads";
        assert_eq!(extrair_spill_do_log(log_ok, "forja_megakernel_regua"), (0, 0));

        let log_ruim = "ptxas info    : Compiling entry function 'forja_megakernel_regua' for 'sm_86'\n    64 bytes stack frame, 32 bytes spill stores, 48 bytes spill loads";
        assert_eq!(extrair_spill_do_log(log_ruim, "forja_megakernel_regua"), (32, 48));
    }
}
