//! Compilador dinâmico NVRTC (`nvrtc64_120_0.dll` / `libnvrtc.so`) + integração opcional com `ptxas -v`.
//!
//! Permite compilar experimentos e megakernels C++20/CUDA em ~100–400 ms com especialização
//! paramétrica real por arquitetura (`sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90a`, `sm_100a`, `sm_120`),
//! gerando artefatos/cubins separados para `sm_100a` e `sm_120`.

#![allow(non_camel_case_types, non_snake_case)]

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr;

use anyhow::{Context, Result, bail};
use forja_abi::ArquiteturaSm;
use libloading::Library;

type nvrtcProgram = *mut c_void;
type nvrtcResult = c_int;
const NVRTC_SUCCESS: nvrtcResult = 0;

/// Artefato compilado pelo NVRTC (PTX ou CUBIN nativo) + metadados de arquitetura.
#[derive(Debug, Clone)]
pub struct ArtefatoCompilado {
    /// Arquitetura solicitada pelo usuário ou detectada na GPU.
    pub sm_solicitada: ArquiteturaSm,
    /// Tag efetivamente emitida pelo NVRTC (ex.: `sm_86`, `compute_90a`, `compute_100a`, `compute_120`).
    pub tag_emitida: String,
    /// Bytes PTX (terminados em `\0`) ou CUBIN ELF.
    pub bytes: Vec<u8>,
    /// `true` quando `bytes` é um CUBIN nativo; `false` quando é PTX pronto para o driver JIT.
    pub eh_cubin: bool,
    /// Log de compilação (avisos/informações).
    pub log: String,
    /// Versão do NVRTC usada (`(major, minor)`).
    pub versao_nvrtc: (i32, i32),
}

/// Loader dinâmico do NVRTC.
pub struct CompiladorNvrtc {
    _builtins: Option<Library>,
    _lib: Library,
    versao: (i32, i32),
    nvrtcGetErrorString: unsafe extern "C" fn(nvrtcResult) -> *const c_char,
    nvrtcCreateProgram: unsafe extern "C" fn(
        *mut nvrtcProgram,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> nvrtcResult,
    nvrtcDestroyProgram: unsafe extern "C" fn(*mut nvrtcProgram) -> nvrtcResult,
    nvrtcCompileProgram:
        unsafe extern "C" fn(nvrtcProgram, c_int, *const *const c_char) -> nvrtcResult,
    nvrtcGetProgramLogSize: unsafe extern "C" fn(nvrtcProgram, *mut usize) -> nvrtcResult,
    nvrtcGetProgramLog: unsafe extern "C" fn(nvrtcProgram, *mut c_char) -> nvrtcResult,
    nvrtcGetPTXSize: unsafe extern "C" fn(nvrtcProgram, *mut usize) -> nvrtcResult,
    nvrtcGetPTX: unsafe extern "C" fn(nvrtcProgram, *mut c_char) -> nvrtcResult,
    nvrtcGetCUBINSize: Option<unsafe extern "C" fn(nvrtcProgram, *mut usize) -> nvrtcResult>,
    nvrtcGetCUBIN: Option<unsafe extern "C" fn(nvrtcProgram, *mut c_char) -> nvrtcResult>,
}

unsafe impl Send for CompiladorNvrtc {}
unsafe impl Sync for CompiladorNvrtc {}

impl CompiladorNvrtc {
    /// Localiza e carrega dinamicamente o NVRTC (CUDA_PATH, PATH do sistema ou diretórios NVIDIA/runtime).
    pub fn carregar() -> Result<Self> {
        let mut candidatos: Vec<PathBuf> = Vec::new();
        if let Ok(custom) = std::env::var("FORJA_NVRTC_PATH") {
            candidatos.push(PathBuf::from(custom));
        }
        if cfg!(windows) {
            if let Ok(cuda_path) = std::env::var("CUDA_PATH") {
                for nome in ["nvrtc64_130_0.dll", "nvrtc64_120_0.dll", "nvrtc64_112_0.dll"] {
                    candidatos.push(Path::new(&cuda_path).join("bin").join(nome));
                }
            }
            for nome in ["nvrtc64_130_0.dll", "nvrtc64_120_0.dll"] {
                candidatos.push(PathBuf::from(nome));
            }
            if let Ok(appdata) = std::env::var("APPDATA") {
                for py in ["Python314", "Python313", "Python312", "Python311"] {
                    let base = Path::new(&appdata).join("Python").join(py).join("site-packages");
                    candidatos.push(base.join("torch").join("lib").join("nvrtc64_120_0.dll"));
                    candidatos.push(base.join("nvidia").join("cuda_nvrtc").join("bin").join("nvrtc64_120_0.dll"));
                }
            }
            for raiz in [r"C:\Python314", r"C:\Python312", r"C:\Python311"] {
                candidatos.push(Path::new(raiz).join(r"Lib\site-packages\torch\lib\nvrtc64_120_0.dll"));
            }
        } else {
            for nome in [
                "libnvrtc.so.13",
                "libnvrtc.so.12",
                "libnvrtc.so",
                "/usr/local/cuda/lib64/libnvrtc.so",
                "/usr/lib/x86_64-linux-gnu/libnvrtc.so",
            ] {
                candidatos.push(PathBuf::from(nome));
            }
        }

        let mut ultimo_err = String::new();
        for caminho in candidatos {
            // Se caminho completo existe, pré-carrega `nvrtc-builtins` do mesmo diretório no Windows.
            let builtins = pre_carregar_builtins(&caminho);
            match unsafe { Library::new(&caminho) } {
                Ok(lib) => {
                    return Self::de_biblioteca(lib, builtins);
                }
                Err(e) => {
                    ultimo_err = format!("{}: {e}", caminho.display());
                }
            }
        }
        bail!(
            "NVRTC não encontrado (defina FORJA_NVRTC_PATH ou CUDA_PATH). Último erro: {ultimo_err}"
        )
    }

    fn de_biblioteca(lib: Library, builtins: Option<Library>) -> Result<Self> {
        macro_rules! sym {
            ($name:literal) => {
                *unsafe { lib.get($name) }.with_context(|| {
                    format!("símbolo NVRTC ausente: {}", String::from_utf8_lossy($name))
                })?
            };
        }
        let nvrtcVersion: unsafe extern "C" fn(*mut c_int, *mut c_int) -> nvrtcResult =
            sym!(b"nvrtcVersion\0");
        let (mut major, mut minor) = (0, 0);
        let _ = unsafe { nvrtcVersion(&mut major, &mut minor) };

        Ok(Self {
            versao: (major, minor),
            nvrtcGetErrorString: sym!(b"nvrtcGetErrorString\0"),
            nvrtcCreateProgram: sym!(b"nvrtcCreateProgram\0"),
            nvrtcDestroyProgram: sym!(b"nvrtcDestroyProgram\0"),
            nvrtcCompileProgram: sym!(b"nvrtcCompileProgram\0"),
            nvrtcGetProgramLogSize: sym!(b"nvrtcGetProgramLogSize\0"),
            nvrtcGetProgramLog: sym!(b"nvrtcGetProgramLog\0"),
            nvrtcGetPTXSize: sym!(b"nvrtcGetPTXSize\0"),
            nvrtcGetPTX: sym!(b"nvrtcGetPTX\0"),
            nvrtcGetCUBINSize: unsafe { lib.get(b"nvrtcGetCUBINSize\0") }.ok().map(|s| *s),
            nvrtcGetCUBIN: unsafe { lib.get(b"nvrtcGetCUBIN\0") }.ok().map(|s| *s),
            _builtins: builtins,
            _lib: lib,
        })
    }

    /// Versão `(major, minor)` do compilador NVRTC carregado.
    #[must_use]
    pub const fn versao(&self) -> (i32, i32) {
        self.versao
    }

    /// Verifica se o NVRTC local já suporta emissão direta da arquitetura solicitada.
    #[must_use]
    pub fn suporta_nativamente(&self, sm: ArquiteturaSm) -> bool {
        let (maj, min) = self.versao;
        match sm {
            ArquiteturaSm::Sm75 | ArquiteturaSm::Sm80 | ArquiteturaSm::Sm86 => maj >= 11,
            ArquiteturaSm::Sm89 | ArquiteturaSm::Sm90a => maj > 12 || (maj == 12 && min >= 0),
            ArquiteturaSm::Sm100a | ArquiteturaSm::Sm120 => maj > 12 || (maj == 12 && min >= 8),
            ArquiteturaSm::WgpuRascunho => false,
        }
    }

    /// Compila um fonte CUDA C++20 com headers embutidos para a arquitetura `sm` desejada.
    ///
    /// - Se `emitir_cubin = true` e o NVRTC suportar nativamente `sm`, gera CUBIN nativo (usando `--gpu-architecture=sm_XX`).
    /// - Caso contrário, gera PTX otimizado (com fallback controlado para `compute_90a` se o host local ainda for CUDA 12.6 compilando em planejamento para Blackwell `sm_100a`/`sm_120`, preservando os macros `FORJA_TARGET_SM`).
    pub fn compilar(
        &self,
        nome: &str,
        codigo: &str,
        headers: &[(&str, &str)],
        sm: ArquiteturaSm,
        emitir_cubin: bool,
        opcoes_extras: &[String],
    ) -> Result<ArtefatoCompilado> {
        let c_src = CString::new(codigo).context("fonte CUDA contém byte nulo")?;
        let c_nome = CString::new(nome)?;
        let c_hdr_src: Vec<CString> =
            headers.iter().map(|(_, s)| CString::new(*s)).collect::<std::result::Result<_, _>>()?;
        let c_hdr_nam: Vec<CString> =
            headers.iter().map(|(n, _)| CString::new(*n)).collect::<std::result::Result<_, _>>()?;
        let ptr_hdr_src: Vec<*const c_char> = c_hdr_src.iter().map(|s| s.as_ptr()).collect();
        let ptr_hdr_nam: Vec<*const c_char> = c_hdr_nam.iter().map(|s| s.as_ptr()).collect();

        let mut prog: nvrtcProgram = ptr::null_mut();
        let res = unsafe {
            (self.nvrtcCreateProgram)(
                &mut prog,
                c_src.as_ptr(),
                c_nome.as_ptr(),
                headers.len() as c_int,
                if headers.is_empty() { ptr::null() } else { ptr_hdr_src.as_ptr() },
                if headers.is_empty() { ptr::null() } else { ptr_hdr_nam.as_ptr() },
            )
        };
        if res != NVRTC_SUCCESS {
            bail!("nvrtcCreateProgram falhou: {}", self.erro_str(res));
        }

        let nativo = self.suporta_nativamente(sm);
        let usar_cubin = emitir_cubin && nativo && self.nvrtcGetCUBIN.is_some();
        let (arch_flag, tag_emitida) = if nativo {
            let tag = if usar_cubin { sm.tag_cuda() } else { sm.tag_compute() };
            (format!("--gpu-architecture={tag}"), tag.to_owned())
        } else {
            // Host local com NVRTC < 12.8 planejando para Blackwell: gera PTX compatível mantendo macro alvo
            let fallback = "compute_90a";
            (
                format!("--gpu-architecture={fallback}"),
                format!("{fallback} (planejamento para {})", sm.tag_cuda()),
            )
        };

        let mut opts_str = vec![
            arch_flag,
            "--std=c++20".to_owned(),
            "--use_fast_math".to_owned(),
            format!("-DFORJA_SM={}", if nativo { sm as u32 } else { 900 }),
            format!("-DFORJA_TARGET_SM={}", sm as u32),
        ];
        if sm == ArquiteturaSm::Sm100a {
            opts_str.push("-DFORJA_BLACKWELL_DC=1".to_owned());
        } else if sm == ArquiteturaSm::Sm120 {
            opts_str.push("-DFORJA_BLACKWELL_CONSUMER=1".to_owned());
        }
        opts_str.extend(opcoes_extras.iter().cloned());

        let c_opts: Vec<CString> =
            opts_str.iter().map(|s| CString::new(s.as_str())).collect::<std::result::Result<_, _>>()?;
        let ptr_opts: Vec<*const c_char> = c_opts.iter().map(|s| s.as_ptr()).collect();

        let comp_res = unsafe {
            (self.nvrtcCompileProgram)(prog, ptr_opts.len() as c_int, ptr_opts.as_ptr())
        };

        let log = self.ler_log(prog);
        if comp_res != NVRTC_SUCCESS {
            let _ = unsafe { (self.nvrtcDestroyProgram)(&mut prog) };
            bail!(
                "NVRTC falhou ao compilar {nome} para {}: {}\n--- LOG NVRTC ---\n{log}",
                tag_emitida,
                self.erro_str(comp_res)
            );
        }

        let bytes = if usar_cubin {
            let mut sz = 0usize;
            let f_sz = self.nvrtcGetCUBINSize.context("nvrtcGetCUBINSize")?;
            let f_get = self.nvrtcGetCUBIN.context("nvrtcGetCUBIN")?;
            let r1 = unsafe { f_sz(prog, &mut sz) };
            if r1 != NVRTC_SUCCESS {
                let _ = unsafe { (self.nvrtcDestroyProgram)(&mut prog) };
                bail!("nvrtcGetCUBINSize falhou: {}", self.erro_str(r1));
            }
            let mut buf = vec![0u8; sz];
            let r2 = unsafe { f_get(prog, buf.as_mut_ptr().cast()) };
            if r2 != NVRTC_SUCCESS {
                let _ = unsafe { (self.nvrtcDestroyProgram)(&mut prog) };
                bail!("nvrtcGetCUBIN falhou: {}", self.erro_str(r2));
            }
            buf
        } else {
            let mut sz = 0usize;
            let r1 = unsafe { (self.nvrtcGetPTXSize)(prog, &mut sz) };
            if r1 != NVRTC_SUCCESS {
                let _ = unsafe { (self.nvrtcDestroyProgram)(&mut prog) };
                bail!("nvrtcGetPTXSize falhou: {}", self.erro_str(r1));
            }
            let mut buf = vec![0u8; sz];
            let r2 = unsafe { (self.nvrtcGetPTX)(prog, buf.as_mut_ptr().cast()) };
            if r2 != NVRTC_SUCCESS {
                let _ = unsafe { (self.nvrtcDestroyProgram)(&mut prog) };
                bail!("nvrtcGetPTX falhou: {}", self.erro_str(r2));
            }
            buf
        };

        let _ = unsafe { (self.nvrtcDestroyProgram)(&mut prog) };
        Ok(ArtefatoCompilado {
            sm_solicitada: sm,
            tag_emitida,
            bytes,
            eh_cubin: usar_cubin,
            log,
            versao_nvrtc: self.versao,
        })
    }

    fn ler_log(&self, prog: nvrtcProgram) -> String {
        let mut sz = 0usize;
        if unsafe { (self.nvrtcGetProgramLogSize)(prog, &mut sz) } != NVRTC_SUCCESS || sz <= 1 {
            return String::new();
        }
        let mut buf = vec![0u8; sz];
        if unsafe { (self.nvrtcGetProgramLog)(prog, buf.as_mut_ptr().cast()) } != NVRTC_SUCCESS {
            return String::new();
        }
        String::from_utf8_lossy(&buf).trim_end_matches('\0').to_owned()
    }

    fn erro_str(&self, res: nvrtcResult) -> String {
        let p = unsafe { (self.nvrtcGetErrorString)(res) };
        if p.is_null() {
            format!("código {res}")
        } else {
            unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
        }
    }
}

/// Se `ptxas` estiver disponível no PATH (Linux/RunPod/Workstation com CUDA Toolkit), roda `ptxas -v`
/// sobre o PTX gerado e devolve a saída completa para auditoria de spill/registradores.
pub fn auditar_com_ptxas_cli(ptx: &[u8], sm: ArquiteturaSm) -> Option<String> {
    let dir = std::env::temp_dir().join(format!("forja-ptxas-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let ptx_path = dir.join("kernel.ptx");
    let cubin_path = dir.join("kernel.cubin");
    let text = String::from_utf8_lossy(ptx);
    let clean = text.trim_end_matches('\0');
    std::fs::write(&ptx_path, clean).ok()?;
    let out = Command::new("ptxas")
        .args(["-v", "-O3", "-arch", sm.tag_cuda()])
        .arg(&ptx_path)
        .arg("-o")
        .arg(&cubin_path)
        .output()
        .ok()?;
    let _ = std::fs::remove_dir_all(&dir);
    let mut s = String::from_utf8_lossy(&out.stderr).into_owned();
    s.push_str(&String::from_utf8_lossy(&out.stdout));
    Some(s)
}

fn pre_carregar_builtins(nvrtc_path: &Path) -> Option<Library> {
    let dir = nvrtc_path.parent()?;
    if !dir.is_dir() {
        return None;
    }
    let entradas = std::fs::read_dir(dir).ok()?;
    for entry in entradas.flatten() {
        let p = entry.path();
        let nome = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if nome.starts_with("nvrtc-builtins")
            && (nome.ends_with(".dll") || nome.contains(".so"))
            && let Ok(lib) = unsafe { Library::new(&p) }
        {
            return Some(lib);
        }
    }
    None
}
