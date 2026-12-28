//! Telemetria opcional via NVML (`nvml.dll` / `libnvidia-ml.so.1`) para PCI Device ID real,
//! utilização de SM/memória, clock e consumo em Watts.

#![allow(non_camel_case_types, non_snake_case)]

use std::ffi::{c_char, c_int, c_uint, c_void};
use std::ptr;

use libloading::Library;

type nvmlReturn_t = c_int;
type nvmlDevice_t = *mut c_void;
const NVML_SUCCESS: nvmlReturn_t = 0;
const NVML_CLOCK_SM: c_int = 1;

#[repr(C)]
#[derive(Clone, Copy)]
struct nvmlPciInfo_t {
    busIdLegacy: [c_char; 16],
    domain: c_uint,
    bus: c_uint,
    device: c_uint,
    pciDeviceId: c_uint,
    pciSubSystemId: c_uint,
    busId: [c_char; 32],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct nvmlUtilization_t {
    gpu: c_uint,
    memory: c_uint,
}

/// Telemetria instantânea obtida via NVML.
#[derive(Debug, Clone, Copy, Default)]
pub struct TelemetriaNvml {
    /// PCI Device ID real (ex.: `0x250410DE` para RTX 3060 12GB).
    pub pci_device_id: u32,
    /// Utilização do núcleo/SM (`0..100%`).
    pub gpu_util_pct: u32,
    /// Utilização do controlador de memória (`0..100%`).
    pub mem_util_pct: u32,
    /// Clock atual dos SMs em MHz.
    pub clock_sm_mhz: u32,
    /// Potência atual em Watts.
    pub potencia_w: f32,
}

/// Handle leve para consultas NVML (falha silenciosamente em ambientes sem NVML).
pub struct MonitorNvml {
    _lib: Library,
    dev: nvmlDevice_t,
    nvmlShutdown: unsafe extern "C" fn() -> nvmlReturn_t,
    nvmlDeviceGetPciInfo_v3: Option<unsafe extern "C" fn(nvmlDevice_t, *mut nvmlPciInfo_t) -> nvmlReturn_t>,
    nvmlDeviceGetUtilizationRates:
        Option<unsafe extern "C" fn(nvmlDevice_t, *mut nvmlUtilization_t) -> nvmlReturn_t>,
    nvmlDeviceGetClockInfo:
        Option<unsafe extern "C" fn(nvmlDevice_t, c_int, *mut c_uint) -> nvmlReturn_t>,
    nvmlDeviceGetPowerUsage: Option<unsafe extern "C" fn(nvmlDevice_t, *mut c_uint) -> nvmlReturn_t>,
}

impl MonitorNvml {
    /// Tenta abrir NVML para o dispositivo `ordinal`.
    #[must_use]
    pub fn abrir(ordinal: u32) -> Option<Self> {
        let nomes: &[&str] = if cfg!(windows) {
            &["nvml.dll", r"C:\Windows\System32\nvml.dll"]
        } else {
            &["libnvidia-ml.so.1", "libnvidia-ml.so"]
        };
        let lib = nomes.iter().find_map(|n| unsafe { Library::new(n) }.ok())?;
        let init: unsafe extern "C" fn() -> nvmlReturn_t = *unsafe { lib.get(b"nvmlInit_v2\0") }.ok()?;
        let shutdown: unsafe extern "C" fn() -> nvmlReturn_t =
            *unsafe { lib.get(b"nvmlShutdown\0") }.ok()?;
        let get_handle: unsafe extern "C" fn(c_uint, *mut nvmlDevice_t) -> nvmlReturn_t =
            *unsafe { lib.get(b"nvmlDeviceGetHandleByIndex_v2\0") }.ok()?;

        if unsafe { init() } != NVML_SUCCESS {
            return None;
        }
        let mut dev: nvmlDevice_t = ptr::null_mut();
        if unsafe { get_handle(ordinal, &mut dev) } != NVML_SUCCESS || dev.is_null() {
            let _ = unsafe { shutdown() };
            return None;
        }

        let nvmlDeviceGetPciInfo_v3 = unsafe { lib.get(b"nvmlDeviceGetPciInfo_v3\0") }
            .or_else(|_| unsafe { lib.get(b"nvmlDeviceGetPciInfo_v2\0") })
            .ok()
            .map(|s| *s);
        let nvmlDeviceGetUtilizationRates =
            unsafe { lib.get(b"nvmlDeviceGetUtilizationRates\0") }.ok().map(|s| *s);
        let nvmlDeviceGetClockInfo =
            unsafe { lib.get(b"nvmlDeviceGetClockInfo\0") }.ok().map(|s| *s);
        let nvmlDeviceGetPowerUsage =
            unsafe { lib.get(b"nvmlDeviceGetPowerUsage\0") }.ok().map(|s| *s);

        Some(Self {
            _lib: lib,
            dev,
            nvmlShutdown: shutdown,
            nvmlDeviceGetPciInfo_v3,
            nvmlDeviceGetUtilizationRates,
            nvmlDeviceGetClockInfo,
            nvmlDeviceGetPowerUsage,
        })
    }

    /// Lê telemetria instantânea do dispositivo.
    #[must_use]
    pub fn ler(&self) -> TelemetriaNvml {
        let mut t = TelemetriaNvml::default();
        if let Some(f) = self.nvmlDeviceGetPciInfo_v3 {
            let mut info = nvmlPciInfo_t {
                busIdLegacy: [0; 16],
                domain: 0,
                bus: 0,
                device: 0,
                pciDeviceId: 0,
                pciSubSystemId: 0,
                busId: [0; 32],
            };
            if unsafe { f(self.dev, &mut info) } == NVML_SUCCESS {
                t.pci_device_id = info.pciDeviceId;
            }
        }
        if let Some(f) = self.nvmlDeviceGetUtilizationRates {
            let mut u = nvmlUtilization_t::default();
            if unsafe { f(self.dev, &mut u) } == NVML_SUCCESS {
                t.gpu_util_pct = u.gpu;
                t.mem_util_pct = u.memory;
            }
        }
        if let Some(f) = self.nvmlDeviceGetClockInfo {
            let mut mhz = 0;
            if unsafe { f(self.dev, NVML_CLOCK_SM, &mut mhz) } == NVML_SUCCESS {
                t.clock_sm_mhz = mhz;
            }
        }
        if let Some(f) = self.nvmlDeviceGetPowerUsage {
            let mut mw = 0;
            if unsafe { f(self.dev, &mut mw) } == NVML_SUCCESS {
                t.potencia_w = mw as f32 / 1000.0;
            }
        }
        t
    }
}

impl Drop for MonitorNvml {
    fn drop(&mut self) {
        let _ = unsafe { (self.nvmlShutdown)() };
    }
}
