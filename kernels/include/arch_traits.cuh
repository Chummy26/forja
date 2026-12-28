#pragma once
// Traços paramétricos de silício por arquitetura:
// sm_75, sm_80, sm_86, sm_89, sm_90a, sm_100a (datacenter Blackwell), sm_120 (consumer Blackwell).
//
// TRAVAS INVIOLÁVEIS EM TEMPO DE COMPILAÇÃO:
// - wgmma / tcgen05 SOMENTE quando M >= 64 (PROIBIDO em matvec unitário H=64).
// - FP8 / MXFP8 / NVFP4 NUNCA habilitados nos portões da GRU ou nos updates do PPO.

#ifndef FORJA_ARCH_TRAITS_CUH
#define FORJA_ARCH_TRAITS_CUH

#ifndef FORJA_SM
#define FORJA_SM 860
#endif

#ifndef FORJA_TARGET_SM
#define FORJA_TARGET_SM FORJA_SM
#endif

// Cópia assíncrona global -> shared (Ampere sm_80+)
#if FORJA_SM >= 800
#define FORJA_TEM_CP_ASYNC 1
#else
#define FORJA_TEM_CP_ASYNC 0
#endif

// BF16 nativo em Tensor Cores (Ampere sm_80+)
#if FORJA_SM >= 800
#define FORJA_TEM_BF16_MMA 1
#else
#define FORJA_TEM_BF16_MMA 0
#endif

// Hopper TMA + wgmma + Clusters/DSMEM (somente em batches reais M >= 64)
#if FORJA_SM >= 900
#define FORJA_TEM_HOPPER_WGMMA 1
#else
#define FORJA_TEM_HOPPER_WGMMA 0
#endif

// Blackwell Datacenter tcgen05 (exclusivo sm_100a; sm_120 usa cubin separado sem tcgen05 DC)
#if defined(FORJA_BLACKWELL_DC) && (FORJA_SM == 1000)
#define FORJA_TEM_TCGEN05 1
#else
#define FORJA_TEM_TCGEN05 0
#endif

// Gate de batch mínimo para instruções Tensor Core em grupo
template <int M_BATCH>
struct GateBatchTensorCore {
    static constexpr bool PODE_WGMMA   = (FORJA_TEM_HOPPER_WGMMA == 1) && (M_BATCH >= 64);
    static constexpr bool PODE_TCGEN05 = (FORJA_TEM_TCGEN05 == 1) && (M_BATCH >= 64);
    static constexpr bool PODE_MMA16   = (M_BATCH >= 16);
};

// Cópia 16 bytes (uint4) global -> shared usando cp.async.cg em sm_80+ e fallback limpo em sm_75
__device__ __forceinline__ void cp_async_16b(void* smem_ptr, const void* gmem_ptr) {
#if FORJA_TEM_CP_ASYNC
    unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(gmem_ptr)
    );
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if FORJA_TEM_CP_ASYNC
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N_PENDING>
__device__ __forceinline__ void cp_async_wait() {
#if FORJA_TEM_CP_ASYNC
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_PENDING));
#endif
}

#endif // FORJA_ARCH_TRAITS_CUH
