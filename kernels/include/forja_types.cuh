#pragma once
// Tipos compactos FP16/BF16/FP8 e helpers inline PTX autocontidos (zero headers externos no NVRTC).

#ifndef FORJA_TYPES_CUH
#define FORJA_TYPES_CUH

#include "forja_abi.h"

struct alignas(2) f16_t { forja_u16 raw; };
struct alignas(2) bf16_t { forja_u16 raw; };
struct alignas(4) f16x2_t { forja_u32 raw; };
struct alignas(4) bf16x2_t { forja_u32 raw; };

__device__ __forceinline__ forja_u32 pack_f16x2(float a, float b) {
    forja_u32 out;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ void unpack_f16x2(forja_u32 v, float& a, float& b) {
    forja_u16 lo = static_cast<forja_u16>(v & 0xFFFFu);
    forja_u16 hi = static_cast<forja_u16>(v >> 16);
    asm("cvt.f32.f16 %0, %1;" : "=f"(a) : "h"(lo));
    asm("cvt.f32.f16 %0, %1;" : "=f"(b) : "h"(hi));
}

__device__ __forceinline__ forja_u32 pack_bf16x2(float a, float b) {
#if FORJA_SM >= 800
    forja_u32 out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(a), "f"(b));
    return out;
#else
    forja_u32 ua = __float_as_uint(a);
    forja_u32 ub = __float_as_uint(b);
    forja_u32 ra = (ua + 0x7FFFu + ((ua >> 16) & 1u)) >> 16;
    forja_u32 rb = (ub + 0x7FFFu + ((ub >> 16) & 1u)) >> 16;
    return (ra & 0xFFFFu) | (rb << 16);
#endif
}

__device__ __forceinline__ void unpack_bf16x2(forja_u32 v, float& a, float& b) {
    a = __uint_as_float((v & 0xFFFFu) << 16);
    b = __uint_as_float(v & 0xFFFF0000u);
}

__device__ __forceinline__ float bf16_to_f32(forja_u16 v) {
    return __uint_as_float(static_cast<forja_u32>(v) << 16);
}

__device__ __forceinline__ float f16_to_f32(forja_u16 v) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(v));
    return out;
}

__device__ __forceinline__ forja_u16 f32_to_f16(float x) {
    forja_u16 out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ forja_u16 f32_to_bf16(float x) {
#if FORJA_SM >= 800
    forja_u16 out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(x));
    return out;
#else
    forja_u32 u = __float_as_uint(x);
    return static_cast<forja_u16>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
#endif
}

__device__ __forceinline__ float forja_sigmoid_f32(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float forja_tanh_f32(float x) {
    float out;
#if FORJA_SM >= 750
    asm("tanh.approx.f32 %0, %1;" : "=f"(out) : "f"(x));
#else
    out = tanhf(x);
#endif
    return out;
}

__device__ __forceinline__ forja_u32 forja_tanh_f16x2(forja_u32 v) {
#if FORJA_SM >= 750
    forja_u32 out;
    asm("tanh.approx.f16x2 %0, %1;" : "=r"(out) : "r"(v));
    return out;
#else
    float a, b;
    unpack_f16x2(v, a, b);
    return pack_f16x2(forja_tanh_f32(a), forja_tanh_f32(b));
#endif
}

__device__ __forceinline__ forja_u32 forja_add_f16x2(forja_u32 a, forja_u32 b) {
    forja_u32 out;
    asm("add.f16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
    return out;
}

#endif // FORJA_TYPES_CUH
