#pragma once
// Curva Z de Morton (2D e 3D) para localidade espacial em L1/L2 e compactação de listas ativas.

#ifndef FORJA_MORTON_CUH
#define FORJA_MORTON_CUH

#include "forja_abi.h"

__device__ __forceinline__ forja_u32 espalhar_bits_2d(forja_u32 x) {
    x &= 0x0000FFFFu;
    x = (x | (x << 8)) & 0x00FF00FFu;
    x = (x | (x << 4)) & 0x0F0F0F0Fu;
    x = (x | (x << 2)) & 0x33333333u;
    x = (x | (x << 1)) & 0x55555555u;
    return x;
}

__device__ __forceinline__ forja_u32 morton_2d(forja_u32 ix, forja_u32 iz) {
    return espalhar_bits_2d(ix) | (espalhar_bits_2d(iz) << 1);
}

__device__ __forceinline__ forja_u32 morton_2d_mundo(float x, float z, float lado_mundo) {
    float inv = 1.0f / (lado_mundo > 1e-3f ? lado_mundo : 1.0f);
    float nx = fminf(fmaxf(x * inv + 0.5f, 0.0f), 0.99999f);
    float nz = fminf(fmaxf(z * inv + 0.5f, 0.0f), 0.99999f);
    forja_u32 ix = static_cast<forja_u32>(nx * 65535.0f);
    forja_u32 iz = static_cast<forja_u32>(nz * 65535.0f);
    return morton_2d(ix, iz);
}

__device__ __forceinline__ forja_u32 espalhar_bits_3d(forja_u32 x) {
    x &= 0x000003FFu;
    x = (x | (x << 16)) & 0x030000FFu;
    x = (x | (x << 8))  & 0x0300F00Fu;
    x = (x | (x << 4))  & 0x030C30C3u;
    x = (x | (x << 2))  & 0x09249249u;
    return x;
}

__device__ __forceinline__ forja_u32 morton_3d(forja_u32 ix, forja_u32 iy, forja_u32 iz) {
    return espalhar_bits_3d(ix) | (espalhar_bits_3d(iy) << 1) | (espalhar_bits_3d(iz) << 2);
}

#endif // FORJA_MORTON_CUH
