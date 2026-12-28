#pragma once
// RNG determinístico Philox4x32-10 endereçado por (semente, env_id, tick, lane).
// Garante determinismo bit a bit independente da ordem de agendamento dos warps/SMs.

#ifndef FORJA_PHILOX_CUH
#define FORJA_PHILOX_CUH

#include "forja_abi.h"

struct Philox4 {
    forja_u32 x, y, z, w;
};

__device__ __forceinline__ void philox_round(
    forja_u32& c0, forja_u32& c1, forja_u32& c2, forja_u32& c3,
    forja_u32 k0, forja_u32 k1
) {
    constexpr forja_u32 M0 = 0xD2511F53u;
    constexpr forja_u32 M1 = 0xCD9E8D57u;
    forja_u32 hi0 = __umulhi(M0, c0);
    forja_u32 lo0 = M0 * c0;
    forja_u32 hi1 = __umulhi(M1, c2);
    forja_u32 lo1 = M1 * c2;
    forja_u32 n0 = hi1 ^ c1 ^ k0;
    forja_u32 n1 = lo1;
    forja_u32 n2 = hi0 ^ c3 ^ k1;
    forja_u32 n3 = lo0;
    c0 = n0; c1 = n1; c2 = n2; c3 = n3;
}

__device__ __forceinline__ Philox4 philox4x32_10(
    forja_u32 semente_lo, forja_u32 semente_hi,
    forja_u32 env_id, forja_u32 tick, forja_u32 sub_id
) {
    constexpr forja_u32 W0 = 0x9E3779B9u;
    constexpr forja_u32 W1 = 0xBB67AE85u;
    forja_u32 k0 = semente_lo;
    forja_u32 k1 = semente_hi;
    forja_u32 c0 = env_id;
    forja_u32 c1 = tick;
    forja_u32 c2 = sub_id;
    forja_u32 c3 = 0xF021A100u;

    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        philox_round(c0, c1, c2, c3, k0, k1);
        k0 += W0;
        k1 += W1;
    }
    return Philox4{c0, c1, c2, c3};
}

// Converte u32 para uniforme estrita em (0, 1) sem risco de log(0)
__device__ __forceinline__ float u32_to_uniform01(forja_u32 u) {
    return (static_cast<float>(u >> 8) + 0.5f) * (1.0f / 16777216.0f);
}

#endif // FORJA_PHILOX_CUH
