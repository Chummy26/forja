#pragma once
// Guarda zero-sync para NaN/Inf/KL e reduções determinísticas em árvore fixa (sem atomicAdd flutuante).

#ifndef FORJA_GUARD_CUH
#define FORJA_GUARD_CUH

#include "forja_abi.h"

__device__ __forceinline__ bool eh_finito(float x) {
    forja_u32 u = __float_as_uint(x);
    return (u & 0x7F800000u) != 0x7F800000u;
}

__device__ __forceinline__ void sinalizar_guarda_se_invalido(float x, forja_u32* guarda_flag) {
    if (!eh_finito(x)) {
        atomicMax(guarda_flag, FORJA_GUARDA_NAN_OU_INF);
    }
}

// Redução determinística intra-warp em árvore fixa (butterfly XOR ordenado)
__device__ __forceinline__ float warp_reduce_sum_det(float val) {
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max_det(float val) {
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, offset));
    }
    return val;
}

// Redução determinística por bloco (256 threads = 8 warps) em árvore fixa
__device__ __forceinline__ float block_reduce_sum_det_256(float val, float* smem_8) {
    val = warp_reduce_sum_det(val);
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) {
        smem_8[wid] = val;
    }
    __syncthreads();
    float soma = (lane < 8) ? smem_8[lane] : 0.0f;
    if (wid == 0) {
        soma = warp_reduce_sum_det(soma);
        if (lane == 0) smem_8[0] = soma;
    }
    __syncthreads();
    return smem_8[0];
}

#endif // FORJA_GUARD_CUH
