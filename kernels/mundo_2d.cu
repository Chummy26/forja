// Arquétipo A: Mundos 2D/2.5D multiagente com curva Z de Morton e intervenções em tempo real.
#include "forja_abi.h"
#include "morton.cuh"
#include "philox.cuh"

extern "C" __global__ void forja_mundo2d_morton_e_territorio(
    const float* pos_x,
    const float* pos_z,
    const forja_u8* grupos,
    forja_u32* morton_keys,
    forja_u32* grid_contagem, // [lado_grade * lado_grade]
    forja_u32 num_agentes,
    float lado_mundo,
    forja_u32 lado_grade
) {
    forja_u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_agentes) return;
    float x = pos_x[i];
    float z = pos_z[i];
    morton_keys[i] = morton_2d_mundo(x, z, lado_mundo);
    if (grid_contagem != nullptr && lado_grade > 0u) {
        float inv = 1.0f / fmaxf(lado_mundo, 1e-3f);
        forja_u32 gx = min(lado_grade - 1u, static_cast<forja_u32>(fmaxf(0.0f, (x * inv + 0.5f) * lado_grade)));
        forja_u32 gz = min(lado_grade - 1u, static_cast<forja_u32>(fmaxf(0.0f, (z * inv + 0.5f) * lado_grade)));
        atomicAdd(&grid_contagem[gz * lado_grade + gx], 1u + static_cast<forja_u32>(grupos ? grupos[i] : 0u));
    }
}
