// Arquétipo B: Campos granulares/feromônios (difusão + evaporação) e enxames massivos.
#include "forja_abi.h"

extern "C" __global__ void forja_difusao_feromonio(
    const float* campo_in,
    float* campo_out,
    forja_u32 largura,
    forja_u32 altura,
    float difusao,
    float evaporacao
) {
    forja_u32 x = blockIdx.x * blockDim.x + threadIdx.x;
    forja_u32 y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= largura || y >= altura) return;

    forja_u32 xm = (x > 0u) ? (x - 1u) : 0u;
    forja_u32 xp = (x + 1u < largura) ? (x + 1u) : (largura - 1u);
    forja_u32 ym = (y > 0u) ? (y - 1u) : 0u;
    forja_u32 yp = (y + 1u < altura) ? (y + 1u) : (altura - 1u);

    float c = campo_in[y * largura + x];
    float viz = 0.25f * (
        campo_in[y * largura + xm] + campo_in[y * largura + xp] +
        campo_in[ym * largura + x] + campo_in[yp * largura + x]
    );
    campo_out[y * largura + x] = fmaxf(0.0f, (c * (1.0f - difusao) + viz * difusao) * evaporacao);
}
