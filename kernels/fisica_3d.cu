// Arquétipo C: Física rígida/articulada 3D em lote + exportação compacta de Pose (20 B/corpo/tick).
#include "forja_abi.h"

struct alignas(4) ForjaPose20B {
    float x, y, z;
    short qx, qy, qz, qw;
};
static_assert(sizeof(ForjaPose20B) == 20, "Pose do Cronista deve ocupar exatamente 20 bytes");

extern "C" __global__ void forja_fisica3d_integrar_e_exportar(
    float* px, float* py, float* pz,
    float* vx, float* vy, float* vz,
    float* qx, float* qy, float* qz, float* qw,
    float* wx, float* wy, float* wz,
    ForjaPose20B* poses_out,
    forja_u32 num_corpos,
    float dt,
    float gravidade,
    float restituicao
) {
    forja_u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_corpos) return;

    float lvy = vy[i] - gravidade * dt;
    float lpx = px[i] + vx[i] * dt;
    float lpy = py[i] + lvy * dt;
    float lpz = pz[i] + vz[i] * dt;
    if (lpy < 0.5f) {
        lpy = 0.5f;
        lvy = fabsf(lvy) * restituicao;
        vx[i] *= 0.92f;
        vz[i] *= 0.92f;
    }
    px[i] = lpx; py[i] = lpy; pz[i] = lpz; vy[i] = lvy;

    // Integração simplética do quatérnio
    float cx = qx[i], cy = qy[i], cz = qz[i], cw = qw[i];
    float ox = wx[i] * 0.5f * dt, oy = wy[i] * 0.5f * dt, oz = wz[i] * 0.5f * dt;
    float nx = cx + ( cw * ox + cy * oz - cz * oy);
    float ny = cy + ( cw * oy + cz * ox - cx * oz);
    float nz = cz + ( cw * oz + cx * oy - cy * ox);
    float nw = cw + (-cx * ox - cy * oy - cz * oz);
    float inv_n = rsqrtf(nx * nx + ny * ny + nz * nz + nw * nw + 1e-12f);
    nx *= inv_n; ny *= inv_n; nz *= inv_n; nw *= inv_n;
    qx[i] = nx; qy[i] = ny; qz[i] = nz; qw[i] = nw;

    if (poses_out != nullptr) {
        auto q16 = [](float v) -> short {
            float c = fminf(fmaxf(v, -1.0f), 1.0f);
            return static_cast<short>(__float2int_rn(c * 32767.0f));
        };
        poses_out[i] = ForjaPose20B{lpx, lpy, lpz, q16(nx), q16(ny), q16(nz), q16(nw)};
    }
}
