// Solver esparso LIF (Leaky Integrate-and-Fire) em formato CSR com deltas sinápticos por instância.
// Projetado para o conectoma biológico real `Janelia MaleCNS` (165.000+ neurônios, CC BY 4.0):
// 1 grafo CSR base compartilhado na VRAM + estado (v, refratário, spikes) e máscara de lesão/mutação por cópia!

#include "forja_abi.h"
#include "guard.cuh"

extern "C" __global__ void forja_lif_csr_passo(
    // Grafo base compartilhado (immutável -> ótimo para L2 pinning & CoW fork)
    const forja_u32* row_ptr,       // [num_neuronios + 1]
    const forja_u32* col_idx,       // [nnz]
    const float*     w_base,        // [nnz]
    // Deltas esparsos por instância (mutações sinápticas evolutivas sobre o conectoma base)
    const forja_u32* delta_ptr,     // [num_instancias * (num_neuronios + 1)] ou nullptr
    const forja_u32* delta_col,     // índices pré-sinápticos alterados ou nullptr
    const float*     delta_w,       // variação de peso sináptico ou nullptr
    // Máscara de ablação/lesão sináptica por instância: 1 = ativo, 0 = lesionado
    const forja_u8*  mascara_vivo,  // [num_instancias * num_neuronios] ou nullptr
    // Estado dinâmico por instância (SoA)
    float*           v_mem,         // [num_instancias * num_neuronios]
    forja_u8*        refratario,    // [num_instancias * num_neuronios]
    const forja_u8*  spikes_prev,   // [num_instancias * num_neuronios]
    forja_u8*        spikes_next,   // [num_instancias * num_neuronios]
    const float*     corrente_ext,  // estímulos sensoriais externos (visão/olfato) ou nullptr
    forja_u32        num_neuronios,
    forja_u32        num_instancias,
    float            dt_ms,
    float            tau_ms,
    float            v_rest,
    float            v_thresh,
    float            v_reset,
    forja_u8         passos_refratario
) {
    forja_u32 gid = blockIdx.x * blockDim.x + threadIdx.x;
    forja_u32 total = num_neuronios * num_instancias;
    if (gid >= total) return;

    forja_u32 inst = gid / num_neuronios;
    forja_u32 neur = gid - inst * num_neuronios;

    if (mascara_vivo != nullptr && mascara_vivo[gid] == 0u) {
        v_mem[gid] = v_rest;
        spikes_next[gid] = 0u;
        return;
    }

    forja_u8 ref = refratario[gid];
    if (ref > 0u) {
        refratario[gid] = ref - 1u;
        v_mem[gid] = v_reset;
        spikes_next[gid] = 0u;
        return;
    }

    const forja_u8* sp_inst = spikes_prev + inst * num_neuronios;
    float i_syn = (corrente_ext != nullptr) ? corrente_ext[gid] : 0.0f;

    forja_u32 ini = row_ptr[neur];
    forja_u32 fim = row_ptr[neur + 1u];
    for (forja_u32 e = ini; e < fim; ++e) {
        forja_u32 pre = col_idx[e];
        if (sp_inst[pre] != 0u) {
            i_syn += w_base[e];
        }
    }

    if (delta_ptr != nullptr && delta_col != nullptr && delta_w != nullptr) {
        forja_u32 d_base = inst * (num_neuronios + 1u);
        forja_u32 di = delta_ptr[d_base + neur];
        forja_u32 df = delta_ptr[d_base + neur + 1u];
        for (forja_u32 e = di; e < df; ++e) {
            if (sp_inst[delta_col[e]] != 0u) {
                i_syn += delta_w[e];
            }
        }
    }

    float v = v_mem[gid];
    float decay = dt_ms / fmaxf(tau_ms, 1e-3f);
    v = v + decay * (-(v - v_rest) + i_syn);

    if (v >= v_thresh) {
        v_mem[gid] = v_reset;
        refratario[gid] = passos_refratario;
        spikes_next[gid] = 1u;
    } else {
        v_mem[gid] = v;
        spikes_next[gid] = 0u;
    }
}
