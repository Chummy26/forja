//! Implementação host de referência do RNG determinístico **Philox4x32-10** (bit a bit igual a `philox.cuh`).

/// Gera 4 palavras `u32` determinísticas para `(semente, env_id, tick, sub_id)`.
#[must_use]
pub fn philox4x32_10(semente: u64, env_id: u32, tick: u32, sub_id: u32) -> [u32; 4] {
    const M0: u64 = 0xD251_1F53;
    const M1: u64 = 0xCD9E_8D57;
    const W0: u32 = 0x9E37_79B9;
    const W1: u32 = 0xBB67_AE85;

    let mut k0 = semente as u32;
    let mut k1 = (semente >> 32) as u32;
    let mut c = [env_id, tick, sub_id, 0xF021_A100];

    for _ in 0..10 {
        let p0 = M0.wrapping_mul(u64::from(c[0]));
        let p1 = M1.wrapping_mul(u64::from(c[2]));
        let hi0 = (p0 >> 32) as u32;
        let lo0 = p0 as u32;
        let hi1 = (p1 >> 32) as u32;
        let lo1 = p1 as u32;
        c = [hi1 ^ c[1] ^ k0, lo1, hi0 ^ c[3] ^ k1, lo0];
        k0 = k0.wrapping_add(W0);
        k1 = k1.wrapping_add(W1);
    }
    c
}

/// Converte `u32` em uniforme estrita em `(0, 1)` (idêntica a `u32_to_uniform01` em `philox.cuh`).
#[must_use]
pub fn u32_para_uniform01(u: u32) -> f32 {
    ((u >> 8) as f32 + 0.5) * (1.0 / 16_777_216.0)
}

#[cfg(test)]
mod testes {
    use super::*;

    #[test]
    fn philox_deterministico_e_uniforme() {
        let a = philox4x32_10(42, 7, 100, 0);
        let b = philox4x32_10(42, 7, 100, 0);
        let c = philox4x32_10(42, 7, 101, 0);
        assert_eq!(a, b);
        assert_ne!(a, c);
        for v in a {
            let f = u32_para_uniform01(v);
            assert!(f > 0.0 && f < 1.0);
        }
    }
}
