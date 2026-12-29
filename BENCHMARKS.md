# Forja Benchmarks & Methodology

<p align="center">
  <img src="assets/benchmarks.svg" alt="Forja measured GPU speedup multipliers on a single consumer NVIDIA RTX 3060" width="100%" />
</p>

All local measurements below were captured directly on a single consumer **NVIDIA GeForce RTX 3060 (12 GB GDDR6, `sm_86`, 28 SMs, 25.5 TFLOP/s FP16-FP32acc peak, 360 GB/s memory bandwidth, 2.2 MiB L2, Driver 13.5, NVRTC 12.6)** using hardware **CUDA Events** inside **CUDA Graphs**.

Every production kernel passed:
- **`0 bytes` register spilling** verified via CUDA JIT / `ptxas` statistics at runtime.
- **Strict `FP32`** for GRU/MinGRU gates & state, V-trace/GAE, advantage normalization, PPO surrogate & clipped value loss, gradient reduction/clipping, Newton-Schulz Muon orthogonalization, and master weights.
- **Active `NaN / Inf / KL` runtime guards** checked after every rollout and update.

---

## 1. Persistent Rollout & Full-Cycle Training (`forja --bench --gpu auto`)

Reference recurrent-curiosity network (`369,360` params, `741.12 kFLOPs/step` forward: `obs 64 -> Encoder 64 -> GRU H=64 [FP32 gates/state] -> Actor/Critic 128->128->16 + 4× Curiosity Predictor MLPs [64->256->192->64]`):

| Workload (Measured on RTX 3060) | Launch Config | Measured Throughput | Effective Compute | Spill / Guard | Notes |
| --- | --- | ---: | ---: | --- | --- |
| **Persistent Rollout (`fp16-prev+fp32-gru`)** | `14,336` envs × `128` steps/wave | **33.46M steps/s** (`4.70 s` / 157.3M) | **24.79 TFLOP/s** | `0 B` / `OK` | `185.9×` vs. 180k/s CPU baseline; L2 hit `99.1%` *(est.)*¹ |
| **Persistent Rollout (`bf16-fp32acc`)** | `14,336` envs × `128` steps/wave | **23.73M steps/s** (`6.63 s` / 157.3M) | **17.59 TFLOP/s** | `0 B` / `OK` | `131.9×` vs. 180k/s CPU baseline; L2 hit `99.1%` *(est.)*¹ |
| **Full Training Cycle (4× predictors 1×/rollout)** | `4,096` envs × `T=16`, 3 PPO/TBPTT epochs + GAE + AdamW (`3.51 MFLOPs/step`) | **2.17M steps/s** | **7.63 TFLOP/s** | `0 B` / `OK` | `218.2 MiB` VRAM, `KL = 0.01655` |
| **Full Training Cycle (4× predictors every epoch)** | `4,096` envs × `T=16`, 3 PPO/TBPTT epochs + GAE + AdamW (`6.99 MFLOPs/step`) | **1.31M steps/s** | **9.13 TFLOP/s** | `0 B` / `OK` | `218.2 MiB` VRAM, `KL = 0.01672` |

*¹ `L2 hit = 99.1% (est.)` is an analytical working-set estimate (`739 KB` packed weights vs. `2.2 MiB` L2 cache), **not** an Nsight Compute (`ncu`) hardware performance counter.*

---

## 2. Numerical Correctness & End-to-End Learning (`--gradcheck`, `--treinar`, `--sweep`, `--verificar`)

### 2.1 Dual Tensor Core Gradient Check vs. Strict FP32 Central Finite Differences (`--gradcheck`)
Both recurrent engines (perturbed weights after a real rollout + GAE so PPO importance ratio `!= 1`):

| Engine / Network Block | Cosine Similarity | Max `\|g_ana - g_num\|` | Result |
| --- | ---: | ---: | --- |
| **`GRU+4MLP` Global (27 params)** | **1.000000** | `0.00001` (`rel_err = 0.0015`) | `[OK]` |
| `Encoder` (`64 -> 64`) · `GRU_Wih` · `GRU_Whh` | `0.994617` · `0.999892` · `0.999773` | `0.00000` | `[OK]` |
| `AC_W1_W2` · `AC_W3_Head` · `Previsora_0` · `Previsora_3` | `1.000000` · `1.000000` · `0.999978` · `1.000000` | `0.00001` | `[OK]` |
| **`MinGRU+SideStream` Global (14 params)** | **1.000000** | `0.00001` (`rel_err = 0.0010`) | `[OK]` |
| `MinGRU_Enc` · `MinGRU_Rec` · `MinGRU_Dec` | `0.999991` · `0.999901` · `1.000000` | `0.00001` | `[OK]` |

### 2.2 Real End-to-End GPU Learning Runs (`--treinar` & `--sweep`)

| Run Command (RTX 3060) | Total Steps | Wall Time / SPS | Measured Learning Gain | Notes |
| --- | ---: | ---: | --- | --- |
| `forja --treinar --atualizacoes 120` (`regua`: `GRU H=64 + 4×MLP`, AdamW) | `7.86M` | `3.37 s` (**2.33M/s**) | Reward **`+0.0015 -> +0.2423`** (**162×**); Curiosity MSE **`0.01758 -> 0.00186`** (**9.5×** drop) | `ent 2.708 -> 1.287`, `KL 0.00093` |
| `forja --treinar --env breakout --opt muon --vtrace --atualizacoes 80` (`MinGRU H=128`) | `5.24M` | `1.13 s` (**4.62M/s**, peak `5.30M/s`) | Reward **`-0.0074 -> +0.0237`** (`+0.0311`), `ent 1.098 -> 0.751` | 128-brick bitset + frameskip=4, `0 B spill` |
| `forja --treinar --env cartpole --opt muon --vtrace --atualizacoes 60` (`MinGRU H=128`) | `3.93M` | `0.71 s` (**5.52M/s**, peak `5.82M/s`) | Reward **`+0.7978 -> +0.8374`** (`+0.0395`), `ent 0.692 -> 0.601` | Real RK4 pendulum physics, `0 B spill` |
| `forja --sweep --config configs/breakout.ini --runs 6 --atualizacoes 40` (**Protein GP**) | `15.7M` (6 runs) | `~7.5 s` total (`4.2–5.1M/s`) | Automatic Matérn-3/2 GP + 2-point Pareto front | PufferLib `.ini` compatible |

### 2.3 Rollout Parity, Determinism & Checkpoints (`--verificar`)
- **FP32 Parity:** `bf16-fp32acc` (`cos(h) = 0.999990`, `100.0%` action agreement), `fp16-fp32acc` (`cos(h) = 1.000000`, `max|dh| = 0.00031`, `100.0%`), `fp16-prev+fp32-gru` (`cos(h) = 1.000000`, `max|dh| = 0.00031`, `100.0%`).
- **Bit-for-bit Determinism:** Verified via `BLAKE3` (`2874e977daf3eb43aaa7e2b2`).
- **Counterfactual CoW Fork & Resumable Checkpoint:** Verified (`controle = 0.2882` vs. intervention `0.2743`; `BLAKE3 = 32f871bd616d00182f80c584`).

---

## 3. Framework Comparisons (`forja --comparar --gpu auto`)

To keep every claim strictly defensible, we separate **matched-FLOP end-to-end RL training suites** (Section 3.1) from **simplified stepping microbenchmarks** (Section 3.2), and we explicitly distinguish **raw measurements on our local RTX 3060** from **theoretical same-GPU estimates**.

### 3.1 Matched-FLOP End-to-End RL Training Suites (PufferLib / Ocean, Craftax, PureJaxRL)

Each suite below executes real GPU environment steps, exact matched (or larger) neural architectures, real FP32 GAE/V-trace + advantage normalization, real multi-epoch Tensor Core forward/backward (`FP32` accumulation) with side-stream `dW // dX`, real FP32 `Muon`/`AdamW` updates, `0 bytes spill`, and NaN/Inf guards:

| Suite | Workload & Published Reference | Published SPS (Ref. GPU) | **Forja Measured (RTX 3060)** | Effective Compute (RTX 3060) | Measured Ratio (3060 ÷ Ref. GPU) | Theoretical Estimate on Ref. GPU† *(not measured)* |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **`ocean-breakout`** | PufferLib Ocean Breakout (`128`-brick bitset, frameskip=4, `118->128 -> MinGRU H=128 -> 3+1`, `Muon` + `V-trace`, 2 ep) | `4.00M/s` (RTX 5090) | **5.66M/s** | **5.5 TFLOP/s** (`Side-Stream dW//dX`) | **1.41×** *(RTX 3060 beats RTX 5090)* | `~39.5M/s` (`~9.9×`) |
| **`craftax-classic`** | Craftax-Classic / PureJaxRL (`1.51M` params, `9×9×16 + 48 = 1344 -> 4×512 -> 18`, 4 ep PPO) | `327k/s` (RTX 4090) | **462k/s** *(405k/s warm)* | **16.4 TFLOP/s** (`35.44 MFLOPs/step`, **64.3%** of 3060 peak) | **1.41×** *(RTX 3060 beats RTX 4090)* | `~2.49M/s` (`~7.6×`) |
| **`purejaxrl-minatar`** | PureJaxRL MinAtar-Breakout (`12.5k` params, `2×64` MLP, 4 ep PPO) | `5.00M/s` (A100 80GB) | **15.80M/s** *(13.71M/s warm)* | **4.3 TFLOP/s** (`270 kFLOPs/step`) | **3.16×** *(RTX 3060 beats A100 80GB)* | `~89.5M/s` (`~17.9×`) |
| **`pufferl-150k`** | PuffeRL 3.0 (`148.7k` params MLP+GRU `H=128`, 3 ep TBPTT/PPO) | `3.00M/s` (RTX 5090) | **2.55M/s** *(2.20M/s warm)* | **7.5 TFLOP/s** (`2.95 MFLOPs/step`) | `0.85×` vs. 5090 *(2.13× vs. PuffeRL 2.0 on RTX 4090 `1.2M/s`)* | `~17.8M/s` (`~5.9×`) |

### 3.2 Simplified Stepping & Lidar Microbenchmarks (Inspired by Madrona — NOT Full Physics/ECS Parity)

> **Important disclosure:** The three suites below are **simplified microbenchmarks** measuring Forja's raw GPU kernel stepping and Tensor Core PPO integration overhead. They are **not** 1:1 physics or ECS equivalents of [Madrona Engine](https://madrona-engine.github.io/):
> - `grid-2d-micro*` (`forja_suite_madrona_2d_ecs` in `comparacao_suites.cu`) packs 2 agents + pot/timer/delivery into `3 × u32` and repeats a `uint4` observation block 8× to exercise `128 B/env/step` VRAM I/O — it does **not** run full Overcooked-AI ECS entities, arbitrary maps, or full recipe state machines.
> - `aabb-30ray-micro*` (`forja_suite_madrona_3d_lidar`) runs 2D `(dx, dz)` AABB collision pushes across 6 boxes (15 pairwise checks) + 30 slab-AABB lidar rays + `128 B/env/step` VRAM I/O — it does **not** implement Madrona's full 3D rigid-body rotational solver, stacking, contact manifolds, or BVH raytracing.
> - `aabb-lidar-ppo*` couples that same simplified AABB+30-ray stepping kernel to a full `2×256` MLP + FP32 GAE + 3-epoch PPO + AdamW loop (`1.87 MFLOPs/step`).

| Microbenchmark Suite | What Forja Actually Runs | **Forja Measured (RTX 3060)** | Reference Point *(different physics/ECS complexity)* | Theoretical Estimate on RTX 4090† *(not measured)* |
| --- | --- | ---: | --- | ---: |
| **`grid-2d-micro*`** | Simplified `3×u32` 2D kernel + per-step VRAM I/O (`obs[64]`, `act`, `rew`, `done`) | **1,147–1,331M steps/s** | Full Madrona Overcooked-AI ECS: `~40M/s` (RTX 4090) | `~3.21B/s` *(non-linear in practice)* |
| **`aabb-30ray-micro*`** | Simplified 2D AABB (6 boxes, 15 pairs) + 30 slab rays + per-step VRAM `obs[64]` | **142–163M steps/s** | Full Madrona 3D Rigid + BVH Hide & Seek: `~2.0M/s` (RTX 4090) | `~764M/s` *(non-linear in practice)* |
| **`aabb-lidar-ppo*`** | Simplified AABB + 30-ray kernel + **real `2×256` MLP + GAE + 3 ep PPO + AdamW (`8.6–9.8 TFLOP/s`)** | **4.59–5.23M steps/s** | Full Madrona 3D + PyTorch PPO: `~500k/s` (RTX 4090) | `~24.7M/s` |

*† **Theoretical estimates only (NOT measured on RTX 4090, RTX 5090, or A100):** analytical projections from `crates/forja-nucleo/src/comparacao.rs`. Real hardware scaling—especially on stepping workloads—is non-linear in TFLOP/s and memory bandwidth. Always treat the **Forja Measured (RTX 3060)** column as the primary empirical result.*

---

## 4. Reproduce Every Number Locally

```bash
cd forja
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo build --release -p forja-cli

./target/release/forja --bench --gpu auto
./target/release/forja --gradcheck --gpu auto
./target/release/forja --treinar --atualizacoes 120 --gpu auto
./target/release/forja --treinar --env breakout --opt muon --vtrace --atualizacoes 80 --gpu auto
./target/release/forja --sweep --config configs/breakout.ini --runs 6 --atualizacoes 40 --gpu auto
./target/release/forja --comparar --gpu auto
./target/release/forja --planejar
./target/release/forja --verificar --gpu auto
```
