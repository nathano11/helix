# Qwen4-35B-A3B-HELIX-Ultimate + Optimized Harness Docker Guide

This stack targets **NVIDIA DGX Spark (128 GB Grace Blackwell GB10, `linux/arm64`)** as the primary flagship learner/server for **`Qwen4-35B-A3B`** (`40` hybrid DeltaNet/GQA layers × `256` fine-grained routed experts, `Top-8` active + `shared_expert` + `27`-layer Vision Tower + `MTP`), optionally paired over LAN with **Node A (RTX 5090 32 GB)** running the Round 28/29 Math Oracle (`Kleinjung non-monic GNFS`, `2048-bit Fast-ECPP`, `GPU SIQS + Block Lanczos`, `2M-digit GPU IBDWT`, `64 KB` packed-`int2` Sieve Surgeon).

## 1. Mathematical MoE Expert-Routing Optimization (`qwen_learning/moe_router_surgeon.py`)
1. **Reward-Covariance & Spectral Expert Selection (`ExpertAttributionProfiler`)**:
   - Computes exact 1st-order Shapley credit $\Phi_{\ell,e}(d) = \text{Cov}(r, \pi_{\ell,e})$, mutual information $I_\ell(e;d)$, and router-key cosine Gram matrix $S_\ell = \hat{G}_\ell \hat{G}_\ell^T$ across all `40 × 256` experts.
   - Selects **Top-$M$ (`16 / 256`)** non-redundant Hero experts per layer and flags Saboteur experts for negative steering.
2. **Closed-Form Blackwell-CUDA Ridge + SVD Router Surgery (`fit_closed_form_router_surgeon`)**:
   - Solves $\Delta W_{\text{gate},\ell}^* = \arg\min \|H_\ell \Delta W^T - \Delta Z_\ell\|_F^2 + \lambda \|\Delta W\|_F^2$ and initializes router `DoRA` weights before step 0 of SGD/GRPO.
3. **Selective 3D Fused-Expert DoRA (`SelectiveFusedExpertDoRA`)**:
   - Adapts ONLY the mathematically selected Top-$M$ slices inside Qwen4's fused 3D `mlp.experts.{gate_up_proj, down_proj}` tensors (**93.75% of experts remain 100% untouched → zero catastrophic forgetting & 16× smaller adapter VRAM**).
4. **Joint Token + Router Online GRPO w/ Sinkhorn-Dual Load Balancing (`train_qwen4_moe_grpo`)**:
   - Uses 0-VRAM reference KL (DoRA toggle) + explicit Top-8 router policy gradient + primal-dual Sinkhorn capacity balancing (zero router collapse, zero auxiliary-loss interference).
5. **Sign-Resolved TIES-Merge (`ties_merge_dora_adapters` + `ties_merge_fused_experts_3d`)**:
   - Merges all 4 specialists (`math_frontier`, `code_swe`, `helix_arms`, `omni_cortex`) cleanly back into standard `Qwen4-35B-A3B` weights — runnable natively in `llama.cpp`, `vLLM`, and HuggingFace with zero custom runtime required.

## 2. Build & Run the All-in-One Docker Stack (DGX Spark or RTX 5090)

```bash
# 1. Build the multi-arch Blackwell image (model + optimized HELIX harness)
docker compose -f docker/docker-compose.helix-ultimate.yml build

# 2. Train Qwen4-35B-A3B-HELIX-Ultimate on DGX Spark 128 GB
HF_TOKEN=<your_hf_token> docker compose -f docker/docker-compose.helix-ultimate.yml --profile train run --rm trainer

# 3. Launch BOTH optimized Qwen4-35B-A3B model (:8094) AND HELIX Harness (:8092)
docker compose -f docker/docker-compose.helix-ultimate.yml up -d
```

## 3. Clean Dual-Track Benchmarking (Zero Cheating!)

- **Track 1 — Pure Standalone Model (Zero Tools, Zero Harness)**:
  ```bash
  docker compose -f docker/docker-compose.helix-ultimate.yml --profile bench run --rm bench-model
  ```
- **Track 2 — Full Optimized HELIX Harness + Arms + `658 KB` Cerebellar Surgeons**:
  ```bash
  docker compose -f docker/docker-compose.helix-ultimate.yml run --rm helix-harness bench-harness
  ```
