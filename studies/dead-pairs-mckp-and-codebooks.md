# Dead-Pair Pre-Hadamard Zeroing, Orientation-Aware MCKP, and Codebook Studies

Empirical quantization findings distilled from Keith Dawson's public studies (`keithdawson/nemochonk-nano-exl3-study`, `keithdawson/ergo-tiered-exl3-study`, `keithdawson/ergo-calibration`) and independently verified against local `mrfakename/NemoChonk-Nano-95B-A7B-Preview-HF` weights.

## TL;DR — Three Orthogonal Levers
1. **Zeroed / dead neurons (lossless, zero kernel changes):** NemoChonk models contain large populations of exact-zero `w2` neurons — **even higher as a percentage in NemoChonk Flash than in Nano** — paired with tiny nonzero `w1` rows that stock ExLlamaV3 `regularize()` amplifies pre-Hadamard.
2. **Domain weighting & per-expert bit allocation/pruning:** Weight experts by what you actually want to retain (in the lineage of the GLM 5.2 TR3 TP=4 coding-retention builds) to shed low-priority domains/languages and concentrate bits on coding/agentic/STEM experts.
3. **CPTC codebook (`https://arxiv.org/abs/2611.22019`):** Originally applied in DeepSeek 4.1 TP=2 quantization; beats `mul1` across `K=2..5`, though it requires custom serving kernels.

## 1. P0 Lossless Dead-Pair Pre-Hadamard Zeroing (Verified on NemoChonk-Nano-95B)

### Root Cause
In ungated clamped-ReLU^2 MoE experts (`y = W2 @ clamp(relu(W1 @ x)^2)`), any column `j` of `W2` whose weights are identically `±0.0` contributes mathematically `0.0` to the expert output regardless of row `j` of `W1`. This phenomenon spans the NemoChonk family — Keith Dawson reports **an even higher percentage of zeroed neurons in NemoChonk Flash than in Nano**.
- **Independent local teacher audit (`L03`):** `379,214 / 2,097,152` (`18.08%`) of `w2` columns are exact `±0.0` (`e287` reaches `3,250 / 4,096` = `79.35%`), and **`0 / 379,214`** paired `w1` rows are exact zero (`1,272,835 / 58,720,256` = `2.168%` across all 28 MoE layers; `L07` `9.9%`, `L05` `8.9%`, `L10` `6.5%`, `L04` `6.0%`; `L23–L37` median `0%`).
- **Amplification bug in stock `exllamav3` `regularize()`:** `out_channel_scales` only skips rows with `abs < 1e-30`, so tiny `~4e-3` leftover weights in dead `w1` rows get amplified **`~200–4,400x`** to unit RMS right before blockwise Hadamard `H_128`. The Hadamard transform then smears amplified junk across all 4,096 live neurons, crushing `g_scale` (`0.775 -> 0.508`).
- **Active on real traffic:** Across 471K native Tekken tokens, `L03` traffic-weighted dead share is `16.07%` and tool-call span dead share is `17.81%`.

### Zero-Cost Lossless Fix (Zero Kernel Changes)
1. **Before PTQ:** Detect exact `±0.0` `w2` columns (`dead_mask`, shape `[28, 512, 4096]`) and set `w1[dead, :] = 0.0` (`max_abs_diff_f32 = 0.0`, `max_abs_diff_bf16 = 0.0`).
2. **After PTQ:** Lock `w1_q.svh[dead] = 0.0` and `w2_q.suh[dead] = 0.0` (both sit outside `H_128`; without explicit `w2.suh[dead] = 0.0`, stock `regularize()` assigns `in_channel_scales[dead] = 0.1`).
3. **During QAD:** Mask gradients on `w1.svh[dead]` and `w2.suh[dead]` to `0` in sparse row-masked AdamW so dead channels stay pinned at exact zero.
4. **Bonus on `w1`:** Setting `apply_out_scales=False` on `w1` post-zeroing preserves `w1.svh[dead] = 0.0` automatically and adds another **`+0.38 dB` post-refit** on `L03` (`14.75 -> 15.13 dB`).

### Measured Impact (`n = 32` Stratified `L03` Experts, Real `L0->L3` Activations)
- `mul1 (1.5, 1.5)`: `+7.60 dB` pre-refit / **`+3.75 dB` post-refit** (`7.33 -> 11.08 dB` — beats un-zeroed `(2.0, 2.0)` `9.80 dB` by **`+1.28 dB`** at 25% fewer bits).
- `mul1 (1.5, 2.0)`: `+8.14 dB` pre-refit / **`+4.26 dB` post-refit** (`7.84 -> 12.10 dB`).
- `mul1 (2.0, 2.0)`: `+8.22 dB` pre-refit / **`+4.95 dB` post-refit** (`9.80 -> 14.75 dB`; median `L03` experts with `15–25%` dead gain `+5.10 dB` post-refit; `50–79%` dead gain `+8.66 dB`).
- **General check for ANY future MoE model:** Always run a 10-second pre-PTQ dead-neuron audit on `down_proj`/`w2` exact-zero columns (and paired `up_proj`/`gate_proj`/`w1` rows) before running Hadamard-based PTQ (ExLlamaV3 / QuIP# / LatticeQ).

## 2. Orientation Sensitivity, Traffic Unions & Domain-Tiered MCKP

- **Layer x orientation depth flip (measured on Ergo 1.1T SwiGLU):** Direct BF16 bit-swaps across 28 layers showed `up` costs `0.12x` of `down` in `L1–15`, `0.60x` in `L16–31`, and **flips to `1.52–1.94x` more sensitive than `down` in `L32–63`**. Cost variance broke down as **44% layer x orientation, 37% traffic, 19% per-expert difficulty** (`quantization_report.json` down-proxy correlated `rho = +0.42` with BF16 difficulty). Always test empirical `w1` vs `w2` sensitivity by depth before locking `w1 <= w2` globally.
- **Corpus-union routing rankings:** Single-panel traffic outliers (e.g., Ergo `L40 e155`, rank 9 on dev vs 246 on fit) are corpus artifacts that vanish on external sweeps; always rank expert traffic using a multi-corpus union.
- **Neutral vs domain-tiered MCKP on NemoChonk-Nano (`1.66 bpw` / `17.43 GiB`):**
  - Neutral V6 (`prob^0.75 * ||W||_F^2`) correlates at `Spearman = 0.961` with REAP latent-projected energy and beats V5 uniform by `12.6–22.7%` across proxies.
  - Late-layer domain specialization climbs to `0.77–0.80` TV distance (`L15–L37`; top 20/512 experts hold `26.1%` of tool mass and `27.7%` of `[THINK]` mass).
  - Domain-tiered shedding (`tiered-work` / `agentic-heavy`) raises Agentic/SWE + Tool effective bitrate from `1.84–1.90` to `2.02–2.10 bpw` (`-8.5% to -10.5%` coding/agentic proxy distortion) at the explicit cost of `+4.9–5.7%` neutral proxy and lower contrast/non-core language fidelity (`1.82 -> 1.60 bpw`).
  - **Two-track release strategy:** Publish a **general/neutral** build (zero domain shedding) alongside a **code/agentic** build (`tiered-work` / `agentic-heavy` MCKP) when targeting tight VRAM budgets like TP1 24 GiB — both reuse the exact same Stage 1 `rtr16` teacher cache (so Stage 1 is paid once).
  - Capping each MoE layer to `k=3` distinct `(w1, w2)` buckets for `grouped_mm` costs only `+0.41–0.79%` proxy distortion.

## 3. Codebook Comparison: `CPTC-E2M5` (`arXiv:2611.22019`) vs `mul1`

- **Quality:** On 104 NemoChonk-Nano matrices, `cptc-e2m5-q6-l16` (64-byte LUT) beats `mul1` `100%` at `K=2..5` (`+1.96%` at `K=2`, `+3.26%` at `K=3`, `+4.86%` at `K=4..5`), retains `~99–100%` after scale-only refit, and stacks orthogonally after dead-pair zeroing (`+1.45–1.93%` at `2.0/2.0`).
- **Limits & serving tradeoffs:**
  - Nearly flat at `K=1` (`+0.4%`) and **crashes at `K=6` (`-6.53%`)** because `E2M5 Q=6` caps at 127 levels vs `mul1`'s 913.
  - On Ergo `3.08 bpw`, `CPTC-E2M5` won English/reasoning but added `+10.58%` multilingual KL.
  - Dead-pair zeroing (`~63–68%` MSE cut) is **`~35x` larger** and requires zero kernel changes, whereas `CPTC-E2M5` currently has **no serving kernel** in upstream ExLlamaV3, Hyperflare (`b12x`), or `hyperflare-ampere-ada-recipes`.
