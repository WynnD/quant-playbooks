---
name: moe-sub2bit-qad
description: Golden-standard sub-2-bit MoE quantization and QAD playbook (LatticeQ / Brandon Music reference). Use when designing PTQ recipes, running QAD distillation, evaluating KLD, or debugging quality loss on quantized MoE models.
---

Golden-standard rules for sub-2-bit MoE quantization and QAD, distilled from `brandonmmusic-max/kimi-k31-e8-1.15bpw-latticeq` and validated on Qwen3.8-Flash-Next / NemoChonk. Apply every rule that fits the active model architecture.

## 1. Pre-Campaign Gate (15-Minute Feasibility Check)

Before burning multi-GPU hours on PTQ or QAD:
- Measure teacher **prompt vs. assistant entropy** (`H_prompt`, `H_asst`) and **`high_H` (`H >= 1.0`) fraction** on a mixed-domain canary.
  - Sharp post-RL assistant distributions (`H_asst ~ 0.70–0.85`, `45%+` at `H < 0.2`) tolerate `1.15–1.35 bpw` routed experts when paired with a trainable BF16 dense backbone.
  - Higher-entropy or smaller-active-param models (e.g., `3B` active vs `104B` active) have much less total bit budget per token: expect higher routed bpw (`1.5–2.5 bpw`) unless a short BF16-backbone QAD probe clears `high_H` assistant KLD `< 0.15` nats.
- Verify the **routed-vs-dense parameter ratio**: dense/attention/shared/lm_head projections are small enough to stay BF16 during QAD and are the primary recovery highway.
- **Pre-encode routing QC gate (`Gini` & `p99:p10`):** Measure MoE routing balance on the PTQ calibration pack *before* multi-GPU encoding. Always budget PTQ calibration by **active tokens** (never row count), following the empirical `55% raw_text / 20% assistant / 25% agentic_reasoning` saturation law (`eidonix/eidocal-ptq` v1.1.0 `mix_E` / `mix_F` with packed `raw_text` and unpacked on-policy traces). Stop and fix the mix if `p99/p10 > 25×` or `Gini > 0.44` (healthy target: `p99/p10 <= 22×`, `Gini <= 0.42`). See `references/calibration-and-eval-methodology.md`.
- **Pre-PTQ dead-neuron audit (10 seconds, mandatory for Hadamard PTQ):** Check every MoE layer's `down_proj`/`w2` for exact `±0.0` columns paired with nonzero `w1`/`up_proj` rows. Stock `exllamav3` `regularize()` amplifies nonzero dead `w1` rows (`~200–4,400x`) before `H_128` Hadamard rotation, smearing phantom noise across live neurons. Zero `w1[dead, :] = 0` pre-PTQ, lock `w1.svh[dead] = 0` and `w2.suh[dead] = 0` post-PTQ (exact `0.0` teacher diff, zero kernel changes, `+3.75–4.95 dB` post-refit on NemoChonk `L03`), mask their QAD grads to `0`, and test `apply_out_scales=False` on `w1` (`+0.38 dB` additional on `L03`). See `references/dead-pairs-mckp-and-codebooks.md`.

## 2. Backbone Precision & What Never Gets Quantized Below BF16/FP32

Keep these in **lossless BF16/FP32** during both QAD and long-context (`100K–1M`) serving:
- **Recurrent decay/forget gates** (GDN `A_log`, `dt_bias`, `in_proj_a/b`; KDA decay/forget).
- **Sparse attention indexers** (QSA `indexer.index_qk_proj` + layernorms; DSA indexers) — AND **freeze sparse indexers (and `q_a_proj` on DSA models) during QAD** unless supervised with explicit indexer auxiliary KL (`lambda_idx = 0.02`). Unsupervised drift compounds geometrically over long contexts.
- **MoE routers** (`mlp.gate`, `shared_expert_gate`, `e_score_correction_bias`).
- **`embed_tokens`** (serve from pinned `mapped_host` RAM for `0 GiB` VRAM) and **`lm_head`** (BF16 during QAD; `>= 5–6 bpw` or BF16/MXFP8 at serving).
- **MTP dense projections** (`mtp.fc_embedding`, `mtp.fc_hidden`, and dense MTP self-attn/shared layers): uncalibrated low-bit RTN destroys near-diagonal `fc_hidden` (`SQNR ~2 dB`, collapsing draft acceptance from `73%` to `6%`).

## 3. QAD Training Recipe (The Recovery Highway)

1. **Train the full BF16 dense backbone during QAD, quantize dense weights AFTER QAD — and NEVER optimize BF16 params without FP32 master weights:**
   - Freeze only discrete routed-expert codes (EXL3 `trellis` or `E8` indices), **`embed_tokens`**, and **`lm_head`** (Brandon freezes `lm_head` so internal layers 0..N must restore teacher representations rather than shortcut-overfitting output rows).
   - Keep **all non-routed linear projections** (attention Q/K/V/O, GDN/KDA projections, shared experts) as **trainable BF16 `nn.Linear`** during QAD, alongside continuous expert scales (`suh`/`svh` or group-128 block scales) and norm/hyperconnection carriers.
   - **CRITICAL BF16 UNDERFLOW TRAP:** Vanilla `torch.optim.AdamW` directly on `torch.bfloat16` parameters silently freezes weights at `lr = 1e-6..1.5e-5` because BF16 half-ULP is `2^-8 * |w|` (`3.9e-3` at `|w|=1.0` for RMSNorms; `6.1e-5` at `|w|=0.03` for linear/router weights — **12×–780× larger than the step**, rounding every update to exact zero!). Always maintain **FP32 master weights** (e.g., Brandon's `Blockwise8BitAdamW` with FP32 `st["master"]` + `float8_e5m2` block-scaled moments + `upd.clamp_(-3.0, 3.0)`, or FP32 params / unbiased stochastic rounding). Also preserve **FP32 dtype on export** for `A_log`/`dt_bias` (casting back to BF16 erases ~98% of learned decay updates) and accumulate `suh`/`svh` gradients in `float32`.
   - Quantize post-QAD dense projections (`5–6 bpw` EXL3 or `mixed_nvfp4_mxfp8`) only at final export; expect only `+0.003..0.011 nats` serving delta while retaining full dense/expert co-adaptation.
2. **Calibrated per-family LR hierarchy & INDEPENDENT per-family gradient clipping:**
   - **Split EXL3 `suh` vs. `svh` into SEPARATE optimizer and grad-clip groups:** ExLlamaV3 `regularize()` folds weight RMS + codebook scale into `suh` (`mean |suh| ~ 0.012`) while normalizing `svh` to `~1.0` (**`~80×` scale ratio**). Pooling both into one AdamW group applies an **`80×` larger relative perturbation to `suh` than `svh`** AND lets `suh` dominate `clip_grad_norm_` `6,400:1`. Give `suh` `~5e-6..1e-5` and `svh` `~1.5e-4..4e-4` (matched to parameter scale), and use **row-masked sparse AdamW** on stacked `[E, D]` expert scale tensors so unrouted experts (`grad == 0`) never coast `~5× lr` on decaying momentum.
   - **Stage-2 post-swap/demote polish:** Compare trellises against Stage-1 and scale down (e.g. `0.15×`) or freeze `suh`/`svh` gradients on unchanged Stage-1 experts so polish adapts newly re-quantized experts without rattling the converged `65–75%` untouched experts. Ensure short Stage-2 runs (`25–50` steps) still enforce a **multi-step warmup (`>= 5` steps)** on Wave-1 AND Wave-2 routers (never `warmup = int(30 * 0.05) = 1` → instant `lr = 1.0`).
   - Dense attention / GDN / shared: `5e-6` (`~2e-6` in Stage-2 polish)
   - Residual / hyperconnection carriers: `2.5e-6 .. 5e-6`
   - MoE routers: **frozen during Wave-1 warmup** (with **per-wave warmup** when unfrozen in Wave 2!), then `2e-6` with **margin-sharpened (`tau=0.25`) router auxiliary KL (`lambda_rtr = 0.02`)**
   - Recurrent decay/forget gates (`A_log`, `dt_bias`, `kda_decay`): `1e-6`
   - Sparse indexers (`self_attn.indexer.*`, DSA `q_a_proj`): discrete `topk` blocks `lm_head` gradients completely — either keep **frozen in BF16** OR supervise explicitly with a **cancellation-free 33-bucket indexer auxiliary KL (`lambda_idx = 0.02`, `stride=4`)**.
   - Norm-absorbed projections: scale LR proportionally to `w_rms` (`min(lr, (lr / 0.04) * max(w_rms, 1e-6))`).
   - **Clip each parameter family independently** (`max_norm = 0.5` per family) rather than one global `clip_grad_norm_` so high-norm scale/dense grads never crush `gdn_decay`, `routers`, or `norms`.
   - **DDP sharding hygiene:** seed the per-epoch shuffle RNG identically across all DDP ranks *before* slicing `[rank::world_size]` so ranks never duplicate ~50% of batches.
3. **Loss, batching & corpus discipline:**
   - Use **exact 129-bucket cancellation-free sparse forward KL** computing `log_q_tail` via separate `tail_max + log(sum_exp_tail)` over non-top-K logits with an **explicit FP32-captured `tail_mass` tensor** (never reconstruct `p_tail = 1 - sum(fp16_probs)` or `q_tail = 1 - q_head`, and skip top-K-renormalized TV losses that ignore tail mass).
   - **Never blindly slice long docs into orphaned chunks for eval (or without carrying span state):** slicing amputates `<tools>` schemas and `<tool_response>` context (causing 3× fake `tool_use` KLD inflation and 0 answer tokens on `code`/`reasoning`). Eval must use **1 intact document per row starting at token 0** (`>= 4K` context so sparse attention budgets like `indexer_budget=2048` actually fire!).
   - Keep **Stage 1 token weighting unweighted (`1.0x`)** — or if weighting assistant tokens, **per-sequence normalize `w / mean(w)`** so 0%-assistant `prose` replay sequences never lose gradient share.
   - Use **large global batches (`128K–262K` tok/step)** over **1 clean epoch of `10–15M+` unique tokens** with **8K + 4K sequences**, multi-domain balanced sampling (including SWE/agentic + on-policy rollouts — avoid relying on 85% single-model off-policy rollouts or injecting random vocab noise into PTQ calibration).
   - Gate any discrete code-flip stage (e.g., ParetoQ Lattice-STE) on strict canary improvement without `p99.9` tail regression.
4. **Per-expert sensitivity allocation & Post-Stage-1 MC-Fisher Swap:**
   - Allocate bitrates **per-expert** via global `O(N log N)` convex-hull MCKP using **measured Hessian-weighted distortion `Tr(dW H dW^T)`** or damped `prob_mass^0.30 * ||W||_F^2` (using a **multi-corpus union** for traffic so single-panel outliers don't skew allocations; never allow `1.25 bpw` 1-bit experts when `>= 1.50 bpw` fits VRAM; test empirical `w1`/`up` vs `w2`/`down` depth sensitivity — on `ReLU²` MoEs such as NemoChonk, EidoCal shifts bit priority **toward `W1`** (`w2_importance_mult = 0.35`) rather than starving `W1` below `W2`). Target final routed budget directly in Stage 1 when skipping post-S1 swaps.
   - After Stage 1 QAD, run **1-pass unbiased Monte Carlo Teacher Fisher (`y ~ P_T`)** -> **hysteresis MCKP (`promote_hysteresis=2.0`, `max_promote_frac=0.08`)** -> **1st-order directional KL guard (`<G_KL, W_new - W_old> < 0`)** to veto any swap fighting Stage-1 dense compensation, selectively re-encoding only changed experts while preserving Stage-1 scales on unchanged ones.
   - **CRITICAL `H_down` TRAP FOR POST-S1 DEMOTION/SWAPS:** Never pool `H_down` across all 512 experts of a layer when re-quantizing `down_proj` — each expert has distinct SwiGLU `silu(gate)*up` channels. Always accumulate **exact per-expert `H_down[l, e]`** for changed experts (`128+` strided multi-domain seqs, shrinking toward layer mean only if `count < 256`), and when tightening bitrate below Stage-1, prefer **surgical demote-only** protecting `max(debiased_fisher_norm, prob_mass_wnorm_norm)` with boundary layers (`L0, L1, L-2, L-1`) locked (`3.5×` lower KLD hit than pooled swap+promote!).

## 4. Mandatory FP64 Evaluation & Serving Receipts

Always report **all four KLD views together** in IEEE-754 FP64, with **TF32 disabled (`allow_tf32=False`)**, **FP32 `lm_head`** for both teacher and student (never save eval `full_logits` in BF16!), and **context length `>= 4K/8K`** (short `1K` evals stay below sparse attention budgets like `indexer_budget=2048` and miss long-context drift):
1. **Equal-domain all-token KLD** and **raw all-token KLD**, plus **`p90` / `p99` / `p99.9` tail quantiles** (reject any commit regressing `p99.9` > 1% or any single domain > 1.5%).
2. **Assistant-only KLD** (`weighted` / equal-domain) and **Assistant Top-1**.
3. **Assistant entropy stratification — specifically `high_H` (`H >= 1.0`) KLD, Top-1, and `nKL = KL / H`**: `high_H` fork tokens (~33% of assistant tokens) carry **~75% of assistant KL mass** and directly predict multi-step reasoning (`lavd-test`, `gpqa-diamond`) pass rates.
4. **Serving-precision KLD**: re-evaluate after post-QAD dense quantization to verify dense quantization cost stays `< 0.01 nats`.

End-to-end serving benchmarks must use **unpinned default sampling** (never `temperature = 0`), with `--completion-stats-save-text`, across reasoning (`lavd-test`, `gpqa-diamond`) and full long-context chains (`30-run estonia` / needle). Pair KLD with **tool-call accuracy**, **Top-1**, **OOD raw-text KLD**, **on-policy KLD**, **live original-MTP mean acceptance** (original unquantized drafter vs. quantized target), and **calibration routing `Gini`/`p99:p10`** — no single consolidated A-vs-B quant metric exists yet (see `references/calibration-and-eval-methodology.md`).

## 5. Empirical Reference Corpus

Detailed model receipts, ablations, and gotchas live in `references/` alongside this playbook:
- `references/calibration-and-eval-methodology.md` — EidoCal-PTQ v1.1.0 (`eidonix/eidocal-ptq`) & TrellisMX-2 calibration laws (`55/20/25` asymmetric style saturation, active-token budgeting vs. short-doc starvation, `Gini <= 0.42` / `p99:p10 <= 22×` routing QC gate, on-policy/multi-turn traces, uncoupled `H_mid` LDLQ, `ReLU²` `W1` weighting) and objective multi-view quant evaluation notes (D-Rock / Eidonix / LIL).
- `references/two-week-lessons-learned.md` — Consolidated two-week sub-2-bit MoE PTQ/QAD/deployment retrospective (KLD methodology, cross-model DeepSeek rollout retokenization, V1->V6 progression + V5 RTX 3090 GPQA/Estonia/LAVD receipts, QFN breakthroughs, throughput engineering `400 -> 1,000+ tok/s`, and 24 GiB runtime lessons).
- `references/nemochonk-nano-v5-v6.md` — NemoChonk-Nano-95B V5 (`1.78 bpw`) -> V6 (`1.66 bpw` MCKP + BF16-backbone QAD + `5/5` dense re-quant: `0.03012` 8K Asst KLD, `-15.0%` vs V5, `81.25%` `high_H` Top-1, `+0.00126` 5/5 delta, `21.04 GiB` TP1 3090 trunk) and operational gotchas.
- `references/dead-pairs-mckp-and-codebooks.md` — Verified NemoChonk-Nano dead-pair pre-Hadamard zeroing (`+3.75–4.95 dB` lossless; Flash has an even higher dead-neuron share), Ergo layer x orientation sensitivity flip (`0.12x -> 1.94x`), GLM 5.2 TR3-style domain-weighted per-expert allocation (`general` vs `code/agentic` two-track builds), and DS 4.1 TP=2 `CPTC-E2M5` (`arXiv:2611.22019`) vs `mul1` benchmarks & serving caveats.
