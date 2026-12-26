# Two-Week Sub-2-Bit MoE Quantization & QAD Engineering Retrospective

Consolidated empirical lessons from two weeks of sub-2-bit MoE PTQ, quantization-aware distillation (QAD), and single-GPU 24 GiB (`RTX 3090 SM86`) deployment across **NemoChonk-Nano-95B-A7B (V1 -> V6)**, **Qwen3.8-Flash-Next (QFN)**, **LatticeQ / Brandon Music**, and **Keith Dawson's dead-pair / tiered-MCKP / CPTC studies**.

All numbers below are from IEEE-754 FP64 evaluations (`allow_tf32=False`, FP32 `lm_head`, active sparse attention) or live single-RTX 3090 runs.

---

## 1. Measuring Quality Honestly (Why Most Quant KLD Numbers Lie)

1. **KLD is measured in nats (natural log) and converts to probability retention as `exp(-KLD)`:**
   - `< 0.10 nats` (~`90.5%` retention) is strong; `< 0.05 nats` (~`95.1%` retention) is near-lossless.
   - **Never evaluate only on 512-token windows or WikiText-2:** Models diverge hardest in the tail of long windows (`2K–8K`) and on high-entropy reasoning/code/tool tokens. Measuring on the same domain you calibrated on is polling bias ("garbage in, garbage out").
2. **Always evaluate 4 separate views on held-out 8K sequences (`>= 80K–100K` tokens across `code`, `reasoning`, `tool_use`/`ds_rollouts`, `prose`):**
   - **All-token KLD + tail quantiles (`p90`, `p99`, `p99.9`)** — catches sparse catastrophic blowups that averages hide.
   - **Assistant-span KLD (equal-domain + token-weighted) + Top-1 agreement** — separates actual generation quality from prompt-echo memorization.
   - **High-entropy slice (`H_teacher >= 1.0 nats`) KLD & Top-1** — the true test of reasoning/decision fidelity; trivial low-entropy formatting tokens (`H < 0.2`) mask real damage.
   - **Span & position breakdown (`[THINK]`, `Answer`, `0–1k`, `1k–2k`, `2k–4k`, `4k–8k`)** — verifies sparse attention (`dsa_topk`) and long-context stability.
3. **Never compare 4K live evals to 8K headlines:** Early tokens (`0–1k`: `0.086`, `1k–2k`: `0.055`) have higher entropy than deep continuations (`4k–8k`: `0.028`). V5-Overnight's exact `0–4K` Asst KLD was `0.04595` while its `0–8K` Asst KLD was `0.03543`. Always compare matched window lengths.
4. **Prevent silent eval leakage:** Deduplicate PTQ/QAD corpora against eval + benchmark (e.g., GPQA) panels by full-body/problem-statement shingles (not wrapper headers), and disable TF32 (`allow_tf32=False`) + run `lm_head` in FP32 so FP64 KLD deltas of `~0.001 nats` are real signal, not hardware jitter.

---

## 2. Calibration Data & Cross-Model Retokenization

1. **WikiText-2 PTQ is a severe handicap for reasoning/agentic MoEs:** Moving NemoChonk-Nano `1.78 bpw` from WikiText-2 PTQ (`0.09536` 8K Asst KLD) to clean multi-domain + retokenized rollout calibration + QAD cut 8K Asst KLD by **`-62.3%`** (`0.03594`) in V5 and **`-68.4%`** (`0.03012`) in V6.
2. **Never feed raw foreign control tokens across model families:** When reusing `brandonmusic/DeepSeek-V4.1-Flash-1214-OnPolicy-T1-Rollouts` on a non-DeepSeek model (e.g., NemoChonk Tekken v15), extract the UTF-8 text fields, strip DeepSeek DSML control markers and foreign XML mentions, re-template into native `[THINK]` / tool tags, and retokenize with the target tokenizer.
3. **Zero synthetic/random noise tokens in PTQ calibration:** Mixing random vocab noise into calibration sequences corrupts Hessians; use `256 x 4096` (`~838K` real active tokens) of clean, deduplicated multi-domain traffic (`code`, `reasoning`, `tool_use`, `ds_rollouts`, `prose`).

---

## 3. PTQ Engineering Breakthroughs

1. **Global MCKP per-expert bit allocation beats uniform bitrates at LOWER total size:**
   - Real MoE routing skew is massive (`1,802x` median `max/min` expert hit ratio across 20.97M tokens on NemoChonk-Nano, with 5 zero-hit experts).
   - Solving a global Multiple-Choice Knapsack Problem (`prob_mass^0.75 * ||W||_F^2`, protecting boundary layers `L3`/`L37` `>= 1.75 bpw`) allocated `1.25 / 1.50 / 1.75 / 2.00 bpw` across 14,336 experts at **`1.66 bpw` average** — beating V5's `1.78 bpw` uniform build across EVERY metric after QAD.
2. **Pre-PTQ dead-pair zeroing (lossless, zero kernel changes, `+3.75–4.95 dB` SQNR):**
   - Verified on NemoChonk-Nano `L03`: `18.08%` of `w2` columns are exact `±0.0` while `0%` of paired `w1` rows are zero (Keith Dawson reports an even higher percentage in NemoChonk Flash).
   - Stock ExLlamaV3 `regularize()` amplifies tiny nonzero dead `w1` rows `200–4,400x` before `H_128` Hadamard rotation, smearing junk across all 4,096 live neurons.
   - Fix: zero `w1[dead, :] = 0` pre-PTQ, lock `w1.svh[dead] = 0` and `w2.suh[dead] = 0` post-PTQ, mask their QAD grads to `0`, and test `apply_out_scales=False` on `w1` (`+0.38 dB` extra).
3. **Two stock ExLlamaV3 PTQ bugs you MUST guard against:**
   - **Monotonic `refit_scales` rollback guard (`max_scale_ratio=8.0`):** Unchecked `refit_scales_batch` occasionally explodes outlier scales (`4` rollbacks caught during V6 PTQ).
   - **2-GPU Hadamard constant race:** Preload ExLlamaV3 Hadamard constants on the main thread before spawning multi-GPU PTQ workers.
4. **Orientation sensitivity & two-track releases:**
   - Do not blindly assume `w1 <= w2` at all depths — Keith Dawson's Ergo BF16 swaps showed `up` flipping from `0.12x` to `1.94x` of `down` sensitivity in deep layers (`L32–63`).
   - For tight consumer VRAM targets (e.g., TP1 24 GiB), maintain a **general/neutral** MCKP track and optionally a **code/agentic** domain-weighted track (in the GLM 5.2 TR3 TP=4 lineage), reusing the same Stage 1 teacher cache.
   - `CPTC-E2M5` (`arXiv:2611.22019`, from DS 4.1 TP=2 work) beats `mul1` at `K=2..5` (`+1.9–4.9%`) and stacks after dead-pair zeroing, but crashes at `K=6` (`-6.53%`) and lacks production serving kernels today.

---

## 4. QAD Architecture & Stability Breakthroughs (Learned Across V1–V6 & QFN)

1. **Train with a BF16 dense backbone, THEN post-QAD re-quantize dense + `lm_head` to `5.0/5.0` EXL3:**
   - Quantized dense/attention layers bottleneck gradient flow during QAD. Keeping the ~3.5% dense backbone + `lm_head` in BF16 during QAD lets the backbone absorb residual MoE quantization error (`0.04681 -> 0.02886` 8K Asst KLD in V6).
   - Post-QAD `5.0/5.0 bpw` EXL3 re-quantization with 64-seq FP64 Hessians costs only **`+0.00126 nats`** (`0.02886 -> 0.03012`, matching QFN's `+0.0011..0.0019` empirical law) while reclaiming ~5 GiB VRAM.
   - **Never quantize below BF16/FP32:** recurrent state-space/GDP gates (`decay_proj`, `beta_proj`, `A_log`, `dt_bias`), DSA indexers, MoE routers, norms, wide-residual scalars, and (when host-RAM pinned) `embed_tokens`.
2. **129-bucket chunked KL (with 129th residual tail bucket) + `rtr16` router margin KL:**
   - Storing top-128 teacher logits + exact `logsumexp` gives an unbiased 129-bucket KL (128 exact + 1 residual tail) that preserves rare-token calibration without blowing up disk cache.
   - Caching top-16 router logits (`rtr16`) enables Wave-2 router unfreezing (`w_router=0.02, tau=0.25`) without routing collapse. Keep routers frozen during Wave-1 (`~30%` of steps), then unfreeze in Wave-2 (`~70%`).
   - **Exact 1.00 clean epoch (`~21M` tokens):** Over-iterating small datasets memorizes; 1 clean pass over `20.97M` real tokens achieved `0` skipped steps and monotonic gains across all domains.
3. **Eliminate step-1 KLD spikes & NaN skips via scale-aware optimization:**
   - EXL3 `suh`/`svh` have **`41–61x` RMS asymmetry** (`58.5x` grad-norm ratio on NemoChonk). Sharing one LR/clip explodes `suh` on step 1!
   - Fix: split param groups (`suh` LR `1e-5`, `svh` LR `2e-4`, per-family grad clip `0.5`), **zero weight decay (`wd=0.0`)** on EXL3 scales, **row-masked FP32 sparse AdamW** (only update experts hit in the batch; don't decay unhit experts' moments), and blockwise FP8 E5M2 compression on `sqrt(v)` (`0/316` skips in V6).
4. **Throughput engineering (`~400 tok/s -> 1,000+ tok/s` on 2x RTX PRO 6000):**
   - `O(C)` analytical GDP recurrent scan backward (`15x` faster than autograd unroll).
   - Dynamic pad trimming + DDP length-paired batching (eliminates straggler waste).
   - FlashAttention fast path, zero MoE `.item()` / `.nonzero()` CPU syncs, `lm_head` `w0` caching.
   - Host RAM safety on 122 GiB hosts: stream eval shards (`8 GiB` vs `64 GiB`), bound train cache LRU (`max_cached_shards=16`), `optimizer.zero_grad(set_to_none=True)` before eval, and `del targets, student, h_map` + `gc.collect()` *before* `torch.cuda.empty_cache()`.

---

## 5. Campaign Progression & Verified Single-RTX 3090 Receipts

| Build | Bitrate | Key Recipe Change | 8K All KLD | 8K Asst KLD | Asst Top-1 | `high_H` Top-1 | TP1 3090 Trunk |
|---|---:|---|---:|---:|---:|---:|---:|
| `V1-WikiText2-PTQ` | `1.78` | Stock WikiText-2 PTQ | — | `0.09536` | — | — | `~20.9 GiB` |
| `V1-Pilot-QAD` (`1M`) | `1.78` | First 1M-tok scale QAD | — | `0.07711` | — | — | `~20.9 GiB` |
| `V5-Overnight-QAD` (`28M`) | `1.78` | Custom 4K PTQ + 2-stage 4K scale QAD | `0.12220` | `0.03543` | `93.98%` | `78.58%` | `20.89 GiB` |
| `V6-PTQ-MCKP` (pre-QAD) | `1.66` | Clean `256x4096` + global MCKP + BF16 bb | `0.15021` | `0.04681` | `93.30%` | `76.99%` | `21.04 GiB` |
| `V6-QAD-BF16BB` | `1.66` | + 1.00-epoch BF16-bb QAD (`21M`, `rtr16`) | `0.09903` | `0.02886` | `94.80%` | `81.57%` | *(BF16 bb)* |
| **`V6-QAD-Serving-5b`** | **`1.66`** | **+ Post-QAD `5.0/5.0` dense/head + RAM `embed`** | **`0.10138`** | **`0.03012`** | **`94.68%`** | **`81.25%`** | **`21.04 GiB`** |

### Verified Downstream Benchmarks on Single RTX 3090 (`24 GiB`, `1M` Context, Flare `ga102-tp1`)
- **`V5-Overnight-QAD` (`1.78 bpw`):**
  - **GPQA Diamond (`198/198`):** **`90.91%` (`180/198`)** (Bio `84.2%`, Chem `89.2%`, Phys `94.2%`)
  - **Estonia (`~136K` ctx, 30 runs):** **`30/30` (`100.0%` PASS)**
  - **LAVD (`48K`-char ledger, 10 runs):** **`10/10` (`100.0%` EXACT)**
  - **Throughput:** **`194.7 tok/s`** decode (`C=1`, MTP-3 `2.98` tok/round), **`2,616–2,770 tok/s`** cold PP through `128K`, `23.46 / 24.00 GiB` VRAM.
- **`V6-QAD-Serving-5b` (`1.66 bpw` MCKP, via `hyperflare-ampere-ada-recipes#6`):**
  - **Estonia (`~136K` ctx, 30 runs):** **`30/30` (`100.0%` PASS)** (avg `1,496` tok vs V5 `1,740`, `0.067s` cached TTFT)
  - **LAVD (`48K`-char ledger, 10 runs):** **`10/10` (`100.0%` EXACT)** (avg `15,513` tok vs V5 `15,768`, `109.8 tok/s` gen)
  - **GPQA Diamond (`198/198`):** **`86.87%` (`172/198`)** (Bio `68.4%`, Chem `86.0%`, Phys `91.9%`; avg `7,728` tok `-10.0%`, `p99` `64,817` `-33.5%`; paired McNemar `p=0.0768` vs V5 `180/198` — rare-expert `1.25 bpw` tail trade-off to address via P0 dead-pair zeroing in V7)
  - **Footprint & Throughput:** `21.68 GiB` GPU (`-0.46 GiB` vs V5) + `1.50 GiB` mapped host BF16 embeddings, **`188,416` pure-VRAM KV tokens** + `811,584` host-RAM KV (`1M` total), **`144.3 tok/s`** warm decode (`C=1`, MTP-3), **`2,080–2,272 tok/s`** cold PP through `145.6K`.

---

## 6. Deployment & Runtime Lessons (24 GiB Single-GPU Engineering)

1. **Keep `embed_tokens` lossless BF16 in pinned host RAM (`mapped_host`, `0.00 GiB` VRAM):** Gathering a few rows per step over PCIe is latency-free, saves `1.50 GiB` VRAM for KV pages and higher dense precision (`5.0/5.0` vs `4.0/3.5`), and avoids embedding quantization damage.
2. **Preserve MTP-3 speculative heads (`2.0 bpw`, `0.81 GiB`):** Verify all `9/9` `mtp_*` config keys and `mtp_bits=2` survive checkpoint export; MTP-3 nearly triples single-user decode throughput on RTX 3090 (`~195 tok/s` in Flare).
3. **HF `config.json` gotcha:** Keep `quantization_config.bits` as an integer (not float) to avoid Hugging Face config parser warnings/failures.
4. **Mixed-rate `1.25 bpw` (`w1=1.0, w2=1.5`) requires `K=1` 1-bit EXL3 MUL1 kernel support:** Stock `flashinfer`/`b12x` only supports `K >= 1.5`; serving global MCKP builds with `1.25 bpw` experts requires self-contained `K=1` MUL1 GEMV/MoE + chunked prefill support on SM80/SM86/SM89.
