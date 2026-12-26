# NemoChonk-Nano-95B Empirical Quantization & QAD Receipts (V5 -> V6)

Verified end-to-end measurements on `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`mrfakename/NemoChonk-Nano-95B-A7B-Preview-HF` MXFP4 teacher, 95.2B total / 6.7B active, 40 fused blocks: 32 GDP + 8 DSA Sparse MQA, 28 MoE layers x 512 experts = 14,336 routed experts, 4 dense FFN layers, 3-stream Wide Residual, MTP-3) targeting TP1 single-RTX 3090 (24 GiB SM86) with 1M native context.

## 1. Architecture & Measured Numerical Properties

- **Parameter split:** 90.19B routed MoE (`94.75%`), 3.39B dense backbone (`3.56%`, 312 linears), 0.805B `lm_head`, 0.805B `embed_tokens`.
- **EXL3 `suh` / `svh` scale asymmetry:** Measured `svh/suh` RMS ratio on real NemoChonk EXL3 weights is **`40.9–61.4x`** (`w1` `46.7x`, `w2` `40.9x`); live QAD Step 1–3 gradient norm ratio was **`58.5x`** (`suh = 2.60`, `svh = 0.044`). Separate LR/clip groups (`suh = 1e-5`, `svh = 2e-4`, per-family `clip = 0.5`) plus row-masked FP32 sparse AdamW and blockwise FP8 E5M2 on `sqrt(v)` eliminated non-finite skips (`0/316` skips).
- **Routing skew (20.97M real tokens, 5.87B total expert hits across 28 MoE layers):** Per-layer `max/min` expert probability mass ratio had median **`1,802x`** (min `325x`), with **5 completely dead (zero-hit) experts** out of 14,336.
- **Exact MXFP4 weight energy:** Dequantizing `experts_w*_weight` (E2M1) + `experts_w*_scale` (UE8M0) matched `modeling_nemochonk.dequantize_mxfp4` to `max_rel_err = 1.92e-16` across all 14,336 experts.

## 2. V6 TP1 RTX 3090 Recipe & Memory Budget

- **Checkpoint:** `WynnD/NemoChonk-Nano-95B-A7B-Preview-exl3-1.66bpw-QAD` (SHA `0c830a43c1e2421c1d6180cb640e5260a3d45698`).
- **MCKP bit allocation (`achieved_bpw = 1.659999`, objective `prob_mass^0.75 * ||W||_F^2`, `L3`/`L37` floor `>= 1.75`):**
  - `1.25 bpw` (`w1=1.0, w2=1.5`): `3,065` experts (`21.38%`)
  - `1.50 bpw` (`w1=1.5, w2=1.5`): `4,854` experts (`33.86%`)
  - `1.75 bpw` (`w1=1.5, w2=2.0`): `594` experts (`4.14%`)
  - `2.00 bpw` (`w1=2.0, w2=2.0`): `5,823` experts (`40.62%`)
  - Boundary layer averages: `L3 = 1.866 bpw`, `L37 = 1.844 bpw`.
- **PTQ calibration:** `256 x 4096` clean real multi-domain (`838,454` active tokens, `0` random vocab noise, `37,255` eval + GPQA shingles excluded); `exl3_ptq_guards(max_scale_ratio=8.0)` caught and rolled back `4` unstable `refit_scales_batch` updates across L3–L37.
- **QAD schedule:** 1.00 exact clean epoch (`10,112 / 10,119` chunks = `20.97M` real tokens, `316` steps = `96` Wave-1 routed+backbone + `220` Wave-2 + routers unfrozen with `rtr16` router margin KL `w_router=0.02, tau=0.25`, `BS=2 x GA=8 x 2 GPUs = 32 samples/step`, `0` skipped steps, `5h 10m` on 2x RTX PRO 6000).
- **Post-QAD serving re-quant:** `64`-seq FP64 Hessians on 313 BF16 dense + `lm_head` linears -> `5.0/5.0 bpw` EXL3 `mul1` (`mean_proxy_err = 0.000202`, `127.6s`, keeping `decay_proj`, `beta_proj`, `A_log`, `dt_bias`, DSA indexers, routers, norms, wide-residual in lossless BF16/FP32).
- **Exact TP1 3090 VRAM trunk:** **`21.036 GiB`** (`17.690` routed 1.66 MCKP + `1.934` dense 5.0 + `0.469` `lm_head` 5.0 + `0.809` MTP-3 2.0 + `0.135` lossless), leaving `2.96 GiB` for Flare KV/runtime, plus `1.500 GiB` lossless BF16 `embed_tokens` in pinned `mapped_host` RAM (`0.00 GiB` VRAM) and `1.190 GiB` 6.0-bpw Pixtral vision.

## 3. Head-to-Head 8K FP64 OOD KLD Results (IEEE-754 FP64, `allow_tf32=False`, FP32 `lm_head`, `dsa_topk=2048` active)

| Candidate | 8K All KLD | `p90` | `p99` | `p99.9` | 8K Asst KLD (Eq / Wtd) | Asst Top-1 | `high_H` KLD | `high_H` Top-1 | `[THINK]` | Answer |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `V5-Overnight-QAD` (`1.78 bpw`, `20.89 GiB`) | `0.12220` | `0.2351` | `2.0621` | `5.3111` | `0.03543` / `0.03473` | `93.98%` | `0.10363` | `78.58%` | `0.03611` | `0.01330` |
| `V6-PTQ-MCKP` (`1.66 bpw`, pre-QAD) | `0.15021` | `0.2359` | `2.8538` | `9.4540` | `0.04681` / `0.04614` | `93.30%` | `0.12983` | `76.99%` | `0.04774` | `0.01682` |
| `V6-QAD-BF16BB` (pre-requant) | `0.09903` | `0.1730` | `1.8072` | `5.0628` | `0.02886` / `0.02823` | `94.80%` | `0.08232` | `81.57%` | `0.02945` | `0.01152` |
| `V6-QAD-Serving-5b` (`1.66 MCKP + 5/5`) | **`0.10138`** (`-17.0%`) | **`0.1789`** | **`1.8243`** | **`5.2071`** | **`0.03012`** / `0.02948` (`-15.0%`) | **`94.68%`** (`+0.70%`) | **`0.08611`** (`-16.9%`) | **`81.25%`** (`+2.67%`) | **`0.03074`** | **`0.01166`** |

Per-domain 8K deltas (`V6-QAD-Serving-5b` vs `V5-Overnight-QAD`):
- `code` Asst KLD: `0.02534 -> 0.01964` (`-22.5%`)
- `reasoning` Asst KLD: `0.02533 -> 0.02127` (`-16.0%`)
- `ds_rollouts` Asst KLD: `0.05562 -> 0.04946` (`-11.1%`)
- `prose` All KLD: `0.16823 -> 0.12314` (`-26.8%`)
- Post-QAD `5.0/5.0` dense + `lm_head` delta: **`+0.00126 nats`** (`0.02886 -> 0.03012`), confirming QFN's `+0.0011..0.0019` empirical law.

## 4. Operational Lessons & Gotchas Learned

- **4K vs 8K comparison trap:** Early assistant tokens (`0–1k`: `0.086`, `1k–2k`: `0.055`) have much higher entropy than deep continuations (`4k–8k`: `0.028`). Always compare live 4K training evals (`V5 = 0.04595` on exact `0–4K` tokens) against 4K baselines, never against 8K headlines (`0.03594`).
- **DDP host RAM budgeting:** Streaming eval shards (`~8 GiB` peak vs `64 GiB` eager), bounding train LRU (`max_cached_shards=16`), and running `optimizer.zero_grad(set_to_none=True)` before eval dropped host RAM from `>80 GiB` to `27 GiB` on 122 GiB hosts.
- **Post-QAD requant VRAM leak:** Always `del targets, student, h_map` and call `gc.collect()` *before* `torch.cuda.empty_cache()` prior to post-export 8K eval, or strong refs in `targets` retain `~6.8 GiB` of BF16 `nn.Linear` modules on GPU.
- **Router hook parity on NemoChonk:** `modeling_nemochonk.py` computes router logits via `F.linear(x_sc.float(), self.gate.weight.float())` rather than `self.gate(x_sc)`; hook `shortcut_moe_pre_norm` when capturing live router statistics.

## 5. Live Single-RTX 3090 (`ga102-tp1`, 24 GiB) Flare Serving & Downstream Benchmarks

Exported and served via `local-inference-lab/hyperflare-ampere-ada-recipes#6` (`--max-concurrency 2 --prefill-chunk-size 1024 --mtp-draft-tokens 3`, `--kv-cache-extend 1M`):
- **Core footprint:** `21.68 GiB` GPU VRAM (`-0.46 GiB` vs V5's `22.14 GiB`) + `1.50 GiB` mapped host BF16 embeddings (`19` CUDA graphs, `26.00 MiB` graph pool, `24.0s` startup).
- **Live KV capacity:** `188,416` pure-VRAM KV tokens + `811,584` host-RAM KV tokens (`1,000,000` total; `23.46 / 24.00 GiB` live `nvidia-smi`).
- **Throughput:** `144.3 tok/s` warm decode (`C=1`, MTP-3); `2,080.0 / 2,243.7 / 2,271.7 / 2,251.3 / 2,137.5 tok/s` cold PP at `4.6K / 18.2K / 36.4K / 72.8K / 145.6K` prompt tokens.
- **Estonia (`~136K` 6-hop chain, 30 runs, `C=2`):** **`30/30` (`100.0%` PASS)** — avg `1,496` tok (vs V5 `1,740`, `-14.0%`), `0.067s` cached TTFT, `94.8 tok/s` gen.
- **LAVD (`48K`-char ledger, 10 runs, `C=2`):** **`10/10` (`100.0%` EXACT)** — avg `15,513` tok (vs V5 `15,768`), `109.8 tok/s` gen, `0` errors.
- **GPQA Diamond (`198/198`, `C=2`):** **`172/198` (`86.87%`)** — Bio `68.4%` (`13/19`), Chem `86.0%` (`80/93`), Phys `91.9%` (`79/86`); avg `7,728` tok (vs V5 `8,583`, `-10.0%`), `p99` `64,817` (vs V5 `97,461`, `-33.5%`); paired McNemar `p = 0.0768` vs V5 (`180/198` `90.91%`, `both_ok=168`, `v5_only=12`, `v6_only=4`, `both_wrong=14`).
- **4-Way GPQA FP64 Root-Cause Ablation (`16` full-prompt GPQA Bio/Chem/Phys items, `30,725` tok, `allow_tf32=False`, live Flare V6 vs PyTorch V6 logprob parity verified first at `98.44%` Top-1 / `0.00194` KL):**

| Stage | GPQA Asst KLD | `p99` | `p99.9` | Top-1 | `high_H` KLD | `high_H` Top-1 | Prompt KLD |
|---|---:|---:|---:|---:|---:|---:|---:|
| `V5-1.78-QAD` (`1.78` uniform) | **`0.08789`** | **`0.834`** | **`2.316`** | `88.71%` | **`0.18041`** | `72.82%` | **`1.1414`** |
| `V6-PTQ-MCKP` (`1.66`, pre-QAD) | `0.15490` | `1.646` | `4.083` | `86.32%` | `0.31386` | `68.62%` | `1.9419` |
| `V6-QAD-BF16BB` (`+ QAD`, pre-5/5) | `0.09821` | `1.031` | `3.063` | **`89.17%`** | `0.20155` | **`74.34%`** | `1.1626` |
| `V6-Serving-5b` (`+ 5/5` re-quant) | `0.10147` | `1.041` | `3.103` | `88.85%` | `0.20815` | `73.53%` | `1.1761` |

- **Key MCKP OOD discovery (CRITICAL):** Stage 3 BF16-backbone QAD cut GPQA KLD by `-36.6%` (`0.15490 -> 0.09821`) and beat V5 on GPQA `high_H` Top-1 (`74.34%` vs `72.82%`), and `5/5` re-quant added only `+0.00326` nats — **the entire GPQA regression originated in Stage 2 PTQ (`0.15490` KLD, `p99.9 = 4.083`)**. Specifically, aggressive traffic-weighted MCKP (`prob_mass^0.75` on our 4-domain corpus) with a `1.25 bpw` (`w1=1.0`, 1-bit) floor cut 4-domain 8K KLD by `-15–27%` (and beat V5 on LiveCodeBench-60 @ 64K: **`52/60 = 86.67%`** vs V5 `49/60 = 81.67%`, Hard `80.56%` vs `69.44%`, LeetCode `95.24%` vs `76.19%`) while starving `3,065` rare/out-of-panel science experts down to 1-bit `w1`, leaving residual `p99.9` tail spikes (`3.103` vs V5 `2.316`) that QAD could not fully erase.

## 6. V7 Resolution (`1.73 bpw` 3-Tier Damped MCKP + Lossless Dead-Pair Zeroing + BF16-BB QAD + `5/5`)

Applying all three lessons cleanly eliminated the GPQA regression while pushing 8K KLD to a new all-time low (`8h 11m` total, reusing Stage 0 cal & Stage 1 21M cache):
- **Zero `1.25 bpw` 1-bit experts (`--min-bpw 1.50`), damped `--prob-power 0.30`, strictly convex `r2_175 = 0.082`:** `0` @ `1.25`, `3,341` (`23.3%`) @ `1.50`, `8,801` (`61.4%`) @ `1.75`, `2,194` (`15.3%`) @ `2.00` (`achieved = 1.7300 bpw`).
- **Keith Dawson's P0 lossless pre-Hadamard dead-pair zeroing:** `1,272,835 / 58,720,256` (`2.168%`) dead neurons across `7,263` experts (`L03 = 379,214 = 18.082%`, `100%` exact MXFP4 match); zeroed `w1[:, dead] = 0.0` pre-PTQ with `apply_out_scales=False`, locked `w1.svh[dead] = 0.0` & `w2.suh[dead] = 0.0` through Stage 2 PTQ, masked QAD grads to `0` across 316 steps, and verified `14,526` tensors / `2,545,670` locked dead entries `== exact 0.0` (`0` violations) after Stage 4 `5/5` re-quant.
- **Stage 5a 8K 4-Domain FP64 Gate (`GATE: PASS`):**
  - **8K Assistant KLD:** **`0.02723`** Eq / **`0.02659`** Wtd (**`-23.2%`** vs V5 `0.03547`, **`-9.6%`** vs V6 `0.03012`; `97.31%` probability retention; Final Answer `0.00993` = `99.01%` retention!)
  - **8K All-Token KLD:** **`0.10001`** (**`-18.1%`** vs V5 `0.12217`; `p90 0.179`, `p99 1.821`, `p99.9 5.117`)
  - **8K Asst Top-1 / `high_H` Top-1:** **`94.81%`** / **`81.64%`** (`+3.05%` vs V5 `78.59%`, `high_H` KLD `0.08067` `-22.2%`)
  - **Per-domain 8K Asst KLD:** `code 0.01850` (`-27.3%`), `reasoning 0.01789` (`-29.5%`), `ds_rollouts 0.04530` (`-18.5%`), `prose All 0.12868` (`-23.5%`); post-QAD `5/5` delta `+0.00133` nats (`0.02590 -> 0.02723`).
- **Stage 5b 24-Item Full-Prompt GPQA Diamond FP64 Gate (`GATE: PASS`, `8 Bio / 8 Chem / 8 Phys`, `34,069` asst tok):**
  - **GPQA ALL_ASST KLD:** **`0.06611`** vs V5 `0.07813` (**`-15.38%`** — a ~31 percentage-point swing from V6's `+15.5%` regression!), **`p99.9` `1.812`** vs V5 `1.883` (`-3.78%`), Asst Top-1 **`91.14%`** vs `90.37%`, `high_H` KLD **`0.15422`** vs `0.18310` (`-15.8%`).
  - **Every science category crushed V5:** Biology `0.08417 -> 0.07349` (`-12.7%`), Chemistry `0.08712 -> 0.06941` (`-20.3%`), Physics `0.05882 -> 0.05277` (`-10.3%`), `v5_only` slice `0.09324 -> 0.08016` (`-14.0%`).
