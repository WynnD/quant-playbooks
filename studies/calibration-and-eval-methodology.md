# Calibration Corpus Engineering & Objective Quantization Evaluation

Empirical calibration laws, routing-balance diagnostics, and evaluation methodology synthesized from **EidoCal-PTQ v1.1.0** (`eidonix/eidocal-ptq`, D-Rock / Eidonix / LIL), **BVT** (`Blackwell-Vernier-Trellis` pure-PTQ releases), **TrellisMX-2** (`brandonmusic/DeepSeek-V4.1-Flash-1214-TrellisMX-v2-OPD-QAD-Dataset`), and Local Inference Lab community notes (Dec 2026).

---

## 1. PTQ Calibration Corpus Laws (`EidoCal-PTQ v1.1.0`)

### A. Asymmetric Style Saturation Law (`55% raw_text / 20% assistant / 25% agentic_reasoning`)
Separating PTQ calibration into three explicit activation manifolds reveals a **~7× saturation asymmetry** (7-arm style sweep, $E(w) = \text{floor} + A / (1 + k w)$):
- **`assistant`** (on-policy non-reasoning visible chat): half-saturates at **`4.0%`** active tokens ($k = 25.2$).
- **`agentic_reasoning`** (on-policy `<think>` + validated OpenAI `tools_json` / `tool_calls`): half-saturates at **`4.6%`** active tokens ($k = 21.7$).
- **`raw_text`** (unwrapped code, math/science papers, legal statutes, tech docs, structured configs, prose): half-saturates at **`31.4%`** active tokens ($k = 3.18$).

**Empirical PTQ optimum:** **`55% raw_text / 20% assistant / 25% agentic_reasoning`** by active tokens (`mix_E_tok_uniform_55_20_25` general default; `mix_F_tok_steered_ds41_55_20_25` code/technical-steered). Calibration mixes dominated by chat/reasoning traces (`~80%` chat / `~20%` prose) invert this saturation curve and under-cover domain-specialist experts.

### B. Budget by Active Tokens (Never Row Count) + Pre-Encode Routing QC Gate
- **Short-document starvation bug:** Equal-row-count sampling silently collapses short-document domains (e.g. `raw_text/code` fell to `~2.4%` of active tokens on DeepSeek-V4.1-Flash-1214), spiking MoE routing skew `p99/p10` from `19.4×` to `31.4×` and degrading code/OOD KLD by **`+50–70%`**.
- **Fix:** Always budget every `(style, domain)` cell by **active tokens** (`~1.05M`–`2.10M` real tokens), **packing `raw_text`** into dense `seq_len` blocks while leaving **`assistant` and `agentic_reasoning` unpacked** to preserve exact chat-template and reasoning boundaries.
- **Pre-encode routing QC gate (`Gini` and `p99:p10`):** Measure per-layer MoE routing balance *before* launching multi-GPU encoding:
  - Target healthy range: **`p99/p10 <= 22×`** and **`Gini <= 0.42`** (EidoCal `mix_F`: `Gini = 0.4105`, `p99/p10 = 19.34×`, OOD raw-text KLD `0.04335` vs `0.05444` under buggy row-count `mix_B`).
  - **Stop-and-fix threshold:** If `p99/p10 > 25×` or `Gini > 0.44`, fix the calibration token mix before burning GPU hours.
- **Domain steering sensitivity:** Across 8 domains, shifting active token share moves domain KLD at **`-2.58%` per `+1 pp` token share** ($r = -0.850$). `legal` and `math` saturate near `~10%`; `code` and `tech_docs` hit a steep starvation cliff below `~6–8%` raw share; keep `grounded_chat >= 12.5%` when broad chat parity matters.

### C. On-Policy, Longer, and Multi-Turn Traces
- **Zero-duplication prompt base + per-model on-policy sidecars:** Keep the canonical calibration base (`calib.jsonl`, `eval*.jsonl`) prompt-only for `assistant` and `agentic_reasoning`, then generate fresh **on-policy teacher completions** from the exact target model being quantized (`row_id` 1:1 join). This eliminates cross-model control-token translation noise (e.g., DeepSeek DSML → NemoChonk Tekken) and matches the target model's native router distribution.
- **Longer traces & multi-turn loops:** Adding longer reasoning traces (`4K–16K`) and multi-turn tool-use / conversational follow-up trajectories noticeably improves post-quant quality (e.g., `eidonix/eidocal-ptq-traces-glm54` `multiturn/` `tool_loops` and `conv_followups`).
- **Chat-template caveat on NemoChonk:** NemoChonk's `chat_template.jinja` uses `reasoning_effort` (`"none"` vs `"high"`), NOT `enable_thinking` (which is silently ignored). Verify exact rendered prefix parity (`full_ids[:len(prompt_ids)] == prompt_ids`) per target tokenizer.

### D. Hessian & `ReLU²` PTQ Hygiene (Pure PTQ Proof Points)
- **Uncoupled post-activation `H_mid` LDLQ:** Quantize `W1`/`W3` under `H_in`, recompute quantized intermediates `A_q = act(W1_hat X)`, and quantize the **original** `W2` directly under `H_mid = A_q^T A_q + lambda_eff I` (with `eff_rank`-adaptive damping for `eff_rank < 10`) **without** least-squares `W2` weight remapping (remapping lowers in-dist MSE but overfits calibration subspaces on OOD code/prose).
- **Squared-activation (`ReLU²`) `W1` priority:** On `ReLU²` MoE architectures (such as NemoChonk), EidoCal recommends shifting bit budget **toward `W1`** (e.g., `w2_importance_mult = 0.35`) rather than starving `W1` below `W2`.
- **Verified pure-PTQ impact (zero QAD):** On `Qwen4-35B-A3B` (`2.50 bpw` BVT, `6.4×` compression), EidoCal lifted `AIME 24+25` by **`+10.0 pp`** (`75.0% -> 85.0%`) and `GPQA Diamond` by **`+2.0 pp`** (`76.3% -> 78.3%`), matching 8-bit `MXFP8` (`79.84%`, `206/258`) and beating 4-bit `NVFP4` (`79.07%`, `204/258`).

---

## 2. Two-Layer Corpus Architecture: PTQ/Eval + QAD/OPD

No single public dataset covers both standardized PTQ calibration and large-scale multilingual QAD polish today — the cleanest production architecture pairs two complementary layers:

| Layer | Reference / Role | Volume & Domains | Strengths & Gaps |
|---|---|---|---|
| **Layer 1: PTQ Calibration + Sealed KLD Eval** | `eidonix/eidocal-ptq` v1.1.0 (`mix_E` / `mix_F` + per-model on-policy sidecars) | `6,144` calib rows (`~1–2M` active tok packed), `eval_dev_384` (screening) + `eval_confirm_1152` (lineage-disjoint sealed confirm, in-family + OOD-source), 8 domains × 3 styles | Strictly permissive (0% ShareAlike), exhaustively decontaminated against 7-panel benchmarks, apples-to-apples community comparability. **Gap:** English-only (`en`), too small for 20–50M token QAD or multi-turn SWE. |
| **Layer 2: QAD / OPD Polish + Multilingual + MTP Draft** | `brandonmusic` `TrellisMX-v2` / LatticeQ sources (model-agnostic canonical extension) | `25M–124M` unique tokens across `2K/4K/8K/16K` + `~4M` `P_DRAFT` MTP alignment, zero-ShareAlike NVIDIA/Nemotron (agentic, SWE, terminal, math, science, code, chat/IF, legal, safety, longctx) + multilingual (`zh`, `ja`, `de`, `fr`, `es`, `cs`) | Covers long-horizon QAD polish, multi-turn SWE, rare STEM/multilingual tail experts, and MTP draft alignment. Must be strictly 13-gram/16-word decontaminated against Layer 1 `eval.jsonl` and all downstream benchmarks. |

---

## 3. Objective Quantization Evaluation: Reliable Indicators & Open Problem

Community experience across **PTQ + QAD polish** (`BVT`, `TrellisMX-2`, `EXL3 + QAD`, `LatticeQ`) converges on two realities:

1. **There is still no single consolidated metric that reliably says "Quant A > Quant B" across all workloads.** A single aggregate KLD number can hide severe task regressions (e.g., NemoChonk V6 cut 4-domain 8K Asst KLD by `-15.0%` to `0.0301` while dropping GPQA Diamond from `90.91% -> 86.87%` due to 3,065 cold science experts starved to `1.25 bpw`).
2. **The most reliable indicator bundle today combines six orthogonal views:**
   - **Tool-call accuracy:** Strict JSON schema validity + exact function name and argument correctness under live serving (`Gate B` / tool-calling evals).
   - **Top-1 token agreement:** Especially stratified on high-entropy decision/fork tokens (`H >= 1.0 nats`).
   - **Three-view KLD triad (never just one):**
     1. **On-policy KLD** (teacher-generated trajectories matching the model's own output distribution)
     2. **Assistant-span KLD** (equal-domain + `high_H` stratified + `p99` / `p99.9` tails)
     3. **OOD raw-text KLD** (unwrapped held-out sources never seen in calibration — catches calibration subspace overfitting and cold-expert starvation)
   - **Original (unquantized) MTP head mean acceptance rate (drafter-as-probe):** Evaluating the **original unquantized MTP drafter** against the quantized target model acts as an independent live-generation fidelity probe (since the original drafter was trained against the unquantized teacher distribution). Higher mean acceptance indicates router expert selection and expert outputs remain close to the full-precision model without heavy distortion (D-Rock / LIL empirical observation).
   - **Routing balance diagnostics (`Gini` and `p99:p10`):** Early warning against calibration/MCKP polling bias before training or serving.
   - **Lineage-disjoint dev vs. sealed confirm + downstream panel:** Screen recipes on `eval_dev_384`, confirm once on `eval_confirm_1152`, and verify end-to-end on frozen downstream suites (e.g., EidoCal's 7-panel `2,258`-item suite: `GPQA Diamond`, `MMLU-Pro 500`, `MATH-500`, `AIME 24+25`, `IFBench`, `AA-LCR`, `AA-Omniscience` with paired bootstrap CIs, plus live prefill-vs-decode `Gate 5A` and concurrent `C=8` long-context needles).

### Open Research Tracking Item (Share Back with LIL / D-Rock)
Across NemoChonk V5 → V6 → V7 → V8 (and future models), record every checkpoint's full vector:
`(ood_raw_kld, on_policy_kld, asst_kld, high_H_kld, high_H_top1, p99_9_tail, tool_call_acc, mtp_mean_accept, cal_gini, cal_p99_p10)` alongside downstream pass rates (`GPQA Diamond`, `LiveCodeBench`, `Estonia`, `LAVD`) to identify which metric or lightweight composite best predicts real downstream regressions and share empirical findings back with the community.
