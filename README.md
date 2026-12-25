# Quant Playbooks

Open, empirically verified playbooks, architecture studies, and IEEE-754 FP64 evaluation receipts for sub-2-bit MoE quantization, quantization-aware distillation (QAD), and single-GPU / consumer-VRAM deployment.

Every rule and number in this repository is backed by reproducible experiments and exact FP64 KLD measurements (with TF32 disabled and FP32 `lm_head`). All receipts are sanitized aggregate metrics only — no private paths, credentials, or raw datasets.

## Contents

- **[`PLAYBOOK.md`](PLAYBOOK.md)** — Golden-standard sub-2-bit MoE quantization & QAD playbook (pre-campaign entropy gates, pre-PTQ dead-neuron audit, lossless backbone precision boundaries, split `suh`/`svh` + FP32-master sparse AdamW, 129-bucket chunked KL, MCKP bit allocation, post-QAD dense re-quantization, and 4-view FP64 evaluation gates).
- **[`studies/nemochonk-nano-v5-v6.md`](studies/nemochonk-nano-v5-v6.md)** — Full NemoChonk-Nano-95B-A7B V5 (`1.78 bpw`) -> V6 (`1.66 bpw` MCKP + BF16-backbone QAD + `5.0/5.0` post-QAD dense re-quant: `0.03012` 8K Asst KLD, `-15.0%` vs V5, `81.25%` `high_H` Top-1, `21.04 GiB` TP1 RTX 3090 trunk) receipts and lessons learned.
- **[`studies/dead-pairs-mckp-and-codebooks.md`](studies/dead-pairs-mckp-and-codebooks.md)** — Pre-Hadamard lossless dead-pair zeroing (`+3.75–4.95 dB` SQNR on NemoChonk `L03`, independently verified on teacher weights), layer x orientation sensitivity flip, two-track (`general` vs `code/agentic`) MCKP strategies, and `CPTC-E2M5` vs `mul1` benchmarks.
- **[`receipts/`](receipts/)** — Raw sanitized FP64 evaluation reports and MCKP allocation summaries.

## Related Model Releases

- [`WynnD/NemoChonk-Nano-95B-A7B-Preview-exl3-1.66bpw-QAD`](https://huggingface.co/WynnD/NemoChonk-Nano-95B-A7B-Preview-exl3-1.66bpw-QAD) (V6 TP1 RTX 3090 build)
- [`WynnD/NemoChonk-Nano-95B-A7B-Preview-exl3-1.78bpw-QAD`](https://huggingface.co/WynnD/NemoChonk-Nano-95B-A7B-Preview-exl3-1.78bpw-QAD) (V5 TP1 RTX 3090 baseline)

## Acknowledgments

Built on open community methodology and tooling from [`brandonmusic`](https://huggingface.co/brandonmusic) (LatticeQ), [`turboderp`](https://github.com/turboderp-org/exllamav3) (ExLlamaV3), [`keithdawson`](https://github.com/keithdawson/nemochonk-nano-exl3-study) (dead-pair pre-Hadamard audit & Ergo tiered EXL3 studies), and the Local Inference Lab community.
