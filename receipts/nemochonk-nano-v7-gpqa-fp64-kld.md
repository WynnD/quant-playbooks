# GPQA Diamond Full-Prompt FP64 KLD Gate Report

- Items: `24` (categories: `Biology=8`, `Chemistry=8`, `Physics=8`)
- Max sequence length: `2048` tokens
- Precision: IEEE-754 FP64, TF32 disabled (`allow_tf32=False`), FP32 `lm_head`
- Teacher cache: single-pass FP16 logits in CPU RAM

## Aggregate GPQA KLD (`ALL_ASST` & `ALL_TOKENS`)

| Candidate | **ALL_ASST KLD** | Asst Top-1 | Asst `high_H` KLD | Asst `p90` | Asst `p99` | **Asst `p99.9`** | ALL_TOKENS KLD | All `p99.9` | Asst Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `V5-1.78-QAD` | **0.078131** | 90.37% | 0.183095 | 0.212210 | 0.769978 | **1.883263** | 0.155098 | 5.756817 | 34069 |
| `V7-PTQ-MCKP` | **0.096249** | 89.31% | 0.223220 | 0.265655 | 1.035056 | **2.277215** | 0.217829 | 10.252224 | 34069 |
| `V7-QAD-Serving-5b` | **0.066114** | 91.14% | 0.154218 | 0.178477 | 0.710729 | **1.812065** | 0.137385 | 5.895973 | 34069 |

## Per-Category Breakdown (`ALL_ASST`)

| Candidate | Category | Items | Asst KLD | Asst Top-1 | Asst `p99.9` | All KLD |
|---|---|---:|---:|---:|---:|---:|
| `V5-1.78-QAD` | `Biology` | 8 | 0.084165 | 89.71% | 2.577787 | 0.175288 |
| `V5-1.78-QAD` | `Chemistry` | 8 | 0.087120 | 89.44% | 1.772160 | 0.160446 |
| `V5-1.78-QAD` | `Physics` | 8 | 0.058821 | 92.40% | 1.505743 | 0.122260 |
| `V7-PTQ-MCKP` | `Biology` | 8 | 0.102053 | 88.49% | 2.418626 | 0.241245 |
| `V7-PTQ-MCKP` | `Chemistry` | 8 | 0.102341 | 88.71% | 2.232335 | 0.216266 |
| `V7-PTQ-MCKP` | `Physics` | 8 | 0.081085 | 91.09% | 1.922054 | 0.190071 |
| `V7-QAD-Serving-5b` | `Biology` | 8 | 0.073492 | 90.28% | 2.306889 | 0.158907 |
| `V7-QAD-Serving-5b` | `Chemistry` | 8 | 0.069409 | 90.61% | 1.551282 | 0.134606 |
| `V7-QAD-Serving-5b` | `Physics` | 8 | 0.052772 | 92.88% | 1.547524 | 0.113657 |

## Per-Slice Breakdown (`ALL_ASST`)

| Candidate | Slice | Items | Asst KLD | Asst Top-1 | Asst `p99.9` |
|---|---|---:|---:|---:|---:|
| `V5-1.78-QAD` | `both_right` | 19 | 0.075436 | 90.63% | 1.870320 |
| `V5-1.78-QAD` | `both_wrong` | 2 | 0.074223 | 90.31% | 1.577730 |
| `V5-1.78-QAD` | `v5_only` | 3 | 0.093243 | 89.08% | 2.115122 |
| `V7-PTQ-MCKP` | `both_right` | 19 | 0.091237 | 89.77% | 2.151235 |
| `V7-PTQ-MCKP` | `both_wrong` | 2 | 0.108081 | 88.22% | 1.902820 |
| `V7-PTQ-MCKP` | `v5_only` | 3 | 0.116233 | 87.48% | 2.761447 |
| `V7-QAD-Serving-5b` | `both_right` | 19 | 0.062819 | 91.58% | 1.812000 |
| `V7-QAD-Serving-5b` | `both_wrong` | 2 | 0.071738 | 90.00% | 1.445143 |
| `V7-QAD-Serving-5b` | `v5_only` | 3 | 0.080164 | 89.44% | 1.989472 |

## GPQA FP64 Gate Results

- **GATE: PASS** (`V5-1.78-QAD` -> `V7-QAD-Serving-5b`): ALL_ASST KLD `0.078131` -> `0.066114` (`-15.38%`), p99.9 `1.883263` -> `1.812065` (`-3.78%`)
