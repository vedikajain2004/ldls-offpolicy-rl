| | 1B (bf16 + LoRA) | 3B (NF4 + QLoRA) |
|---|---|---|
| sd of log(π_old/μ), round 0 | 0.352 | 0.353 |
| mean \|log(π_old/μ)\| | 0.147 | 0.112 |
| fraction truncated at C | 0.014 | 0.013 |
| held-out pass@1 base | 0.125 | 0.336 |
| held-out pass@8 base | 0.285 | 0.711 |
| held-out pass@1 dpo-r1 | 0.253 | 0.353 |
| held-out pass@8 dpo-r1 | 0.497 | 0.708 |
| held-out pass@1 pg-r1 | 0.173 | 0.380 |
| held-out pass@8 pg-r1 | 0.373 | 0.742 |
| sampler rollouts/h (A1+A2) | 4332.246 | - |
| peak RSS GB (A1+A2) | 2.032 | - |
