| | 1B (bf16 + LoRA) | 3B (NF4 + QLoRA) |
|---|---|---|
| sd of log(π_old/μ), round 0 | 0.345 | 0.337 |
| mean \|log(π_old/μ)\| | 0.144 | 0.108 |
| fraction truncated at C | 0.013 | 0.012 |
| held-out pass@1 base | 0.122 | 0.338 |
| held-out pass@8 base | 0.324 | 0.709 |
| held-out pass@1 dpo-r1 | 0.155 | 0.470 |
| held-out pass@8 dpo-r1 | 0.464 | 0.770 |
| held-out pass@1 pg-r1 | 0.167 | 0.420 |
| held-out pass@8 pg-r1 | 0.382 | 0.739 |
| sampler rollouts/h (A1+A2) | 5297.116 | - |
| peak RSS GB (A1+A2) | 2.208 | - |
