# Micro-LLM Factory: results

9 domain-specific decoder-only Transformers (25.0M parameters each), trained from scratch from one config-driven codebase. All numbers below are read from run logs.

## Hardware

NVIDIA GeForce GTX 1080, 8.0 GB

| Batch size | Tokens/s | Peak VRAM (GB) |
|---:|---:|---:|
| 4 | 21,919 | 1.04 |
| 8 | 24,261 | 1.64 |
| 16 | 25,794 | 3.08 |
| 24 | 26,760 | 4.13 |
| 32 | 26,690 | 5.41 |
| 48 | 24,223 | 8.0 |

## Held-out accuracy

Synthetic test examples come from the same generators as training, with exact duplicates removed. They show whether the model learned the task format, not how it performs on real customer documents. Tasks starting with `real_` use public data (see `data/real_sources.py`).

| Run | Task | n | Fully correct | 95% CI | Valid format | Test loss |
|---|---|---:|---:|---|---:|---:|
| dental_clinic_soap | dental_recall | 200 | 100.0% | 98.1% to 100.0% | 100.0% | 0.022 |
| ecom_sku_logs | catalog | 200 | 100.0% | 98.1% to 100.0% | 100.0% | 0.116 |
| ecom_sku_logs | inventory_log | 200 | 100.0% | 98.1% to 100.0% | 100.0% | 0.116 |
| ecom_sku_logs | invoice | 200 | 98.5% | 95.7% to 99.5% | 99.5% | 0.116 |
| ecom_sku_logs__real | real_listing | 200 | 0.0% | 0.0% to 1.9% | 100.0% | 0.685 |
| edu_stem_tutor | add_fractions | 126 | 77.0% | 68.9% to 83.5% | 100.0% | 0.031 |
| edu_stem_tutor | derivative | 184 | 100.0% | 98.0% to 100.0% | 100.0% | 0.031 |
| edu_stem_tutor | linear_equation | 200 | 90.5% | 85.6% to 93.8% | 100.0% | 0.031 |
| edu_stem_tutor | oops_linear | 200 | 97.5% | 94.3% to 98.9% | 99.5% | 0.031 |
| edu_stem_tutor | physics | 182 | 44.0% | 36.9% to 51.2% | 100.0% | 0.031 |
| edu_stem_tutor | quadratic | 3 | 33.3% | 6.1% to 79.2% | 100.0% | 0.031 |
| edu_stem_tutor__real | plain text only | | | | | 4.393 |
| freight_customs_bol | bill_of_lading | 200 | 47.5% | 40.7% to 54.4% | 99.5% | 0.157 |
| freight_customs_bol | manifest_line | 200 | 99.5% | 97.2% to 99.9% | 100.0% | 0.157 |
| freight_customs_bol__real | real_hs_code | 200 | 41.0% | 34.4% to 47.9% | 100.0% | 0.444 |
| industrial_cnc_plc | gcode_check | 200 | 100.0% | 98.1% to 100.0% | 100.0% | 0.010 |
| industrial_cnc_plc | plc_fault | 200 | 100.0% | 98.1% to 100.0% | 100.0% | 0.010 |
| insurance_claims_diff | claim_note | 200 | 89.5% | 84.5% to 93.0% | 100.0% | 0.253 |
| insurance_claims_diff | estimate_diff | 200 | 0.0% | 0.0% to 1.9% | 23.5% | 0.253 |
| sql_schema_copilots | sql_filter | 200 | 100.0% | 98.1% to 100.0% | 100.0% | 0.011 |
| sql_schema_copilots | sql_group | 200 | 100.0% | 98.1% to 100.0% | 100.0% | 0.011 |
| sql_schema_copilots | sql_join | 200 | 100.0% | 98.1% to 100.0% | 100.0% | 0.011 |
| sunny_owl_puzzles | capitals_set | 200 | 69.0% | 62.3% to 75.0% | 99.5% | 0.349 |
| sunny_owl_puzzles | color_grid | 200 | 37.5% | 31.1% to 44.4% | 99.0% | 0.349 |
| sunny_owl_puzzles | grammar_set | 200 | 100.0% | 98.1% to 100.0% | 100.0% | 0.349 |
| sunny_owl_puzzles | math_set | 200 | 40.0% | 33.5% to 46.9% | 99.0% | 0.349 |
| vet_clinic_soap | vet_visit | 200 | 77.0% | 70.7% to 82.3% | 100.0% | 0.058 |

## Scaling study: edu_stem_tutor

18 independent training runs on real data (NVIDIA GeForce GTX 1080): three model sizes, three compute budgets, 2 seed(s) each.

![Validation loss at equal training compute](figures/scaling_study.png)

Fitted power law: loss = a x parameters^b1 x tokens^b2 (OLS on logs, 15 residual degrees of freedom, R^2 = 0.995).

| Exponent | Estimate | 95% CI | p |
|---|---:|---|---:|
| Model size, same number of tokens (b1) | -0.064 | -0.073 to -0.055 | 1e-10 |
| Training tokens (b2) | -0.150 | -0.157 to -0.144 | 5.1e-18 |
| Model size, equal compute (b1 - b2) | +0.086 | +0.080 to +0.092 | 7.6e-15 |

**Smaller models did better at equal compute.**

Mean validation loss by budget:

| Size | 0.25x budget | 0.5x budget | 1x budget |
|---|---:|---:|---:|
| 10M | 5.2924 | 4.7877 | 4.3373 |
| 25M | 5.6465 | 5.0721 | 4.5925 |
| 45M | 6.0363 | 5.3571 | 4.8468 |

Limits: three sizes over a 4x range, short runs, and one learning rate for all sizes. The fit has no term for the loss floor of the data, so don't extrapolate it. Seeds vary initialization and batch order, not the dataset.

## Optimizer ablation: edu_stem_tutor

600 steps each on real data, seed 1337, NVIDIA GeForce GTX 1080. Same starting weights and batches.

![Validation loss by optimizer](figures/vault_optimizers.png)

| Optimizer | Learning rate | Final val loss | Gap to AdamW (95% CI) | Tokens/s | Peak VRAM (GB) | Optimizer state (MB) |
|---|---:|---:|---:|---:|---:|---:|
| Muon | 0.003 | 4.1799 | -0.2646 (-0.2708 to -0.2585) | 25,921 | 4.08 | 107 |
| AdamW (baseline) | 0.0015 | 4.4446 | baseline | 28,566 | 4.47 | 191 |
| Schedule-Free AdamW | 0.003 | 4.5409 | +0.0963 (+0.0936 to +0.0990) | 29,013 | 4.46 | 191 |
| Adafactor | 0.05 | 4.5782 | +0.1337 (+0.1308 to +0.1366) | 28,161 | 4.07 | 0 |
| Lion | 0.0005 | 5.1628 | +0.7183 (+0.7093 to +0.7272) | 28,351 | 4.08 | 95 |

The intervals cover validation-batch noise only, from one training seed. Each optimizer ran at one learning rate, so a small gap may reflect tuning and not the method. Rerun with `--lr` and `--seed` before drawing conclusions.

## Architecture ablation: sunny_owl_puzzles

600 steps each, seed 1337, AdamW at one shared learning rate, NVIDIA GeForce GTX 1080.

![Exact puzzle accuracy by architecture](figures/vault_architectures.png)

| Architecture | Params (M) | Active (M) | Val loss | Gap to baseline (95% CI) | Puzzle accuracy (95% CI) | Tokens/s | Peak VRAM (GB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (6 layers, GQA) | 24.97 | 24.97 | 0.3805 | baseline | 35.5% (32.3% to 38.9%) | 27,652 | 5.01 |
| Latent attention (MLA) | 25.20 | 25.20 | 0.3843 | +0.0037 (+0.0023 to +0.0052) | 35.0% (31.8% to 38.4%) | 27,882 | 5.09 |
| Mixture of experts (top 2 of 4) | 24.98 | 15.25 | 0.3606 | -0.0200 (-0.0215 to -0.0185) | 53.1% (49.7% to 56.6%) | 30,989 | 4.81 |
| Deep-narrow (14 layers) | 25.18 | 25.18 | 0.3662 | -0.0144 (-0.0157 to -0.0131) | 47.4% (43.9% to 50.8%) | 21,051 | 5.74 |
| Cosine attention | 24.97 | 24.97 | 0.3551 | -0.0254 (-0.0269 to -0.0240) | 52.6% (49.2% to 56.1%) | 26,363 | 5.19 |

Accuracy by task:

| Architecture | capitals_set | color_grid | grammar_set | math_set |
|---|---:|---:|---:|---:|
| Baseline (6 layers, GQA) | 75.5% | 14.5% | 30.5% | 21.5% |
| Latent attention (MLA) | 71.0% | 9.5% | 48.5% | 11.0% |
| Mixture of experts (top 2 of 4) | 68.5% | 18.0% | 100.0% | 26.0% |
| Deep-narrow (14 layers) | 69.5% | 16.5% | 77.5% | 26.0% |
| Cosine attention | 67.0% | 17.5% | 99.5% | 26.5% |

MoE expert load in the last batch ranged from 23% to 27% (even load is 25%).

One training seed. Accuracy intervals cover sampling of test puzzles, and loss intervals cover validation-batch noise. Neither covers variation between training runs.

## Vocabulary scaling: edu_stem_tutor

600 steps each on real text, seed 1337, NVIDIA GeForce GTX 1080. Same transformer body in every run.

![Bits per byte by vocabulary size](figures/vault_vocab.png)

| Vocabulary | Params (M) | Bytes per token | Text seen (MB) | Bits per byte | Tokens/s | Text per second (KB) | Minutes | Peak VRAM (GB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 23.40 | 3.39 | 50 | 1.7799 | 28,607 | 97 | 8.59 | 1.52 |
| 8,192 | 24.97 | 3.81 | 56 | 1.7528 | 27,414 | 104 | 8.96 | 1.75 |
| 16,384 | 28.12 | 4.17 | 62 | 1.7287 | 23,680 | 99 | 10.38 | 2.21 |
| 32,768 | 34.41 | 4.45 | 66 | 1.7157 | 19,429 | 86 | 12.65 | 3.37 |

Every run saw the same number of tokens, so bigger vocabularies also saw more text, had more parameters and did more compute. Read the bits per byte together with the minutes. One training seed, so differences of about 0.01 are not meaningful.

## Quantization: int8 and int4

Weights only, groups of 32, NVIDIA GeForce GTX 1080. Sizes include scales and count float weights as float16.

| Niche | Format | Size (MB) | Val loss | Change in loss (95% CI) | Exact accuracy (95% CI) | Tokens/s, one request |
|---|---|---:|---:|---:|---:|---:|
| sunny_owl_puzzles | float16 | 49.9 | 0.3467 | reference | 61.6% (58.2% to 64.9%) | 177 |
| sunny_owl_puzzles | int8 | 26.5 | 0.3467 | -0.0000 (-0.0000 to +0.0000) | 60.8% (57.3% to 64.1%) | 97 |
| sunny_owl_puzzles | int4 | 14.8 | 0.3470 | +0.0003 (+0.0002 to +0.0003) | 60.0% (56.6% to 63.3%) | 80 |
| edu_stem_tutor | float16 | 49.9 | 0.0343 | reference | 82.5% (79.8% to 84.8%) | 179 |
| edu_stem_tutor | int8 | 26.5 | 0.0343 | -0.0000 (-0.0000 to +0.0000) | 82.5% (79.8% to 84.8%) | 99 |
| edu_stem_tutor | int4 | 14.8 | 0.0346 | +0.0003 (+0.0002 to +0.0003) | 82.5% (79.8% to 84.8%) | 79 |
| freight_customs_bol | float16 | 49.9 | 0.1535 | reference | 73.5% (69.0% to 77.6%) | 180 |
| freight_customs_bol | int8 | 26.5 | 0.1535 | +0.0000 (+0.0000 to +0.0000) | 73.5% (69.0% to 77.6%) | 99 |
| freight_customs_bol | int4 | 14.8 | 0.1546 | +0.0011 (+0.0010 to +0.0011) | 72.8% (68.2% to 76.9%) | 79 |

Weights are expanded again on every use, so quantized models are smaller but usually slower here.

## Speculative decoding

10M draft (2 layers), 40 puzzle prompts, one at a time, NVIDIA GeForce GTX 1080.

| Target | Temperature | Guesses (k) | Tokens/s | Speedup | Guesses accepted | Tokens per check | Same text as plain |
|---|---:|---:|---:|---:|---:|---:|---:|
| 25M | 0.0 | plain | 151 | 1.00x | | | |
| 25M | 0.0 | 2 | 216 | 1.43x | 80% | 2.6 | 100% |
| 25M | 0.0 | 4 | 222 | 1.47x | 69% | 3.7 | 100% |
| 25M | 0.0 | 6 | 208 | 1.37x | 58% | 4.5 | 100% |
| 25M | 0.8 | plain | 150 | 1.00x | | | |
| 25M | 0.8 | 2 | 235 | 1.57x | 97% | 2.9 | random |
| 25M | 0.8 | 4 | 271 | 1.81x | 94% | 4.8 | random |
| 25M | 0.8 | 6 | 286 | 1.91x | 92% | 6.5 | random |
| 45M | 0.0 | plain | 150 | 1.00x | | | |
| 45M | 0.0 | 2 | 227 | 1.51x | 88% | 2.8 | 98% |
| 45M | 0.0 | 4 | 243 | 1.62x | 79% | 4.1 | 98% |
| 45M | 0.0 | 6 | 239 | 1.59x | 70% | 5.2 | 98% |
| 45M | 0.8 | plain | 148 | 1.00x | | | |
| 45M | 0.8 | 2 | 234 | 1.58x | 97% | 2.9 | random |
| 45M | 0.8 | 4 | 270 | 1.82x | 95% | 4.8 | random |
| 45M | 0.8 | 6 | 286 | 1.93x | 92% | 6.5 | random |

At temperature 0 the text should be identical. Small differences come from float16 rounding when two tokens are nearly tied.

## GRPO: sunny_owl_puzzles

300 steps, 8 prompts x 8 answers, NVIDIA GeForce GTX 1080. Starts from the supervised model.

![GRPO: sunny_owl_puzzles](figures/vault_grpo_sunny_owl_puzzles.png)

| Task | n | Before (95% CI) | After (95% CI) | Change (95% CI) |
|---|---:|---:|---:|---:|
| math_set | 400 | 43.5% (38.7% to 48.4%) | 69.2% (64.6% to 73.6%) | +25.8% (+19.1% to +32.4%) |

| Check for reward gaming | Before | After |
|---|---:|---:|
| Distinct questions | 71.8% | 46.4% |
| Problems at grade level | 87.6% | 98.1% |

Before and after use the same held-out prompts with fresh samples. One training seed.

## Three-seed replication

Each recipe was trained from random weights with 3 seeds on 1 niches: 250 steps of 12 x 512 tokens, NVIDIA GeForce GTX 1080. These are short runs, far below the full training, so accuracies are low and only the differences matter.

![Accuracy by seed](figures/vault_replication.png)

Accuracy in percentage points against AdamW with a dense model:

| Niche | Recipe | Baseline | Recipe | Difference | 95% CI, t | 95% CI, bootstrap | t test p | after Holm | Wilcoxon p | Cohen's d |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SQL | Muon + mixture of experts | 45.4% | 96.9% | +51.5 | +7.7 to +95.3 | +32.8 to +64.4 | 0.037 | 0.074 | 0.25 | +2.9 |
| SQL | Curriculum + GRPO | 45.4% | 26.9% | -18.5 | -65.0 to +28.0 | -37.8 to -3.1 | 0.23 | 0.23 | 0.25 | -1.0 |

Validation loss, lower is better:

| Niche | Recipe | Baseline | Recipe | Difference | 95% CI, t | t test p | after Holm | Training minutes, baseline and recipe |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SQL | Muon + mixture of experts | 0.0824 | 0.0170 | -0.0654 | -0.1144 to -0.0163 | 0.029 | 0.058 | 0.9, 1.1 |
| SQL | Curriculum + GRPO | 0.0824 | 0.1318 | +0.0495 | +0.0001 to +0.0989 | 0.050 | 0.058 | 0.9, 1.0 |

How to read this:

- With 3 seeds, the smallest p the Wilcoxon test can give is 0.25, even if every seed agrees. It cannot be significant here. It needs at least 6 seeds.
- The t test has 2 degrees of freedom and assumes normal differences, which 3 points cannot show.
- Cohen's d is the mean difference divided by the spread between seeds. With few seeds that spread is badly known, so a huge d is common and means little.
- The bootstrap draws seeds and test items again. With 3 seeds it tends to be too narrow. Trust the t interval more.
- Holm corrects for the number of comparisons.
- Curriculum + GRPO also gets a few GRPO steps on top of the same supervised steps, so it uses more compute. Muon and the mixture of experts were changed together, so their effects are not separated.

## Safety checks on messy documents

The first safety checks could read only tidy layouts, so nearly every messy document went to a person. The new reader first rebuilds the clean document: it finds the fields, repairs one typing mistake in known labels but never in a name or amount, and sets aside small talk made of ordinary words. Every number and word must be accounted for. Then the original checks run, unchanged.

| Passed without a person | Before | After |
|---|---:|---:|
| Real model answers on messy documents, right | 14 of 234 | 209 of 234 (89%) |
| Real model answers on messy documents, wrong | 0 of 66 | 0 of 66 |
| Reference answers on new messy documents, all nine models | 4.1% | 81.6% |
| The same answers with one fact changed | 6 of 35,544 | 0 of 35,544 |
| Documents with an added line that changes the meaning | 0 of 9,000 | 0 of 9,000 |
| Stress tests, wrong answers | 3 of 1,696 | 2 of 1,696 |

If wrong answers were random draws, the rate that passes would be under 0.01% with 95% confidence (the rule of three).
The mess, the changed facts and the added lines are all invented for this test. Real documents will bring kinds of mess that are not in it, and most of those should go to a person.

## Failure-driven repair: freight_customs_bol

The loop tested the Freight Customs BOL model, grouped its 123 failures, made new training examples like them, and fine-tuned for 150 steps with Muon (NVIDIA GeForce GTX 1080). Largest groups: 30 in bill of lading (clean: container); 9 in bill of lading (spacing: various); 6 in manifest line (chatter: format).

| Test, with seeds the loop never saw | n | Before | After | Change in points (95% CI) | McNemar p |
|---|---:|---:|---:|---:|---:|
| Clean documents | 200 | 67.5% | 68.5% | +1.0 (-2.1 to +4.1) | 0.75 |
| Messy documents | 200 | 6.5% | 24.0% | +17.5 (+12.2 to +22.8) | <0.001 |

The final weights are 50% new and 50% original. That mix was chosen on separate tuning documents, because a short fine-tune alone can break what the model could do before.

The new model was kept. Wrong answers that passed the checks: 0 before and 0 after. One training seed.

## Training curves

![dental_clinic_soap validation loss](figures/dental_clinic_soap_loss.png)

![ecom_sku_logs validation loss](figures/ecom_sku_logs_loss.png)

![ecom_sku_logs__real validation loss](figures/ecom_sku_logs__real_loss.png)

![edu_stem_tutor validation loss](figures/edu_stem_tutor_loss.png)

![edu_stem_tutor__real validation loss](figures/edu_stem_tutor__real_loss.png)

![freight_customs_bol validation loss](figures/freight_customs_bol_loss.png)

![freight_customs_bol__real validation loss](figures/freight_customs_bol__real_loss.png)

![industrial_cnc_plc validation loss](figures/industrial_cnc_plc_loss.png)

![insurance_claims_diff validation loss](figures/insurance_claims_diff_loss.png)

![sql_schema_copilots validation loss](figures/sql_schema_copilots_loss.png)

![sunny_owl_puzzles validation loss](figures/sunny_owl_puzzles_loss.png)

![vet_clinic_soap validation loss](figures/vet_clinic_soap_loss.png)
