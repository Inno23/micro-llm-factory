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
