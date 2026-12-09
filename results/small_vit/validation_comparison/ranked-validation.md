# Small ViT validation comparison

Same 512-image validation split; never a held-out test result. Each checkpoint was selected within its run by lowest validation log loss. The selected checkpoints are ranked below by validation macro F1; ties use lower log loss, then run name.

**Final selection: balanced.**

| Rank | Run | Macro F1 | Log loss | Oil recall | False oil alarms | No-oil recall | Accuracy |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | balanced | 0.5916 | 0.8731 | 72.27% | 105/274 (38.32%) | 38.69% | 61.52% |
| 2 | rare-balanced | 0.5794 | 0.8915 | 73.53% | 107/274 (39.05%) | 30.66% | 61.52% |
| 3 | weighted | 0.5631 | 0.8803 | 89.50% | 154/274 (56.20%) | 27.01% | 62.11% |
| 4 | rare-standard | 0.5475 | 0.9987 | 43.28% | 57/274 (20.80%) | 51.82% | 54.69% |
| 5 | rare-weighted | 0.5367 | 0.8838 | 79.83% | 139/274 (50.73%) | 18.25% | 60.16% |
| 6 | standard | 0.5031 | 0.8738 | 76.89% | 124/274 (45.26%) | 13.87% | 58.01% |
| 7 | historical-baseline | 0.5031 | 0.8738 | 76.89% | 124/274 (45.26%) | 13.87% | 58.01% |

False oil alarms are No_oil or Lookalike examples predicted Oil (out of 274 non-oil validation images); per-class counts are in the JSON confusion matrices.

Reduced-oil runs are training-set stress tests; their training distribution differs from the full-data runs. One seed does not establish statistical significance. The official test split must be verified independently before a single final test evaluation.
