# Small ViT class-imbalance experiments

As of 7 December 2026, HPC array 355455 has started the full-data standard run; the other five runs are queued. **No completed new experiment results are reported here yet.** Keep the validation manifest unchanged, use the same seed and settings across comparisons, and keep the official test set untouched until final evaluation.

- `--imbalance standard`: original training distribution and ordinary cross entropy.
- `--imbalance weighted`: inverse training-class-frequency weighted cross entropy.
- `--imbalance balanced`: sample with replacement using inverse training-class frequency; ordinary loss.
- `--oil-fraction 0.25`: example controlled training-only reduction of Oil rows (the fraction is an experiment choice, not an observed dataset statistic). Apply the same fraction across the three strategies. The actual retained counts and settings are saved in each run.

Use separate output directories and keep the manifest and shared data unchanged. The baseline training script requires an allocated GPU. Compare accuracy, per-class oil recall and precision, macro F1 and log loss on validation; calculate false alarms from the confusion matrix. A trained checkpoint and the shared images are required. Do not present synthetic tests as experimental results.
