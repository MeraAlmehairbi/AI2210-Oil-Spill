# Small ViT class-imbalance experiments

At 12:13 UAE time on 7 December 2026, HPC array 355455 had started the full-data standard and weighted runs; the other four were queued. **No completed new experiment results are reported here yet.** Keep the validation manifest unchanged, use the same seed and settings across comparisons, and keep the official test set untouched until final evaluation.

- `--imbalance standard`: original training distribution and ordinary cross entropy.
- `--imbalance weighted`: inverse training-class-frequency weighted cross entropy.
- `--imbalance balanced`: sample with replacement using inverse training-class frequency; ordinary loss.
- `--oil-fraction 0.25`: example controlled training-only reduction of Oil rows (the fraction is an experiment choice, not an observed dataset statistic). Apply the same fraction across the three strategies. The actual retained counts and settings are saved in each run.

Use separate output directories and keep the manifest and shared data unchanged. The baseline training script requires an allocated GPU. Compare accuracy, per-class oil recall and precision, macro F1 and log loss on validation; calculate false alarms from the confusion matrix. A trained checkpoint and the shared images are required. Do not present synthetic tests as experimental results.

## Comparing completed runs

`src/compare_vit_runs.py` compares the historical baseline and the six run directories. Supply `--baseline-dir`, `--runs-dir`, `--manifest` and `--output-dir`; it checks checkpoint and manifest hashes, common settings, selected epoch history, class supports, and metrics against each confusion matrix. It ranks the selected checkpoints by validation macro F1 and displays no-oil recall and accuracy. Each run selects its checkpoint by lowest validation log loss; between-run F1 ranking uses the same validation set, so a separate untouched test is still essential. Reduced-oil runs are stress tests with different training distributions.

Incomplete or invalid runs are excluded and explicitly marked; the program does not declare a final winner until all six have passed its checks. The comparison job writes files to the private HPC workspace after the array finishes; a person or assistant still needs to verify and publish the resulting metrics.
