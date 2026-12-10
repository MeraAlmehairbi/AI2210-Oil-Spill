# AI2210 oil-spill project — Small ViT branch

This branch contains Alaa's Small Vision Transformer contribution for the team project. It is a draft for team review, not a complete project submission. The shared code and data pipeline are from the team repository.

## Small ViT work

The model classifies Oil, No_oil, and Lookalike using the VV and VH SAR channels. The recorded scratch-trained baseline selected at epoch 5 achieved **58.01% accuracy and 0.5031 macro F1 on validation**, not on the held-out test set. See [the Small ViT results](results/small_vit/README.md) for provenance, the confusion matrix, and limitations.

Training, validation, and reproducibility instructions are in [the Small ViT guide](experiments/small_vit.md). Class-weighted, balanced-sampling, and reduced-oil experiments are described in [the imbalance guide](experiments/imbalance/README.md); attention rollout is described in [the attention guide](experiments/attention/README.md). Implemented options are not evidence of completed experiments. The project manifest contains only training and validation rows. The frozen balanced variant was scored separately on the [dataset authors' held-out Part III benchmark](results/small_vit/official_test/).

## AI use — Alaa's Small ViT contribution

Alaa used HeyClicky AI agents built on OpenAI Codex to prepare the Small ViT implementation, training and evaluation code, class-imbalance, attention, and validation-comparison tools, synthetic tests, result summaries, guides, and pull request text. The reported baseline measurements come from an actual HPC run and an independent checkpoint re-evaluation, not AI-generated estimates. Synthetic checks do not measure performance on real images.

Files prepared or edited with this assistance:

- src/models/vit.py, src/train_small_vit.py, src/evaluate_small_vit.py
- src/vit_imbalance.py, src/vit_attention.py, src/visualize_vit_attention.py, src/select_vit_lookalike_error.py, src/compare_vit_runs.py, src/plot_small_vit_results.py
- tests/test_small_vit.py, tests/test_compare_vit_runs.py, tests/test_select_vit_lookalike_error.py
- experiments/small_vit.md, experiments/imbalance/README.md, experiments/attention/README.md
- results/small_vit/README.md, results/small_vit/validation.json, results/small_vit/validation_history.csv, results/small_vit/hpc-validation-run-325069.md, results/small_vit/baseline-history.svg, results/small_vit/recheck-2026-12-07.json, results/small_vit/attention-0.png, results/small_vit/attention-238.png, results/small_vit/attention-375.png, results/small_vit/missed-oil.png, results/small_vit/false-oil-alarm.png, results/small_vit/attention-error-cases.json, results/small_vit/small_vit.md, results/small_vit/small_vit_training_history.json, results/small_vit/small_vit_confusion_matrix.png, results/small_vit/small_vit_loss.png, results/small_vit/small_vit_accuracy.png
- This README and the draft pull request description

For the six-run handoff, OpenAI’s assistant recovered the cluster output, ran the existing comparator, verified the checkpoint hashes and settings, and drafted the validation comparison and documentation updates. `results/small_vit/validation_comparison/` keeps the generated comparison and original machine-produced run records. The measurements are from the actual experiments.

OpenAI’s assistant also ran the existing plotter and case selector to generate the selected balanced checkpoint figures and one validation lookalike example, checked its provenance, and drafted the interpretation in the same results folder and attention guide.

For the separate authors' holdout, OpenAI's assistant prepared and debugged the hash-pinned evaluator, checked the cluster result, and drafted the benchmark report.

The available records do not establish all of Alaa's personal design decisions or whether other tools or people contributed. Alaa must verify the disclosure, read, run, and understand the work before submission; course guidance does not allow AI assistance during the oral exam. This section does not cover teammates' work; the team should add any other disclosures required by the course.
