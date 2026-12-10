# Small ViT: author benchmark

The final balanced Small ViT checkpoint (epoch 5, chosen across validation run checkpoints by macro F1 before accessing test outcomes) was evaluated once on the dataset authors’ [450-image SAR Oil Spill Classification Benchmark Part III](https://zenodo.org/records/13761290). The initial job stopped before inference because of checkpoint-format metadata; the retry retained weights-only loading with a narrow format allowlist and did not change the checkpoint, input preprocessing, or predictions rule.

| Split | Images | Accuracy | Macro F1 | Oil recall |
|---|---:|---:|---:|---:|
| Project validation | 512 | 61.52% (315/512) | 0.5916 | 72.27% |
| Authors’ held-out test | 450 | 57.56% (259/450) | 0.5708 | 42.00% (63/150) |

Test log loss: 0.9509. Test rows are actual class, columns are predicted class:

| Actual \\ Predicted | Oil | No_oil | Lookalike |
|---|---:|---:|---:|
| Oil | 63 | 6 | 81 |
| No_oil | 65 | 77 | 8 |
| Lookalike | 14 | 17 | 119 |

The most frequent test error was true Oil predicted as Lookalike (81/150). Oil recall was 30.27 percentage points lower than in project validation. The splits may differ in class mix or scene characteristics; this comparison cannot identify the cause of the drop. Use this benchmark for model comparisons only when the models were evaluated on the same held-out set under matched conditions.

The archive MD5 matched the authors’ value. The manifest contains 150 images per class, and SHA-256 comparison found no exact file overlap with the 2,058 training and 512 validation images; this does not establish independence at the scene level. The [aggregate JSON](official-test.json) records release, manifest, and checkpoint fingerprints. No raw images or weights are included.

AI assistance supported evaluation plumbing, checks, and documentation. The figures are measured results, not AI-generated estimates. Read this alongside the project’s AI-use disclosure.

## Reproduction

Install the project’s Python dependencies and `libarchive-c` with system libarchive. Use Python 3.11+, the authors’ original Part III archive, the original project manifest and its image files, and the exact trusted balanced checkpoint whose SHA-256 is recorded in the result. The [evaluator](../../../src/evaluate_official_vit_test.py) takes those paths via `--archive`, `--train-manifest`, `--checkpoint`, and `--output`. Run from the repository root with `python src/evaluate_official_vit_test.py --help` to see the full options. It rejects a differently hashed checkpoint and uses `weights_only=True` with a narrow `TorchVersion` metadata allowlist for the checked checkpoint. The output directory needs space for all staged images.
