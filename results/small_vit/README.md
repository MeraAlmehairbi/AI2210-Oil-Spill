# Small ViT baseline: validation results

For the team-formatted model summary, findings and figures, see [small_vit.md](small_vit.md).

The proposed Small ViT was trained from scratch for five epochs on both SAR channels. The selected epoch 5 checkpoint was re-evaluated on the same validation split on 27 November 2026; the re-evaluation matched the original run. This is a validation result, not an untouched test-set result. The exact team architecture still needs confirmation.

| Metric | Value |
| --- | ---: |
| Accuracy | 58.01% (297 / 512) |
| Macro F1 | 0.5031 |
| Multiclass log loss | 0.8738 |

Confusion matrix, rows actual and columns predicted:

| Actual | Oil | No_oil | Lookalike |
| --- | ---: | ---: | ---: |
| Oil | 183 | 10 | 45 |
| No_oil | 85 | 19 | 33 |
| Lookalike | 39 | 3 | 95 |

Derived from the matrix: oil recall is 76.89% (183/238), oil precision 59.61% (183/307), and no-oil recall 13.87% (19/137). These are per-class validation figures, not test results.

## Run settings

- Training / validation: 2,058 / 512 images from the shared manifest.
- Input: VV and VH, 256 × 256; fixed normalization; no noise filter.
- ViT: 32-pixel patches, embedding 192, six layers, three heads, MLP 768, dropout 0.1.
- Cross entropy, AdamW, learning rate 0.0003, weight decay 0.01, batch size 8, seed 2210.
- Selected by lowest validation log loss. Epoch 4 had 61.33% accuracy, but its checkpoint was overwritten and its log loss was higher.
- Original job 325069 used an NVIDIA RTX 5000 Ada GPU, Python 3.11.4, PyTorch 2.6.0+cu124 and CUDA 12.4.

`validation_history.csv` transcribes the five epoch validation accuracies and log losses as rounded in the 27 November run record. The full-precision history has since been recovered: see [the 325069 results summary](hpc-validation-run-325069.md) and [training curves](baseline-history.svg).

The original model and validation metrics were independently rechecked against the saved checkpoint on 27 November. The evaluation script was subsequently changed to normalize float32 softmax outputs in float64, removing a rounding warning; the reported metrics did not materially change. The checkpoint and raw images are not in this public repository. On 7 December the HPC checkpoint was recovered and re-evaluated in job 355454: [the recheck](recheck-2026-12-07.json) reproduced 297/512 and the same confusion matrix. `validation.json` records the previously checked checkpoint and manifest hashes for later verification.

## Remaining

Three real validation attention-rollout overlays are available: [Oil correctly classified](attention-0.png), [No_oil classified as Lookalike](attention-238.png), and [Lookalike correctly classified](attention-375.png). Additional targeted error examples are [a missed oil image](missed-oil.png) and [a false oil alarm](false-oil-alarm.png); their manifest indices and selection method are in [the case record](attention-error-cases.json). These are selected examples, not a representative sample or a causal explanation.

At the last successful check on 7 December at 12:14 UAE time, two HPC array 355455 variants were running and four were queued. A subsequent check could not reach HPC, so current status and outcomes are unknown. The checkpoint still needs a team-accessible handoff. Compare completed runs on validation, then identify the official held-out test set and evaluate the chosen model once. Integration and a controlled comparison remain. Do not infer experiment outcomes from the baseline.
