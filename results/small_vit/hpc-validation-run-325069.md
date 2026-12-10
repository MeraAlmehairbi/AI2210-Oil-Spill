# Small ViT baseline: recovered HPC run 325069

Source: Alaa's private HPC workspace, run 325069, recovered 7 December 2026. These are the original real-data records, not new experiments. The trusted selected checkpoint SHA-256 is `c9bb39552c6146b3c7f0b7e15059ab8ec8c5ee4cec5b206c9a522f949d531c46`; the train/validation manifest SHA-256 is `5b885573754477fb4aae717afcb611c6b3944461c783522c890ddc04b3da2bf4`.

## Selected checkpoint: validation only

Epoch 5 was selected for lowest validation log loss. It achieved 297/512 correct, **58.0078125% accuracy**, **0.50310498 macro F1**, and **0.87382805 log loss**. These are validation metrics, not a held-out test result.

| Actual class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Oil | 0.5961 | 0.7689 | 0.6716 | 238 |
| No_oil | 0.5938 | 0.1387 | 0.2249 | 137 |
| Lookalike | 0.5491 | 0.6934 | 0.6129 | 137 |

Precision, recall and F1 above were computed from the recorded confusion matrix, whose rows are actual classes and columns are predicted classes:

| Actual / predicted | Oil | No_oil | Lookalike |
|---|---:|---:|---:|
| Oil | 183 | 10 | 45 |
| No_oil | 85 | 19 | 33 |
| Lookalike | 39 | 3 | 95 |

Only 19 of 137 No_oil images were correctly identified. Attention rollout is a diagnostic, not a causal explanation. The ResNet comparison is not controlled until its original data split and settings are verified.

## Original training history

![Training loss, validation log loss, accuracy and macro F1 by epoch](baseline-history.svg)

These full-precision values are from the recovered original `history.json`. Validation log loss is used for model selection. The epoch 4 validation accuracy is higher, but its checkpoint was not retained; do not attribute that result to the selected epoch 5 checkpoint.

| Epoch | Training loss | Validation log loss | Validation accuracy | Validation macro F1 |
|---:|---:|---:|---:|---:|
| 1 | 1.087458435601697 | 1.118967290357876 | 0.26953125 | 0.1462619125176443 |
| 2 | 0.9936450182290999 | 1.0935026380887862 | 0.5234375 | 0.3773950942092535 |
| 3 | 0.947474340076465 | 0.9503809004364651 | 0.560546875 | 0.4791467984267253 |
| 4 | 0.8532339799334635 | 0.9432946499664424 | 0.61328125 | 0.533493674111575 |
| 5 | 0.8513617480229821 | 0.873828048959719 | 0.580078125 | 0.5031049766132972 |

The baseline used seed 2210, 5 epochs, batch size 8, AdamW at 0.0003 and weight decay 0.01, with 2,058 training and 512 validation images. See [the run guide](../../experiments/small_vit.md) and [baseline result card](README.md). The AI assistant prepared this summary from the recovered files and computed the class metrics; no new scores are invented.
