# Small ViT: imbalance results and model selection

The six planned runs in HPC array `355455` finished. We verified the selected checkpoint hashes, train/validation manifest, common configuration, epoch histories, and confusion-matrix metrics with the corrected comparison script. See the [full ranking](ranked-validation.md), [machine-readable results](ranked-validation.json), and [per-run results and histories](runs/).

## Findings on the 512-image validation split

- **Balanced sampling, full training data** gave the highest macro F1 (**0.5916** vs **0.5031** standard), 61.52% accuracy (315/512), and 0.8731 log loss. It cut false oil alarms from 124 to 105 out of 274 non-oil images and improved No_oil recall from 13.87% to 38.69%. The trade-off was lower Oil recall (72.27% vs 76.89%).
- **Class-weighted loss, full training data** had the highest accuracy (62.11%) and caught more spills (89.50% Oil recall) but flagged 154/274 non-oil images as oil. We selected by macro F1, not accuracy or Oil recall alone.
- **Reduced-oil training stress test:** we retained 240 of the 962 Oil training examples while keeping all 1,096 non-oil examples and exactly the same validation set. Under that setup, balanced sampling reached 0.5794 macro F1 vs 0.5475 for standard and 0.5367 for class weighting. The rare-standard run missed more than half of actual oil spills (43.28% Oil recall).

Each run trained the same scratch model for five epochs with seed 2210. Within a run, the selected checkpoint was the epoch with lowest validation log loss; across runs, we ranked those checkpoints by validation macro F1. The historical baseline and the new standard run agree to the reported precision. These are single-seed results, not a reliability estimate or a matched test comparison with other models. The checkpoints and source images are not included in this public repository.

Held-out status: the dataset authors publish a [separate 450-image benchmark](https://zenodo.org/records/13761290). The shared GitHub manifest contains train/validation rows only; the validation numbers above must never be presented as official test scores.

## Selected model figures and error example

- [Validation confusion matrix](balanced_figures/small_vit_confusion_matrix.png)
- [Training loss and validation log loss](balanced_figures/small_vit_loss.png)
- [Validation accuracy by epoch](balanced_figures/small_vit_accuracy.png)
- [Lookalike predicted as Oil](balanced-lookalike-false-alarm.png), with [selection and checkpoint provenance](lookalike-false-alarm.json).

The selected example is the first Lookalike predicted Oil in validation-manifest order (index 384). The strongest overlay patch lies along a narrow bright streak near the upper center, with some attention also near the bottom edge. The crop-level classification is wrong. The overlay highlights attention routed through tokens; it does not show that the streak caused the decision or establish a general error pattern. The selected balanced checkpoint misclassified 30 of 137 Lookalike examples as Oil.

SAR imagery: Trujillo-Acatitla, Tuxpan-Vargas, Ovando-Vázquez and Monterrubio-Martínez, [Sentinel-1 SAR Oil Spill dataset, Part II](https://doi.org/10.5281/zenodo.8253899), CC BY 4.0. This figure resizes the VV image and adds a computed attention overlay.
