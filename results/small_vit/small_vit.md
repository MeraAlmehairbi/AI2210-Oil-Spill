# Small ViT Baseline Results

## Model
- Architecture: Small Vision Transformer, trained from scratch.
- Input: VV and VH SAR channels, resized to 256 × 256.
- Classes: Oil, No_oil and Lookalike.
- Configuration: 32 × 32 patches, 192-dimensional embedding, 6 transformer blocks, 3 attention heads, MLP dimension 768 and dropout 0.1.
- Training: 5 epochs, batch size 8, AdamW, learning rate 0.0003, weight decay 0.01, seed 2210. The selected checkpoint is epoch 5, chosen by minimum validation log loss.
- Data: 2,058 training and 512 validation images from the shared manifest. This is **not a held-out test result**.

## Validation Results
- Accuracy: **58.01%** (297/512).
- Macro F1-score: **0.5031**; macro precision: **0.5797**; macro recall: **0.5337**.
- Multiclass log loss: **0.8738**.
- Oil precision / recall: **59.61% / 76.89%**. No_oil recall: **13.87%** (19/137).

These are the selected epoch 5 checkpoint's scores from original HPC job 325069, independently rechecked on 7 December 2026. The recheck and full-precision source history are [here](recheck-2026-12-07.json) and [here](small_vit_training_history.json). The manifest and checkpoint hashes are recorded in the recheck.

## Confusion Matrix
See [small_vit_confusion_matrix.png](small_vit_confusion_matrix.png). Rows are actual classes; columns are predictions. Of 137 No_oil images, 85 were predicted Oil and 33 Lookalike. Of 238 actual Oil images, 55 were missed (10 No_oil, 45 Lookalike). Across the 274 non-oil validation images, 124 were incorrectly predicted Oil.

## Training and Validation Curves
See [small_vit_loss.png](small_vit_loss.png) and [small_vit_accuracy.png](small_vit_accuracy.png). Training cross-entropy loss and validation log loss are explicitly distinguished; accuracy is validation-only. Validation log loss fell from 1.119 at epoch 1 to 0.874 at epoch 5. Epoch 4 reached 61.33% validation accuracy, but its log loss was higher and that checkpoint was not retained; it is not the selected checkpoint's accuracy.

## Attention and Misclassifications
Attention rollout shows a coarse visualization of token attention, not proof of why the model made a decision. In the selected validation examples, the brightest overlay lies near the lower-right of a [missed Oil image](missed-oil.png) and near the upper-right of a [No_oil image falsely predicted Oil](false-oil-alarm.png). These are the first examples of each error in manifest order, not a representative sample; the location alone does not establish an error mechanism. See the [attention analysis](../../experiments/attention/README.md) for all five examples and their selection.

## Class Imbalance and Remaining Work
The baseline detects Oil more often than No_oil on this validation set. The implemented standard, weighted and balanced experiments, including reduced-oil training subsets, are intended to test the effect of training distribution and loss weighting; their comparative outcomes cannot be inferred from the baseline. At the last successful HPC check on 7 December at 12:14 UAE time, the full-data standard and weighted runs were running and four variants were queued. A later check could not reach the HPC, so their current status and results are unknown. Compare completed selected checkpoints on the same validation manifest using macro F1, No_oil recall and accuracy, and distinguish reduced-oil stress tests from full-data runs.

The manifest contains no verified held-out test rows. The team's independent test split and its separation from training/validation must be confirmed before a final test evaluation. The reported ResNet result is not a controlled comparison until its split and run provenance are verified. Alaa must review and understand the work and its AI-use disclosure before submission.
