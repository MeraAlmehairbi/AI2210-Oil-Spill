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

## Class Imbalance and Model Selection
The [six-run comparison](validation_comparison/README.md) uses the same validation manifest as the baseline. Full-data balanced sampling ranked highest on validation macro F1 (**0.5916**, **61.52%** accuracy, **0.8731** log loss); this checkpoint is the selected ViT. The figures above remain labeled as the historical **standard baseline**, not the selected model.

The shared manifest has no test rows. The dataset authors provide a [separate held-out benchmark](https://zenodo.org/records/13761290); no test score is reported on this page. Alaa must review and understand the work and verify the AI-use disclosure before submission.
