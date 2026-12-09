# Small ViT attention analysis

`src/visualize_vit_attention.py` produces a class-token attention-rollout overlay for one validation image using a trusted checkpoint. The overlay averages heads, adds residual connections and combines layers. Attention is a diagnostic, **not proof of causal explanation**.

Example after the checkpoint and images are accessible: `python src/visualize_vit_attention.py --checkpoint PATH_TO_TRUSTED_BEST_PT --index 0 --output attention-example.png`. Load checkpoints only from trusted sources because PyTorch checkpoint deserialization uses pickle.

On 7 December 2026, HPC job 355454 generated real validation-image rollout overlays with the selected baseline checkpoint: [index 0: Oil → Oil](../../results/small_vit/attention-0.png), [index 238: No_oil → Lookalike](../../results/small_vit/attention-238.png), and [index 375: Lookalike → Lookalike](../../results/small_vit/attention-375.png). These first validation examples represent each actual class, not a random or representative sample. Index 238 is a misclassification, but not a false oil alarm. Job 355482 also selected the first error of each category in validation manifest order: [index 2: Oil → Lookalike (missed oil)](../../results/small_vit/missed-oil.png) and [index 239: No_oil → Oil (false oil alarm)](../../results/small_vit/false-oil-alarm.png); [the case record](../../results/small_vit/attention-error-cases.json) identifies the inputs and hashes. In these two examples the brightest overlay areas are near the lower-right and upper-right corners, respectively. These coarse patch-level highlights do not establish that those regions caused the errors, or that the same pattern holds across the dataset.

## Lookalike false-alarm example

The existing false-alarm image is No_oil → Oil, not Lookalike → Oil. To select the first Lookalike → Oil validation example in manifest order, run `python src/select_vit_lookalike_error.py --checkpoint PATH_TO_TRUSTED_BEST_PT --output PRIVATE_CASE_JSON --device cuda` where the original data and checkpoint are accessible. It checks the checkpoint's manifest hash and validation size, records the checkpoint and manifest hashes, and reports the validation index. Use that index with `visualize_vit_attention.py` to create the overlay. If no such case is found it raises an error rather than inventing one. Selection and overlay for this example have not yet been run; synthetic tests are not real-image evidence.

## Selected balanced checkpoint

Validation case 384 is a [Lookalike predicted as Oil](../../results/small_vit/validation_comparison/balanced-lookalike-false-alarm.png), separate from the original `No_oil → Oil` baseline case. Read the [interpretation and provenance](../../results/small_vit/validation_comparison/README.md#selected-model-figures-and-error-example). No test images informed case selection.
