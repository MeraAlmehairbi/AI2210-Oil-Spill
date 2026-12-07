# Small ViT attention analysis

`src/visualize_vit_attention.py` produces a class-token attention-rollout overlay for one validation image using a trusted checkpoint. The overlay averages heads, adds residual connections and combines layers. Attention is a diagnostic, **not proof of causal explanation**.

Example after the checkpoint and images are accessible: `python src/visualize_vit_attention.py --checkpoint PATH_TO_TRUSTED_BEST_PT --index 0 --output attention-example.png`. Load checkpoints only from trusted sources because PyTorch checkpoint deserialization uses pickle.

On 7 December 2026, HPC job 355454 generated real validation-image rollout overlays with the selected baseline checkpoint: [index 0: Oil → Oil](../../results/small_vit/attention-0.png), [index 238: No_oil → Lookalike](../../results/small_vit/attention-238.png), and [index 375: Lookalike → Lookalike](../../results/small_vit/attention-375.png). These first validation examples represent each actual class, not a random or representative sample. Index 238 is a misclassification, but not a false oil alarm. Further analysis should deliberately include missed oil spills and false oil alarms. Do not infer a general pattern or causal explanation from these examples.
