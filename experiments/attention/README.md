# Small ViT attention analysis

`src/visualize_vit_attention.py` produces a class-token attention-rollout overlay for one validation image using a trusted checkpoint. The overlay averages heads, adds residual connections and combines layers. Attention is a diagnostic, **not proof of causal explanation**.

Example after the checkpoint and images are accessible: `python src/visualize_vit_attention.py --checkpoint PATH_TO_TRUSTED_BEST_PT --index 0 --output attention-example.png`. Load checkpoints only from trusted sources because PyTorch checkpoint deserialization uses pickle.

The implementation has synthetic tests, but **no real-image attention maps have been generated in this change**. Once the HPC is available, select and compare correct oil detections, missed oil spills and false oil alarms using the validation predictions; record the chosen cases and avoid claiming a pattern until it is measured.
