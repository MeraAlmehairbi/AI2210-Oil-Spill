# Small ViT: setup and execution

The baseline code is in `src/models/vit.py`, `src/train_small_vit.py` and `src/evaluate_small_vit.py`. Install PyTorch, NumPy, scikit-learn, SciPy and tifffile in an appropriate Python environment; matplotlib is needed for attention plots, and pytest for tests. The historical run used Python 3.11.4 and PyTorch 2.6.0+cu124 on an NVIDIA GPU.

The repository manifest references `extracted/...` image files relative to the repository root. Place or link the authorized image dataset there without modifying the manifest or committing the data. The official test split is not used by these commands. The baseline training program requires CUDA and checks the expected train/validation sizes and image-name overlap.

For a baseline in a fresh output directory, from the repository root on an allocated GPU:

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python src/train_small_vit.py --output PATH_TO_NEW_RUN --epochs 5 --batch-size 8 --learning-rate 0.0003 --weight-decay 0.01 --seed 2210
```

The run saves `best.pt`, `final.pt`, `history.json` and `results.json` in that directory. The best checkpoint is selected by validation log loss. Never publish or load untrusted checkpoint files: PyTorch pickle deserialization can execute code. To re-evaluate a trusted checkpoint against the matching manifest:

```bash
python src/evaluate_small_vit.py --checkpoint PATH_TO_TRUSTED_BEST_PT --output PATH_TO_EVALUATION_JSON
```

Test without the dataset using `python -m pytest tests/test_small_vit.py`. See `experiments/imbalance/README.md` and `experiments/attention/README.md` for the separate analyses. See the [historical baseline](../results/small_vit/README.md) and [verified six-run comparison](../results/small_vit/validation_comparison/README.md). Raw data and checkpoints are not included.
