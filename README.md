# Student Performance Prediction — Neural Network from Scratch

A complete **Neural Networks course project** implemented in pure Python (`NumPy`, `Pandas`, `Matplotlib`) without heavy black-box frameworks.

## Features
- Multi-Layer Perceptron (`8 -> 32 -> 16 -> 1`, 833 trainable parameters) built completely from scratch in NumPy.
- He weight initialization, ReLU hidden activations, Linear output layer, and L2 regularization (`lambda = 1e-2`).
- Manual analytical backpropagation + mini-batch **Adam optimizer** + **early stopping** (`patience = 30`).
- Automatic Z-score standardization (fit strictly on training data to avoid leakage).
- Evaluation against an Ordinary Least Squares (Linear Regression) baseline (`R^2 = 0.8459` vs `0.6127`).
- 4 publication-quality evaluation plots saved automatically to `plots/`.
- Ready-to-use `predict.py` CLI script (both `--demo` and interactive modes).

## Quick Start

```bash
pip install -r requirements.txt
python student_performance_nn.py
python predict.py --demo
python predict.py
```

## Project Structure
- `student_performance_nn.py` — Full pipeline (data loading/generation, training, evaluation, plotting).
- `predict.py` — Inference script for new students using `model_weights.npz`.
- `dataset.csv` — 1,000-student dataset (auto-generated if deleted).
- `model_weights.npz` — Saved trained weights & scaler statistics.
- `plots/` — Training curves, actual vs. predicted, residuals, and feature correlations.
- `requirements.txt` — Python package requirements.
