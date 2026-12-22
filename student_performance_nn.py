"""
Student Performance Prediction using a Neural Network from Scratch (NumPy)
--------------------------------------------------------------------------
Course Project: Neural Networks
Architecture:   Input (8) -> Dense(32, ReLU) -> Dense(16, ReLU) -> Output(1, Linear)
Loss Function:  Mean Squared Error (MSE) + L2 Regularization
Optimizer:      Adam (with mini-batch training and early stopping)
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
DATA_PATH = "dataset.csv"
WEIGHTS_PATH = "model_weights.npz"
PLOTS_DIR = "plots"

FEATURE_COLS = [
    "study_hours_per_week",
    "attendance_rate",
    "previous_gpa",
    "assignments_completed",
    "sleep_hours_per_day",
    "midterm_score",
    "extracurricular_hours",
    "tutoring_sessions",
]
TARGET_COL = "final_score"
PASS_THRESHOLD = 60.0

# Visual palette (calm, harmonious, high-contrast academic style)
NAVY = "#1B365D"
TEAL = "#2A7B76"
AMBER = "#C87D28"
CORAL = "#B84A44"
SLATE = "#5C6B7A"
GRID = "#E2E8F0"


# ---------------------------------------------------------------------------
# 1. Dataset Generation (used if dataset.csv does not already exist)
# ---------------------------------------------------------------------------
def generate_student_dataset(n_samples: int = 1000, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Create a realistic synthetic dataset for student performance prediction."""
    rng = np.random.default_rng(seed)

    study_hours = np.clip(rng.normal(13.0, 6.0, n_samples), 1.0, 30.0)
    attendance = np.clip(rng.normal(76.0, 14.0, n_samples), 40.0, 100.0)
    prev_gpa = np.clip(rng.normal(2.75, 0.68, n_samples), 1.0, 4.0)
    assignments = np.clip(0.55 * attendance + rng.normal(28.0, 14.0, n_samples), 0.0, 100.0)
    sleep_hours = np.clip(rng.normal(6.8, 1.35, n_samples), 4.0, 10.0)
    midterm = np.clip(
        18.0 + 0.90 * study_hours + 0.22 * attendance + 6.5 * prev_gpa
        + 0.11 * assignments + rng.normal(0.0, 8.5, n_samples),
        20.0, 100.0
    )
    extracurricular = np.clip(rng.gamma(2.2, 2.2, n_samples), 0.0, 15.0)
    tutoring = np.clip(rng.poisson(1.6, n_samples), 0, 8)

    # Realistic non-linear effects (why a Neural Network outperforms linear regression)
    sleep_effect = -2.2 * (sleep_hours - 7.4) ** 2 + 4.0
    study_diminishing = 8.0 * np.log1p(study_hours * 0.40)
    interaction = 0.025 * (midterm - 62.0) * (study_hours - 13.0)
    burnout_excess = np.maximum(extracurricular - 8.0, 0.0)
    burnout_penalty = -1.6 * (burnout_excess ** 1.35)

    final_score = (
        -2.5
        + 0.42 * midterm
        + 0.13 * attendance
        + 0.10 * assignments
        + 3.6 * prev_gpa
        + 0.85 * study_diminishing
        + sleep_effect
        + 1.15 * tutoring
        + interaction
        + burnout_penalty
        + rng.normal(0.0, 3.5, n_samples)
    )
    final_score = np.clip(final_score, 15.0, 100.0)

    df = pd.DataFrame({
        "study_hours_per_week": np.round(study_hours, 1),
        "attendance_rate": np.round(attendance, 1),
        "previous_gpa": np.round(prev_gpa, 2),
        "assignments_completed": np.round(assignments, 1),
        "sleep_hours_per_day": np.round(sleep_hours, 1),
        "midterm_score": np.round(midterm, 1),
        "extracurricular_hours": np.round(extracurricular, 1),
        "tutoring_sessions": tutoring.astype(int),
        "final_score": np.round(final_score, 1),
    })
    return df


def load_or_create_dataset(path: str = DATA_PATH) -> pd.DataFrame:
    if os.path.exists(path):
        print(f"[INFO] Loading existing dataset from '{path}'...")
        return pd.read_csv(path)
    print(f"[INFO] Generating realistic dataset ({path}, 1000 students)...")
    df = generate_student_dataset(n_samples=1000, seed=RANDOM_SEED)
    df.to_csv(path, index=False)
    return df


# ---------------------------------------------------------------------------
# 2. Preprocessing: Train / Validation / Test Split + Z-score Standardization
# ---------------------------------------------------------------------------
def split_and_standardize(df: pd.DataFrame, seed: int = RANDOM_SEED):
    X = df[FEATURE_COLS].values.astype(np.float64)
    y = df[TARGET_COL].values.astype(np.float64).reshape(-1, 1)

    n = len(X)
    rng = np.random.default_rng(seed)
    indices = rng.permutation(n)

    n_train = int(0.70 * n)
    n_val = int(0.15 * n)

    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    # Fit scaler ONLY on training data to avoid data leakage
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0) + 1e-8

    X_train_s = (X_train - mean) / std
    X_val_s = (X_val - mean) / std
    X_test_s = (X_test - mean) / std

    return (
        X_train_s, y_train,
        X_val_s, y_val,
        X_test_s, y_test,
        mean, std,
    )


# ---------------------------------------------------------------------------
# 3. Neural Network (MLP) Built from Scratch in NumPy
# ---------------------------------------------------------------------------
class StudentPerformanceMLP:
    """Multi-Layer Perceptron for Regression with ReLU hidden layers & Adam."""

    def __init__(
        self,
        layer_sizes: list,
        learning_rate: float = 0.005,
        l2_reg: float = 1e-2,
        seed: int = RANDOM_SEED,
    ):
        self.layer_sizes = layer_sizes
        self.lr = learning_rate
        self.l2_reg = l2_reg
        self.rng = np.random.default_rng(seed)
        self.num_layers = len(layer_sizes) - 1

        # He Initialization for ReLU layers
        self.weights = {}
        self.biases = {}
        # Adam moment estimates
        self.m_w, self.v_w = {}, {}
        self.m_b, self.v_b = {}, {}
        self.t = 0

        for i in range(1, len(layer_sizes)):
            n_in, n_out = layer_sizes[i - 1], layer_sizes[i]
            scale = np.sqrt(2.0 / n_in)
            self.weights[i] = self.rng.normal(0.0, scale, size=(n_in, n_out))
            self.biases[i] = np.zeros((1, n_out))
            self.m_w[i] = np.zeros_like(self.weights[i])
            self.v_w[i] = np.zeros_like(self.weights[i])
            self.m_b[i] = np.zeros_like(self.biases[i])
            self.v_b[i] = np.zeros_like(self.biases[i])

    @staticmethod
    def relu(z):
        return np.maximum(0.0, z)

    @staticmethod
    def relu_derivative(z):
        return (z > 0.0).astype(np.float64)

    def parameter_count(self) -> int:
        return sum(w.size + b.size for w, b in zip(self.weights.values(), self.biases.values()))

    def forward(self, X: np.ndarray):
        """Forward propagation through all layers, caching intermediates."""
        cache = {"A0": X}
        A = X
        for i in range(1, self.num_layers + 1):
            Z = A @ self.weights[i] + self.biases[i]
            if i < self.num_layers:
                A = self.relu(Z)  # Hidden layers: ReLU
            else:
                A = Z             # Output layer: Linear (for regression)
            cache[f"Z{i}"] = Z
            cache[f"A{i}"] = A
        return A, cache

    def compute_loss(self, y_true: np.ndarray, y_pred: np.ndarray, include_l2: bool = True) -> float:
        mse = float(np.mean((y_pred - y_true) ** 2))
        if not include_l2:
            return mse
        l2_term = 0.5 * self.l2_reg * sum(np.sum(w ** 2) for w in self.weights.values()) / len(y_true)
        return mse + float(l2_term)

    def backward(self, y_true: np.ndarray, cache: dict):
        """Analytical backpropagation using the chain rule."""
        m = y_true.shape[0]
        grads_w, grads_b = {}, {}

        # Derivative of MSE w.r.t. final linear output Z_L
        dZ = (2.0 / m) * (cache[f"A{self.num_layers}"] - y_true)

        for i in reversed(range(1, self.num_layers + 1)):
            A_prev = cache[f"A{i - 1}"]
            grads_w[i] = (A_prev.T @ dZ) + (self.l2_reg / m) * self.weights[i]
            grads_b[i] = np.sum(dZ, axis=0, keepdims=True)
            if i > 1:
                dA_prev = dZ @ self.weights[i].T
                dZ = dA_prev * self.relu_derivative(cache[f"Z{i - 1}"])

        return grads_w, grads_b

    def adam_step(self, grads_w: dict, grads_b: dict, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        """Update weights and biases using the Adam optimizer."""
        self.t += 1
        for i in range(1, self.num_layers + 1):
            # Weights
            self.m_w[i] = beta1 * self.m_w[i] + (1.0 - beta1) * grads_w[i]
            self.v_w[i] = beta2 * self.v_w[i] + (1.0 - beta2) * (grads_w[i] ** 2)
            m_hat = self.m_w[i] / (1.0 - beta1 ** self.t)
            v_hat = self.v_w[i] / (1.0 - beta2 ** self.t)
            self.weights[i] -= self.lr * m_hat / (np.sqrt(v_hat) + eps)

            # Biases
            self.m_b[i] = beta1 * self.m_b[i] + (1.0 - beta1) * grads_b[i]
            self.v_b[i] = beta2 * self.v_b[i] + (1.0 - beta2) * (grads_b[i] ** 2)
            m_hat_b = self.m_b[i] / (1.0 - beta1 ** self.t)
            v_hat_b = self.v_b[i] / (1.0 - beta2 ** self.t)
            self.biases[i] -= self.lr * m_hat_b / (np.sqrt(v_hat_b) + eps)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 300,
        batch_size: int = 32,
        patience: int = 30,
    ):
        """Train with mini-batch Adam and early stopping on validation MSE."""
        history = {"train_loss": [], "val_loss": []}
        best_val_loss = float("inf")
        best_epoch = 0
        best_weights = None
        best_biases = None
        wait = 0
        n = len(X_train)

        for epoch in range(1, epochs + 1):
            perm = self.rng.permutation(n)
            X_shuffled = X_train[perm]
            y_shuffled = y_train[perm]

            for start in range(0, n, batch_size):
                Xb = X_shuffled[start:start + batch_size]
                yb = y_shuffled[start:start + batch_size]
                _, cache = self.forward(Xb)
                gw, gb = self.backward(yb, cache)
                self.adam_step(gw, gb)

            train_pred, _ = self.forward(X_train)
            val_pred, _ = self.forward(X_val)
            train_loss = self.compute_loss(y_train, train_pred, include_l2=False)
            val_loss = self.compute_loss(y_val, val_pred, include_l2=False)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)

            if val_loss < best_val_loss - 1e-4:
                best_val_loss = val_loss
                best_epoch = epoch
                best_weights = {k: v.copy() for k, v in self.weights.items()}
                best_biases = {k: v.copy() for k, v in self.biases.items()}
                wait = 0
            else:
                wait += 1

            if epoch == 1 or epoch % 25 == 0:
                print(
                    f"Epoch {epoch:3d}/{epochs} | "
                    f"Train MSE: {train_loss:6.2f} (RMSE {np.sqrt(train_loss):4.2f}) | "
                    f"Val MSE: {val_loss:6.2f} (RMSE {np.sqrt(val_loss):4.2f})"
                )

            if wait >= patience:
                print(f"[EARLY STOP] Stopped at epoch {epoch} (best epoch: {best_epoch}, best Val MSE: {best_val_loss:.2f})")
                break

        # Restore best model weights
        self.weights = best_weights
        self.biases = best_biases
        return history, best_epoch

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds, _ = self.forward(X)
        return np.clip(preds, 0.0, 100.0)

    def save(self, path: str, mean: np.ndarray, std: np.ndarray):
        payload = {
            "layer_sizes": np.array(self.layer_sizes),
            "mean": mean,
            "std": std,
        }
        for i in range(1, self.num_layers + 1):
            payload[f"W{i}"] = self.weights[i]
            payload[f"b{i}"] = self.biases[i]
        np.savez(path, **payload)


# ---------------------------------------------------------------------------
# 4. Evaluation Metrics & Baseline Comparison
# ---------------------------------------------------------------------------
def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray):
    yt = y_true.ravel()
    yp = y_pred.ravel()

    errors = yp - yt
    mae = float(np.mean(np.abs(errors)))
    mse = float(np.mean(errors ** 2))
    rmse = float(np.sqrt(mse))
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = 1.0 - ss_res / ss_tot

    # Derived Pass/Fail classification metrics
    yt_cls = (yt >= PASS_THRESHOLD).astype(int)
    yp_cls = (yp >= PASS_THRESHOLD).astype(int)
    tp = int(np.sum((yt_cls == 1) & (yp_cls == 1)))
    tn = int(np.sum((yt_cls == 0) & (yp_cls == 0)))
    fp = int(np.sum((yt_cls == 0) & (yp_cls == 1)))
    fn = int(np.sum((yt_cls == 1) & (yp_cls == 0)))

    acc = (tp + tn) / len(yt_cls)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {
        "mae": mae, "mse": mse, "rmse": rmse, "r2": r2,
        "acc": acc, "precision": precision, "recall": recall, "f1": f1,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def linear_regression_baseline(X_train, y_train, X_test):
    """Ordinary Least Squares via closed-form Normal Equation for comparison."""
    Xb_tr = np.hstack([np.ones((len(X_train), 1)), X_train])
    Xb_te = np.hstack([np.ones((len(X_test), 1)), X_test])
    theta, _, _, _ = np.linalg.lstsq(Xb_tr, y_train, rcond=None)
    return np.clip(Xb_te @ theta, 0.0, 100.0)


# ---------------------------------------------------------------------------
# 5. Visualization (Clean Academic Matplotlib Plots)
# ---------------------------------------------------------------------------
def generate_plots(df, history, best_epoch, y_test, y_pred, output_dir: str = PLOTS_DIR):
    os.makedirs(output_dir, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    # Plot 1: Training vs Validation Loss
    fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=220)
    epochs_range = np.arange(1, len(history["train_loss"]) + 1)
    ax.plot(epochs_range, history["train_loss"], color=NAVY, linewidth=2.0, label="Training MSE")
    ax.plot(epochs_range, history["val_loss"], color=TEAL, linewidth=2.0, linestyle="--", label="Validation MSE")
    ax.axvline(best_epoch, color=AMBER, linestyle=":", linewidth=1.6, label=f"Best Epoch ({best_epoch})")
    ax.set_title("Training & Validation Loss Curve (MSE)", fontsize=12, fontweight="bold", color=NAVY, pad=10)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean Squared Error (MSE)")
    ax.set_ylim(bottom=0, top=min(max(history["val_loss"][5:]) * 1.4, 300))
    ax.legend(frameon=True, facecolor="white", edgecolor=GRID)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "01_training_curves.png"), bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Actual vs Predicted
    yt = y_test.ravel()
    yp = y_pred.ravel()
    r2 = 1.0 - np.sum((yt - yp) ** 2) / np.sum((yt - yt.mean()) ** 2)

    fig, ax = plt.subplots(figsize=(6.8, 4.0), dpi=220)
    ax.scatter(yt, yp, color=TEAL, alpha=0.68, edgecolors=NAVY, linewidths=0.4, s=40, label="Test Students (n=150)")
    lims = [min(yt.min(), yp.min()) - 3, max(yt.max(), yp.max()) + 3]
    ax.plot(lims, lims, color=CORAL, linewidth=1.8, linestyle="--", label="Ideal Prediction (y = x)")
    ax.set_title(f"Actual vs. Predicted Final Scores (Test R² = {r2:.3f})", fontsize=12, fontweight="bold", color=NAVY, pad=10)
    ax.set_xlabel("Actual Final Score")
    ax.set_ylabel("Predicted Final Score")
    ax.legend(frameon=True, facecolor="white", edgecolor=GRID, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "02_actual_vs_predicted.png"), bbox_inches="tight")
    plt.close(fig)

    # Plot 3: Residuals Distribution
    residuals = yp - yt
    fig, ax = plt.subplots(figsize=(6.8, 3.6), dpi=220)
    ax.hist(residuals, bins=22, color=NAVY, alpha=0.80, edgecolor="white", linewidth=0.8)
    ax.axvline(0, color=CORAL, linestyle="--", linewidth=1.8, label="Zero Error")
    ax.axvline(residuals.mean(), color=AMBER, linestyle="-", linewidth=1.6, label=f"Mean Error ({residuals.mean():+.2f})")
    ax.set_title("Test Set Prediction Error Distribution (Residuals)", fontsize=12, fontweight="bold", color=NAVY, pad=10)
    ax.set_xlabel("Prediction Error (Predicted - Actual)")
    ax.set_ylabel("Number of Students")
    ax.legend(frameon=True, facecolor="white", edgecolor=GRID)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "03_residuals_distribution.png"), bbox_inches="tight")
    plt.close(fig)

    # Plot 4: Feature Correlation with Final Score
    corrs = df[FEATURE_COLS].corrwith(df[TARGET_COL]).sort_values()
    labels = [c.replace("_", " ").title() for c in corrs.index]
    colors = [CORAL if v < 0 else TEAL for v in corrs.values]

    fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=220)
    bars = ax.barh(labels, corrs.values, color=colors, edgecolor="none", height=0.62)
    ax.axvline(0, color=SLATE, linewidth=1.0)
    ax.set_xlim(-0.35, 1.0)
    for bar, val in zip(bars, corrs.values):
        offset = 0.02 if val >= 0 else -0.02
        ha = "left" if val >= 0 else "right"
        ax.text(val + offset, bar.get_y() + bar.get_height() / 2, f"{val:+.2f}",
                va="center", ha=ha, fontsize=9, fontweight="bold", color=NAVY)
    ax.set_title("Feature Correlation with Final Exam Score", fontsize=12, fontweight="bold", color=NAVY, pad=10)
    ax.set_xlabel("Pearson Correlation Coefficient (r)")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "04_feature_correlation.png"), bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def main():
    print("=" * 64)
    print("  STUDENT PERFORMANCE PREDICTION - NEURAL NETWORK (FROM SCRATCH)")
    print("=" * 64)

    # 1. Load or create dataset
    df = load_or_create_dataset(DATA_PATH)
    pass_rate = (df[TARGET_COL] >= PASS_THRESHOLD).mean() * 100
    print(f"[INFO] Dataset shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(
        f"[INFO] Final score range: {df[TARGET_COL].min():.1f} - {df[TARGET_COL].max():.1f} "
        f"(mean: {df[TARGET_COL].mean():.2f}, pass rate: {pass_rate:.1f}%)"
    )

    # 2. Split & standardize
    X_train, y_train, X_val, y_val, X_test, y_test, mean, std = split_and_standardize(df)
    print(f"[INFO] Split sizes -> Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    # 3. Initialize model
    architecture = [len(FEATURE_COLS), 32, 16, 1]
    model = StudentPerformanceMLP(
        layer_sizes=architecture,
        learning_rate=0.005,
        l2_reg=1e-2,
        seed=RANDOM_SEED,
    )
    print(f"[INFO] Architecture: {architecture} | Trainable parameters: {model.parameter_count()}")
    print("-" * 64)

    # 4. Train
    history, best_epoch = model.fit(
        X_train, y_train,
        X_val, y_val,
        epochs=300,
        batch_size=32,
        patience=30,
    )
    print("-" * 64)

    # 5. Evaluate NN vs Linear Regression baseline
    y_test_pred_nn = model.predict(X_test)
    y_test_pred_lr = linear_regression_baseline(X_train, y_train, X_test)

    nn_metrics = evaluate_predictions(y_test, y_test_pred_nn)
    lr_metrics = evaluate_predictions(y_test, y_test_pred_lr)

    print("TEST SET EVALUATION SUMMARY")
    print("-" * 64)
    print(f"  Neural Network (MLP) -> MAE: {nn_metrics['mae']:.2f} | RMSE: {nn_metrics['rmse']:.2f} | R^2: {nn_metrics['r2']:.4f}")
    print(f"  Linear Regression    -> MAE: {lr_metrics['mae']:.2f} | RMSE: {lr_metrics['rmse']:.2f} | R^2: {lr_metrics['r2']:.4f}")
    print()
    print(f"  Pass/Fail Classification (Threshold >= {PASS_THRESHOLD:.0f})")
    print(f"    Accuracy : {nn_metrics['acc']*100:.2f}% | F1-Score: {nn_metrics['f1']*100:.2f}%")
    print(f"    Precision: {nn_metrics['precision']*100:.2f}% | Recall  : {nn_metrics['recall']*100:.2f}%")
    print(f"    Confusion Matrix: TP={nn_metrics['tp']}, TN={nn_metrics['tn']}, FP={nn_metrics['fp']}, FN={nn_metrics['fn']}")
    print("-" * 64)

    # 6. Save weights & plots
    model.save(WEIGHTS_PATH, mean, std)
    generate_plots(df, history, best_epoch, y_test, y_test_pred_nn, PLOTS_DIR)
    print(f"[INFO] Saved trained model to '{WEIGHTS_PATH}'")
    print(f"[INFO] Saved 4 evaluation charts to '{PLOTS_DIR}/'")
    print("=" * 64)


if __name__ == "__main__":
    main()
