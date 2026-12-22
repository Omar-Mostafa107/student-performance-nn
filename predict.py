"""
Interactive & Demo Prediction Script for Student Performance NN
---------------------------------------------------------------
Usage:
    python predict.py --demo      # Run 3 sample student predictions
    python predict.py             # Enter student data interactively
"""

import argparse
import os
import numpy as np

WEIGHTS_PATH = "model_weights.npz"
PASS_THRESHOLD = 60.0

FEATURE_PROMPTS = [
    ("study_hours_per_week", "Study hours per week (1 - 30)", 14.0),
    ("attendance_rate", "Attendance rate % (40 - 100)", 85.0),
    ("previous_gpa", "Previous GPA (1.0 - 4.0)", 3.0),
    ("assignments_completed", "Assignments completed % (0 - 100)", 85.0),
    ("sleep_hours_per_day", "Average sleep hours per day (4 - 10)", 7.0),
    ("midterm_score", "Midterm exam score (20 - 100)", 75.0),
    ("extracurricular_hours", "Extracurricular hours per week (0 - 15)", 3.0),
    ("tutoring_sessions", "Tutoring sessions per month (0 - 8)", 2.0),
]


def load_model(path: str = WEIGHTS_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"'{path}' not found. Run 'python student_performance_nn.py' first to train the model."
        )
    data = np.load(path)
    layer_sizes = data["layer_sizes"].tolist()
    mean = data["mean"]
    std = data["std"]
    num_layers = len(layer_sizes) - 1
    weights = {i: data[f"W{i}"] for i in range(1, num_layers + 1)}
    biases = {i: data[f"b{i}"] for i in range(1, num_layers + 1)}
    return weights, biases, mean, std, num_layers


def predict_score(features: list, weights: dict, biases: dict, mean: np.ndarray, std: np.ndarray, num_layers: int) -> float:
    x = (np.array(features, dtype=np.float64).reshape(1, -1) - mean) / std
    A = x
    for i in range(1, num_layers + 1):
        Z = A @ weights[i] + biases[i]
        A = np.maximum(0.0, Z) if i < num_layers else Z
    return float(np.clip(A[0, 0], 0.0, 100.0))


def classify_result(score: float):
    status = "PASS" if score >= PASS_THRESHOLD else "AT RISK (FAIL)"
    if score >= 90:
        grade = "A"
    elif score >= 80:
        grade = "B"
    elif score >= 70:
        grade = "C"
    elif score >= 60:
        grade = "D"
    else:
        grade = "F"
    return status, grade


def main():
    parser = argparse.ArgumentParser(description="Predict a student's final exam score.")
    parser.add_argument("--demo", action="store_true", help="Run predictions on 3 example students.")
    args = parser.parse_args()

    weights, biases, mean, std, num_layers = load_model(WEIGHTS_PATH)

    if args.demo:
        samples = [
            ("High-Achieving Student", [22.0, 95.0, 3.8, 96.0, 7.5, 91.0, 3.0, 2]),
            ("Average Student",        [13.0, 80.0, 2.8, 78.0, 6.5, 70.0, 4.0, 1]),
            ("At-Risk Student",        [4.0,  55.0, 1.7, 45.0, 4.5, 42.0, 11.0, 0]),
        ]
        print("=" * 62)
        print("  STUDENT PERFORMANCE PREDICTIONS (DEMO MODE)")
        print("=" * 62)
        for label, vals in samples:
            score = predict_score(vals, weights, biases, mean, std, num_layers)
            status, grade = classify_result(score)
            print(f"  {label:<24} -> Predicted Score: {score:5.1f} / 100 | Grade: {grade} | {status}")
        print("=" * 62)
        return

    print("=" * 62)
    print("  INTERACTIVE STUDENT PERFORMANCE PREDICTOR")
    print("=" * 62)
    values = []
    for _, prompt_text, default in FEATURE_PROMPTS:
        raw = input(f"  {prompt_text} [default={default}]: ").strip()
        values.append(float(raw) if raw else float(default))

    score = predict_score(values, weights, biases, mean, std, num_layers)
    status, grade = classify_result(score)
    print("-" * 62)
    print(f"  Predicted Final Score : {score:.1f} / 100")
    print(f"  Estimated Letter Grade: {grade}")
    print(f"  Academic Status       : {status}")
    print("=" * 62)


if __name__ == "__main__":
    main()
