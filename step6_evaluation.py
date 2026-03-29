"""
========================================
STEP 6: MODEL EVALUATION
Speech Emotion Recognition Project
========================================

We'll evaluate the trained model on the held-out TEST set
(data the model has NEVER seen during training or validation).

METRICS EXPLAINED:
------------------
Accuracy     : What % of all predictions are correct?
Precision    : Of all times I predicted 'happy', how many were actually happy?
Recall       : Of all actual 'happy' samples, how many did I correctly find?
F1-Score     : Harmonic mean of Precision & Recall (balanced metric)
Confusion Matrix : Shows exactly where the model is confused
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os

import tensorflow as tf
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

os.makedirs("results", exist_ok=True)

# ─────────────────────────────────────────────
# LOAD MODEL + DATA + ENCODER
# ─────────────────────────────────────────────


def load_all(model_path="models/best_model.keras",
             data_path="data/processed_data.npz",
             encoder_path="data/label_encoder.pkl"):

    print("Loading model...")
    model = tf.keras.models.load_model(model_path)

    print("Loading test data...")
    data = np.load(data_path, allow_pickle=True)
    X_test = data['X_test']
    y_test = data['y_test']

    print("Loading label encoder...")
    with open(encoder_path, "rb") as f:
        label_encoder = pickle.load(f)

    class_names = label_encoder.classes_.tolist()
    print(f"Classes: {class_names}")
    return model, X_test, y_test, label_encoder, class_names


# ─────────────────────────────────────────────
# MAKE PREDICTIONS
# ─────────────────────────────────────────────
def get_predictions(model, X_test, y_test):
    """
    model outputs probabilities per class, e.g.
        [0.05, 0.70, 0.15, 0.10]
    np.argmax picks the index with highest probability → 1 → 'happy'
    """
    y_pred_proba = model.predict(
        X_test, verbose=0)        # (n, 4) probabilities
    # (n,) integer predictions
    y_pred_int = np.argmax(y_pred_proba, axis=1)
    # (n,) true integer labels
    y_true_int = np.argmax(y_test, axis=1)

    test_accuracy = accuracy_score(y_true_int, y_pred_int)
    print(f"\n Test Accuracy: {test_accuracy*100:.2f}%")

    return y_pred_int, y_true_int, y_pred_proba


# ─────────────────────────────────────────────
# CLASSIFICATION REPORT
# ─────────────────────────────────────────────
def print_classification_report(y_true, y_pred, class_names):
    """
    Shows per-class metrics. Example output:

              precision  recall  f1-score  support
    angry       0.85      0.82    0.83      120
    happy       0.78      0.81    0.79      118
    neutral     0.80      0.76    0.78      124
    sad         0.79      0.82    0.80      116
    accuracy                      0.80      478

    INTERPRETING:
    - High precision but low recall → model is picky (misses some)
    - Low precision but high recall → model is trigger-happy (false positives)
    - F1 ≥ 0.75 is generally good for 4-class speech emotion
    """
    print("\n" + "="*55)
    print(" CLASSIFICATION REPORT")
    print("="*55)
    report = classification_report(y_true, y_pred, target_names=class_names)
    print(report)
    return report


# ─────────────────────────────────────────────
# CONFUSION MATRIX
# ─────────────────────────────────────────────
def plot_confusion_matrix(y_true, y_pred, class_names):
    """
    A confusion matrix is a grid showing:
    - Rows   = actual emotions
    - Columns = predicted emotions
    - Diagonal = correct predictions (want these high)
    - Off-diagonal = mistakes (want these low)

    Example: cell[sad][happy]=15 means the model confused 15 sad samples as happy.
    """
    cm = confusion_matrix(y_true, y_pred)
    cm_percent = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Confusion Matrix — Speech Emotion Recognition", fontsize=14)

    # Raw counts
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                ax=axes[0], linewidths=0.5)
    axes[0].set_title('Raw counts')
    axes[0].set_ylabel('True label')
    axes[0].set_xlabel('Predicted label')

    # Percentages (normalized per true class)
    sns.heatmap(cm_percent, annot=True, fmt='.1f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                ax=axes[1], linewidths=0.5)
    axes[1].set_title('Percentage (row-normalized)')
    axes[1].set_ylabel('True label')
    axes[1].set_xlabel('Predicted label')

    plt.tight_layout()
    plt.savefig("results/confusion_matrix.png", dpi=150)
    plt.show()
    print("Saved: results/confusion_matrix.png")
    return cm


# ─────────────────────────────────────────────
# PER-CLASS ACCURACY BAR CHART
# ─────────────────────────────────────────────
def plot_per_class_accuracy(y_true, y_pred, class_names):
    """Shows which emotions the model handles best/worst."""
    cm = confusion_matrix(y_true, y_pred)
    per_class_acc = cm.diagonal() / cm.sum(axis=1)

    colors = ['#4CAF50' if a >= 0.80 else '#FF9800' if a >= 0.65 else '#F44336'
              for a in per_class_acc]

    plt.figure(figsize=(8, 5))
    bars = plt.bar(class_names, per_class_acc * 100,
                   color=colors, edgecolor='white')
    plt.title('Per-class accuracy')
    plt.ylabel('Accuracy (%)')
    plt.ylim(0, 110)
    plt.axhline(y=80, color='gray', linestyle='--',
                alpha=0.5, label='80% line')

    for bar, acc in zip(bars, per_class_acc):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                 f'{acc*100:.1f}%', ha='center', va='bottom', fontsize=11)

    plt.legend()
    plt.tight_layout()
    plt.savefig("results/per_class_accuracy.png", dpi=150)
    plt.show()
    print("Saved: results/per_class_accuracy.png")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    model, X_test, y_test, label_encoder, class_names = load_all()

    y_pred, y_true, y_proba = get_predictions(model, X_test, y_test)

    print_classification_report(y_true, y_pred, class_names)
    plot_confusion_matrix(y_true, y_pred, class_names)
    plot_per_class_accuracy(y_true, y_pred, class_names)

    print("\n All evaluation plots saved to results/")
    print(" Ready for Step 7!")
