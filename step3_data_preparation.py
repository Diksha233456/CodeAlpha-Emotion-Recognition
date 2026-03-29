"""
========================================
STEP 3: DATA PREPARATION
Speech Emotion Recognition Project
========================================

We'll:
  1. Load the saved features from Step 2
  2. Encode string labels → integers → one-hot vectors
  3. Normalize features (zero mean, unit variance)
  4. Reshape for CNN input: (samples, 40, 174, 1)
  5. Split into train / validation / test sets
"""

import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import pickle

# ─────────────────────────────────────────────
# 1. LOAD FEATURES
# ─────────────────────────────────────────────


def load_features(path="data/features.npz"):
    """Load the pre-extracted MFCC features."""
    data = np.load(path, allow_pickle=True)
    X = data['X']   # shape: (n, 40, 174)
    y = data['y']   # shape: (n,) — string labels

    print(f"Loaded features: X={X.shape}, y={y.shape}")
    print(f"Unique labels: {np.unique(y)}")
    return X, y


# ─────────────────────────────────────────────
# 2. LABEL ENCODING
# ─────────────────────────────────────────────
def encode_labels(y):
    """
    Convert string labels to integers, then one-hot encode.

    Example:
      'angry'   → 0 → [1, 0, 0, 0]
      'happy'   → 1 → [0, 1, 0, 0]
      'neutral' → 2 → [0, 0, 1, 0]
      'sad'     → 3 → [0, 0, 0, 1]

    One-hot encoding is needed because our model output layer
    uses softmax — it outputs 4 probabilities (one per class).
    """
    from tensorflow.keras.utils import to_categorical

    le = LabelEncoder()
    y_int = le.fit_transform(y)          # e.g. [0, 2, 1, 3, ...]
    y_onehot = to_categorical(y_int)     # e.g. [[1,0,0,0], [0,0,1,0], ...]

    n_classes = len(le.classes_)

    print(f"\nLabel encoding:")
    for i, cls in enumerate(le.classes_):
        print(f"  {cls:<10} → {i}")
    print(f"\nOne-hot shape: {y_onehot.shape}")

    # Save the encoder so we can decode predictions later
    with open("data/label_encoder.pkl", "wb") as f:
        pickle.dump(le, f)
    print("Label encoder saved to data/label_encoder.pkl")

    return y_onehot, le, n_classes


# ─────────────────────────────────────────────
# 3. NORMALIZE FEATURES
# ─────────────────────────────────────────────
def normalize_features(X):
    """
    Normalize MFCCs to zero mean, unit variance.

    WHY? Neural networks train much faster and more stably
    when input features are on a similar scale.
    Without normalization, large MFCC values dominate.
    """
    mean = X.mean()
    std = X.std()

    X_norm = (X - mean) / (std + 1e-8)  # +1e-8 avoids division by zero

    print(f"\nNormalization:")
    print(f"  Before → mean={X.mean():.3f}, std={X.std():.3f}")
    print(f"  After  → mean={X_norm.mean():.4f}, std={X_norm.std():.4f}")

    # Save mean & std so we normalize new inputs the same way
    np.savez("data/normalization_stats.npz", mean=mean, std=std)
    print("  Stats saved to data/normalization_stats.npz")

    return X_norm


# ─────────────────────────────────────────────
# 4. RESHAPE FOR CNN
# ─────────────────────────────────────────────
def reshape_for_cnn(X):
    """
    CNN layers expect a 'channel' dimension.

    For images: (height, width, channels) e.g. (28, 28, 3) for RGB
    For MFCCs:  (n_mfcc, time_steps, 1) — 1 channel (grayscale)

    So (n, 40, 174) → (n, 40, 174, 1)
    """
    X_reshaped = X[..., np.newaxis]  # add channel dim at the end
    print(f"\nReshaped for CNN: {X.shape} → {X_reshaped.shape}")
    return X_reshaped


# ─────────────────────────────────────────────
# 5. TRAIN / VALIDATION / TEST SPLIT
# ─────────────────────────────────────────────
def split_data(X, y):
    """
    Split data into:
      - 70% training   (model learns from this)
      - 15% validation (tunes hyperparameters during training)
      - 15% test       (final, unbiased evaluation)

    stratify=y ensures each emotion has equal representation in all splits.
    random_state=42 makes this reproducible.
    """
    # First split: 70% train, 30% temp
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )

    # Second split: 50/50 of temp → val=15%, test=15%
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    print(f"\nData splits:")
    print(
        f"  Training set  : {X_train.shape[0]} samples ({X_train.shape[0]/len(X)*100:.0f}%)")
    print(
        f"  Validation set: {X_val.shape[0]} samples ({X_val.shape[0]/len(X)*100:.0f}%)")
    print(
        f"  Test set      : {X_test.shape[0]} samples ({X_test.shape[0]/len(X)*100:.0f}%)")

    return X_train, X_val, X_test, y_train, y_val, y_test


# ─────────────────────────────────────────────
# MAIN: run everything and save splits
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import os
    os.makedirs("data", exist_ok=True)

    # Load
    X, y = load_features("data/features.npz")

    # Encode
    y_encoded, label_encoder, n_classes = encode_labels(y)

    # Normalize
    X_norm = normalize_features(X)

    # Reshape
    X_cnn = reshape_for_cnn(X_norm)

    # Split
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(
        X_cnn, y_encoded)

    # Save processed data
    np.savez(
        "data/processed_data.npz",
        X_train=X_train, X_val=X_val, X_test=X_test,
        y_train=y_train, y_val=y_val, y_test=y_test,
        n_classes=n_classes
    )
    print("\n Processed data saved to data/processed_data.npz")
    print(f"\n Ready for Step 4! Input shape per sample: {X_train.shape[1:]}")
    print(f" Number of classes: {n_classes}")
