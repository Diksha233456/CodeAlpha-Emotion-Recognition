# -*- coding: utf-8 -*-
"""
run_all.py  -- Speech Emotion Recognition Pipeline (RAVDESS)
============================================================
Steps:
  1.  Scan RAVDESS .wav files
  2.  Extract MFCC features (40 coeffs, max_pad_len=174)
  3.  Filter 4 emotions: neutral(01), happy(03), sad(04), angry(05)
  4.  Save raw features  -> data/features.npz
  5.  Label-encode + one-hot encode labels
  6.  Normalize features (zero mean, unit variance)
  7.  Reshape -> (N, 40, 174, 1)
  8.  Split 70/15/15 train/val/test
  9.  Save processed data -> data/processed_data.npz
  10. Save label encoder -> data/label_encoder.pkl
  11. Save normalization stats -> data/normalization_stats.npz
  12. Build CNN model
  13. Train with EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
  14. Save best model -> models/best_model.keras
  15. Evaluate on test set (classification report + confusion matrix)
  16. Skip already-done steps when re-running
"""

import os
import sys
import glob
import pickle
import warnings
import traceback

warnings.filterwarnings("ignore")

# Force UTF-8 output so box-drawing chars never crash the console
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# ------------------------------------------------------------------
#  Resolve paths relative to this script file
# ------------------------------------------------------------------
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
DATA_DIR      = os.path.join(BASE_DIR, "data")
RAVDESS_DIR   = os.path.join(DATA_DIR, "ravdess", "audio_speech_actors_01-24")
FEATURES_NPZ  = os.path.join(DATA_DIR, "features.npz")
PROCESSED_NPZ = os.path.join(DATA_DIR, "processed_data.npz")
LE_PKL        = os.path.join(DATA_DIR, "label_encoder.pkl")
NORM_NPZ      = os.path.join(DATA_DIR, "normalization_stats.npz")
MODELS_DIR    = os.path.join(BASE_DIR, "models")
MODEL_PATH    = os.path.join(MODELS_DIR, "best_model.keras")

os.makedirs(DATA_DIR,   exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# ------------------------------------------------------------------
#  RAVDESS emotion codes to keep
# ------------------------------------------------------------------
EMOTION_MAP = {
    "01": "neutral",
    "03": "happy",
    "04": "sad",
    "05": "angry",
}

N_MFCC      = 40
MAX_PAD_LEN = 174

SEP = "=" * 60


# ======================================================================
#  Helper: validate an existing .npz file has real data
# ======================================================================
def _npz_valid(path, key):
    """Return True if path exists, can be loaded, and key has size > 0."""
    try:
        import numpy as _np
        d = _np.load(path, allow_pickle=True)
        return d[key].size > 0
    except Exception:
        return False


# ======================================================================
#  STEP 1-4 -- Feature extraction
# ======================================================================
def extract_features():
    """Steps 1-4: scan files, extract MFCCs, filter emotions, save .npz."""

    if os.path.exists(FEATURES_NPZ):
        if _npz_valid(FEATURES_NPZ, "X"):
            print("[SKIP] features.npz already exists and is valid -- skipping extraction.")
            return
        else:
            print("[WARN] features.npz exists but is empty/corrupt -- re-extracting ...")

    print("\n" + SEP)
    print("STEP 1-4: Extracting MFCC features from RAVDESS ...")
    print(SEP)

    try:
        import librosa
        import numpy as np
    except ImportError as e:
        print("[ERROR] Missing library:", e)
        sys.exit(1)

    # Step 1 -- Scan
    wav_files = glob.glob(os.path.join(RAVDESS_DIR, "**", "*.wav"), recursive=True)
    print("  Found", len(wav_files), ".wav files in", RAVDESS_DIR)
    if len(wav_files) == 0:
        print("[ERROR] No .wav files found. Check RAVDESS_DIR path.")
        sys.exit(1)

    features_list = []
    labels_list   = []
    skipped       = 0

    def mfcc_from_audio(y, sr):
        """Extract padded/truncated MFCC from a raw waveform."""
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
        if mfcc.shape[1] < MAX_PAD_LEN:
            mfcc = np.pad(mfcc, ((0, 0), (0, MAX_PAD_LEN - mfcc.shape[1])), mode="constant")
        else:
            mfcc = mfcc[:, :MAX_PAD_LEN]
        return mfcc

    def augment_audio(y, sr):
        """Return 3 augmented variants of the waveform."""
        aug = []
        # 1) Gaussian noise
        noise = y + 0.005 * np.random.randn(len(y)).astype(np.float32)
        aug.append(noise)
        # 2) Time stretch (slightly faster)
        try:
            stretched = librosa.effects.time_stretch(y, rate=1.1)
            aug.append(stretched)
        except Exception:
            aug.append(y.copy())
        # 3) Pitch shift (+2 semitones)
        try:
            shifted = librosa.effects.pitch_shift(y, sr=sr, n_steps=2)
            aug.append(shifted)
        except Exception:
            aug.append(y.copy())
        return aug

    for i, wav_path in enumerate(wav_files, 1):
        fname = os.path.basename(wav_path)
        parts = fname.replace(".wav", "").split("-")

        # RAVDESS format: Modality-Vocal-Emotion-Intensity-Statement-Rep-Actor
        if len(parts) < 3:
            print("  [WARN] Unexpected filename format:", fname, "-- skipping.")
            skipped += 1
            continue

        # Step 3 -- Filter emotions
        emotion_code = parts[2]
        if emotion_code not in EMOTION_MAP:
            continue  # silently skip unwanted emotions

        emotion_label = EMOTION_MAP[emotion_code]

        # Step 2 -- Extract MFCCs (original + 3 augmented versions)
        try:
            # ENFORCE FIXED SAMPLING RATE (CRITICAL)
            y, sr = librosa.load(wav_path, sr=22050, res_type="soxr_hq")
            
            # Normalize audio raw peak (fixes volume bias)
            y = librosa.util.normalize(y)

            # Original
            features_list.append(mfcc_from_audio(y, 22050))
            labels_list.append(emotion_label)

            # 3 augmented variants (noise, stretch, shift)
            for aug_y in augment_audio(y, 22050):
                # normalization again for augmented
                aug_y = librosa.util.normalize(aug_y)
                features_list.append(mfcc_from_audio(aug_y, 22050))
                labels_list.append(emotion_label)

        except Exception as exc:
            print("  [WARN] Failed to process", fname, ":", exc, "-- skipping.")
            skipped += 1
            continue

        if i % 100 == 0 or i == len(wav_files):
            print("  Processed", i, "/", len(wav_files), "files (x4 augmentation) ...")



    if len(features_list) == 0:
        print("[ERROR] No features extracted -- check emotion codes and file names.")
        sys.exit(1)

    X        = np.array(features_list, dtype=np.float32)  # (N, 40, 174)
    y_labels = np.array(labels_list)

    label_counts = {e: int((y_labels == e).sum()) for e in EMOTION_MAP.values()}
    print("\n  Emotion distribution:", label_counts)
    print("  Total samples kept :", len(X), " | Skipped:", skipped)

    # Step 4 -- Save
    np.savez_compressed(FEATURES_NPZ, X=X, y=y_labels)
    print("  [OK] Saved features to", FEATURES_NPZ)


# ======================================================================
#  STEP 5-11 -- Preprocessing
# ======================================================================
def preprocess():
    """Steps 5-11: encode, normalize, reshape, split, save."""

    all_exist = (
        os.path.exists(PROCESSED_NPZ)
        and os.path.exists(LE_PKL)
        and os.path.exists(NORM_NPZ)
    )
    if all_exist and _npz_valid(PROCESSED_NPZ, "X_train"):
        print("\n[SKIP] processed_data.npz / label_encoder.pkl / normalization_stats.npz "
              "already exist -- skipping preprocessing.")
        return
    elif all_exist:
        print("[WARN] processed_data.npz exists but is empty/corrupt -- re-preprocessing ...")

    print("\n" + SEP)
    print("STEP 5-11: Preprocessing features ...")
    print(SEP)

    try:
        import numpy as np
        from sklearn.preprocessing import LabelEncoder
        from sklearn.model_selection import train_test_split
        from tensorflow.keras.utils import to_categorical
    except ImportError as e:
        print("[ERROR] Missing library:", e)
        sys.exit(1)

    data  = np.load(FEATURES_NPZ, allow_pickle=True)
    X     = data["X"]   # (N, 40, 174)
    y_raw = data["y"]

    if len(y_raw) == 0:
        print("[ERROR] Label array is empty -- features.npz is corrupted. "
              "Delete it and re-run.")
        sys.exit(1)

    # Step 5 -- Label encode
    le      = LabelEncoder()
    y_int   = le.fit_transform(y_raw)
    n_cls   = len(le.classes_)
    print("  Classes:", list(le.classes_), " (n =", n_cls, ")")

    # Step 8 -- Split 70 / 15 / 15 (split BEFORE normalising to avoid leakage)
    X_tr, X_tmp, yi_tr, yi_tmp = train_test_split(
        X, y_int, test_size=0.30, random_state=42, stratify=y_int
    )
    X_val, X_test, yi_val, yi_test = train_test_split(
        X_tmp, yi_tmp, test_size=0.50, random_state=42, stratify=yi_tmp
    )
    print("  Train:", len(X_tr), " Val:", len(X_val), " Test:", len(X_test))

    # Step 6 -- Normalize using train-set statistics only
    mean = float(X_tr.mean())
    std  = float(X_tr.std()) + 1e-8
    X_tr   = (X_tr   - mean) / std
    X_val  = (X_val  - mean) / std
    X_test = (X_test - mean) / std
    print("  Normalization -- mean =", round(mean, 4), " std =", round(std, 4))

    # Step 7 -- Reshape -> (N, 40, 174, 1)
    X_tr   = X_tr.reshape(-1,   N_MFCC, MAX_PAD_LEN, 1)
    X_val  = X_val.reshape(-1,  N_MFCC, MAX_PAD_LEN, 1)
    X_test = X_test.reshape(-1, N_MFCC, MAX_PAD_LEN, 1)
    print("  Reshaped -- X_train:", X_tr.shape,
          " X_val:", X_val.shape, " X_test:", X_test.shape)

    # One-hot encode AFTER split (uses n_cls derived above)
    y_train = to_categorical(yi_tr,   num_classes=n_cls)
    y_val   = to_categorical(yi_val,  num_classes=n_cls)
    y_test  = to_categorical(yi_test, num_classes=n_cls)

    # Step 9 -- Save processed data (include int labels for class_weight)
    np.savez_compressed(
        PROCESSED_NPZ,
        X_train=X_tr,   y_train=y_train,  yi_train=yi_tr,
        X_val=X_val,    y_val=y_val,
        X_test=X_test,  y_test=y_test,
    )
    print("  [OK] Saved processed data to", PROCESSED_NPZ)

    # Step 10 -- Save label encoder
    with open(LE_PKL, "wb") as fh:
        pickle.dump(le, fh)
    print("  [OK] Saved label encoder to", LE_PKL)

    # Step 11 -- Save normalization stats
    np.savez_compressed(NORM_NPZ, mean=np.float32(mean), std=np.float32(std))
    print("  [OK] Saved normalization stats to", NORM_NPZ)


# ======================================================================
#  STEP 12 -- Build CNN model
# ======================================================================
def build_model(n_classes):
    """Step 12: construct 4-block deeper CNN for higher accuracy."""
    import tensorflow as tf
    from tensorflow.keras import layers, models, regularizers

    inp = layers.Input(shape=(N_MFCC, MAX_PAD_LEN, 1))

    # Block 1 -- 32 filters
    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu",
                      kernel_regularizer=regularizers.l2(1e-4))(inp)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.15)(x)

    # Block 2 -- 64 filters
    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu",
                      kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.20)(x)

    # Block 3 -- 128 filters
    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu",
                      kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.20)(x)

    # Block 4 -- 128 filters (De-cap from 256 for better generalization)
    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu",
                      kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)

    # Classification head
    x   = layers.Flatten()(x)
    x   = layers.Dense(256, activation="relu",
                       kernel_regularizer=regularizers.l2(0.005))(x) # Stronger L2
    x   = layers.Dropout(0.40)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)

    model = models.Model(inputs=inp, outputs=out)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ======================================================================
#  STEP 13-14 -- Train and save
# ======================================================================
def train():
    """Steps 13-14: train with callbacks and save best model."""

    if os.path.exists(MODEL_PATH):
        print("\n[SKIP] best_model.keras already exists -- skipping training.")
        return

    print("\n" + SEP)
    print("STEP 12-14: Building and training CNN ...")
    print(SEP)

    try:
        import numpy as np
        import tensorflow as tf
        from tensorflow.keras.callbacks import (
            EarlyStopping, ReduceLROnPlateau, ModelCheckpoint,
        )
    except ImportError as e:
        print("[ERROR] Missing library:", e)
        sys.exit(1)

    data    = np.load(PROCESSED_NPZ)
    X_train = data["X_train"]
    y_train = data["y_train"]
    X_val   = data["X_val"]
    y_val   = data["y_val"]

    n_classes = y_train.shape[1]

    # Compute class weights to handle imbalance (neutral has fewer samples)
    from sklearn.utils.class_weight import compute_class_weight
    try:
        yi_train = data["yi_train"]   # integer labels saved during preprocessing
    except KeyError:
        yi_train = np.argmax(y_train, axis=1)  # fallback
    unique_classes = np.unique(yi_train)
    weights = compute_class_weight("balanced", classes=unique_classes, y=yi_train)
    class_weight_dict = {int(c): float(w) for c, w in zip(unique_classes, weights)}
    print("  Class weights:", class_weight_dict)

    # Step 12 -- Build
    model = build_model(n_classes)
    model.summary()

    # Step 13 -- Callbacks
    callbacks = [
        EarlyStopping(
            monitor="val_accuracy", patience=15,   # patience 10->15, watch accuracy
            restore_best_weights=True, verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=7,
            min_lr=1e-6, verbose=1,
        ),
        ModelCheckpoint(
            filepath=MODEL_PATH, monitor="val_accuracy",
            save_best_only=True, verbose=1,
        ),
    ]

    print("\n  Training on", len(X_train), "samples, validating on", len(X_val), "...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=150,           # more epochs (was 100)
        batch_size=32,
        class_weight=class_weight_dict,
        callbacks=callbacks,
        verbose=1,
    )

    # Step 14 -- ModelCheckpoint already saved the best model
    print("\n  [OK] Best model saved to", MODEL_PATH)

    # Save training history plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].plot(history.history["loss"],     label="train loss")
        axes[0].plot(history.history["val_loss"], label="val loss")
        axes[0].set_title("Loss")
        axes[0].legend()
        axes[1].plot(history.history["accuracy"],     label="train acc")
        axes[1].plot(history.history["val_accuracy"], label="val acc")
        axes[1].set_title("Accuracy")
        axes[1].legend()
        plot_path = os.path.join(MODELS_DIR, "training_history.png")
        plt.tight_layout()
        plt.savefig(plot_path)
        plt.close()
        print("  [OK] Training history plot saved to", plot_path)
    except Exception as e:
        print("  [WARN] Could not save training plot:", e)


# ======================================================================
#  STEP 15 -- Evaluate
# ======================================================================
def evaluate():
    """Step 15: evaluate best model on the held-out test set."""

    print("\n" + SEP)
    print("STEP 15: Evaluating on test set ...")
    print(SEP)

    try:
        import numpy as np
        import tensorflow as tf
        from sklearn.metrics import classification_report, confusion_matrix
        import seaborn as sns
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as e:
        print("[ERROR] Missing library:", e)
        sys.exit(1)

    if not os.path.exists(MODEL_PATH):
        print("[ERROR] Model not found at", MODEL_PATH, "-- run training first.")
        return

    model = tf.keras.models.load_model(MODEL_PATH)

    data   = np.load(PROCESSED_NPZ)
    X_test = data["X_test"]
    y_test = data["y_test"]

    with open(LE_PKL, "rb") as fh:
        le = pickle.load(fh)
    class_names = list(le.classes_)

    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print("\n  Test Loss    :", round(loss, 4))
    print("  Test Accuracy:", round(acc * 100, 2), "%")

    y_pred_prob = model.predict(X_test, verbose=0)
    y_pred      = y_pred_prob.argmax(axis=1)
    y_true      = y_test.argmax(axis=1)

    print("\n  Classification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names))

    cm = confusion_matrix(y_true, y_pred)
    print("  Confusion Matrix:")
    print(cm)

    # Save confusion matrix plot
    try:
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=class_names, yticklabels=class_names, ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title("Confusion Matrix -- Test Set")
        plot_path = os.path.join(MODELS_DIR, "confusion_matrix.png")
        plt.tight_layout()
        plt.savefig(plot_path)
        plt.close()
        print("  [OK] Confusion matrix saved to", plot_path)
    except Exception as e:
        print("  [WARN] Could not save confusion matrix plot:", e)

    # Save stats to JSON for Streamlit
    try:
        import json
        stats = {
            "test_accuracy": float(acc),
            "test_loss": float(loss),
            "class_names": class_names.tolist()
        }
        stats_path = os.path.join(DATA_DIR, "model_stats.json")
        with open(stats_path, "w") as jf:
            json.dump(stats, jf)
        print("  [OK] Model stats saved to", stats_path)
    except Exception as e:
        print("  [WARN] Could not save model stats JSON:", e)


# ======================================================================
#  MAIN
# ======================================================================
def main():
    print("\n" + "*" * 60)
    print("  Speech Emotion Recognition -- Full Pipeline")
    print("  Base directory:", BASE_DIR)
    print("*" * 60)

    # Sanity-check TF
    try:
        import tensorflow as tf
        print("\n  TensorFlow version :", tf.__version__)
        print("  Python version     :", sys.version.split()[0])
        gpus = tf.config.list_physical_devices("GPU")
        print("  GPUs available     :", len(gpus))
    except ImportError:
        print("[ERROR] TensorFlow is not installed.")
        sys.exit(1)

    # --- Run pipeline ---
    try:
        extract_features()     # Steps 1-4
    except SystemExit:
        raise
    except Exception:
        print("[ERROR] Feature extraction failed:")
        traceback.print_exc()
        sys.exit(1)

    try:
        preprocess()           # Steps 5-11
    except SystemExit:
        raise
    except Exception:
        print("[ERROR] Preprocessing failed:")
        traceback.print_exc()
        sys.exit(1)

    try:
        train()                # Steps 12-14
    except SystemExit:
        raise
    except Exception:
        print("[ERROR] Training failed:")
        traceback.print_exc()
        sys.exit(1)

    try:
        evaluate()             # Step 15
    except SystemExit:
        raise
    except Exception:
        print("[ERROR] Evaluation failed:")
        traceback.print_exc()
        sys.exit(1)

    print("\n" + "=" * 60)
    print("  ALL STEPS COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print("\nDONE! Run: streamlit run step8_streamlit_app.py")


if __name__ == "__main__":
    main()
