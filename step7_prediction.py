"""
========================================
STEP 7: PREDICT EMOTION ON NEW AUDIO
Speech Emotion Recognition Project
========================================

Given any .wav file, this script:
  1. Extracts MFCC features (same way as training)
  2. Normalizes using the SAME stats used in training
  3. Feeds to the trained model
  4. Returns the predicted emotion + confidence scores
"""

import numpy as np
import librosa
import pickle
import os

import tensorflow as tf

# ─────────────────────────────────────────────
# LOAD ALL REQUIRED ASSETS
# ─────────────────────────────────────────────


def load_assets(model_path="models/best_model.keras",
                encoder_path="data/label_encoder.pkl",
                stats_path="data/normalization_stats.npz"):
    """Load the trained model, label encoder, and normalization stats."""

    model = tf.keras.models.load_model(model_path)
    print(f"Model loaded from: {model_path}")

    with open(encoder_path, "rb") as f:
        label_encoder = pickle.load(f)
    print(f"Label encoder loaded. Classes: {label_encoder.classes_.tolist()}")

    stats = np.load(stats_path)
    mean = float(stats['mean'])
    std = float(stats['std'])
    print(f"Normalization stats: mean={mean:.3f}, std={std:.3f}")

    return model, label_encoder, mean, std


# ─────────────────────────────────────────────
# PREPROCESS A SINGLE AUDIO FILE
# ─────────────────────────────────────────────
def preprocess_audio(file_path, mean, std, n_mfcc=40, max_pad_len=174):
    """
    Extract and normalize MFCCs from a single audio file.
    MUST use the same parameters as training!

    Returns: numpy array of shape (1, 40, 174, 1)
    """
    # Load audio
    audio, sample_rate = librosa.load(file_path, res_type='kaiser_fast')
    print(
        f"  Audio loaded: duration={len(audio)/sample_rate:.2f}s, sr={sample_rate}Hz")

    # Extract MFCCs
    mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=n_mfcc)

    # Pad or trim to fixed length
    if mfccs.shape[1] < max_pad_len:
        pad = max_pad_len - mfccs.shape[1]
        mfccs = np.pad(mfccs, ((0, 0), (0, pad)), mode='constant')
    else:
        mfccs = mfccs[:, :max_pad_len]

    # Normalize using TRAINING stats (not recalculated from this single file)
    mfccs = (mfccs - mean) / (std + 1e-8)

    # Reshape: (40, 174) → (1, 40, 174, 1)
    #          Add batch dim (1) and channel dim (1) for CNN
    mfccs = mfccs[np.newaxis, ..., np.newaxis]

    return mfccs


# ─────────────────────────────────────────────
# PREDICT EMOTION
# ─────────────────────────────────────────────
def predict_emotion(file_path, model, label_encoder, mean, std):
    """
    Predict the emotion in an audio file.

    Returns:
        predicted_label : string e.g. 'happy'
        confidence      : float e.g. 0.87
        all_probs       : dict of {emotion: probability}
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    print(f"\nPredicting emotion for: {file_path}")

    # Preprocess
    X = preprocess_audio(file_path, mean, std)

    # Predict
    proba = model.predict(X, verbose=0)[0]   # shape: (4,)

    # Decode
    classes = label_encoder.classes_
    predicted_idx = np.argmax(proba)
    predicted_label = classes[predicted_idx]
    confidence = proba[predicted_idx]

    # Build dict of all probabilities
    all_probs = {cls: float(prob) for cls, prob in zip(classes, proba)}

    return predicted_label, confidence, all_probs


# ─────────────────────────────────────────────
# PRETTY-PRINT RESULTS
# ─────────────────────────────────────────────
def display_result(file_path, predicted_label, confidence, all_probs):
    """Print a clean result summary."""
    emoji_map = {
        'happy':   '😄',
        'sad':     '😢',
        'angry':   '😡',
        'neutral': '😐',
        'calm':    '😌',
        'fearful': '😨',
        'disgust': '🤢',
        'surprised': '😲',
    }
    emoji = emoji_map.get(predicted_label, '🎵')

    print("\n" + "="*45)
    print(f"  FILE: {os.path.basename(file_path)}")
    print("="*45)
    print(f"  PREDICTED EMOTION : {emoji} {predicted_label.upper()}")
    print(f"  CONFIDENCE        : {confidence*100:.1f}%")
    print("\n  All probabilities:")
    for emotion, prob in sorted(all_probs.items(), key=lambda x: -x[1]):
        bar = "█" * int(prob * 25)
        print(f"    {emotion:<10} {prob*100:5.1f}%  {bar}")
    print("="*45)


# ─────────────────────────────────────────────
# BATCH PREDICTION (optional utility)
# ─────────────────────────────────────────────
def predict_batch(file_paths, model, label_encoder, mean, std):
    """Predict emotions for a list of audio files."""
    results = []
    for fp in file_paths:
        try:
            label, conf, probs = predict_emotion(
                fp, model, label_encoder, mean, std)
            results.append({
                "file": fp,
                "emotion": label,
                "confidence": conf,
                "probabilities": probs
            })
        except Exception as e:
            print(f"[ERROR] {fp}: {e}")
    return results


# ─────────────────────────────────────────────
# MAIN — usage example
# ─────────────────────────────────────────────
if __name__ == "__main__":
    # Load everything
    model, label_encoder, mean, std = load_assets()

    # ── SINGLE FILE PREDICTION ─────────────────
    # Replace this path with your own audio file!
    audio_file = "path/to/your/audio.wav"

    # Example with a RAVDESS file:
    # audio_file = "data/ravdess/Actor_01/03-01-03-01-01-01-01.wav"

    predicted_label, confidence, all_probs = predict_emotion(
        audio_file, model, label_encoder, mean, std
    )
    display_result(audio_file, predicted_label, confidence, all_probs)

    # ── QUICK DEMO with multiple files ─────────
    # demo_files = [
    #     "data/ravdess/Actor_01/03-01-03-01-01-01-01.wav",  # happy
    #     "data/ravdess/Actor_02/03-01-04-01-02-01-02.wav",  # sad
    # ]
    # results = predict_batch(demo_files, model, label_encoder, mean, std)
    # for r in results:
    #     print(f"{r['file']} → {r['emotion']} ({r['confidence']*100:.1f}%)")
