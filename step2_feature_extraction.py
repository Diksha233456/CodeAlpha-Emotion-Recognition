"""
========================================
STEP 2: FEATURE EXTRACTION (MFCCs)
Speech Emotion Recognition Project
========================================

WHAT ARE MFCCs?
---------------
MFCC = Mel-Frequency Cepstral Coefficients

Think of it this way:
  - Your ear doesn't hear all frequencies equally.
    Low frequencies (like bass) are more "important" to humans than very high frequencies.
  - The "Mel scale" mimics how humans perceive pitch — it compresses high frequencies.
  - MFCCs capture the "shape" or "texture" of the sound at any moment.
  - They're like a fingerprint for a sound clip.

In simple terms:
  → Take the audio wave → convert to frequencies → compress to human hearing scale
  → Extract 40 numbers that summarize that slice of sound
  → Repeat for every small time window → get a 2D feature map

WHY USE MFCCs FOR EMOTION?
--------------------------
- Happy speech: faster pace, higher pitch, more energy in high frequencies
- Sad speech: slower, lower pitch, more energy in lower frequencies
- MFCCs capture these differences in a compact form that neural networks can learn from
"""

import os
import numpy as np
import librosa
import pandas as pd
from tqdm import tqdm  # pip install tqdm  (progress bar)

# ─────────────────────────────────────────────
#  EMOTION MAP (RAVDESS codes → labels)
#  We only use 4 emotions for simplicity.
#  You can expand to all 8 later.
# ─────────────────────────────────────────────
EMOTION_MAP = {
    '01': 'neutral',
    '03': 'happy',
    '04': 'sad',
    '05': 'angry',
}

# ─────────────────────────────────────────────
#  CORE FUNCTION: extract MFCCs from one file
# ─────────────────────────────────────────────


def extract_mfcc(file_path, n_mfcc=40, max_pad_len=174):
    """
    Load an audio file and extract MFCC features.

    Args:
        file_path   : path to the .wav file
        n_mfcc      : number of MFCC coefficients (40 is standard)
        max_pad_len : pad/trim to fixed width (174 ≈ 4 seconds at 22050 Hz)

    Returns:
        numpy array of shape (n_mfcc, max_pad_len) = (40, 174)
    """
    # Load audio at native sample rate
    audio, sample_rate = librosa.load(file_path, res_type='kaiser_fast')

    # Compute MFCCs
    # Result shape: (n_mfcc, time_steps) — e.g. (40, 150)
    mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=n_mfcc)

    # Pad with zeros if too short, or trim if too long
    # → ensures all feature vectors have the same fixed size
    if mfccs.shape[1] < max_pad_len:
        pad_width = max_pad_len - mfccs.shape[1]
        mfccs = np.pad(mfccs, pad_width=(
            (0, 0), (0, pad_width)), mode='constant')
    else:
        mfccs = mfccs[:, :max_pad_len]

    return mfccs  # shape: (40, 174)


# ─────────────────────────────────────────────
#  PROCESS THE ENTIRE DATASET
# ─────────────────────────────────────────────
def build_dataset(data_path="data/ravdess/audio_speech_actors_01-24", save_path="data/features.npz"):
    """
    Walk through all RAVDESS audio files, extract MFCCs,
    and save the features + labels to disk.

    Args:
        data_path : folder containing Actor_XX/ subdirectories
        save_path : where to save the resulting numpy arrays

    Returns:
        X : numpy array, shape (n_samples, 40, 174)
        y : numpy array of string labels, shape (n_samples,)
    """
    X, y = [], []
    skipped = 0

    # Gather all .wav files
    all_files = []
    for root, dirs, files in os.walk(data_path):
        for fname in files:
            if fname.endswith(".wav"):
                all_files.append(os.path.join(root, fname))

    print(f"\nFound {len(all_files)} audio files. Extracting MFCCs...\n")

    for file_path in tqdm(all_files, desc="Extracting"):
        fname = os.path.basename(file_path)
        parts = fname.replace(".wav", "").split("-")

        # Validate filename format
        if len(parts) < 3:
            skipped += 1
            continue

        emotion_code = parts[2]

        # Skip emotions we don't want in this 4-class version
        if emotion_code not in EMOTION_MAP:
            continue

        label = EMOTION_MAP[emotion_code]

        try:
            mfcc = extract_mfcc(file_path)  # shape: (40, 174)
            X.append(mfcc)
            y.append(label)
        except Exception as e:
            print(f"\n[WARN] Could not process {fname}: {e}")
            skipped += 1

    X = np.array(X)  # shape: (n_samples, 40, 174)
    y = np.array(y)

    print(f"\n Done! Extracted {len(X)} samples.")
    print(f" Skipped: {skipped}")
    print(f" Feature array shape: {X.shape}")
    print(f"\n Label distribution:")
    for label in np.unique(y):
        count = np.sum(y == label)
        print(f"  {label:<10} {count} samples")

    # Save to disk so you don't re-extract every run
    np.savez(save_path, X=X, y=y)
    print(f"\n Features saved to: {save_path}")

    return X, y


# ─────────────────────────────────────────────
#  VISUALIZE A SINGLE FILE'S MFCC (optional)
# ─────────────────────────────────────────────
def visualize_mfcc(file_path):
    """
    Plot the MFCC heatmap for one audio file.
    Useful to see what the model will 'see'.
    """
    import matplotlib.pyplot as plt

    audio, sr = librosa.load(file_path, res_type='kaiser_fast')
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)

    plt.figure(figsize=(12, 4))
    librosa.display.specshow(mfccs, x_axis='time', sr=sr, cmap='viridis')
    plt.colorbar(format='%+2.0f dB')
    plt.title(f'MFCC — {os.path.basename(file_path)}')
    plt.tight_layout()
    plt.savefig("mfcc_visualization.png", dpi=150)
    plt.show()
    print("Saved: mfcc_visualization.png")


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    X, y = build_dataset(
        data_path="data/ravdess/audio_speech_actors_01-24",
        save_path="data/features.npz"
    )
    print(f"\nReady for Step 3!")
    print(f"X shape: {X.shape}  ← (samples, mfcc_coefficients, time_steps)")
    print(f"y shape: {y.shape}  ← (samples,)")
