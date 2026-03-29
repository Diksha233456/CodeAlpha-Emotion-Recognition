"""
========================================
STEP 1: DATASET SETUP
Speech Emotion Recognition Project
========================================

DATASET OPTIONS:
-----------------
1. RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)
   - 24 professional actors
   - 8 emotions: neutral, calm, happy, sad, angry, fearful, disgust, surprised
   - Link: https://zenodo.org/record/1188976

2. TESS (Toronto Emotional Speech Set)
   - 2 female actors
   - 7 emotions: angry, disgust, fear, happy, pleasant surprise, sad, neutral
   - Link: https://tspace.library.utoronto.ca/handle/1807/24487

WE WILL USE RAVDESS — it's the most popular benchmark dataset.

======================
HOW TO DOWNLOAD:
======================

OPTION A: Manual Download
--------------------------
1. Visit: https://zenodo.org/record/1188976
2. Click "Download All" — downloads a zip (~24 GB for full dataset)
3. For quick start, download only "Audio_Speech_Actors_01-24.zip" (~200 MB)

OPTION B: Kaggle Dataset (Recommended for beginners)
-----------------------------------------------------
A smaller, ready-to-use version is on Kaggle:
  https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio

Install kaggle CLI:
  pip install kaggle

Download:
  kaggle datasets download -d uwrfkaggler/ravdess-emotional-speech-audio
  unzip ravdess-emotional-speech-audio.zip -d data/ravdess/

======================
FILE NAMING FORMAT:
======================
RAVDESS files are named like:
  03-01-06-01-02-01-12.wav

Each position means:
  [Modality]-[VocalChannel]-[Emotion]-[Intensity]-[Statement]-[Repetition]-[Actor]

Emotion codes:
  01 = neutral
  02 = calm
  03 = happy
  04 = sad
  05 = angry
  06 = fearful
  07 = disgust
  08 = surprised

======================
EXPECTED FOLDER STRUCTURE:
======================
data/
└── ravdess/
    ├── Actor_01/
    │   ├── 03-01-01-01-01-01-01.wav
    │   ├── 03-01-02-01-01-01-01.wav
    │   └── ...
    ├── Actor_02/
    │   └── ...
    └── Actor_24/
        └── ...

======================
INSTALL DEPENDENCIES FIRST:
======================
Run this in your terminal:

  pip install librosa numpy pandas scikit-learn tensorflow matplotlib seaborn streamlit

"""

import os

# This utility function scans your RAVDESS folder and shows a summary


def explore_dataset(data_path="data/ravdess/audio_speech_actors_01-24"):
    """Scan the dataset folder and print a summary."""
    if not os.path.exists(data_path):
        print(f"[ERROR] Folder not found: {data_path}")
        print("Please download the dataset and place it at:", data_path)
        return

    emotion_map = {
        '01': 'neutral', '02': 'calm', '03': 'happy', '04': 'sad',
        '05': 'angry',   '06': 'fearful', '07': 'disgust', '08': 'surprised'
    }

    file_count = 0
    emotion_counts = {}

    for root, dirs, files in os.walk(data_path):
        for fname in files:
            if fname.endswith(".wav"):
                file_count += 1
                parts = fname.replace(".wav", "").split("-")
                if len(parts) >= 3:
                    emotion_code = parts[2]
                    emotion_name = emotion_map.get(emotion_code, "unknown")
                    emotion_counts[emotion_name] = emotion_counts.get(
                        emotion_name, 0) + 1

    print(f"\n Dataset found at: {data_path}")
    print(f" Total .wav files: {file_count}")
    print(f"\n Emotion distribution:")
    for emotion, count in sorted(emotion_counts.items()):
        bar = "#" * (count // 5)
        print(f"  {emotion:<12} {count:>4} files  {bar}")


if __name__ == "__main__":
    explore_dataset("data/ravdess/audio_speech_actors_01-24")
