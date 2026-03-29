# 🎙️ EmotiVoice AI: Speech Emotion Recognition

A professional end-to-end Speech Emotion Recognition (SER) pipeline and web application built with **TensorFlow/Keras**, **Librosa**, and **Streamlit**.

![App Screenshot](https://img.shields.io/badge/Status-Complete-green?style=for-the-badge) ![Python Version](https://img.shields.io/badge/Python-3.13-blue?style=for-the-badge) ![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-orange?style=for-the-badge)

## 🌟 Features
- **Full Pipeline (`run_all.py`)**: Automatic data scanning, 4x data augmentation, MFCC feature extraction, CNN training, and model evaluation.
- **Data Augmentation**: Robust training using Noise injection, Time stretching, and Pitch shifting to handle varied real-world audio.
- **Modern UI (`step8_streamlit_app.py`)**: Premium dark-mode interface with glassmorphism, real-time audio waveform, and **Mel Spectrogram** visualizations.
- **Confidence Scoring**: Real-time emotion probability breakdown with confidence indicators (High/Moderate/Low).
- **RAVDESS Dataset**: Trained on the professional Ryerson Audio-Visual Database of Emotional Speech and Song.

## 🎭 Supported Emotions
- 😄 **Happy**
- 😢 **Sad**
- 😡 **Angry**
- 😐 **Neutral**

## 🏗️ Technical Architecture
The system uses a **Deep Convolutional Neural Network (CNN)** on time-frequency MFCC images:
1. **Feature Extraction**: 40 MFCC coefficients extracted at 22,050 Hz.
2. **Normalization**: Audio Peak Normalization (RMS) ensuring volume consistency.
3. **CNN Model**: 
   - 4 Convolutional blocks (32, 64, 128, 128 filters).
   - Batch Normalization & Dropout (0.15 - 0.25).
   - Dense Head with L2 Regularization (0.005).

## 🚀 Getting Started

### 1. Installation
```bash
pip install tensorflow librosa numpy pandas scikit-learn matplotlib seaborn streamlit
```

### 2. Prepare Data
Ensure your RAVDESS dataset is in:
`data/ravdess/audio_speech_actors_01-24/`

### 3. Training the Model
Run the full pipeline to extract features and train the CNN:
```bash
python run_all.py
```

### 4. Running the Web App
Launch the interactive dashboard:
```bash
streamlit run step8_streamlit_app.py
```

## 📊 Performance
- **Data size**: ~2,600 augmented samples.
- **Sampling Rate**: 22,050 Hz (Synchronized).
- **Visualization**: Mel-scaled Spectrogram & Waveform display.

---
*Developed for CodeAlpha — Speech Emotion Recognition Project*
