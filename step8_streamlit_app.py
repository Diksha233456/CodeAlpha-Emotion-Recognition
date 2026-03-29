# -*- coding: utf-8 -*-
"""
step8_streamlit_app.py  --  Speech Emotion Recognizer
Premium UI | Demo samples from RAVDESS | CNN model
"""

import streamlit as st
import numpy as np
import librosa
import pickle
import os
import glob
import tempfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import tensorflow as tf

# ─── PAGE CONFIG ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="EmotiVoice AI",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─── PREMIUM CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Dark gradient background */
.stApp {
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    min-height: 100vh;
}

/* Hide default header */
header[data-testid="stHeader"] { background: transparent; }

/* ── HERO BANNER ── */
.hero-banner {
    background: linear-gradient(135deg,
        rgba(99,102,241,0.18) 0%,
        rgba(168,85,247,0.18) 50%,
        rgba(236,72,153,0.18) 100%);
    border: 1px solid rgba(168,85,247,0.35);
    border-radius: 24px;
    padding: 2.5rem 3rem;
    text-align: center;
    margin-bottom: 2rem;
    backdrop-filter: blur(12px);
}
.hero-title {
    font-size: 3rem;
    font-weight: 800;
    background: linear-gradient(90deg, #a78bfa, #ec4899, #f59e0b);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 0.4rem 0;
}
.hero-sub {
    font-size: 1.05rem;
    color: rgba(255,255,255,0.65);
    margin: 0;
}
.badge-row {
    display:flex; gap:0.6rem; justify-content:center; margin-top:1rem; flex-wrap:wrap;
}
.badge {
    background: rgba(168,85,247,0.2);
    border: 1px solid rgba(168,85,247,0.5);
    border-radius: 999px;
    padding: 0.2rem 0.8rem;
    font-size: 0.78rem;
    color: #c4b5fd;
    font-weight: 500;
}

/* ── CARDS ── */
.glass-card {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 20px;
    padding: 1.5rem 2rem;
    margin-bottom: 1.5rem;
    backdrop-filter: blur(10px);
}
.section-title {
    font-size: 1.1rem;
    font-weight: 700;
    color: #e2e8f0;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin: 0 0 1rem 0;
}

/* ── EMOTION RESULT CARD ── */
.result-card {
    background: linear-gradient(135deg,
        rgba(99,102,241,0.25) 0%,
        rgba(168,85,247,0.25) 100%);
    border: 1px solid rgba(168,85,247,0.5);
    border-radius: 20px;
    padding: 2rem;
    text-align: center;
    margin: 1rem 0;
}
.emotion-emoji { font-size: 4rem; margin: 0; }
.emotion-label {
    font-size: 2.2rem;
    font-weight: 800;
    color: #fff;
    margin: 0.3rem 0 0.1rem 0;
}
.emotion-confidence {
    font-size: 1rem;
    color: rgba(255,255,255,0.65);
}
.confidence-pill {
    display: inline-block;
    padding: 0.3rem 1rem;
    border-radius: 999px;
    font-size: 1rem;
    font-weight: 600;
    margin-top: 0.5rem;
}
.high-conf  { background: rgba(34,197,94,0.25);  color: #4ade80; border: 1px solid #22c55e; }
.mid-conf   { background: rgba(234,179,8,0.25);   color: #fbbf24; border: 1px solid #ca8a04; }
.low-conf   { background: rgba(239,68,68,0.25);   color: #f87171; border: 1px solid #ef4444; }

/* ── SAMPLE BUTTON GRID ── */
.sample-grid { display: flex; flex-wrap: wrap; gap: 0.7rem; }

/* ──  STAT BOXES ── */
.stat-box {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 14px;
    padding: 1rem 1.2rem;
    text-align: center;
}
.stat-num { font-size: 1.6rem; font-weight: 800; color: #a78bfa; }
.stat-label { font-size: 0.76rem; color: rgba(255,255,255,0.5); text-transform: uppercase; letter-spacing:.06em; }

/* ── FILE UPLOADER ── */
[data-testid="stFileUploaderDropzone"] {
    background: rgba(99,102,241,0.08) !important;
    border: 2px dashed rgba(168,85,247,0.5) !important;
    border-radius: 16px !important;
}

/* ── BUTTONS ── */
.stButton>button {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    padding: 0.6rem 1.4rem !important;
    transition: transform .15s, box-shadow .15s !important;
}
.stButton>button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 24px rgba(139,92,246,0.45) !important;
}

/* ── DIVIDER ── */
hr { border-color: rgba(255,255,255,0.08) !important; }

/* ── STEP PILLS ── */
.step-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    background: rgba(99,102,241,0.15);
    border: 1px solid rgba(99,102,241,0.35);
    border-radius: 999px;
    padding: 0.35rem 1rem;
    font-size: 0.82rem;
    color: #a5b4fc;
    margin: 0.2rem;
}
</style>
""", unsafe_allow_html=True)

# ────────────────────────────────────────────────────────────────────────────
# PATHS
# ────────────────────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
RAVDESS_DIR  = os.path.join(BASE_DIR, "data", "ravdess", "audio_speech_actors_01-24")
MODEL_PATH   = os.path.join(BASE_DIR, "models", "best_model.keras")
LE_PATH      = os.path.join(BASE_DIR, "data", "label_encoder.pkl")
NORM_PATH    = os.path.join(BASE_DIR, "data", "normalization_stats.npz")
STATS_JSON   = os.path.join(BASE_DIR, "data", "model_stats.json")
CONF_MAT_IMG = os.path.join(BASE_DIR, "models", "confusion_matrix.png")
HIST_IMG     = os.path.join(BASE_DIR, "models", "training_history.png")

EMOTION_MAP  = {"01": "neutral", "03": "happy", "04": "sad", "05": "angry"}
EMOJI_MAP    = {"happy": "😄", "sad": "😢", "angry": "😡", "neutral": "😐"}
COLOR_MAP    = {
    "happy":   "#f59e0b",
    "sad":     "#60a5fa",
    "angry":   "#f87171",
    "neutral": "#a78bfa",
}

# ────────────────────────────────────────────────────────────────────────────
# MODEL LOADING (cached)
# ────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_assets():
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(LE_PATH, "rb") as f:
        le = pickle.load(f)
    stats = np.load(NORM_PATH)
    return model, le, float(stats["mean"]), float(stats["std"])

# ────────────────────────────────────────────────────────────────────────────
# DEMO SAMPLE PICKER  — one per emotion from RAVDESS
# ────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def get_demo_samples():
    """Return one representative wav path per emotion from RAVDESS."""
    samples = {}
    wav_files = glob.glob(
        os.path.join(RAVDESS_DIR, "**", "*.wav"), recursive=True
    )
    for wav in wav_files:
        parts = os.path.basename(wav).replace(".wav", "").split("-")
        if len(parts) < 3:
            continue
        code = parts[2]
        if code in EMOTION_MAP and EMOTION_MAP[code] not in samples:
            samples[EMOTION_MAP[code]] = wav
        if len(samples) == 4:
            break
    return samples  # {"happy": path, "sad": path, ...}

# ────────────────────────────────────────────────────────────────────────────
# FEATURE EXTRACTION  (same pipeline as training)
# ────────────────────────────────────────────────────────────────────────────
def extract_features(file_path, mean, std, n_mfcc=40, max_pad_len=174):
    # CRITICAL: Match 22050Hz + Normalization from training
    audio, sr = librosa.load(file_path, sr=22050, res_type="soxr_hq")
    audio = librosa.util.normalize(audio)
    
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
    if mfccs.shape[1] < max_pad_len:
        mfccs = np.pad(mfccs, ((0, 0), (0, max_pad_len - mfccs.shape[1])), mode="constant")
    else:
        mfccs = mfccs[:, :max_pad_len]
    
    # Use training mean/std
    mfccs = (mfccs - mean) / (std + 1e-8)
    return mfccs[np.newaxis, ..., np.newaxis]   # (1, 40, 174, 1)

# ────────────────────────────────────────────────────────────────────────────
# WAVEFORM & SPECTROGRAM PLOTS
# ────────────────────────────────────────────────────────────────────────────
def plot_waveform(file_path):
    y, sr = librosa.load(file_path, sr=22050, duration=10, res_type="soxr_hq")
    y = librosa.util.normalize(y)
    times = np.linspace(0, len(y) / sr, num=len(y))
    fig, ax = plt.subplots(figsize=(8, 1.4))
    fig.patch.set_facecolor("#1e1b4b")
    ax.set_facecolor("#1e1b4b")
    ax.plot(times, y, color="#a78bfa", linewidth=0.6, alpha=0.9)
    ax.fill_between(times, y, alpha=0.25, color="#8b5cf6")
    ax.set_xlim(0, times[-1])
    ax.axis("off")
    plt.tight_layout(pad=0)
    return fig

def plot_spectrogram(file_path):
    import librosa.display
    y, sr = librosa.load(file_path, sr=22050, duration=10, res_type="soxr_hq")
    y = librosa.util.normalize(y)
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
    S_dB = librosa.power_to_db(S, ref=np.max)
    fig, ax = plt.subplots(figsize=(8, 2.2))
    fig.patch.set_facecolor("#1e1b4b")
    ax.set_facecolor("#1e1b4b")
    img = librosa.display.specshow(S_dB, x_axis='time', y_axis='mel', sr=sr, fmax=8000, ax=ax, cmap='magma')
    ax.axis("off")
    plt.tight_layout(pad=0)
    return fig

# ────────────────────────────────────────────────────────────────────────────
# PROBABILITY RADAR-STYLE BAR CHART
# ────────────────────────────────────────────────────────────────────────────
def plot_probabilities(probs_dict, predicted_label):
    emotions = list(probs_dict.keys())
    values   = [probs_dict[e] * 100 for e in emotions]
    colors   = [COLOR_MAP.get(e, "#a78bfa") for e in emotions]

    fig, ax = plt.subplots(figsize=(7, 3.2))
    fig.patch.set_facecolor("#1e1b4b")
    ax.set_facecolor("#1e1b4b")

    y_pos = np.arange(len(emotions))
    bars = ax.barh(
        y_pos, values, color=colors, height=0.65, edgecolor="none",
    )
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{EMOJI_MAP.get(e,'')} {e.capitalize()}" for e in emotions], color="white", fontsize=11, fontweight="500")

    for bar, val in zip(bars, values):
        ax.text(
            val + 1.5, bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%", va="center", fontsize=11,
            color="white", fontweight="700",
        )
    ax.set_xlim(0, 115)
    ax.tick_params(colors="white", labelsize=10, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.xaxis.set_visible(False)
    plt.tight_layout(pad=0.5)
    return fig

# ────────────────────────────────────────────────────────────────────────────
# RUN INFERENCE
# ────────────────────────────────────────────────────────────────────────────
def run_inference(file_path, model, le, mean, std):
    X     = extract_features(file_path, mean, std)
    proba = model.predict(X, verbose=0)[0]
    idx   = int(np.argmax(proba))
    label = le.classes_[idx]
    conf  = float(proba[idx])
    probs = {cls: float(p) for cls, p in zip(le.classes_, proba)}
    return label, conf, probs

# ────────────────────────────────────────────────────────────────────────────
# MAIN APP
# ────────────────────────────────────────────────────────────────────────────
def main():

    # ── HERO BANNER ──────────────────────────────────────────────────────────
    st.markdown("""
    <div class="hero-banner">
        <p class="hero-title">🎙️ EmotiVoice AI</p>
        <p class="hero-sub">
            Deep-learning speech emotion recognition powered by CNN + MFCCs
        </p>
        <div class="badge-row">
            <span class="badge">RAVDESS Dataset</span>
            <span class="badge">CNN Model</span>
            <span class="badge">4 Emotions</span>
            <span class="badge">MFCC Features</span>
            <span class="badge">TensorFlow 2.x</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── LOAD MODEL ───────────────────────────────────────────────────────────
    try:
        with st.spinner("Loading model..."):
            model, le, mean, std = load_assets()
    except FileNotFoundError as e:
        st.error(f"Model files not found. Run **run_all.py** first.\n\n`{e}`")
        st.stop()

    demo_samples = get_demo_samples()

    # ── SIDEBAR STATS ────────────────────────────────────────────────────────
    import json
    model_accuracy = 0.0
    if os.path.exists(STATS_JSON):
        try:
            with open(STATS_JSON, "r") as f:
                sdata = json.load(f)
                model_accuracy = sdata.get("test_accuracy", 0.0)
        except: pass

    # ── LAYOUT: left main | right sidebar ───────────────────────────────────
    col_main, col_side = st.columns([3, 1.4], gap="large")

    # ════════════════════════════════════════════════════════════════
    #  LEFT COLUMN -- Upload + Results
    # ════════════════════════════════════════════════════════════════
    with col_main:

        # ── STATUS -------------------------------------------------------
        st.markdown("""
        <div class="glass-card" style="padding:0.9rem 1.4rem; display:flex; align-items:center; gap:.7rem;">
            <span style="font-size:1.3rem;">✅</span>
            <span style="color:#86efac; font-weight:600;">Model ready &nbsp;·&nbsp;
            <span style="color:rgba(255,255,255,0.55); font-weight:400;">
            Upload or pick a demo sample below</span></span>
        </div>
        """, unsafe_allow_html=True)

        # ── DEMO SAMPLES --------------------------------------------------
        st.markdown('<p class="section-title">🎵 Try a Demo Sample</p>', unsafe_allow_html=True)
        st.caption("Pick a real RAVDESS clip to test the model instantly:")

        demo_file_path = None
        selected_demo = st.session_state.get("demo_label", None)
        demo_cols = st.columns(len(demo_samples))
        for i, (emotion, path) in enumerate(demo_samples.items()):
            with demo_cols[i]:
                emoji = EMOJI_MAP.get(emotion, "🎵")
                is_active = (selected_demo == emotion)
                btn_label = f"✓ {emoji} {emotion.capitalize()}" if is_active else f"{emoji} {emotion.capitalize()}"
                if st.button(btn_label, key=f"demo_{emotion}", use_container_width=True):
                    st.session_state["demo_path"]    = path
                    st.session_state["demo_label"]   = emotion
                    st.session_state.pop("last_result", None)
                    st.rerun()

        st.markdown('<div style="margin-top:2.5rem;"></div>', unsafe_allow_html=True)
        
        # ── FILE UPLOADER ------------------------------------------------
        st.markdown('<p class="section-title">📁 Upload Your Audio</p>', unsafe_allow_html=True)
        uploaded = st.file_uploader(
            "Choose a .wav, .mp3, or .mpeg file",
            type=["wav", "mp3", "mpeg"],
            label_visibility="collapsed",
        )
        st.caption("💡 Tip: Use clean speech recordings (2+ seconds) for best accuracy")
        st.markdown("---")

        # ── DETERMINE ACTIVE FILE ----------------------------------------
        active_path  = None
        active_label = None   # known label (demo only)

        if uploaded is not None:
            # Uploaded file takes priority; clear any cached demo
            st.session_state.pop("demo_path",    None)
            st.session_state.pop("demo_label",   None)
            st.session_state.pop("last_result",  None)
            ext = os.path.splitext(uploaded.name)[-1].lower() or ".wav"
            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                tmp.write(uploaded.read())
                active_path = tmp.name
        elif "demo_path" in st.session_state:
            active_path  = st.session_state["demo_path"]
            active_label = st.session_state.get("demo_label")

        if active_path and not os.path.exists(active_path):
            st.warning("Demo file not found. Please pick another sample.")
            st.session_state.pop("demo_path", None)
            active_path = None

        # ── AUDIO PLAYER + WAVEFORM + INFERENCE --------------------------
        # ── AUDIO PLAYER + WAVEFORM + INFERENCE --------------------------
        if active_path:
            st.markdown('<p class="section-title" style="margin-top:2rem;">▶ Audio Preview</p>', unsafe_allow_html=True)

            # MIME
            ext_lower = os.path.splitext(active_path)[-1].lower()
            mime = "audio/wav" if ext_lower == ".wav" else "audio/mpeg"
            with open(active_path, "rb") as af:
                st.audio(af.read(), format=mime)

            # Visualizations
            vcol1, vcol2 = st.columns(2)
            with vcol1:
                try:
                    wfig = plot_waveform(active_path)
                    st.markdown('<p style="color:rgba(255,255,255,0.5); font-size:0.8rem; text-align:center; margin-bottom:0;">WAVEFORM</p>', unsafe_allow_html=True)
                    st.pyplot(wfig, use_container_width=True)
                    plt.close(wfig)
                except Exception: pass
            with vcol2:
                try:
                    sfig = plot_spectrogram(active_path)
                    st.markdown('<p style="color:rgba(255,255,255,0.5); font-size:0.8rem; text-align:center; margin-bottom:0;">MEL SPECTROGRAM</p>', unsafe_allow_html=True)
                    st.pyplot(sfig, use_container_width=True)
                    plt.close(sfig)
                except Exception: pass

            if active_label:
                st.info(f"This is a **{active_label.capitalize()}** clip from the RAVDESS dataset (known label).")

            # ── ANALYZE BUTTON -------------------------------------------
            if st.button("🔍  Analyze Emotion", type="primary", use_container_width=True):
                with st.spinner("Extracting MFCCs and running CNN..."):
                    try:
                        pred_label, conf, probs = run_inference(
                            active_path, model, le, mean, std
                        )
                        st.session_state["last_result"] = (pred_label, conf, probs)
                    except Exception as e:
                        st.error(f"Error processing audio: {e}")
                        st.session_state.pop("last_result", None)

            # ── RESULTS --------------------------------------------------
            if "last_result" in st.session_state:
                pred_label, conf, probs = st.session_state["last_result"]
                emoji = EMOJI_MAP.get(pred_label, "🎵")

                conf_class = "high-conf" if conf >= 0.6 else ("mid-conf" if conf >= 0.4 else "low-conf")
                conf_label = "High Confidence" if conf >= 0.6 else ("Moderate" if conf >= 0.4 else "Low Confidence")

                st.markdown(f"""
                <div class="result-card">
                    <p class="emotion-emoji">{emoji}</p>
                    <p class="emotion-label">{pred_label.capitalize()}</p>
                    <p class="emotion-confidence">Detected Emotion</p>
                    <span class="confidence-pill {conf_class}">{conf*100:.1f}% &nbsp;·&nbsp; {conf_label}</span>
                </div>
                """, unsafe_allow_html=True)

                # Probability bars
                st.markdown('<p class="section-title" style="margin-top:2rem;">📊 Emotion Probabilities</p>', unsafe_allow_html=True)
                pfig = plot_probabilities(probs, pred_label)
                st.pyplot(pfig, use_container_width=True)
                plt.close(pfig)

                # Accuracy check for demo samples
                if active_label:
                    if pred_label == active_label:
                        st.success(f"✅ Correct! Model predicted **{pred_label}** — matches the known label.")
                    else:
                        st.warning(f"⚠️ Model predicted **{pred_label}** but the true label is **{active_label}**.")

                # Low confidence warning
                if conf < 0.40:
                    st.warning("⚠️ Very low confidence. Try a longer, cleaner speech recording.")

            # Cleanup temp file
            if uploaded is not None and active_path and os.path.exists(active_path):
                try:
                    os.unlink(active_path)
                except Exception:
                    pass

    # ════════════════════════════════════════════════════════════════
    #  RIGHT COLUMN -- Stats + How it Works
    # ════════════════════════════════════════════════════════════════
    with col_side:

        # ── MODEL STATS ──────────────────────────────────────────────────
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<p class="section-title">🧠 Model Info</p>', unsafe_allow_html=True)

        if model_accuracy > 0:
            st.markdown(f"""
            <div style="text-align:center; padding: 0.5rem 0 1.2rem 0;">
                <p style="color:rgba(255,255,255,0.6); font-size:0.8rem; margin:0; text-transform:uppercase; letter-spacing:0.1em;">Test Accuracy</p>
                <p style="color:#22c55e; font-size:2.8rem; font-weight:900; margin:0; line-height:1;">{model_accuracy*100:.1f}<span style="font-size:1.5rem;">%</span></p>
            </div>
            <hr style="margin-top:0;">
            """, unsafe_allow_html=True)

        s1, s2 = st.columns(2)
        with s1:
            st.markdown('<div class="stat-box"><div class="stat-num">4</div><div class="stat-label">Emotions</div></div>', unsafe_allow_html=True)
        with s2:
            st.markdown('<div class="stat-box"><div class="stat-num">40</div><div class="stat-label">MFCCs</div></div>', unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        s3, s4 = st.columns(2)
        with s3:
            st.markdown('<div class="stat-box"><div class="stat-num">CNN</div><div class="stat-label">Model</div></div>', unsafe_allow_html=True)
        with s4:
            st.markdown('<div class="stat-box"><div class="stat-num">4</div><div class="stat-label">Conv Blocks</div></div>', unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

        # ── EMOTION LEGEND ───────────────────────────────────────────────
        emotion_html = "".join([f"""
            <div style="display:flex; align-items:center; gap:.6rem; margin-bottom:.5rem;">
                <span style="font-size:1.4rem; min-width:30px;">{EMOJI_MAP.get(em, "")}</span>
                <span style="color:#e2e8f0; font-weight:500; min-width:70px;">{em.capitalize()}</span>
                <span style="flex:1; height:6px; border-radius:3px; background: linear-gradient(90deg, {COLOR_MAP.get(em, "#a78bfa")}, {COLOR_MAP.get(em, "#a78bfa")}33);"></span>
            </div>""" for em in EMOJI_MAP.keys()])
        
        st.markdown(f'<div class="glass-card"><p class="section-title">🎭 Emotions</p>{emotion_html}</div>', unsafe_allow_html=True)

        # ── HOW IT WORKS ─────────────────────────────────────────────────
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<p class="section-title">⚙️ How It Works</p>', unsafe_allow_html=True)
        steps = [
            ("🎤", "Load & normalize audio"),
            ("〰️", "Compute 40 MFCCs"),
            ("🔲", "Reshape → (40×174×1)"),
            ("🧠", "4-block CNN forward pass"),
            ("📊", "Softmax → 4 probabilities"),
            ("🏆", "argmax → Emotion"),
        ]
        for icon, desc in steps:
            st.markdown(f"""
            <div style="display:flex; align-items:center; gap:.55rem; margin-bottom:.5rem;">
                <span>{icon}</span>
                <span style="color:rgba(255,255,255,0.72); font-size:.87rem;">{desc}</span>
            </div>
            """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        # ── PERFORMANCE ──────────────────────────────────────────────────
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<p class="section-title">📈 Performance</p>', unsafe_allow_html=True)
        
        tab_mat, tab_hist = st.tabs(["Confusion Matrix", "History"])
        with tab_mat:
            if os.path.exists(CONF_MAT_IMG):
                st.image(CONF_MAT_IMG, use_container_width=True)
            else:
                st.caption("Run training to see Matrix")
        with tab_hist:
            if os.path.exists(HIST_IMG):
                st.image(HIST_IMG, use_container_width=True)
            else:
                st.caption("Run training to see History")
        
        st.markdown("</div>", unsafe_allow_html=True)

        # ── DATASET INFO ─────────────────────────────────────────────────
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<p class="section-title">📂 Dataset</p>', unsafe_allow_html=True)
        total = len(glob.glob(os.path.join(RAVDESS_DIR, "**", "*.wav"), recursive=True))
        st.markdown(f"""
        <div style="color:rgba(255,255,255,0.7); font-size:.88rem; line-height:1.7;">
            <b style="color:#c4b5fd;">RAVDESS</b><br>
            24 professional actors<br>
            {total} audio files found<br>
            Emotions: Neutral, Happy, Sad, Angry
        </div>
        """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
