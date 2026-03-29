"""
========================================
STEP 4 + 5: BUILD & TRAIN THE CNN MODEL
Speech Emotion Recognition Project
========================================

WHY CNN FOR AUDIO?
------------------
An MFCC is a 2D matrix (time × frequency coefficients).
This is structurally similar to a grayscale image!

A CNN learns local patterns — in images that's edges/textures.
In MFCCs, that's rhythmic patterns and tonal shifts that encode emotion.

HOW THE MODEL WORKS (simplified):
  Conv layer  → scan for local patterns (e.g. sharp pitch rise = happy?)
  MaxPooling  → keep only the strongest patterns, discard noise
  BatchNorm   → keep training stable and fast
  Dropout     → randomly ignore 30% of neurons → prevents memorizing training data
  Dense       → combine all patterns into a final decision
  Softmax     → output 4 probabilities (one per emotion), must sum to 1.0
"""

import numpy as np
import pickle
import matplotlib.pyplot as plt
import os

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten,
    Dense, Dropout, BatchNormalization
)
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
)
from tensorflow.keras.optimizers import Adam

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

# ─────────────────────────────────────────────
# LOAD PROCESSED DATA FROM STEP 3
# ─────────────────────────────────────────────


def load_data(path="data/processed_data.npz"):
    data = np.load(path, allow_pickle=True)
    X_train = data['X_train']
    X_val = data['X_val']
    X_test = data['X_test']
    y_train = data['y_train']
    y_val = data['y_val']
    y_test = data['y_test']
    n_classes = int(data['n_classes'])

    print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    print(f"Input shape per sample: {X_train.shape[1:]}")
    print(f"Classes: {n_classes}")
    return X_train, X_val, X_test, y_train, y_val, y_test, n_classes


# ─────────────────────────────────────────────
# BUILD THE CNN MODEL
# ─────────────────────────────────────────────
def build_cnn(input_shape, n_classes):
    """
    Build a 3-block CNN for emotion classification.

    input_shape : (40, 174, 1) — (mfcc_coefficients, time_steps, channels)
    n_classes   : 4 (happy, sad, angry, neutral)
    """
    model = Sequential([

        # ─── BLOCK 1 ───────────────────────────────
        # 32 filters of size 3×3 scan for basic patterns
        Conv2D(32, kernel_size=(3, 3), activation='relu',
               padding='same', input_shape=input_shape),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        # ─── BLOCK 2 ───────────────────────────────
        # 64 filters learn more complex combinations
        Conv2D(64, kernel_size=(3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        # ─── BLOCK 3 ───────────────────────────────
        # 128 filters learn high-level emotion features
        Conv2D(128, kernel_size=(3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.30),

        # ─── CLASSIFIER HEAD ───────────────────────
        Flatten(),                         # (40, 174, 128) → flat vector
        Dense(256, activation='relu'),
        Dropout(0.40),
        Dense(n_classes, activation='softmax')  # final output: 4 probabilities
    ])

    return model


# ─────────────────────────────────────────────
# COMPILE THE MODEL
# ─────────────────────────────────────────────
def compile_model(model, learning_rate=0.001):
    """
    optimizer   : Adam — adapts learning rate automatically (best default choice)
    loss        : categorical_crossentropy — standard for multi-class classification
    metrics     : accuracy — what % of predictions are correct
    """
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    model.summary()  # print architecture table
    return model


# ─────────────────────────────────────────────
# TRAINING CALLBACKS
# ─────────────────────────────────────────────
def get_callbacks():
    """
    EarlyStopping      : stop training when validation loss stops improving
                         (prevents wasting time + overfitting)
    ReduceLROnPlateau  : if stuck, halve the learning rate and try again
    ModelCheckpoint    : automatically save the best model weights
    """
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=10,          # wait 10 epochs before stopping
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,           # halve the LR
            patience=5,
            min_lr=1e-6,
            verbose=1
        ),
        ModelCheckpoint(
            filepath='models/best_model.keras',
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
    ]
    return callbacks


# ─────────────────────────────────────────────
# TRAIN THE MODEL
# ─────────────────────────────────────────────
def train_model(model, X_train, y_train, X_val, y_val, epochs=50, batch_size=32):
    """
    epochs     : max training iterations (EarlyStopping will cut it short)
    batch_size : process 32 samples at a time before updating weights
    """
    print(f"\nStarting training...")
    print(f"  Epochs: up to {epochs} (EarlyStopping may stop earlier)")
    print(f"  Batch size: {batch_size}")

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=get_callbacks(),
        verbose=1
    )

    return history


# ─────────────────────────────────────────────
# STEP 5: PLOT TRAINING CURVES
# ─────────────────────────────────────────────
def plot_training_history(history):
    """
    Plot accuracy and loss over epochs.

    What to look for:
    - Both curves should trend downward/upward together.
    - If val_loss goes UP while train_loss goes DOWN → overfitting.
    - If both stagnate early → underfitting (need bigger model or more data).
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Training History — Speech Emotion Recognition", fontsize=14)

    # ── Accuracy ──────────────────────────
    axes[0].plot(history.history['accuracy'],
                 label='Train accuracy', color='steelblue')
    axes[0].plot(history.history['val_accuracy'],
                 label='Val accuracy',   color='orange', linestyle='--')
    axes[0].set_title('Accuracy per epoch')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # ── Loss ──────────────────────────────
    axes[1].plot(history.history['loss'],
                 label='Train loss', color='steelblue')
    axes[1].plot(history.history['val_loss'], label='Val loss',
                 color='orange', linestyle='--')
    axes[1].set_title('Loss per epoch')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("results/training_history.png", dpi=150)
    plt.show()
    print("Saved: results/training_history.png")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    # Load data
    X_train, X_val, X_test, y_train, y_val, y_test, n_classes = load_data()

    input_shape = X_train.shape[1:]  # e.g. (40, 174, 1)

    # Build + compile model
    model = build_cnn(input_shape, n_classes)
    model = compile_model(model, learning_rate=0.001)

    # Train
    history = train_model(
        model,
        X_train, y_train,
        X_val, y_val,
        epochs=50,
        batch_size=32
    )

    # Plot results
    plot_training_history(history)

    # Final evaluation on validation set
    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    print(f"\n Final validation accuracy: {val_acc*100:.2f}%")
    print(f" Final validation loss: {val_loss:.4f}")
    print(f"\n Best model saved to: models/best_model.keras")
    print(f" Ready for Step 6!")
