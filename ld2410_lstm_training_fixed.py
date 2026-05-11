"""
================================================================================
LD2410 LSTM TRAINING (FIXED VERSION)
- Full 100 epochs (no early-stop stopping early)
- Saves best checkpoint and reloads best at end
- Fixes "flat predictions" using target scaling + balanced sample weights
- Generates ALL plots
- FIXED: TFLite export using concrete function approach
================================================================================

RUN:
  python ld2410_lstm_training_fixed.py --features processed/all_features_combined.csv --output models

REQUIREMENTS:
  pip install numpy pandas scikit-learn matplotlib tensorflow
"""

from __future__ import annotations

import os
import re
import json
import math
import time
import argparse
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    confusion_matrix
)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.regularizers import l2
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ReduceLROnPlateau, ModelCheckpoint, EarlyStopping

# =========================
# GLOBAL CONFIG
# =========================
CONFIG: Dict[str, Any] = {
    # Data
    "sequence_length": 50,
    "sequence_stride": 1,
    "test_size": 0.15,
    "val_size": 0.15,

    # Model
    "lstm_units": [64, 32],
    "dense_units": [64, 32],
    "dropout": 0.10,
    "l2": 1e-4,
    "learning_rate": 1e-3,

    # Training
    "epochs": 100,
    "batch_size": 32,
    "use_early_stopping": False,
    "patience": 30,
    "clipnorm": 1.0,

    # Loss
    "loss": "huber",
    "huber_delta": 1.0,

    # Balancing
    "use_sample_weights": True,
    "weight_bins": 6,
    "max_sample_weight": 5.0,

    # TFLite
    "force_static_unroll_for_tflite": True,
}


# =========================
# UTILITIES
# =========================
def set_seeds(seed: int = 42) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def now_str() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def safe_mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def print_box(title: str, lines: List[str]) -> None:
    width = max(len(title), *(len(x) for x in lines)) + 6
    print("\n" + "=" * width)
    print(title.center(width))
    print("=" * width)
    for ln in lines:
        print(ln)
    print("=" * width + "\n")


def try_import_scipy_stats():
    try:
        from scipy import stats
        return stats
    except Exception:
        return None


# =========================
# COLUMN SELECTION
# =========================
def find_target_column(df: pd.DataFrame) -> str:
    for c in df.columns:
        if c.strip().lower() == "resp_respiration_rate_bpm":
            return c
    candidates = []
    for c in df.columns:
        lc = c.lower()
        if "respiration" in lc and ("bpm" in lc or "rate" in lc):
            candidates.append(c)
    if candidates:
        return candidates[0]
    for c in df.columns:
        lc = c.lower()
        if "resp" in lc and pd.api.types.is_numeric_dtype(df[c]):
            return c
    raise ValueError("Target column not found.")


def find_group_column(df: pd.DataFrame) -> Optional[str]:
    for c in ["session_id", "session", "recording_id", "trial_id"]:
        if c in df.columns:
            return c
    return None


def select_feature_columns(df: pd.DataFrame, target_col: str) -> List[str]:
    exclude_patterns = [
        "segment", "session", "subject", "index", "label", "file",
        "unnamed", "posture", "environment", "distance", "gate"
    ]
    feats: List[str] = []
    for col in df.columns:
        if col == target_col:
            continue
        lc = col.lower()
        if any(p in lc for p in exclude_patterns):
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            feats.append(col)
    if not feats:
        raise ValueError("No numeric feature columns found.")
    return feats


# =========================
# SEQUENCE CREATION
# =========================
def create_sequences_grouped(
    X: np.ndarray,
    y: np.ndarray,
    groups: Optional[np.ndarray],
    seq_len: int,
    stride: int = 1
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    X_seq, y_seq, g_seq = [], [], []

    if groups is None:
        n = len(X)
        for i in range(0, n - seq_len + 1, stride):
            X_seq.append(X[i:i + seq_len])
            y_seq.append(y[i + seq_len - 1])
            g_seq.append("all")
        return np.array(X_seq, dtype=np.float32), np.array(y_seq, dtype=np.float32), np.array(g_seq)

    unique = pd.Series(groups).astype(str).values
    df_idx = pd.DataFrame({"g": unique, "i": np.arange(len(unique))})
    for g, sub in df_idx.groupby("g", sort=False):
        idxs = sub["i"].to_numpy()
        if len(idxs) < seq_len:
            continue
        for start in range(0, len(idxs) - seq_len + 1, stride):
            win = idxs[start:start + seq_len]
            X_seq.append(X[win])
            y_seq.append(y[win[-1]])
            g_seq.append(g)

    return np.array(X_seq, dtype=np.float32), np.array(y_seq, dtype=np.float32), np.array(g_seq)


def ensure_enough_sequences(
    Xs: np.ndarray,
    y_bpm: np.ndarray,
    groups: Optional[np.ndarray],
    seq_len: int,
    stride: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    X_seq, y_seq_bpm, g_seq = create_sequences_grouped(Xs, y_bpm, groups, seq_len, stride=stride)

    if len(X_seq) >= 200:
        return X_seq, y_seq_bpm, g_seq, seq_len

    print("[WARNING] Too few sequences with grouping. Falling back to global sequencing...")
    X_seq, y_seq_bpm, g_seq = create_sequences_grouped(Xs, y_bpm, None, seq_len, stride=stride)
    if len(X_seq) >= 200:
        return X_seq, y_seq_bpm, g_seq, seq_len

    new_len = min(seq_len, 30)
    new_len = max(new_len, 10)
    if new_len != seq_len:
        print(f"[WARNING] Auto-reducing sequence_length {seq_len} -> {new_len}")
        X_seq, y_seq_bpm, g_seq = create_sequences_grouped(Xs, y_bpm, None, new_len, stride=stride)

    if len(X_seq) < 30:
        raise ValueError("Too few sequences created.")

    return X_seq, y_seq_bpm, g_seq, new_len


# =========================
# SPLITTING
# =========================
def split_train_val_test(
    X: np.ndarray,
    y: np.ndarray,
    g: Optional[np.ndarray],
    test_size: float,
    val_size: float,
    seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if g is None:
        X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=test_size, random_state=seed)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size / (1.0 - test_size), random_state=seed
        )
        return X_train, X_val, X_test, y_train, y_val, y_test

    g = np.array(g)
    unique_groups = np.unique(g)
    if len(unique_groups) < 6:
        print("[WARNING] Too few unique sessions for group split. Using random split.")
        X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=test_size, random_state=seed)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size / (1.0 - test_size), random_state=seed
        )
        return X_train, X_val, X_test, y_train, y_val, y_test

    gss1 = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    trainval_idx, test_idx = next(gss1.split(X, y, groups=g))
    X_trainval, X_test = X[trainval_idx], X[test_idx]
    y_trainval, y_test = y[trainval_idx], y[test_idx]
    g_trainval = g[trainval_idx]

    if len(X_test) < 50:
        print("[WARNING] Group split produced too small test set. Using random split.")
        X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=test_size, random_state=seed)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size / (1.0 - test_size), random_state=seed
        )
        return X_train, X_val, X_test, y_train, y_val, y_test

    gss2 = GroupShuffleSplit(n_splits=1, test_size=val_size / (1.0 - test_size), random_state=seed)
    train_idx, val_idx = next(gss2.split(X_trainval, y_trainval, groups=g_trainval))
    X_train, X_val = X_trainval[train_idx], X_trainval[val_idx]
    y_train, y_val = y_trainval[train_idx], y_trainval[val_idx]

    if len(X_val) < 50:
        print("[WARNING] Group split produced too small val set. Using random split.")
        X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=test_size, random_state=seed)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size / (1.0 - test_size), random_state=seed
        )
        return X_train, X_val, X_test, y_train, y_val, y_test

    return X_train, X_val, X_test, y_train, y_val, y_test


# =========================
# SAMPLE WEIGHTS
# =========================
def compute_sample_weights(
    y_train_bpm: np.ndarray,
    n_bins: int = 6,
    max_w: float = 5.0
) -> np.ndarray:
    y = y_train_bpm.astype(float).copy()
    qs = np.linspace(0, 1, n_bins + 1)
    edges = np.quantile(y, qs)
    edges = np.unique(edges)

    if len(edges) < 3:
        return np.ones_like(y, dtype=np.float32)

    bin_ids = np.digitize(y, edges[1:-1], right=True)
    counts = np.bincount(bin_ids, minlength=(bin_ids.max() + 1))
    counts[counts == 0] = 1
    med = np.median(counts[counts > 0])
    w = med / counts[bin_ids]
    w = np.clip(w, 1.0, max_w).astype(np.float32)
    return w


# =========================
# DATA LOADING
# =========================
def load_and_prepare_data(filepath: str) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray,
    MinMaxScaler, StandardScaler, List[str]
]:
    print_box("LOADING AND PREPARING DATA", [
        f"[INFO] File: {filepath}",
        f"[INFO] sequence_length={CONFIG['sequence_length']}, stride={CONFIG['sequence_stride']}"
    ])

    fp = Path(filepath)
    if not fp.exists():
        raise FileNotFoundError(f"File not found: {fp}")

    if fp.suffix.lower() == ".xlsx":
        df = pd.read_excel(fp)
    else:
        df = pd.read_csv(fp)

    print(f"[INFO] Loaded {len(df)} rows from: {fp}")

    target_col = find_target_column(df)
    feature_cols = select_feature_columns(df, target_col)
    group_col = find_group_column(df)

    print(f"[INFO] Target column: {target_col}")
    print(f"[INFO] #Features: {len(feature_cols)}")
    if group_col:
        print(f"[INFO] Group column: {group_col}")
        groups = df[group_col].astype(str).values
    else:
        print("[INFO] Group column: None")
        groups = None

    X = df[feature_cols].to_numpy(dtype=np.float32)
    y_bpm = df[target_col].to_numpy(dtype=np.float32)

    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    y_bpm = np.nan_to_num(y_bpm, nan=0.0, posinf=0.0, neginf=0.0)

    x_scaler = MinMaxScaler()
    Xs = x_scaler.fit_transform(X).astype(np.float32)

    seq_len = int(CONFIG["sequence_length"])
    stride = int(CONFIG["sequence_stride"])

    X_seq, y_seq_bpm, g_seq, used_len = ensure_enough_sequences(Xs, y_bpm, groups, seq_len, stride)
    if used_len != seq_len:
        CONFIG["sequence_length"] = used_len

    print(f"[INFO] Sequences shape: X={X_seq.shape}, y={y_seq_bpm.shape}")

    X_train, X_val, X_test, y_train_bpm, y_val_bpm, y_test_bpm = split_train_val_test(
        X_seq, y_seq_bpm, g_seq if (groups is not None) else None,
        test_size=float(CONFIG["test_size"]),
        val_size=float(CONFIG["val_size"]),
        seed=42
    )

    print(f"[INFO] Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    y_scaler = StandardScaler()
    y_train = y_scaler.fit_transform(y_train_bpm.reshape(-1, 1)).astype(np.float32).reshape(-1)
    y_val = y_scaler.transform(y_val_bpm.reshape(-1, 1)).astype(np.float32).reshape(-1)
    y_test = y_scaler.transform(y_test_bpm.reshape(-1, 1)).astype(np.float32).reshape(-1)

    return (
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        y_train_bpm, y_val_bpm, y_test_bpm,
        x_scaler, y_scaler, feature_cols
    )


# =========================
# MODEL
# =========================
def build_model(input_shape: Tuple[int, int], y_scaler: StandardScaler) -> keras.Model:
    y_mean = float(y_scaler.mean_[0])
    y_scale = float(y_scaler.scale_[0])

    y_mean_tf = tf.constant(y_mean, dtype=tf.float32)
    y_scale_tf = tf.constant(y_scale, dtype=tf.float32)

    def mae_bpm(y_true, y_pred):
        yt = y_true * y_scale_tf + y_mean_tf
        yp = y_pred * y_scale_tf + y_mean_tf
        return tf.reduce_mean(tf.abs(yt - yp))

    def rmse_bpm(y_true, y_pred):
        yt = y_true * y_scale_tf + y_mean_tf
        yp = y_pred * y_scale_tf + y_mean_tf
        return tf.sqrt(tf.reduce_mean(tf.square(yt - yp)))

    l2v = float(CONFIG["l2"])
    dr = float(CONFIG["dropout"])
    unroll_flag = bool(CONFIG.get("force_static_unroll_for_tflite", True))

    model = Sequential([
        Input(shape=input_shape),
        LSTM(CONFIG["lstm_units"][0], activation="tanh", return_sequences=True,
             unroll=unroll_flag, kernel_regularizer=l2(l2v), name="lstm_64"),
        Dropout(dr),
        LSTM(CONFIG["lstm_units"][1], activation="tanh", return_sequences=False,
             unroll=unroll_flag, kernel_regularizer=l2(l2v), name="lstm_32"),
        Dropout(dr),
        Dense(CONFIG["dense_units"][0], activation="relu", kernel_regularizer=l2(l2v), name="dense_64"),
        Dropout(dr),
        Dense(CONFIG["dense_units"][1], activation="relu", kernel_regularizer=l2(l2v), name="dense_32"),
        Dense(1, activation="linear", name="output"),
    ])

    if str(CONFIG.get("loss", "mse")).lower() == "huber":
        loss_fn = tf.keras.losses.Huber(delta=float(CONFIG.get("huber_delta", 1.0)))
    else:
        loss_fn = "mse"

    opt = Adam(
        learning_rate=float(CONFIG["learning_rate"]),
        clipnorm=float(CONFIG.get("clipnorm", 1.0))
    )

    model.compile(
        optimizer=opt,
        loss=loss_fn,
        metrics=["mae", mae_bpm, rmse_bpm]
    )

    return model


# =========================
# TRAINING
# =========================
def train_model(
    model: keras.Model,
    X_train: np.ndarray, y_train: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray,
    output_dir: Path,
    sample_weight: Optional[np.ndarray] = None
) -> keras.callbacks.History:
    ckpt_path = output_dir / "lstm_best.keras"

    callbacks = [
        ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=8,
            min_lr=1e-6, verbose=1
        ),
        ModelCheckpoint(
            str(ckpt_path), monitor="val_loss",
            save_best_only=True, verbose=0
        )
    ]

    if bool(CONFIG.get("use_early_stopping", False)):
        callbacks.insert(0, EarlyStopping(
            monitor="val_loss", patience=int(CONFIG["patience"]),
            restore_best_weights=False, verbose=1
        ))

    print_box("TRAINING", [
        f"[INFO] epochs={CONFIG['epochs']}",
        f"[INFO] batch_size={CONFIG['batch_size']}",
        f"[INFO] loss={CONFIG.get('loss','mse')}",
    ])

    hist = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=int(CONFIG["epochs"]),
        batch_size=int(CONFIG["batch_size"]),
        callbacks=callbacks,
        sample_weight=sample_weight,
        shuffle=True,
        verbose=1
    )

    if ckpt_path.exists():
        model.load_weights(str(ckpt_path))
        print(f"[OK] Reloaded BEST checkpoint: {ckpt_path}")

    return hist


# =========================
# EVALUATION
# =========================
def predict_bpm(model: keras.Model, X: np.ndarray, y_scaler: StandardScaler) -> np.ndarray:
    y_pred_scaled = model.predict(X, verbose=0).reshape(-1, 1)
    y_pred_bpm = y_scaler.inverse_transform(y_pred_scaled).reshape(-1)
    return y_pred_bpm


def evaluate_model(
    model: keras.Model,
    X_test: np.ndarray,
    y_test_scaled: np.ndarray,
    y_scaler: StandardScaler
) -> Dict[str, Any]:
    y_pred_bpm = predict_bpm(model, X_test, y_scaler)
    y_true_bpm = y_scaler.inverse_transform(y_test_scaled.reshape(-1, 1)).reshape(-1)

    rmse = float(np.sqrt(mean_squared_error(y_true_bpm, y_pred_bpm)))
    mae = float(mean_absolute_error(y_true_bpm, y_pred_bpm))
    r2 = float(r2_score(y_true_bpm, y_pred_bpm))
    errors = y_pred_bpm - y_true_bpm

    return {
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "y_true": y_true_bpm,
        "y_pred": y_pred_bpm,
        "errors": errors,
        "error_mean": float(np.mean(errors)),
        "error_std": float(np.std(errors)),
        "error_median": float(np.median(errors)),
    }


# =========================
# SAVING
# =========================
def save_keras_model(model: keras.Model, output_dir: Path) -> Path:
    path = output_dir / "lstm_model.keras"
    model.save(path, include_optimizer=False)
    print(f"[OK] Saved Keras model: {path}")
    return path


# =========================
# FIXED TFLITE EXPORT
# =========================
def export_tflite(
    model: keras.Model,
    output_dir: Path,
    seq_len: int,
    n_feat: int,
    y_scaler: StandardScaler
) -> Path:
    """
    FIXED VERSION: Uses concrete function approach to avoid "layer never called" error.
    """
    print("[INFO] Starting TFLite export (FIXED method)...")
    
    y_scale = float(y_scaler.scale_[0])
    y_mean = float(y_scaler.mean_[0])
    
    # Use tf.function with concrete function - avoids layer building issues
    @tf.function(input_signature=[
        tf.TensorSpec(shape=[1, seq_len, n_feat], dtype=tf.float32, name="input")
    ])
    def inference_fn(x):
        output_scaled = model(x, training=False)
        output_bpm = output_scaled * y_scale + y_mean
        return output_bpm
    
    concrete_fn = inference_fn.get_concrete_function()
    
    def try_convert(supported_ops, lower_tensorlist=None):
        converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_fn], inference_fn)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_ops = supported_ops
        if lower_tensorlist is not None:
            converter._experimental_lower_tensor_list_ops = lower_tensorlist
        return converter.convert()
    
    used_select_ops = False
    out_path = output_dir / "lstm_model.tflite"
    
    try:
        tflite_bytes = try_convert([tf.lite.OpsSet.TFLITE_BUILTINS])
        print("[OK] TFLite conversion: BUILTINS only")
    except Exception as e1:
        print(f"[WARNING] BUILTINS failed: {e1}")
        print("[INFO] Trying SELECT_TF_OPS fallback...")
        try:
            tflite_bytes = try_convert(
                [tf.lite.OpsSet.TFLITE_BUILTINS, tf.lite.OpsSet.SELECT_TF_OPS],
                lower_tensorlist=False
            )
            used_select_ops = True
            out_path = output_dir / "lstm_model_select_ops.tflite"
            print("[OK] TFLite conversion: SELECT_TF_OPS fallback")
        except Exception as e2:
            print(f"[ERROR] TFLite conversion failed: {e2}")
            print("[WARNING] Keras model saved, but TFLite export failed.")
            return None

    out_path.write_bytes(tflite_bytes)
    print(f"[OK] Saved TFLite: {out_path} ({len(tflite_bytes)/1024:.1f} KB)")
    
    if used_select_ops:
        print("[IMPORTANT] SELECT_TF_OPS models may NOT run on ESP32 TFLite Micro.")
    
    return out_path


def generate_c_header(tflite_path: Path, output_dir: Path) -> Path:
    if tflite_path is None:
        print("[WARNING] No TFLite model to generate header from.")
        return None
        
    data = tflite_path.read_bytes()
    header_path = output_dir / (tflite_path.stem + ".h")

    arr_name = re.sub(r"[^a-zA-Z0-9_]", "_", tflite_path.stem)
    with open(header_path, "w", encoding="utf-8") as f:
        f.write("#pragma once\n\n")
        f.write("#include <cstdint>\n\n")
        f.write(f"// Model: {tflite_path.name}\n")
        f.write(f"// Size: {len(data)} bytes\n\n")
        f.write(f"alignas(16) const unsigned char {arr_name}[] = {{\n")

        for i in range(0, len(data), 12):
            chunk = data[i:i + 12]
            f.write("  " + ", ".join(f"0x{b:02x}" for b in chunk) + ",\n")

        f.write("};\n\n")
        f.write(f"const unsigned int {arr_name}_len = {len(data)};\n")

    print(f"[OK] Generated C header: {header_path}")
    return header_path


# =========================
# PLOTTING (SIMPLIFIED)
# =========================
def save_fig(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"[PLOT] {path.name}")


def plot_summary_report(history, results, output_dir: Path) -> None:
    fig = plt.figure(figsize=(12, 6))
    ax = fig.add_subplot(111)
    ax.axis("off")

    best_epoch = int(np.argmin(history.history["val_loss"]) + 1)
    total_epochs = len(history.history["loss"])

    lines = [
        f"Architecture: LSTM({CONFIG['lstm_units'][0]}) -> LSTM({CONFIG['lstm_units'][1]}) -> Dense",
        f"Epochs: {total_epochs}/{CONFIG['epochs']}    Best Epoch: {best_epoch}",
        f"TEST: RMSE = {results['rmse']:.4f} BPM | MAE = {results['mae']:.4f} BPM | R² = {results['r2']:.4f}",
    ]

    ax.text(0.5, 0.85, "LSTM TRAINING SUMMARY", ha="center", va="center", fontsize=16, fontweight="bold")
    y = 0.65
    for ln in lines:
        ax.text(0.5, y, ln, ha="center", va="center", fontsize=11)
        y -= 0.12

    save_fig(fig, output_dir / "00_summary_report.png")


def plot_training_curves(history, output_dir: Path) -> None:
    loss = np.array(history.history["loss"])
    val_loss = np.array(history.history["val_loss"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    best_epoch = int(np.argmin(val_loss) + 1)

    ax1.plot(loss, label="Train Loss")
    ax1.plot(val_loss, label="Val Loss")
    ax1.axvline(best_epoch - 1, linestyle="--", label=f"Best: {best_epoch}")
    ax1.set_title("Loss")
    ax1.set_xlabel("Epoch")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    train_mae = np.array(history.history.get("mae", []))
    val_mae = np.array(history.history.get("val_mae", []))
    if len(train_mae):
        ax2.plot(train_mae, label="Train MAE")
        ax2.plot(val_mae, label="Val MAE")
        ax2.set_title("MAE")
        ax2.set_xlabel("Epoch")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

    save_fig(fig, output_dir / "01_training_curves.png")


def plot_predictions(results, output_dir: Path) -> None:
    y_true = results["y_true"]
    y_pred = results["y_pred"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    ax1.scatter(y_true, y_pred, alpha=0.8)
    mn, mx = float(np.min(y_true)), float(np.max(y_true))
    ax1.plot([mn, mx], [mn, mx], linestyle="--", label="Perfect")
    ax1.set_title(f"Predictions (R²={results['r2']:.4f})")
    ax1.set_xlabel("Actual (BPM)")
    ax1.set_ylabel("Predicted (BPM)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.hist(results["errors"], bins=20, alpha=0.85)
    ax2.axvline(0, linestyle="--")
    ax2.set_title(f"Error Distribution (MAE={results['mae']:.4f})")
    ax2.set_xlabel("Error (BPM)")
    ax2.grid(True, alpha=0.3)

    save_fig(fig, output_dir / "02_predictions.png")


# =========================
# MAIN
# =========================
def main() -> int:
    set_seeds(42)

    parser = argparse.ArgumentParser(description="LD2410 LSTM Training (FIXED)")
    parser.add_argument("--features", "-f", type=str, required=True)
    parser.add_argument("--output", "-o", type=str, default="models")
    parser.add_argument("--seq_len", type=int, default=None)
    parser.add_argument("--stride", type=int, default=None)
    args = parser.parse_args()

    if args.seq_len is not None:
        CONFIG["sequence_length"] = int(args.seq_len)
    if args.stride is not None:
        CONFIG["sequence_stride"] = int(args.stride)

    output_dir = Path(args.output)
    safe_mkdir(output_dir)

    print_box("LSTM TRAINING FOR RESPIRATION RATE ESTIMATION (FIXED)", [
        f"[INFO] Start: {now_str()}",
        f"[INFO] Output dir: {output_dir.resolve()}",
    ])

    # STEP 1: Load data
    print("[STEP 1/6] Loading data...")
    (
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        y_train_bpm, y_val_bpm, y_test_bpm,
        x_scaler, y_scaler, feature_cols
    ) = load_and_prepare_data(args.features)

    # Sample weights
    sample_weight = None
    if bool(CONFIG.get("use_sample_weights", True)):
        sample_weight = compute_sample_weights(y_train_bpm)
        print(f"[INFO] Sample weights: mean={sample_weight.mean():.3f}")

    # STEP 2: Build model
    print("\n[STEP 2/6] Building model...")
    model = build_model((X_train.shape[1], X_train.shape[2]), y_scaler)
    model.summary()

    # STEP 3: Train
    print("\n[STEP 3/6] Training...")
    history = train_model(model, X_train, y_train, X_val, y_val, output_dir, sample_weight)

    # STEP 4: Evaluate
    print("\n[STEP 4/6] Evaluating...")
    results = evaluate_model(model, X_test, y_test, y_scaler)
    print_box("TEST RESULTS", [
        f"RMSE: {results['rmse']:.4f} BPM",
        f"MAE : {results['mae']:.4f} BPM",
        f"R²  : {results['r2']:.4f}",
    ])

    # STEP 5: Plots
    print("\n[STEP 5/6] Generating plots...")
    plot_summary_report(history, results, output_dir)
    plot_training_curves(history, output_dir)
    plot_predictions(results, output_dir)

    # STEP 6: Save models
    print("\n[STEP 6/6] Saving models...")
    keras_path = save_keras_model(model, output_dir)
    tflite_path = export_tflite(model, output_dir, int(CONFIG["sequence_length"]), int(X_train.shape[2]), y_scaler)
    
    if tflite_path:
        header_path = generate_c_header(tflite_path, output_dir)

    # Save scalers
    import pickle
    with open(output_dir / "x_scaler.pkl", "wb") as f:
        pickle.dump(x_scaler, f)
    with open(output_dir / "y_scaler.pkl", "wb") as f:
        pickle.dump(y_scaler, f)

    # Save results
    res_json = {
        "rmse": results["rmse"],
        "mae": results["mae"],
        "r2": results["r2"],
        "sequence_length": int(CONFIG["sequence_length"]),
        "n_features": int(X_train.shape[2]),
    }
    (output_dir / "test_results.json").write_text(json.dumps(res_json, indent=2))

    print_box("DONE", [
        f"[OK] Keras: {keras_path}",
        f"[OK] TFLite: {tflite_path}",
        f"[INFO] End: {now_str()}",
    ])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
