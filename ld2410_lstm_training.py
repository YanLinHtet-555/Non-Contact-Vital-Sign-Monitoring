"""
================================================================================
LD2410 LSTM TRAINING (COMPLETE, ONE-FILE SCRIPT)
- Full 100 epochs (no early-stop stopping early)
- Saves best checkpoint and reloads best at end
- Fixes "flat predictions" using target scaling + balanced sample weights
- Generates ALL plots (summary + training + loss + predictions + errors + residuals + learning curve + confusion matrix)
- Exports TFLite + C header (tries BUILTINS first, fallback to SELECT_TF_OPS if needed)
================================================================================

RUN:
  python ld2410_lstm_training_complete.py --features processed/all_features_combined.csv --output models

REQUIREMENTS:
  pip install numpy pandas scikit-learn matplotlib tensorflow

Notes:
- If you have "session_id" column, it will window without crossing sessions and group-split by session.
- If too few sequences, it automatically falls back to global windowing and/or reduces sequence_length.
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
    "epochs": 100,                 # FULL 100 epochs
    "batch_size": 32,
    "use_early_stopping": False,   # DO NOT stop early
    "patience": 30,                # only if early stopping enabled
    "clipnorm": 1.0,

    # Loss
    "loss": "huber",
    "huber_delta": 1.0,

    # Balancing to avoid mean-collapse
    "use_sample_weights": True,
    "weight_bins": 6,
    "max_sample_weight": 5.0,

    # TFLite export stability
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
        from scipy import stats  # type: ignore
        return stats
    except Exception:
        return None


# =========================
# COLUMN SELECTION
# =========================
def find_target_column(df: pd.DataFrame) -> str:
    # Priority: exact known name
    for c in df.columns:
        if c.strip().lower() == "resp_respiration_rate_bpm":
            return c

    # Fuzzy match
    candidates = []
    for c in df.columns:
        lc = c.lower()
        if "respiration" in lc and ("bpm" in lc or "rate" in lc):
            candidates.append(c)
    if candidates:
        return candidates[0]

    # fallback: first numeric with "resp" in name
    for c in df.columns:
        lc = c.lower()
        if "resp" in lc and pd.api.types.is_numeric_dtype(df[c]):
            return c

    raise ValueError("Target column not found. Expected something like resp_respiration_rate_bpm.")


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
        raise ValueError("No numeric feature columns found after filtering.")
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
    """
    Create sequences without crossing session boundaries if groups provided.
    y label is the value at the end of each window.
    """
    X_seq, y_seq, g_seq = [], [], []

    if groups is None:
        n = len(X)
        for i in range(0, n - seq_len + 1, stride):
            X_seq.append(X[i:i + seq_len])
            y_seq.append(y[i + seq_len - 1])
            g_seq.append("all")
        return np.array(X_seq, dtype=np.float32), np.array(y_seq, dtype=np.float32), np.array(g_seq)

    # group indices
    unique = pd.Series(groups).astype(str).values
    # assume rows are already time-ordered within each session in file
    # we keep original order and window inside each group slice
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
    """
    Try grouped sequences first, then fallback to global, then auto-reduce seq_len.
    """
    X_seq, y_seq_bpm, g_seq = create_sequences_grouped(Xs, y_bpm, groups, seq_len, stride=stride)

    if len(X_seq) >= 200:
        return X_seq, y_seq_bpm, g_seq, seq_len

    print("[WARNING] Too few sequences with grouping. Falling back to global sequencing...")
    X_seq, y_seq_bpm, g_seq = create_sequences_grouped(Xs, y_bpm, None, seq_len, stride=stride)
    if len(X_seq) >= 200:
        return X_seq, y_seq_bpm, g_seq, seq_len

    # auto reduce sequence length
    new_len = min(seq_len, 30)
    new_len = max(new_len, 10)
    if new_len != seq_len:
        print(f"[WARNING] Still too few sequences. Auto-reducing sequence_length {seq_len} -> {new_len}")
        X_seq, y_seq_bpm, g_seq = create_sequences_grouped(Xs, y_bpm, None, new_len, stride=stride)

    if len(X_seq) < 30:
        raise ValueError(
            "Too few sequences created even after fallback. "
            "Need more data or reduce sequence_length more."
        )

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
    """
    Group split by session_id if enough groups and enough samples.
    Otherwise fallback to random split.
    """
    if g is None:
        X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=test_size, random_state=seed)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size / (1.0 - test_size), random_state=seed
        )
        return X_train, X_val, X_test, y_train, y_val, y_test

    g = np.array(g)
    unique_groups = np.unique(g)
    # If too few groups, group split becomes useless / tiny sets
    if len(unique_groups) < 6:
        print("[WARNING] Too few unique sessions for group split. Using random split instead.")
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
        print("[WARNING] Group split produced too small test set. Using random split instead.")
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
        print("[WARNING] Group split produced too small val set. Using random split instead.")
        X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=test_size, random_state=seed)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size / (1.0 - test_size), random_state=seed
        )
        return X_train, X_val, X_test, y_train, y_val, y_test

    return X_train, X_val, X_test, y_train, y_val, y_test


# =========================
# SAMPLE WEIGHTS (to fix imbalance)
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
        print("[INFO] Group column: None (global windowing)")
        groups = None

    X = df[feature_cols].to_numpy(dtype=np.float32)
    y_bpm = df[target_col].to_numpy(dtype=np.float32)

    # clean
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    y_bpm = np.nan_to_num(y_bpm, nan=0.0, posinf=0.0, neginf=0.0)

    # scale X
    x_scaler = MinMaxScaler()
    Xs = x_scaler.fit_transform(X).astype(np.float32)

    # sequences
    seq_len = int(CONFIG["sequence_length"])
    stride = int(CONFIG["sequence_stride"])

    X_seq, y_seq_bpm, g_seq, used_len = ensure_enough_sequences(Xs, y_bpm, groups, seq_len, stride)
    if used_len != seq_len:
        CONFIG["sequence_length"] = used_len

    print(f"[INFO] Sequences shape: X={X_seq.shape}, y={y_seq_bpm.shape}")
    print(f"[INFO] Used sequence_length={CONFIG['sequence_length']}")

    # split
    X_train, X_val, X_test, y_train_bpm, y_val_bpm, y_test_bpm = split_train_val_test(
        X_seq, y_seq_bpm, g_seq if (groups is not None) else None,
        test_size=float(CONFIG["test_size"]),
        val_size=float(CONFIG["val_size"]),
        seed=42
    )

    print("[INFO] Split sizes:")
    print(f"  Train: {len(X_train)}")
    print(f"  Val:   {len(X_val)}")
    print(f"  Test:  {len(X_test)}")

    # scale y (KEY FIX for mean-collapse)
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

    # OPTIONAL (disabled by default)
    if bool(CONFIG.get("use_early_stopping", False)):
        callbacks.insert(0, EarlyStopping(
            monitor="val_loss", patience=int(CONFIG["patience"]),
            restore_best_weights=False, verbose=1
        ))

    print_box("TRAINING", [
        f"[INFO] epochs={CONFIG['epochs']} (full run)",
        f"[INFO] batch_size={CONFIG['batch_size']}",
        f"[INFO] loss={CONFIG.get('loss','mse')}",
        f"[INFO] dropout={CONFIG['dropout']}, l2={CONFIG['l2']}, lr={CONFIG['learning_rate']}",
        f"[INFO] sample_weight={'ON' if sample_weight is not None else 'OFF'}",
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

    # Load best checkpoint at the end (best val_loss)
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


def export_tflite(
    model: keras.Model,
    output_dir: Path,
    seq_len: int,
    n_feat: int,
    y_scaler: StandardScaler
) -> Path:
    """
    Creates a static-batch (1) inference model and converts to TFLite.
    Output is BPM directly (scaled -> bpm).
    """
    unroll_flag = bool(CONFIG.get("force_static_unroll_for_tflite", True))
    l2v = float(CONFIG["l2"])
    dr = float(CONFIG["dropout"])

    # Rebuild with static batch for converter
    base = Sequential([
        Input(batch_shape=(1, seq_len, n_feat)),
        LSTM(CONFIG["lstm_units"][0], activation="tanh", return_sequences=True,
             unroll=unroll_flag, kernel_regularizer=l2(l2v)),
        Dropout(dr),
        LSTM(CONFIG["lstm_units"][1], activation="tanh", return_sequences=False,
             unroll=unroll_flag, kernel_regularizer=l2(l2v)),
        Dropout(dr),
        Dense(CONFIG["dense_units"][0], activation="relu", kernel_regularizer=l2(l2v)),
        Dropout(dr),
        Dense(CONFIG["dense_units"][1], activation="relu", kernel_regularizer=l2(l2v)),
        Dense(1, activation="linear"),
    ])

    base.set_weights(model.get_weights())

    # scaled -> bpm: y = y_scaled * scale + mean
    y_scale = float(y_scaler.scale_[0])
    y_mean = float(y_scaler.mean_[0])

    inp = base.input
    out_scaled = base.output
    out_bpm = tf.keras.layers.Rescaling(scale=y_scale, offset=y_mean, name="to_bpm")(out_scaled)
    export_model = tf.keras.Model(inp, out_bpm)

    def try_convert(supported_ops, lower_tensorlist=None):
        converter = tf.lite.TFLiteConverter.from_keras_model(export_model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_ops = supported_ops
        if lower_tensorlist is not None:
            converter._experimental_lower_tensor_list_ops = lower_tensorlist
        return converter.convert()

    used_select_ops = False
    try:
        tflite_bytes = try_convert([tf.lite.OpsSet.TFLITE_BUILTINS])
        out_path = output_dir / "lstm_model.tflite"
        print("[OK] TFLite conversion: BUILTINS only")
    except Exception as e1:
        print("[WARNING] TFLite BUILTINS-only failed. Trying SELECT_TF_OPS fallback...")
        tflite_bytes = try_convert(
            [tf.lite.OpsSet.TFLITE_BUILTINS, tf.lite.OpsSet.SELECT_TF_OPS],
            lower_tensorlist=False
        )
        used_select_ops = True
        out_path = output_dir / "lstm_model_select_ops.tflite"
        print("[OK] TFLite conversion: SELECT_TF_OPS fallback")

    out_path.write_bytes(tflite_bytes)
    print(f"[OK] Saved TFLite: {out_path} ({len(tflite_bytes)/1024:.1f} KB)")
    if used_select_ops:
        print("[IMPORTANT] SELECT_TF_OPS models usually do NOT run on Arduino TFLite Micro.")
    return out_path


def generate_c_header(tflite_path: Path, output_dir: Path) -> Path:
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
# PLOTTING HELPERS
# =========================
def save_fig(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"[PLOT] {path.name}")


def moving_average(x: np.ndarray, w: int = 7) -> np.ndarray:
    if len(x) < w:
        return x
    return np.convolve(x, np.ones(w) / w, mode="same")


def linear_fit(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    # y = a*x + b
    if len(x) < 2:
        return 0.0, float(np.mean(y)) if len(y) else 0.0
    a, b = np.polyfit(x, y, 1)
    return float(a), float(b)


# =========================
# PLOTS (ALL)
# =========================
def plot_summary_report(history, results, output_dir: Path) -> None:
    fig = plt.figure(figsize=(12, 6))
    ax = fig.add_subplot(111)
    ax.axis("off")

    best_epoch = int(np.argmin(history.history["val_loss"]) + 1)
    total_epochs = len(history.history["loss"])

    lines = [
        f"Architecture: LSTM({CONFIG['lstm_units'][0]}) -> LSTM({CONFIG['lstm_units'][1]}) -> Dense({CONFIG['dense_units'][0]}) -> Dense({CONFIG['dense_units'][1]}) -> Output(1)",
        f"Epochs: {total_epochs}/{CONFIG['epochs']}    Best Epoch: {best_epoch}",
        f"TEST RESULTS: RMSE = {results['rmse']:.4f} BPM   |   MAE = {results['mae']:.4f} BPM   |   R² = {results['r2']:.4f}",
    ]

    title = "LSTM TRAINING SUMMARY"
    ax.text(0.5, 0.85, title, ha="center", va="center", fontsize=16, fontweight="bold")
    y = 0.65
    for ln in lines:
        ax.text(0.5, y, ln, ha="center", va="center", fontsize=11)
        y -= 0.12

    ax.text(0.5, 0.15, f"Generated: {now_str()}\nConfig: epochs={CONFIG['epochs']}, batch={CONFIG['batch_size']}, dropout={CONFIG['dropout']}, lr={CONFIG['learning_rate']}, l2={CONFIG['l2']}, unroll={CONFIG['force_static_unroll_for_tflite']}",
            ha="center", va="center", fontsize=9, alpha=0.8)

    save_fig(fig, output_dir / "00_summary_report.png")


def plot_training_curves(history, output_dir: Path) -> None:
    loss = np.array(history.history["loss"])
    val_loss = np.array(history.history["val_loss"])

    fig = plt.figure(figsize=(14, 5))
    ax1 = fig.add_subplot(121)
    ax2 = fig.add_subplot(122)

    best_epoch = int(np.argmin(val_loss) + 1)

    ax1.plot(loss, label="Train Loss")
    ax1.plot(val_loss, label="Val Loss")
    ax1.axvline(best_epoch - 1, linestyle="--", label=f"Best: {best_epoch}")
    ax1.set_title("Training & Validation Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # MAE (scaled target MAE from Keras metric "mae")
    train_mae = np.array(history.history.get("mae", []))
    val_mae = np.array(history.history.get("val_mae", []))
    if len(train_mae) and len(val_mae):
        ax2.plot(train_mae, label="Train MAE")
        ax2.plot(val_mae, label="Val MAE")
        ax2.axvline(best_epoch - 1, linestyle="--", label=f"Best: {best_epoch}")
        ax2.set_title("Training & Validation MAE")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("MAE (scaled)")
        ax2.grid(True, alpha=0.3)
        ax2.legend()
    else:
        ax2.axis("off")
        ax2.text(0.5, 0.5, "MAE metric not found in history.", ha="center", va="center")

    save_fig(fig, output_dir / "01_training_curves.png")


def plot_loss_detailed(history, output_dir: Path) -> None:
    loss = np.array(history.history["loss"])
    val_loss = np.array(history.history["val_loss"])
    best_epoch = int(np.argmin(val_loss) + 1)

    fig = plt.figure(figsize=(14, 8))

    ax1 = fig.add_subplot(221)
    ax1.plot(loss, label="Train")
    ax1.plot(val_loss, label="Val")
    ax1.set_title("Loss (Linear)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2 = fig.add_subplot(222)
    ax2.semilogy(loss + 1e-9, label="Train")
    ax2.semilogy(val_loss + 1e-9, label="Val")
    ax2.set_title("Loss (Log)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss (log)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    ax3 = fig.add_subplot(223)
    gap = loss - val_loss
    colors = ["red" if g > 0 else "green" for g in gap]
    ax3.bar(np.arange(len(gap)), gap, color=colors, alpha=0.8)
    ax3.axhline(0, linewidth=1)
    ax3.set_title("Train - Val Loss (Gap)")
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("Gap")
    ax3.grid(True, alpha=0.2)

    ax4 = fig.add_subplot(224)
    ax4.bar(["Train", "Val"], [loss[-1], val_loss[-1]])
    ax4.set_title("Final Loss")
    ax4.set_ylabel("Loss")
    ax4.grid(True, alpha=0.2)

    fig.suptitle(f"Best Epoch: {best_epoch}", y=1.02, fontsize=12)
    save_fig(fig, output_dir / "02_loss_detailed.png")


def plot_predictions(results, output_dir: Path) -> None:
    y_true = results["y_true"]
    y_pred = results["y_pred"]

    fig = plt.figure(figsize=(14, 6))
    ax1 = fig.add_subplot(121)
    ax2 = fig.add_subplot(122)

    # Pred vs actual with fit line
    ax1.scatter(y_true, y_pred, alpha=0.8)
    mn, mx = float(np.min(y_true)), float(np.max(y_true))
    ax1.plot([mn, mx], [mn, mx], linestyle="--", label="Perfect")

    a, b = linear_fit(y_true, y_pred)
    xs = np.linspace(mn, mx, 100)
    ax1.plot(xs, a * xs + b, label=f"Fit: y={a:.2f}x+{b:.2f}")

    ax1.set_title(f"Predictions (R²={results['r2']:.4f}, RMSE={results['rmse']:.4f})")
    ax1.set_xlabel("Actual (BPM)")
    ax1.set_ylabel("Predicted (BPM)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Bland–Altman
    mean_ = (y_true + y_pred) / 2.0
    diff = y_pred - y_true
    md = float(np.mean(diff))
    sd = float(np.std(diff))
    loa1 = md + 1.96 * sd
    loa2 = md - 1.96 * sd

    ax2.scatter(mean_, diff, alpha=0.8)
    ax2.axhline(md, label=f"Mean: {md:.3f}")
    ax2.axhline(loa1, linestyle="--", label="+1.96SD")
    ax2.axhline(loa2, linestyle="--", label="-1.96SD")
    ax2.set_title("Bland–Altman Plot")
    ax2.set_xlabel("Mean (BPM)")
    ax2.set_ylabel("Difference (BPM)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    save_fig(fig, output_dir / "03_predictions.png")


def plot_error_distribution(results, output_dir: Path) -> None:
    errors = results["errors"]
    fig = plt.figure(figsize=(14, 6))

    ax1 = fig.add_subplot(121)
    ax2 = fig.add_subplot(122)

    ax1.hist(errors, bins=12, density=True, alpha=0.85)
    ax1.axvline(0, linestyle="--", label="Zero")
    ax1.axvline(float(np.mean(errors)), label=f"Mean: {np.mean(errors):.3f}")
    ax1.set_title(f"Error Distribution (Std: {np.std(errors):.4f})")
    ax1.set_xlabel("Error (BPM)")
    ax1.set_ylabel("Density")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.boxplot(errors, vert=True)
    ax2.axhline(0, linestyle="--")
    ax2.set_title(f"Box Plot (Median: {np.median(errors):.4f})")
    ax2.set_ylabel("Error (BPM)")
    ax2.grid(True, alpha=0.3)

    save_fig(fig, output_dir / "04_error_distribution.png")


def plot_residual_analysis(results, output_dir: Path) -> None:
    y_true = results["y_true"]
    y_pred = results["y_pred"]
    resid = y_pred - y_true

    stats = try_import_scipy_stats()

    fig = plt.figure(figsize=(14, 8))
    ax1 = fig.add_subplot(221)
    ax2 = fig.add_subplot(222)
    ax3 = fig.add_subplot(223)
    ax4 = fig.add_subplot(224)

    ax1.scatter(y_pred, resid, alpha=0.8)
    ax1.axhline(0, linestyle="--")
    ax1.set_title("Residuals vs Predicted")
    ax1.set_xlabel("Predicted (BPM)")
    ax1.set_ylabel("Residual")
    ax1.grid(True, alpha=0.3)

    ax2.scatter(y_true, resid, alpha=0.8)
    ax2.axhline(0, linestyle="--")
    ax2.set_title("Residuals vs Actual")
    ax2.set_xlabel("Actual (BPM)")
    ax2.set_ylabel("Residual")
    ax2.grid(True, alpha=0.3)

    ax3.hist(resid, bins=12, density=True, alpha=0.85)
    ax3.axvline(0, linestyle="--")
    ax3.set_title(f"Residual Distribution (Mean: {np.mean(resid):.4f})")
    ax3.set_xlabel("Residual")
    ax3.set_ylabel("Density")
    ax3.grid(True, alpha=0.3)

    if stats is not None and len(resid) >= 3:
        (osm, osr), (slope, intercept, r) = stats.probplot(resid, dist="norm")
        ax4.scatter(osm, osr, alpha=0.8)
        ax4.plot(osm, slope * np.array(osm) + intercept, linestyle="--")
        ax4.set_title("Q-Q Plot (Normality)")
        ax4.set_xlabel("Theoretical Quantiles")
        ax4.set_ylabel("Residual Quantiles")
        ax4.grid(True, alpha=0.3)
    else:
        ax4.axis("off")
        ax4.text(0.5, 0.5, "SciPy not available for Q-Q plot.", ha="center", va="center")

    save_fig(fig, output_dir / "05_residual_analysis.png")


def plot_learning_curve(model_builder_fn, X_train, y_train, X_val, y_val, output_dir: Path, y_scaler: StandardScaler) -> None:
    """
    Trains small models on fractions of train data to see underfit/overfit trend.
    """
    fracs = [0.10, 0.20, 0.40, 0.60, 0.80, 1.00]
    train_rmse, val_rmse = [], []

    # small epochs for curve
    lc_epochs = 20
    bs = int(CONFIG["batch_size"])

    y_true_val_bpm = y_scaler.inverse_transform(y_val.reshape(-1, 1)).reshape(-1)

    for f in fracs:
        n = max(50, int(len(X_train) * f))
        Xi = X_train[:n]
        yi = y_train[:n]

        m = model_builder_fn((X_train.shape[1], X_train.shape[2]), y_scaler)
        m.fit(
            Xi, yi,
            validation_data=(X_val, y_val),
            epochs=lc_epochs,
            batch_size=bs,
            verbose=0
        )

        y_pred_train_bpm = predict_bpm(m, Xi, y_scaler)
        y_true_train_bpm = y_scaler.inverse_transform(yi.reshape(-1, 1)).reshape(-1)
        y_pred_val_bpm = predict_bpm(m, X_val, y_scaler)

        tr = float(np.sqrt(mean_squared_error(y_true_train_bpm, y_pred_train_bpm)))
        va = float(np.sqrt(mean_squared_error(y_true_val_bpm, y_pred_val_bpm)))

        train_rmse.append(tr)
        val_rmse.append(va)

    fig = plt.figure(figsize=(14, 6))
    ax1 = fig.add_subplot(121)
    ax2 = fig.add_subplot(122)

    ax1.plot(np.array(fracs) * 100, train_rmse, marker="o", label="Train RMSE")
    ax1.plot(np.array(fracs) * 100, val_rmse, marker="o", label="Val RMSE")
    ax1.set_title("Learning Curve")
    ax1.set_xlabel("Training Set Size (%)")
    ax1.set_ylabel("RMSE (BPM)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    gap = np.array(val_rmse) - np.array(train_rmse)
    ax2.bar(np.array(fracs) * 100, gap)
    ax2.set_title("Validation - Training RMSE Gap")
    ax2.set_xlabel("Training Data Used (%)")
    ax2.set_ylabel("Gap (BPM)")
    ax2.grid(True, alpha=0.3)

    save_fig(fig, output_dir / "06_learning_curve.png")


def plot_performance_metrics(results, history, output_dir: Path) -> None:
    fig = plt.figure(figsize=(14, 10))

    ax_table = fig.add_subplot(211)
    ax_table.axis("off")

    best_epoch = int(np.argmin(history.history["val_loss"]) + 1)
    loss_train = float(history.history["loss"][-1])
    loss_val = float(history.history["val_loss"][-1])

    rows = [
        ("RMSE", f"{results['rmse']:.4f} BPM", "Root Mean Square Error"),
        ("MAE", f"{results['mae']:.4f} BPM", "Mean Absolute Error"),
        ("R²", f"{results['r2']:.4f}", "Coefficient of Determination"),
        ("Error Mean", f"{results['error_mean']:.4f} BPM", "Bias (target ~0)"),
        ("Error Std", f"{results['error_std']:.4f} BPM", "Variability"),
        ("Best Epoch", f"{best_epoch}", "Lowest val_loss epoch"),
        ("Final Train Loss", f"{loss_train:.6f}", "Training loss (scaled)"),
        ("Final Val Loss", f"{loss_val:.6f}", "Validation loss (scaled)"),
    ]

    col_labels = ["Metric", "Value", "Meaning"]
    table_data = [[a, b, c] for a, b, c in rows]
    table = ax_table.table(cellText=table_data, colLabels=col_labels, loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.0, 1.4)
    ax_table.set_title("Performance Metrics Summary", pad=10)

    ax1 = fig.add_subplot(234)
    ax1.bar(["RMSE", "MAE"], [results["rmse"], results["mae"]])
    ax1.set_title("Error Metrics (BPM)")
    ax1.grid(True, alpha=0.3)

    ax2 = fig.add_subplot(235)
    ax2.bar(["R²"], [results["r2"]])
    ax2.set_title("R² Score")
    ax2.set_ylim(0, 1)
    ax2.grid(True, alpha=0.3)

    ax3 = fig.add_subplot(236)
    ax3.bar(["Train", "Val"], [loss_train, loss_val])
    ax3.set_title(f"Final Loss Gap: {abs(loss_val - loss_train):.4f}")
    ax3.grid(True, alpha=0.3)

    save_fig(fig, output_dir / "07_performance_metrics.png")


def plot_training_analysis(history, output_dir: Path) -> None:
    loss = np.array(history.history["loss"])
    val_loss = np.array(history.history["val_loss"])
    best_epoch = int(np.argmin(val_loss) + 1)

    fig = plt.figure(figsize=(14, 10))

    ax1 = fig.add_subplot(331)
    ax1.plot(loss, label="Train")
    ax1.plot(val_loss, label="Val")
    ax1.axvline(best_epoch - 1, linestyle="--")
    ax1.set_title("Loss (Linear)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2 = fig.add_subplot(332)
    ax2.semilogy(loss + 1e-9, label="Train")
    ax2.semilogy(val_loss + 1e-9, label="Val")
    ax2.set_title("Loss (Log)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    ax3 = fig.add_subplot(333)
    mae = np.array(history.history.get("mae", []))
    val_mae = np.array(history.history.get("val_mae", []))
    if len(mae) and len(val_mae):
        ax3.plot(mae, label="Train MAE")
        ax3.plot(val_mae, label="Val MAE")
        ax3.set_title("MAE (scaled)")
        ax3.grid(True, alpha=0.3)
        ax3.legend()
    else:
        ax3.axis("off")
        ax3.text(0.5, 0.5, "MAE not found", ha="center", va="center")

    ax4 = fig.add_subplot(334)
    ax4.plot(val_loss - loss)
    ax4.axhline(0, linewidth=1)
    ax4.set_title("Val Loss - Train Loss")
    ax4.grid(True, alpha=0.3)

    ax5 = fig.add_subplot(335)
    improv = np.diff(val_loss, prepend=val_loss[0])
    ax5.bar(np.arange(len(improv)), -improv)
    ax5.set_title("Val Loss Improvement / Epoch")
    ax5.grid(True, alpha=0.3)

    ax6 = fig.add_subplot(336)
    ax6.plot(moving_average(loss, 9), label="Train (smooth)")
    ax6.plot(moving_average(val_loss, 9), label="Val (smooth)")
    ax6.set_title("Smoothed Loss")
    ax6.grid(True, alpha=0.3)
    ax6.legend()

    ax7 = fig.add_subplot(337)
    ratio = val_loss / (loss + 1e-9)
    ax7.plot(ratio)
    ax7.axhline(1.0, linestyle="--")
    ax7.set_title("Val/Train Loss Ratio")
    ax7.grid(True, alpha=0.3)

    ax8 = fig.add_subplot(338)
    recent = val_loss[-10:] if len(val_loss) >= 10 else val_loss
    cv = float(np.std(recent) / (np.mean(recent) + 1e-9)) * 100.0
    ax8.plot(val_loss, label="Val Loss")
    ax8.axhline(np.mean(recent), linestyle="--", label=f"Recent mean (CV={cv:.2f}%)")
    ax8.set_title("Convergence Check")
    ax8.grid(True, alpha=0.3)
    ax8.legend()

    ax9 = fig.add_subplot(339)
    ax9.axis("off")
    txt = (
        f"TRAINING SUMMARY\n"
        f"Total Epochs: {len(loss)}\n"
        f"Best Epoch: {best_epoch}\n\n"
        f"Initial Loss:\n  Train: {loss[0]:.6f}\n  Val:   {val_loss[0]:.6f}\n\n"
        f"Final Loss:\n  Train: {loss[-1]:.6f}\n  Val:   {val_loss[-1]:.6f}\n\n"
        f"Best Val Loss: {np.min(val_loss):.6f}\n"
        f"Final Gap: {(val_loss[-1] - loss[-1]):.6f}\n"
    )
    ax9.text(0.02, 0.98, txt, va="top", ha="left",
             bbox=dict(boxstyle="round", alpha=0.2))

    save_fig(fig, output_dir / "08_training_analysis.png")


def plot_prediction_analysis(results, output_dir: Path) -> None:
    y_true = results["y_true"]
    y_pred = results["y_pred"]
    resid = y_pred - y_true
    abs_err = np.abs(resid)

    fig = plt.figure(figsize=(14, 10))

    ax1 = fig.add_subplot(331)
    ax1.scatter(y_true, y_pred, alpha=0.8)
    mn, mx = float(np.min(y_true)), float(np.max(y_true))
    ax1.plot([mn, mx], [mn, mx], linestyle="--")
    ax1.set_title("Pred vs Actual")
    ax1.set_xlabel("Actual")
    ax1.set_ylabel("Predicted")
    ax1.grid(True, alpha=0.3)

    ax2 = fig.add_subplot(332)
    # density-ish: hexbin
    ax2.hexbin(y_true, y_pred, gridsize=25, mincnt=1)
    ax2.plot([mn, mx], [mn, mx], linestyle="--")
    ax2.set_title("Prediction Density (Hexbin)")
    ax2.set_xlabel("Actual")
    ax2.set_ylabel("Predicted")
    ax2.grid(True, alpha=0.3)

    ax3 = fig.add_subplot(333)
    mean_ = (y_true + y_pred) / 2.0
    ax3.scatter(mean_, resid, alpha=0.8)
    ax3.axhline(0, linestyle="--")
    ax3.set_title("Bland–Altman (Diff vs Mean)")
    ax3.set_xlabel("Mean")
    ax3.set_ylabel("Diff")
    ax3.grid(True, alpha=0.3)

    ax4 = fig.add_subplot(334)
    ax4.scatter(y_pred, resid, alpha=0.8)
    ax4.axhline(0, linestyle="--")
    ax4.set_title("Residual vs Predicted")
    ax4.grid(True, alpha=0.3)

    ax5 = fig.add_subplot(335)
    ax5.scatter(np.arange(len(resid)), resid, alpha=0.8)
    ax5.axhline(0, linestyle="--")
    ax5.set_title("Residual vs Sample Index")
    ax5.grid(True, alpha=0.3)

    ax6 = fig.add_subplot(336)
    ax6.scatter(y_true, abs_err, alpha=0.8)
    a, b = linear_fit(y_true, abs_err)
    xs = np.linspace(mn, mx, 100)
    ax6.plot(xs, a * xs + b, linestyle="--")
    ax6.set_title("Abs Error vs Actual")
    ax6.grid(True, alpha=0.3)

    ax7 = fig.add_subplot(337)
    nshow = min(100, len(y_true))
    ax7.plot(y_true[:nshow], label="Actual")
    ax7.plot(y_pred[:nshow], label="Pred")
    ax7.set_title("Sequence (first 100)")
    ax7.grid(True, alpha=0.3)
    ax7.legend()

    ax8 = fig.add_subplot(338)
    ax8.hist(resid, bins=12, density=True, alpha=0.85)
    ax8.axvline(0, linestyle="--")
    ax8.set_title("Error Distribution")
    ax8.grid(True, alpha=0.3)

    ax9 = fig.add_subplot(339)
    stats = try_import_scipy_stats()
    if stats is not None and len(resid) >= 3:
        (osm, osr), (slope, intercept, r) = stats.probplot(resid, dist="norm")
        ax9.scatter(osm, osr, alpha=0.8)
        ax9.plot(osm, slope * np.array(osm) + intercept, linestyle="--")
        ax9.set_title("Q-Q Plot (Errors)")
        ax9.grid(True, alpha=0.3)
    else:
        ax9.axis("off")
        ax9.text(0.5, 0.5, "SciPy not available for Q-Q plot.", ha="center", va="center")

    save_fig(fig, output_dir / "09_prediction_analysis.png")


def plot_error_analysis(results, output_dir: Path) -> None:
    y_true = results["y_true"]
    err = results["errors"]
    abs_err = np.abs(err)

    fig = plt.figure(figsize=(14, 10))

    ax1 = fig.add_subplot(231)
    ax1.hist(err, bins=12, alpha=0.85)
    ax1.axvline(0, linestyle="--")
    ax1.set_title("Error Histogram")
    ax1.grid(True, alpha=0.3)

    ax2 = fig.add_subplot(232)
    ax2.bar(["Mean", "Std", "Median"], [np.mean(err), np.std(err), np.median(err)])
    ax2.set_title("Error Statistics")
    ax2.grid(True, alpha=0.3)

    ax3 = fig.add_subplot(233)
    bins = [0.5, 1.0, 2.0, 5.0]
    labels = ["<0.5", "0.5-1", "1-2", "2-5", ">5"]
    counts = []
    counts.append(int(np.sum(abs_err < bins[0])))
    counts.append(int(np.sum((abs_err >= bins[0]) & (abs_err < bins[1]))))
    counts.append(int(np.sum((abs_err >= bins[1]) & (abs_err < bins[2]))))
    counts.append(int(np.sum((abs_err >= bins[2]) & (abs_err < bins[3]))))
    counts.append(int(np.sum(abs_err >= bins[3])))
    ax3.bar(labels, counts)
    ax3.set_title("Absolute Error Bins")
    ax3.grid(True, alpha=0.3)

    ax4 = fig.add_subplot(234)
    sort_abs = np.sort(abs_err)
    cum = np.arange(1, len(sort_abs) + 1) / max(1, len(sort_abs)) * 100
    ax4.plot(sort_abs, cum)
    ax4.set_title("Cumulative Absolute Error (%)")
    ax4.set_xlabel("Abs Error (BPM)")
    ax4.set_ylabel("Cumulative %")
    ax4.grid(True, alpha=0.3)

    ax5 = fig.add_subplot(235)
    ax5.scatter(y_true, err, alpha=0.8)
    ax5.axhline(0, linestyle="--")
    ax5.set_title("Error vs Actual")
    ax5.set_xlabel("Actual")
    ax5.set_ylabel("Error")
    ax5.grid(True, alpha=0.3)

    ax6 = fig.add_subplot(236)
    ax6.scatter(np.arange(len(err)), err, alpha=0.8)
    ax6.axhline(0, linestyle="--")
    ax6.set_title("Error vs Index")
    ax6.grid(True, alpha=0.3)

    save_fig(fig, output_dir / "10_error_analysis.png")


def plot_confusion_matrix_binned(results, output_dir: Path, n_bins: int = 5) -> None:
    """
    Bin actual/pred into classes and show confusion matrix.
    """
    y_true = results["y_true"]
    y_pred = results["y_pred"]

    # quantile bins
    edges = np.unique(np.quantile(y_true, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 3:
        edges = np.linspace(float(np.min(y_true)), float(np.max(y_true)), n_bins + 1)

    # class 0..n_bins-1
    yt = np.digitize(y_true, edges[1:-1], right=True)
    yp = np.digitize(y_pred, edges[1:-1], right=True)

    cm = confusion_matrix(yt, yp, labels=list(range(n_bins)))

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111)
    im = ax.imshow(cm, aspect="auto")
    ax.set_title("Confusion Matrix (Binned BPM)")
    ax.set_xlabel("Predicted bin")
    ax.set_ylabel("Actual bin")
    ax.set_xticks(range(n_bins))
    ax.set_yticks(range(n_bins))

    for i in range(n_bins):
        for j in range(n_bins):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    save_fig(fig, output_dir / "11_confusion_matrix_binned.png")


# =========================
# MAIN
# =========================
def main() -> int:
    set_seeds(42)

    parser = argparse.ArgumentParser(description="LD2410 LSTM Training (Complete)")
    parser.add_argument("--features", "-f", type=str, required=True, help="Path to features CSV/XLSX")
    parser.add_argument("--output", "-o", type=str, default="models", help="Output directory")
    parser.add_argument("--seq_len", type=int, default=None, help="Override sequence_length")
    parser.add_argument("--stride", type=int, default=None, help="Override sequence_stride")
    args = parser.parse_args()

    if args.seq_len is not None:
        CONFIG["sequence_length"] = int(args.seq_len)
    if args.stride is not None:
        CONFIG["sequence_stride"] = int(args.stride)

    output_dir = Path(args.output)
    safe_mkdir(output_dir)

    print_box("LSTM TRAINING FOR RESPIRATION RATE ESTIMATION", [
        f"[INFO] Start: {now_str()}",
        f"[INFO] Output dir: {output_dir.resolve()}",
    ])
    print("[CONFIG]")
    for k in sorted(CONFIG.keys()):
        print(f"  {k}: {CONFIG[k]}")
    print()

    # STEP 1: load
    print("[STEP 1/6] Loading data...")
    (
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        y_train_bpm, y_val_bpm, y_test_bpm,
        x_scaler, y_scaler, feature_cols
    ) = load_and_prepare_data(args.features)

    # sample weights
    sample_weight = None
    if bool(CONFIG.get("use_sample_weights", True)):
        sample_weight = compute_sample_weights(
            y_train_bpm,
            n_bins=int(CONFIG.get("weight_bins", 6)),
            max_w=float(CONFIG.get("max_sample_weight", 5.0))
        )
        print(f"[INFO] Sample weights: mean={sample_weight.mean():.3f}, max={sample_weight.max():.3f}")

    # STEP 2: model
    print("\n[STEP 2/6] Building model...")
    model = build_model((X_train.shape[1], X_train.shape[2]), y_scaler)
    model.summary()

    # STEP 3: train
    print("\n[STEP 3/6] Training...")
    history = train_model(model, X_train, y_train, X_val, y_val, output_dir, sample_weight=sample_weight)

    # STEP 4: evaluate
    print("\n[STEP 4/6] Evaluating...")
    results = evaluate_model(model, X_test, y_test, y_scaler)
    print_box("TEST RESULTS", [
        f"RMSE: {results['rmse']:.4f} BPM",
        f"MAE : {results['mae']:.4f} BPM",
        f"R²  : {results['r2']:.4f}",
        f"Error mean: {results['error_mean']:.4f} BPM",
        f"Error std : {results['error_std']:.4f} BPM",
        f"Error median: {results['error_median']:.4f} BPM",
    ])

    # STEP 5: plots (ALL)
    print("\n[STEP 5/6] Generating ALL plots...")
    plot_summary_report(history, results, output_dir)
    plot_training_curves(history, output_dir)
    plot_loss_detailed(history, output_dir)
    plot_predictions(results, output_dir)
    plot_error_distribution(results, output_dir)
    plot_residual_analysis(results, output_dir)
    plot_learning_curve(build_model, X_train, y_train, X_val, y_val, output_dir, y_scaler)
    plot_performance_metrics(results, history, output_dir)
    plot_training_analysis(history, output_dir)
    plot_prediction_analysis(results, output_dir)
    plot_error_analysis(results, output_dir)
    plot_confusion_matrix_binned(results, output_dir)

    # STEP 6: save models + scalers + json
    print("\n[STEP 6/6] Saving models and artifacts...")
    keras_path = save_keras_model(model, output_dir)
    tflite_path = export_tflite(model, output_dir, int(CONFIG["sequence_length"]), int(X_train.shape[2]), y_scaler)
    header_path = generate_c_header(tflite_path, output_dir)

    # save scalers
    import pickle
    with open(output_dir / "x_scaler.pkl", "wb") as f:
        pickle.dump(x_scaler, f)
    with open(output_dir / "y_scaler.pkl", "wb") as f:
        pickle.dump(y_scaler, f)

    # save history
    hist_json = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    (output_dir / "training_history.json").write_text(json.dumps(hist_json, indent=2), encoding="utf-8")

    # save results
    res_json = {
        "rmse": float(results["rmse"]),
        "mae": float(results["mae"]),
        "r2": float(results["r2"]),
        "error_mean": float(results["error_mean"]),
        "error_std": float(results["error_std"]),
        "error_median": float(results["error_median"]),
        "sequence_length": int(CONFIG["sequence_length"]),
        "n_features": int(X_train.shape[2]),
    }
    (output_dir / "test_results.json").write_text(json.dumps(res_json, indent=2), encoding="utf-8")

    # save config
    (output_dir / "config.json").write_text(json.dumps(CONFIG, indent=2), encoding="utf-8")

    print_box("DONE", [
        f"[OK] Keras:  {keras_path}",
        f"[OK] TFLite: {tflite_path}",
        f"[OK] Header: {header_path}",
        f"[OK] Plots saved in: {output_dir}",
        f"[INFO] End: {now_str()}",
    ])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
