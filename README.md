# Non-Contact Vital Sign Monitoring via 24 GHz Microwave Radar

> **Thesis Project — Asian Institute of Technology**  
> Author: Yan Lin Htet | Period: January 2025 – Present

A complete end-to-end pipeline for estimating respiration rates non-invasively using the **HLK-LD2410** 24 GHz FMCW radar sensor and machine learning. Raw radar gate-energy signals are collected, preprocessed with Kalman filtering and FFT analysis, then used to train LSTM and classical ML models for respiration rate prediction (BPM).

---

## Table of Contents

- [Overview](#overview)
- [Hardware Setup](#hardware-setup)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Pipeline Walkthrough](#pipeline-walkthrough)
  - [Stage 1 — Data Collection](#stage-1--data-collection)
  - [Stage 2 — Visualization & Exploration](#stage-2--visualization--exploration)
  - [Stage 3 — Signal Preprocessing](#stage-3--signal-preprocessing)
  - [Stage 4 — Data Organization](#stage-4--data-organization)
  - [Stage 5 — Model Training (LSTM)](#stage-5--model-training-lstm)
  - [Stage 6 — Classical ML & Fine-tuning](#stage-6--classical-ml--fine-tuning)
  - [Stage 7 — Evaluation & Plots](#stage-7--evaluation--plots)
- [Experimental Design](#experimental-design)
- [Data Formats](#data-formats)
- [Model Architecture](#model-architecture)
- [Deployment](#deployment)
- [Results & Outputs](#results--outputs)

---

## Overview

This project implements a **non-contact respiration monitoring system** using microwave radar. The sensor emits 24 GHz radio waves and measures reflected energy across 9 distance gates. Subtle chest-wall movements during breathing modulate this energy — the system extracts those modulations and estimates respiration rate in breaths per minute (BPM) without any physical contact.

**Key capabilities:**

- Real-time serial data collection from HLK-LD2410 radar in engineering mode
- Kalman filtering + bandpass filtering (0.1–0.5 Hz) for respiratory signal isolation
- 30+ hand-crafted time-domain and frequency-domain features
- LSTM deep learning model with TFLite/C-header export for edge deployment
- Comparative classical ML models: SVM, Random Forest, Gradient Boosting
- Stratified evaluation across distance, posture, environment, and lighting conditions

---

## Hardware Setup

The system supports two connection options:

### Option A — Direct USB-to-Serial

```text
PC <—— USB ——> CP2102/CH340 adapter <—— UART 256000 baud ——> HLK-LD2410
```

### Option B — ESP32 Passthrough (Recommended)

```text
PC <—— USB 115200 baud ——> ESP32-WROOM-32D <—— UART 256000 baud ——> HLK-LD2410
```

The ESP32 acts as a transparent serial bridge, improving stability and enabling future on-device inference.

**Wiring (Option B):**

| LD2410 Pin | ESP32 Pin |
|------------|-----------|
| VCC        | 5V        |
| GND        | GND       |
| TX         | GPIO 27   |
| RX         | GPIO 26   |

Flash the sketch at [ESP32_Passthrough/ESP32_Passthrough.ino](ESP32_Passthrough/ESP32_Passthrough.ino) using Arduino IDE before use.

---

## Repository Structure

```text
Non-Contact-Vital-Sign-Monitoring/
│
├── ESP32_Passthrough/
│   └── ESP32_Passthrough.ino              # Arduino passthrough sketch
│
├── data/                                  # Raw JSON session files + diagnostic plots
│   └── plots/
│
├── processed/                             # Preprocessed feature CSVs and signal NPZs
│   ├── all_features_combined.csv          # Unified dataset (~34k rows x 31 columns)
│   ├── session_*_features.csv            # Per-session feature tables
│   └── session_*_signals.npz            # Per-session processed signals
│
├── models/                               # Trained models and result artifacts
│   ├── lstm_model.keras                  # Full Keras model
│   ├── lstm_model.tflite                 # TensorFlow Lite model (313 KB)
│   ├── lstm_model.h                      # C header for embedded deployment
│   ├── training_history.json             # Per-epoch loss/MAE logs
│   ├── x_scaler.pkl / y_scaler.pkl       # Feature and target scalers
│   └── *.png                             # 12 training/result visualization plots
│
├── Experiment/                           # Organized experimental data by case
│   ├── Case01/ Case02/ Case03/           # Replications 1, 2, 3
│   └── Json/                            # Original JSON session files
│
├── plots/                               # Summary condition and feature plots
├── Paper/                               # Thesis PDF, DOCX, and originality certificate
│
├── ld2410_collector.py                  # Stage 1: Data collection
├── ld2410_diagnostic.py                 # Debug tool: port scan, raw byte inspection
├── ld2410_visualizer.py                 # Stage 2: Dashboard visualization
├── ld2410_preprocessing.py              # Stage 3: Signal processing & features
├── ld2410_data_organizer_individual.py  # Stage 4a: Per-condition folders
├── ld2410_data_organizer_case.py        # Stage 4b: Consolidated case JSONs
├── ld2410_model_training.py             # Stage 6a: SVM / RF / GB training
├── ld2410_lstm_training.py              # Stage 5: LSTM training (v1)
├── ld2410_lstm_training_fixed.py        # Stage 5: LSTM training (v2)
├── ld2410_lstm_training_complete_fixed.py  # Stage 5: LSTM training (v3 - latest)
├── ld2410_finetune.py                   # Stage 6b: GridSearchCV hyperparameter tuning
├── ld2410_evaluation.py                 # Stage 7a: MAE/RMSE/R2 stratified evaluation
├── ld2410_model_plots.py                # Stage 7b: Training curves, comparisons
├── ld2410_plot_features.py              # Feature distribution visualizer
│
├── requirements.txt
└── SETUP_GUIDE.md                       # Detailed hardware + software setup guide
```

---

## Installation

**Requirements:** Python 3.9+ recommended.

```bash
pip install -r requirements.txt
```

**Core dependencies:**

| Package        | Purpose                                    |
|----------------|--------------------------------------------|
| `pyserial`     | Serial communication with radar / ESP32    |
| `numpy`        | Numerical arrays and FFT                   |
| `scipy`        | Bandpass filtering, signal processing      |
| `pandas`       | Feature CSV manipulation                   |
| `matplotlib`   | All visualizations                         |
| `scikit-learn` | SVM, Random Forest, Gradient Boosting, CV  |
| `joblib`       | Model persistence                          |
| `tensorflow`   | LSTM training and TFLite export            |

> TensorFlow is optional if you only use classical ML models. Install separately if needed:
> `pip install tensorflow>=2.13.0`

---

## Pipeline Walkthrough

### Stage 1 — Data Collection

**Script:** [ld2410_collector.py](ld2410_collector.py)

Connects to the LD2410 radar via serial port, enables engineering mode to expose per-gate energy readings, and records 180-second sessions at 10 Hz.

```bash
python ld2410_collector.py
```

- Prompts for COM port, distance, posture, environment, lighting, and subject ID
- Outputs a timestamped JSON file: `data/session_YYYYMMDD_HHMMSS.json`
- ~1785 samples per 3-minute session

**Diagnostic tool** (if connection fails):

```bash
python ld2410_diagnostic.py
```

---

### Stage 2 — Visualization & Exploration

**Script:** [ld2410_visualizer.py](ld2410_visualizer.py)

Loads a session JSON and generates a dashboard with 8 subplots:

- Raw stationary energy over time
- All 9 gate energies
- Kalman-filtered signal
- Bandpass-filtered respiratory signal (0.1–0.5 Hz)
- FFT spectrum with respiration peak annotation
- Estimated respiration rate (BPM)

```bash
python ld2410_visualizer.py
```

Supports batch processing for all sessions in a folder.

---

### Stage 3 — Signal Preprocessing

**Script:** [ld2410_preprocessing.py](ld2410_preprocessing.py)

Implements the full signal processing chain described in the thesis (Chapter 3):

1. **Kalman Filter** — 1D recursive state estimation to reduce sensor noise
2. **Bandpass Filter** — 2nd-order Butterworth at 0.1–0.5 Hz, isolates respiration band
3. **Segmentation** — Sliding windows for feature extraction
4. **Feature Extraction** — 30+ features per segment:
   - **Time-domain:** mean, std, RMS, skewness, kurtosis, zero-crossing rate, energy, peak-to-peak, variance
   - **Frequency-domain:** peak frequency, spectral centroid, spectral bandwidth, spectral entropy, respiration-band ratio, heart-band ratio, total power
   - **Respiration-specific:** estimated rate (BPM), breath interval mean/std, inhalation ratio, signal quality

```bash
python ld2410_preprocessing.py
```

Outputs:

- `processed/session_*_features.csv` — per-segment features
- `processed/session_*_signals.npz` — processed signal arrays
- `processed/all_features_combined.csv` — unified dataset for training

---

### Stage 4 — Data Organization

Two scripts organize sessions into experimental replications for cross-validation:

**Per-condition folders** (exploratory analysis):

```bash
python ld2410_data_organizer_individual.py
```

Produces `Experiment/Case01/`, `Case02/`, `Case03/` with sessions grouped by replication.

**Consolidated case JSONs** (for training):

```bash
python ld2410_data_organizer_case.py
```

Produces `Case1.json`, `Case2.json`, `Case3.json`, each containing ~48 condition records.

---

### Stage 5 — Model Training (LSTM)

**Script:** [ld2410_lstm_training_complete_fixed.py](ld2410_lstm_training_complete_fixed.py) (latest version)

Trains a two-layer LSTM on sliding windows of processed gate-energy signals.

```bash
python ld2410_lstm_training_complete_fixed.py
```

**Training hyperparameters:**

| Parameter          | Value                       |
|--------------------|-----------------------------|
| Sequence length    | 50 timesteps (~5 seconds)   |
| Epochs             | 100                         |
| Batch size         | 32                          |
| Optimizer          | Adam (lr=0.001)             |
| Loss function      | Huber (delta=1.0)           |
| Dropout            | 10%                         |
| L2 regularization  | 1e-4                        |
| Gradient clipping  | clipnorm=1.0                |
| Data split         | 70% / 15% / 15%             |

**Key design choices:**

- **Huber loss** — robust to outlier BPM labels
- **Sample weighting** — balances 6 BPM frequency bins to prevent mean-collapse
- **Session-aware windowing** — no sequences span session boundaries
- **GroupShuffleSplit** — session-level CV to prevent data leakage

Outputs saved to `models/`:

- `lstm_model.keras`, `lstm_model.tflite`, `lstm_model.h`
- `x_scaler.pkl`, `y_scaler.pkl`, `training_history.json`
- 12 PNG visualization plots

---

### Stage 6 — Classical ML & Fine-tuning

**Script:** [ld2410_model_training.py](ld2410_model_training.py)

Trains and compares classical regression models on the extracted feature set:

```bash
python ld2410_model_training.py
```

| Model               | Notes                                      |
|---------------------|--------------------------------------------|
| SVR (RBF kernel)    | Non-linear support vector regression       |
| Random Forest       | 100 trees, ensemble regressor              |
| Gradient Boosting   | Sequential ensemble, subsample=0.8         |
| Ridge Regression    | L2-regularized linear baseline             |
| Lasso Regression    | L1-regularized linear baseline             |

**Hyperparameter tuning:**

```bash
python ld2410_finetune.py
```

Uses GridSearchCV with 5-fold CV. Generates learning curves and validation curves to diagnose underfitting/overfitting.

---

### Stage 7 — Evaluation & Plots

**Stratified metrics:**

```bash
python ld2410_evaluation.py
```

Reports MAE, RMSE, R², and Max Error stratified by distance, posture, environment, lighting, and subject ID.

**Result visualization:**

```bash
python ld2410_model_plots.py
```

Generates 11+ PNG plots: training loss curves, prediction scatter plots, residual distributions, error by condition, feature importance rankings, and model comparison bar charts.

---

## Experimental Design

A full-factorial design was used to evaluate robustness across realistic deployment conditions:

| Factor               | Levels               | Count  |
|----------------------|----------------------|--------|
| Environment          | Living room, Hall    | 2      |
| Distance             | 0.5 m, 0.8 m, 1.0 m  | 3      |
| Posture              | Sitting, Standing    | 2      |
| Lighting             | On, Off              | 2      |
| **Total conditions** |                      | **24** |

- **Subjects:** 2
- **Sessions per condition:** 3 replications (Case 1 / Case 2 / Case 3)
- **Total sessions:** 2 × 24 × 3 = **144 sessions**

---

## Data Formats

### Raw Session JSON

```json
{
  "session_info": {
    "session_id": "session_20260124_181519",
    "duration_seconds": 180,
    "target_sample_rate_hz": 10,
    "actual_sample_rate_hz": 9.92,
    "total_samples": 1785,
    "radar_model": "HLK-LD2410",
    "frequency_ghz": 24,
    "distance_m": 0.5,
    "posture": "sitting",
    "environment": "living_room",
    "light_condition": "on",
    "subject_id": "subject_01"
  },
  "samples": [
    {
      "t": 100,
      "s": 3,
      "md": 46,  "me": 100,
      "sd": 72,  "se": 100,
      "dd": 36,
      "mg": [8, 8, 100, ...],
      "sg": [5, 7, 0, ...],
      "eng": true
    }
  ]
}
```

| Field    | Meaning                                               |
|----------|-------------------------------------------------------|
| `t`      | Timestamp (ms)                                        |
| `s`      | Target state (0=none, 1=moving, 2=static, 3=both)     |
| `md/me`  | Moving target distance (cm) / energy (0–100)          |
| `sd/se`  | Stationary distance (cm) / energy (0–100) — key signal |
| `dd`     | Detection distance (cm)                               |
| `mg/sg`  | Per-gate energies (9 gates, 75 cm each)               |

### Processed Features CSV

31 columns: time-domain features, frequency-domain features, respiration metrics, session metadata (`subject_id`, `distance_m`, `posture`, `environment`), and the `label_resp_rate` target column (BPM).

---

## Model Architecture

```
Input: (batch, 50 timesteps, N features)
  |
  LSTM(64 units, return_sequences=True)
  |
  LSTM(32 units)
  |
  Dense(64) + ReLU
  |
  Dropout(0.1)
  |
  Dense(32) + ReLU
  |
  Dense(1)  -->  Respiration Rate (BPM)

Loss: Huber(delta=1.0) | Optimizer: Adam(lr=0.001) | Epochs: 100
```

---

## Deployment

Three export formats are provided for different deployment targets:

| Format   | File                      | Size    | Target                               |
|----------|---------------------------|---------|--------------------------------------|
| Keras    | `models/lstm_model.keras` | 510 KB  | Python inference, fine-tuning        |
| TFLite   | `models/lstm_model.tflite`| 313 KB  | Embedded Linux, Android, MCU         |
| C header | `models/lstm_model.h`     | 1.96 MB | Direct embedding in C/C++ (ESP32)    |

The TFLite model can run on-device on the ESP32 using the TensorFlow Lite for Microcontrollers C API, enabling a fully self-contained real-time respiration monitoring unit.

---

## Results & Outputs

After completing the full pipeline, the following artifacts are produced:

| Artifact         | Location                             | Description                        |
|------------------|--------------------------------------|------------------------------------|
| Feature dataset  | `processed/all_features_combined.csv`| ~34k rows, 31 columns              |
| LSTM model       | `models/lstm_model.keras`            | Full TensorFlow/Keras model        |
| TFLite model     | `models/lstm_model.tflite`           | Edge-deployable quantized model    |
| Training logs    | `models/training_history.json`       | Loss & MAE per epoch               |
| Test metrics     | `models/test_results.json`           | MAE, RMSE, R², Max Error           |
| Result plots     | `models/*.png`                       | 12 training & evaluation figures   |
| Condition plots  | `plots/`                             | Bar charts, feature distributions  |

---

## Citation

If you use this code or dataset in your research, please cite the associated thesis:

> Yan Lin Htet. *Microwave-Based Non-Contact Vital Sign Monitoring Using HLK-LD2410 Radar Sensor and Machine Learning.* Asian Institute of Technology, 2025.

---

## License

This repository is for academic research purposes. Please contact the author for reuse permissions.
