"""
================================================================================
LD2410 Radar Data Visualizer & Analyzer
================================================================================
Author: Yan Lin Htet
Thesis: Microwave-Based Non-Contact Vital Sign Monitoring
Institution: Asian Institute of Technology
Date: January 2025

Description:
This script provides comprehensive visualization and analysis of collected
LD2410 radar data for respiration detection.

Features:
- Load and plot JSON data files
- Real-time plotting during collection
- Signal processing (filtering, FFT)
- Respiration rate extraction
- Multi-panel dashboard views
- Export plots as images

Usage:
    python ld2410_visualizer.py --file session_20250124_143022.json
    python ld2410_visualizer.py --file data.json --save-plots
    python ld2410_visualizer.py --folder D:\Thesis\LD2410\data --batch

================================================================================
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.animation import FuncAnimation
import matplotlib.dates as mdates
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional, Dict, List, Tuple, Any
from dataclasses import dataclass
import argparse
from scipy import signal
from scipy.fft import fft, fftfreq
import warnings
warnings.filterwarnings('ignore')

# Set matplotlib style
plt.style.use('seaborn-v0_8-darkgrid')
plt.rcParams['figure.figsize'] = [14, 8]
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 10


# ============================================================================
# DATA LOADER
# ============================================================================

@dataclass
class RadarSession:
    """Container for radar session data."""
    session_id: str
    start_time: datetime
    duration: float
    sample_rate: float
    total_samples: int
    distance_m: float
    posture: str
    environment: str
    light_condition: str
    subject_id: str
    
    # Time series data
    timestamps: np.ndarray          # seconds
    target_state: np.ndarray
    moving_distance: np.ndarray     # cm
    moving_energy: np.ndarray       # 0-100
    stationary_distance: np.ndarray # cm
    stationary_energy: np.ndarray   # 0-100
    detection_distance: np.ndarray  # cm
    
    # Gate energy arrays (9 gates x N samples)
    moving_gates: np.ndarray        # shape: (N, 9)
    stationary_gates: np.ndarray    # shape: (N, 9)


def load_json_data(filepath: str) -> Optional[RadarSession]:
    """
    Load radar data from JSON file.
    
    Args:
        filepath: Path to JSON file
        
    Returns:
        RadarSession object with all data
    """
    filepath = Path(filepath)
    
    if not filepath.exists():
        print(f"[ERROR] File not found: {filepath}")
        return None
    
    print(f"[INFO] Loading: {filepath}")
    
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        print(f"[ERROR] Invalid JSON: {e}")
        return None
    
    info = data.get('session_info', {})
    samples = data.get('samples', [])
    
    if not samples:
        print("[ERROR] No samples in file!")
        return None
    
    # Extract time series
    n_samples = len(samples)
    
    timestamps = np.array([s.get('t', 0) / 1000.0 for s in samples])  # ms to seconds
    target_state = np.array([s.get('s', 0) for s in samples])
    moving_distance = np.array([s.get('md', 0) for s in samples])
    moving_energy = np.array([s.get('me', 0) for s in samples])
    stationary_distance = np.array([s.get('sd', 0) for s in samples])
    stationary_energy = np.array([s.get('se', 0) for s in samples])
    detection_distance = np.array([s.get('dd', 0) for s in samples])
    
    # Extract gate energies
    moving_gates = np.array([s.get('mg', [0]*9) for s in samples])
    stationary_gates = np.array([s.get('sg', [0]*9) for s in samples])
    
    # Parse start time
    try:
        start_time = datetime.fromisoformat(info.get('start_time', '2025-01-01T00:00:00'))
    except:
        start_time = datetime.now()
    
    # Calculate actual sample rate
    if len(timestamps) > 1:
        actual_rate = len(timestamps) / (timestamps[-1] - timestamps[0])
    else:
        actual_rate = info.get('actual_sample_rate_hz', 10)
    
    session = RadarSession(
        session_id=info.get('session_id', 'unknown'),
        start_time=start_time,
        duration=info.get('actual_duration_seconds', timestamps[-1]),
        sample_rate=actual_rate,
        total_samples=n_samples,
        distance_m=info.get('distance_m', 0.5),
        posture=info.get('posture', 'unknown'),
        environment=info.get('environment', 'unknown'),
        light_condition=info.get('light_condition', 'unknown'),
        subject_id=info.get('subject_id', 'unknown'),
        timestamps=timestamps,
        target_state=target_state,
        moving_distance=moving_distance,
        moving_energy=moving_energy,
        stationary_distance=stationary_distance,
        stationary_energy=stationary_energy,
        detection_distance=detection_distance,
        moving_gates=moving_gates,
        stationary_gates=stationary_gates
    )
    
    print(f"[OK] Loaded {n_samples} samples ({session.duration:.1f}s at {actual_rate:.1f} Hz)")
    
    return session


# ============================================================================
# SIGNAL PROCESSING
# ============================================================================

def bandpass_filter(data: np.ndarray, fs: float, 
                   lowcut: float = 0.1, highcut: float = 0.5,
                   order: int = 4) -> np.ndarray:
    """
    Apply Butterworth bandpass filter.
    
    Args:
        data: Input signal
        fs: Sample rate (Hz)
        lowcut: Low cutoff frequency (Hz)
        highcut: High cutoff frequency (Hz)
        order: Filter order
        
    Returns:
        Filtered signal
    """
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    
    # Ensure valid frequency range
    low = max(0.001, min(low, 0.99))
    high = max(low + 0.01, min(high, 0.99))
    
    b, a = signal.butter(order, [low, high], btype='band')
    
    # Use filtfilt for zero-phase filtering
    filtered = signal.filtfilt(b, a, data)
    
    return filtered


def compute_fft(data: np.ndarray, fs: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute FFT of signal.
    
    Args:
        data: Input signal
        fs: Sample rate (Hz)
        
    Returns:
        Tuple of (frequencies, magnitudes)
    """
    n = len(data)
    
    # Remove DC component
    data = data - np.mean(data)
    
    # Apply window
    window = signal.windows.hann(n)
    data_windowed = data * window
    
    # Compute FFT
    yf = fft(data_windowed)
    xf = fftfreq(n, 1/fs)
    
    # Take positive frequencies only
    positive_mask = xf >= 0
    frequencies = xf[positive_mask]
    magnitudes = 2.0/n * np.abs(yf[positive_mask])
    
    return frequencies, magnitudes


def estimate_respiration_rate(data: np.ndarray, fs: float,
                              min_rate: float = 6,    # breaths/min
                              max_rate: float = 30    # breaths/min
                              ) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Estimate respiration rate from energy signal.
    
    Args:
        data: Energy signal
        fs: Sample rate (Hz)
        min_rate: Minimum respiration rate (breaths/min)
        max_rate: Maximum respiration rate (breaths/min)
        
    Returns:
        Tuple of (respiration_rate_bpm, frequencies, magnitudes)
    """
    # Convert to Hz
    min_freq = min_rate / 60.0  # 0.1 Hz for 6 bpm
    max_freq = max_rate / 60.0  # 0.5 Hz for 30 bpm
    
    # Bandpass filter
    filtered = bandpass_filter(data, fs, min_freq, max_freq)
    
    # Compute FFT
    frequencies, magnitudes = compute_fft(filtered, fs)
    
    # Find peak in respiration range
    resp_mask = (frequencies >= min_freq) & (frequencies <= max_freq)
    resp_freqs = frequencies[resp_mask]
    resp_mags = magnitudes[resp_mask]
    
    if len(resp_mags) > 0:
        peak_idx = np.argmax(resp_mags)
        peak_freq = resp_freqs[peak_idx]
        resp_rate_bpm = peak_freq * 60.0
    else:
        resp_rate_bpm = 0.0
    
    return resp_rate_bpm, frequencies, magnitudes


def simple_kalman_filter(data: np.ndarray, 
                         process_variance: float = 1e-4,
                         measurement_variance: float = 0.1) -> np.ndarray:
    """
    Apply simple 1D Kalman filter for smoothing.
    
    Args:
        data: Input signal
        process_variance: Q - process noise
        measurement_variance: R - measurement noise
        
    Returns:
        Filtered signal
    """
    n = len(data)
    
    # Initialize
    x_est = np.zeros(n)
    p_est = np.zeros(n)
    
    x_est[0] = data[0]
    p_est[0] = 1.0
    
    # Kalman filter
    for k in range(1, n):
        # Predict
        x_pred = x_est[k-1]
        p_pred = p_est[k-1] + process_variance
        
        # Update
        K = p_pred / (p_pred + measurement_variance)
        x_est[k] = x_pred + K * (data[k] - x_pred)
        p_est[k] = (1 - K) * p_pred
    
    return x_est


# ============================================================================
# PLOTTING FUNCTIONS
# ============================================================================

def plot_raw_signals(session: RadarSession, save_path: Optional[str] = None):
    """
    Plot raw radar signals overview.
    
    Creates a multi-panel plot showing:
    - Stationary energy over time
    - Moving energy over time
    - Target state
    - Distance readings
    """
    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
    
    t = session.timestamps
    
    # Plot 1: Stationary Energy
    ax1 = axes[0]
    ax1.plot(t, session.stationary_energy, 'b-', linewidth=0.8, label='Stationary Energy')
    ax1.set_ylabel('Energy (0-100)')
    ax1.set_title(f'Raw Radar Signals - {session.session_id}')
    ax1.legend(loc='upper right')
    ax1.set_ylim(0, 100)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Moving Energy
    ax2 = axes[1]
    ax2.plot(t, session.moving_energy, 'r-', linewidth=0.8, label='Moving Energy')
    ax2.set_ylabel('Energy (0-100)')
    ax2.legend(loc='upper right')
    ax2.set_ylim(0, 100)
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Target State
    ax3 = axes[2]
    ax3.plot(t, session.target_state, 'g-', linewidth=1, label='Target State')
    ax3.set_ylabel('State')
    ax3.set_yticks([0, 1, 2, 3])
    ax3.set_yticklabels(['None', 'Moving', 'Static', 'Both'])
    ax3.legend(loc='upper right')
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Distances
    ax4 = axes[3]
    ax4.plot(t, session.stationary_distance, 'b-', linewidth=0.8, label='Stationary Dist')
    ax4.plot(t, session.moving_distance, 'r-', linewidth=0.8, alpha=0.7, label='Moving Dist')
    ax4.set_ylabel('Distance (cm)')
    ax4.set_xlabel('Time (seconds)')
    ax4.legend(loc='upper right')
    ax4.grid(True, alpha=0.3)
    
    # Add session info
    info_text = (f"Subject: {session.subject_id} | Distance: {session.distance_m}m | "
                f"Posture: {session.posture} | Samples: {session.total_samples}")
    fig.suptitle(info_text, y=0.98, fontsize=10)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[OK] Saved: {save_path}")
    
    plt.show()


def plot_gate_energies(session: RadarSession, gate_type: str = 'stationary',
                       save_path: Optional[str] = None):
    """
    Plot energy values for all 9 distance gates.
    
    Args:
        session: Radar session data
        gate_type: 'stationary' or 'moving'
        save_path: Path to save plot
    """
    fig, axes = plt.subplots(3, 3, figsize=(15, 10), sharex=True, sharey=True)
    
    t = session.timestamps
    gates = session.stationary_gates if gate_type == 'stationary' else session.moving_gates
    
    gate_ranges = [
        "0-75cm", "75-150cm", "150-225cm",
        "225-300cm", "300-375cm", "375-450cm",
        "450-525cm", "525-600cm", "600-675cm"
    ]
    
    # Determine which gate the subject is likely in
    subject_gate = int(session.distance_m * 100 / 75)
    subject_gate = min(subject_gate, 8)
    
    for i, ax in enumerate(axes.flat):
        color = 'green' if i == subject_gate else 'blue'
        alpha = 1.0 if i == subject_gate else 0.7
        
        ax.plot(t, gates[:, i], color=color, linewidth=0.8, alpha=alpha)
        ax.set_title(f'Gate {i}: {gate_ranges[i]}', fontsize=10,
                    fontweight='bold' if i == subject_gate else 'normal')
        ax.set_ylim(0, 100)
        ax.grid(True, alpha=0.3)
        
        if i >= 6:
            ax.set_xlabel('Time (s)')
        if i % 3 == 0:
            ax.set_ylabel('Energy')
    
    title = f'{gate_type.capitalize()} Gate Energies - {session.session_id}'
    subtitle = f'Subject at {session.distance_m}m (Gate {subject_gate} highlighted)'
    fig.suptitle(f'{title}\n{subtitle}', fontsize=12)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[OK] Saved: {save_path}")
    
    plt.show()


def plot_respiration_analysis(session: RadarSession, gate_index: Optional[int] = None,
                              save_path: Optional[str] = None):
    """
    Comprehensive respiration analysis plot.
    
    Shows:
    - Raw signal
    - Filtered signal
    - Kalman smoothed signal
    - FFT spectrum
    - Estimated respiration rate
    """
    # Determine which gate to analyze
    if gate_index is None:
        gate_index = int(session.distance_m * 100 / 75)
        gate_index = min(gate_index, 8)
    
    # Get signal from the appropriate gate
    raw_signal = session.stationary_gates[:, gate_index]
    t = session.timestamps
    fs = session.sample_rate
    
    # Apply filters
    filtered_signal = bandpass_filter(raw_signal, fs, 0.1, 0.5)
    kalman_signal = simple_kalman_filter(raw_signal)
    
    # Estimate respiration rate
    resp_rate, frequencies, magnitudes = estimate_respiration_rate(raw_signal, fs)
    
    # Create figure
    fig = plt.figure(figsize=(15, 12))
    gs = GridSpec(3, 2, figure=fig, height_ratios=[1, 1, 1])
    
    # Plot 1: Raw Signal (top left)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(t, raw_signal, 'b-', linewidth=0.8, alpha=0.8)
    ax1.set_ylabel('Energy (0-100)')
    ax1.set_title(f'Raw Signal - Gate {gate_index} ({int(gate_index*75)}-{int((gate_index+1)*75)}cm)')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 100)
    
    # Plot 2: Kalman Filtered (top right)
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(t, raw_signal, 'b-', linewidth=0.5, alpha=0.3, label='Raw')
    ax2.plot(t, kalman_signal, 'r-', linewidth=1, label='Kalman Filtered')
    ax2.set_ylabel('Energy')
    ax2.set_title('Kalman Filter Smoothing')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Bandpass Filtered for Respiration (middle left)
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(t, filtered_signal, 'g-', linewidth=1)
    ax3.set_ylabel('Amplitude')
    ax3.set_title('Bandpass Filtered (0.1-0.5 Hz) - Respiration Band')
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: FFT Spectrum (middle right)
    ax4 = fig.add_subplot(gs[1, 1])
    
    # Limit to relevant frequency range
    freq_mask = frequencies <= 2.0
    ax4.plot(frequencies[freq_mask], magnitudes[freq_mask], 'b-', linewidth=1)
    
    # Highlight respiration band
    ax4.axvspan(0.1, 0.5, alpha=0.2, color='green', label='Respiration Band (0.1-0.5 Hz)')
    ax4.axvspan(0.8, 2.0, alpha=0.2, color='red', label='Heart Rate Band (0.8-2.0 Hz)')
    
    # Mark peak
    resp_freq = resp_rate / 60.0
    ax4.axvline(x=resp_freq, color='green', linestyle='--', linewidth=2,
               label=f'Peak: {resp_rate:.1f} BPM ({resp_freq:.2f} Hz)')
    
    ax4.set_xlabel('Frequency (Hz)')
    ax4.set_ylabel('Magnitude')
    ax4.set_title('FFT Spectrum')
    ax4.legend(loc='upper right', fontsize=8)
    ax4.grid(True, alpha=0.3)
    ax4.set_xlim(0, 2.0)
    
    # Plot 5: Combined Analysis (bottom, full width)
    ax5 = fig.add_subplot(gs[2, :])
    
    # Normalize signals for comparison
    raw_norm = (raw_signal - np.mean(raw_signal)) / (np.std(raw_signal) + 1e-6)
    filt_norm = (filtered_signal - np.mean(filtered_signal)) / (np.std(filtered_signal) + 1e-6)
    
    ax5.plot(t, raw_norm, 'b-', linewidth=0.5, alpha=0.4, label='Raw (normalized)')
    ax5.plot(t, filt_norm * 2, 'g-', linewidth=1.5, label='Filtered (scaled)')
    
    ax5.set_xlabel('Time (seconds)')
    ax5.set_ylabel('Normalized Amplitude')
    ax5.set_title(f'Respiration Signal Extraction | Estimated Rate: {resp_rate:.1f} breaths/min')
    ax5.legend(loc='upper right')
    ax5.grid(True, alpha=0.3)
    
    # Add session info
    info_text = (f"Session: {session.session_id} | Subject: {session.subject_id} | "
                f"Distance: {session.distance_m}m | Posture: {session.posture}")
    fig.suptitle(info_text, fontsize=11, y=0.98)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[OK] Saved: {save_path}")
    
    plt.show()
    
    return resp_rate


def plot_dashboard(session: RadarSession, save_path: Optional[str] = None):
    """
    Create a comprehensive dashboard with all key visualizations.
    """
    # Determine subject gate
    gate_index = int(session.distance_m * 100 / 75)
    gate_index = min(gate_index, 8)
    
    # Get signals
    raw_signal = session.stationary_gates[:, gate_index]
    t = session.timestamps
    fs = session.sample_rate
    
    # Process signals
    filtered_signal = bandpass_filter(raw_signal, fs, 0.1, 0.5)
    kalman_signal = simple_kalman_filter(raw_signal)
    resp_rate, frequencies, magnitudes = estimate_respiration_rate(raw_signal, fs)
    
    # Create dashboard
    fig = plt.figure(figsize=(16, 12))
    
    # Title
    fig.suptitle(f'LD2410 Radar Data Dashboard\n{session.session_id}', 
                fontsize=14, fontweight='bold')
    
    # Grid layout
    gs = GridSpec(4, 4, figure=fig, hspace=0.35, wspace=0.3)
    
    # 1. Session Info Panel (top left)
    ax_info = fig.add_subplot(gs[0, 0])
    ax_info.axis('off')
    info_text = (
        f"Session Info\n"
        f"─────────────\n"
        f"Subject: {session.subject_id}\n"
        f"Distance: {session.distance_m} m\n"
        f"Posture: {session.posture}\n"
        f"Environment: {session.environment}\n"
        f"Light: {session.light_condition}\n"
        f"Duration: {session.duration:.1f} s\n"
        f"Samples: {session.total_samples}\n"
        f"Sample Rate: {session.sample_rate:.1f} Hz"
    )
    ax_info.text(0.1, 0.9, info_text, transform=ax_info.transAxes,
                fontsize=10, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    
    # 2. Results Panel (top right of info)
    ax_results = fig.add_subplot(gs[0, 1])
    ax_results.axis('off')
    results_text = (
        f"Analysis Results\n"
        f"────────────────\n"
        f"Gate Analyzed: {gate_index}\n"
        f"Gate Range: {gate_index*75}-{(gate_index+1)*75} cm\n"
        f"\n"
        f"Respiration Rate:\n"
        f"  {resp_rate:.1f} breaths/min\n"
        f"  ({resp_rate/60:.2f} Hz)\n"
        f"\n"
        f"Signal Quality:\n"
        f"  Mean: {np.mean(raw_signal):.1f}\n"
        f"  Std: {np.std(raw_signal):.1f}"
    )
    ax_results.text(0.1, 0.9, results_text, transform=ax_results.transAxes,
                   fontsize=10, verticalalignment='top', fontfamily='monospace',
                   bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
    
    # 3. All Gates Heatmap (top right)
    ax_heat = fig.add_subplot(gs[0, 2:])
    im = ax_heat.imshow(session.stationary_gates.T, aspect='auto', cmap='viridis',
                        extent=[t[0], t[-1], 8.5, -0.5])
    ax_heat.set_ylabel('Gate')
    ax_heat.set_xlabel('Time (s)')
    ax_heat.set_title('All Gates Energy Heatmap')
    ax_heat.axhline(y=gate_index, color='red', linestyle='--', linewidth=2, alpha=0.7)
    plt.colorbar(im, ax=ax_heat, label='Energy')
    
    # 4. Raw Signal (second row)
    ax_raw = fig.add_subplot(gs[1, :])
    ax_raw.plot(t, raw_signal, 'b-', linewidth=0.7, alpha=0.8)
    ax_raw.plot(t, kalman_signal, 'r-', linewidth=1, alpha=0.8, label='Kalman')
    ax_raw.set_ylabel('Energy')
    ax_raw.set_title(f'Raw Signal with Kalman Filter - Gate {gate_index}')
    ax_raw.legend(loc='upper right')
    ax_raw.grid(True, alpha=0.3)
    ax_raw.set_ylim(0, 100)
    
    # 5. Filtered Signal (third row left)
    ax_filt = fig.add_subplot(gs[2, :2])
    ax_filt.plot(t, filtered_signal, 'g-', linewidth=1)
    ax_filt.set_ylabel('Amplitude')
    ax_filt.set_xlabel('Time (s)')
    ax_filt.set_title('Bandpass Filtered (0.1-0.5 Hz) - Respiration')
    ax_filt.grid(True, alpha=0.3)
    
    # 6. FFT Spectrum (third row right)
    ax_fft = fig.add_subplot(gs[2, 2:])
    freq_mask = frequencies <= 1.5
    ax_fft.plot(frequencies[freq_mask], magnitudes[freq_mask], 'b-', linewidth=1)
    ax_fft.axvspan(0.1, 0.5, alpha=0.2, color='green', label='Resp Band')
    ax_fft.axvline(x=resp_rate/60, color='red', linestyle='--', linewidth=2)
    ax_fft.set_xlabel('Frequency (Hz)')
    ax_fft.set_ylabel('Magnitude')
    ax_fft.set_title(f'FFT Spectrum - Peak at {resp_rate:.1f} BPM')
    ax_fft.legend(loc='upper right')
    ax_fft.grid(True, alpha=0.3)
    
    # 7. Target State (bottom row left)
    ax_state = fig.add_subplot(gs[3, :2])
    ax_state.plot(t, session.target_state, 'purple', linewidth=1)
    ax_state.set_ylabel('State')
    ax_state.set_xlabel('Time (s)')
    ax_state.set_yticks([0, 1, 2, 3])
    ax_state.set_yticklabels(['None', 'Moving', 'Static', 'Both'])
    ax_state.set_title('Target Detection State')
    ax_state.grid(True, alpha=0.3)
    
    # 8. Distance (bottom row right)
    ax_dist = fig.add_subplot(gs[3, 2:])
    ax_dist.plot(t, session.stationary_distance, 'b-', linewidth=0.8, label='Stationary')
    ax_dist.axhline(y=session.distance_m * 100, color='red', linestyle='--', 
                   label=f'Expected ({session.distance_m*100:.0f} cm)')
    ax_dist.set_ylabel('Distance (cm)')
    ax_dist.set_xlabel('Time (s)')
    ax_dist.set_title('Measured Distance')
    ax_dist.legend(loc='upper right')
    ax_dist.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[OK] Saved: {save_path}")
    
    plt.show()
    
    return resp_rate


def plot_comparison(sessions: List[RadarSession], save_path: Optional[str] = None):
    """
    Compare multiple sessions side by side.
    """
    n_sessions = len(sessions)
    
    fig, axes = plt.subplots(n_sessions, 3, figsize=(15, 4*n_sessions))
    
    if n_sessions == 1:
        axes = axes.reshape(1, -1)
    
    for i, session in enumerate(sessions):
        gate_index = int(session.distance_m * 100 / 75)
        gate_index = min(gate_index, 8)
        
        raw_signal = session.stationary_gates[:, gate_index]
        t = session.timestamps
        fs = session.sample_rate
        
        filtered = bandpass_filter(raw_signal, fs, 0.1, 0.5)
        resp_rate, freqs, mags = estimate_respiration_rate(raw_signal, fs)
        
        # Raw signal
        axes[i, 0].plot(t, raw_signal, 'b-', linewidth=0.7)
        axes[i, 0].set_ylabel('Energy')
        axes[i, 0].set_title(f'{session.subject_id} - {session.distance_m}m - Raw')
        axes[i, 0].grid(True, alpha=0.3)
        
        # Filtered
        axes[i, 1].plot(t, filtered, 'g-', linewidth=1)
        axes[i, 1].set_ylabel('Amplitude')
        axes[i, 1].set_title(f'Filtered (Resp: {resp_rate:.1f} BPM)')
        axes[i, 1].grid(True, alpha=0.3)
        
        # FFT
        freq_mask = freqs <= 1.0
        axes[i, 2].plot(freqs[freq_mask], mags[freq_mask], 'r-', linewidth=1)
        axes[i, 2].axvline(x=resp_rate/60, color='green', linestyle='--')
        axes[i, 2].set_ylabel('Magnitude')
        axes[i, 2].set_title('FFT Spectrum')
        axes[i, 2].grid(True, alpha=0.3)
        
        if i == n_sessions - 1:
            axes[i, 0].set_xlabel('Time (s)')
            axes[i, 1].set_xlabel('Time (s)')
            axes[i, 2].set_xlabel('Frequency (Hz)')
    
    fig.suptitle('Session Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[OK] Saved: {save_path}")
    
    plt.show()


# ============================================================================
# REAL-TIME PLOTTING (for live data collection)
# ============================================================================

class RealTimePlotter:
    """Real-time plotter for live data visualization during collection."""
    
    def __init__(self, window_seconds: float = 30, sample_rate: float = 10):
        """
        Initialize real-time plotter.
        
        Args:
            window_seconds: Time window to display
            sample_rate: Expected sample rate (Hz)
        """
        self.window_seconds = window_seconds
        self.sample_rate = sample_rate
        self.max_samples = int(window_seconds * sample_rate)
        
        # Data buffers
        self.timestamps = []
        self.energy_data = []
        self.filtered_data = []
        
        # Setup figure
        self.fig, self.axes = plt.subplots(2, 1, figsize=(12, 6))
        self.fig.suptitle('Real-Time Radar Data', fontsize=12)
        
        # Raw signal plot
        self.line_raw, = self.axes[0].plot([], [], 'b-', linewidth=1)
        self.axes[0].set_ylabel('Energy (0-100)')
        self.axes[0].set_title('Raw Signal')
        self.axes[0].set_ylim(0, 100)
        self.axes[0].grid(True, alpha=0.3)
        
        # Filtered plot
        self.line_filt, = self.axes[1].plot([], [], 'g-', linewidth=1)
        self.axes[1].set_ylabel('Amplitude')
        self.axes[1].set_xlabel('Time (seconds)')
        self.axes[1].set_title('Filtered (Respiration)')
        self.axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.ion()  # Interactive mode
        plt.show()
    
    def update(self, timestamp: float, energy: float):
        """
        Update plot with new data point.
        
        Args:
            timestamp: Time in seconds
            energy: Energy value (0-100)
        """
        self.timestamps.append(timestamp)
        self.energy_data.append(energy)
        
        # Keep only recent data
        if len(self.timestamps) > self.max_samples:
            self.timestamps = self.timestamps[-self.max_samples:]
            self.energy_data = self.energy_data[-self.max_samples:]
        
        # Update raw plot
        self.line_raw.set_data(self.timestamps, self.energy_data)
        
        # Update filtered plot if enough data
        if len(self.energy_data) > 20:
            try:
                filtered = bandpass_filter(np.array(self.energy_data), 
                                          self.sample_rate, 0.1, 0.5)
                self.line_filt.set_data(self.timestamps, filtered)
            except:
                pass
        
        # Update axes limits
        if self.timestamps:
            t_max = self.timestamps[-1]
            t_min = max(0, t_max - self.window_seconds)
            
            self.axes[0].set_xlim(t_min, t_max)
            self.axes[1].set_xlim(t_min, t_max)
            
            if self.energy_data:
                self.axes[1].set_ylim(min(self.energy_data[-self.max_samples:]) - 10,
                                     max(self.energy_data[-self.max_samples:]) + 10)
        
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
    
    def close(self):
        """Close the plot window."""
        plt.ioff()
        plt.close(self.fig)


# ============================================================================
# BATCH PROCESSING
# ============================================================================

def process_batch(folder_path: str, save_plots: bool = True):
    """
    Process all JSON files in a folder.
    
    Args:
        folder_path: Path to folder containing JSON files
        save_plots: Whether to save plots as images
    """
    folder = Path(folder_path)
    
    if not folder.exists():
        print(f"[ERROR] Folder not found: {folder}")
        return
    
    json_files = list(folder.glob("*.json"))
    
    if not json_files:
        print(f"[WARNING] No JSON files found in {folder}")
        return
    
    print(f"\n[INFO] Found {len(json_files)} JSON files")
    print("=" * 50)
    
    results = []
    
    for json_file in json_files:
        print(f"\nProcessing: {json_file.name}")
        
        session = load_json_data(str(json_file))
        
        if session is None:
            continue
        
        # Analyze
        gate_index = int(session.distance_m * 100 / 75)
        gate_index = min(gate_index, 8)
        raw_signal = session.stationary_gates[:, gate_index]
        
        resp_rate, _, _ = estimate_respiration_rate(raw_signal, session.sample_rate)
        
        results.append({
            'file': json_file.name,
            'subject': session.subject_id,
            'distance': session.distance_m,
            'posture': session.posture,
            'samples': session.total_samples,
            'duration': session.duration,
            'resp_rate': resp_rate
        })
        
        print(f"  → Respiration Rate: {resp_rate:.1f} BPM")
        
        # Save plots
        if save_plots:
            plot_folder = folder / "plots"
            plot_folder.mkdir(exist_ok=True)
            
            # Save dashboard
            dashboard_path = plot_folder / f"{json_file.stem}_dashboard.png"
            plt.ioff()
            plot_dashboard(session, save_path=str(dashboard_path))
            plt.close('all')
    
    # Print summary
    print("\n" + "=" * 50)
    print("BATCH PROCESSING SUMMARY")
    print("=" * 50)
    print(f"{'File':<40} {'Subject':<12} {'Dist':<6} {'Resp Rate':<10}")
    print("-" * 70)
    
    for r in results:
        print(f"{r['file']:<40} {r['subject']:<12} {r['distance']:<6.1f} {r['resp_rate']:<10.1f}")
    
    # Save results to CSV
    csv_path = folder / "analysis_results.csv"
    with open(csv_path, 'w') as f:
        f.write("file,subject,distance_m,posture,samples,duration_s,resp_rate_bpm\n")
        for r in results:
            f.write(f"{r['file']},{r['subject']},{r['distance']},{r['posture']},"
                   f"{r['samples']},{r['duration']:.1f},{r['resp_rate']:.1f}\n")
    
    print(f"\n[OK] Results saved to: {csv_path}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="LD2410 Radar Data Visualizer & Analyzer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # View single file with dashboard
  python ld2410_visualizer.py --file session_20250124_143022.json
  
  # Analyze and save plots
  python ld2410_visualizer.py --file data.json --save-plots
  
  # Specific analysis type
  python ld2410_visualizer.py --file data.json --plot raw
  python ld2410_visualizer.py --file data.json --plot gates
  python ld2410_visualizer.py --file data.json --plot respiration
  python ld2410_visualizer.py --file data.json --plot dashboard
  
  # Batch process folder
  python ld2410_visualizer.py --folder D:\\Thesis\\LD2410\\data --batch
  
  # Specify gate to analyze
  python ld2410_visualizer.py --file data.json --gate 0
        """
    )
    
    parser.add_argument("--file", "-f", type=str,
                       help="Path to JSON data file")
    parser.add_argument("--folder", type=str,
                       help="Path to folder with JSON files")
    parser.add_argument("--plot", "-p", type=str, 
                       choices=['raw', 'gates', 'respiration', 'dashboard', 'all'],
                       default='dashboard',
                       help="Type of plot to generate")
    parser.add_argument("--gate", "-g", type=int, default=None,
                       help="Specific gate index to analyze (0-8)")
    parser.add_argument("--save-plots", "-s", action="store_true",
                       help="Save plots as PNG files")
    parser.add_argument("--batch", "-b", action="store_true",
                       help="Batch process all JSON files in folder")
    parser.add_argument("--output", "-o", type=str, default=None,
                       help="Output directory for saved plots")
    
    args = parser.parse_args()
    
    # Header
    print("\n" + "=" * 60)
    print("LD2410 RADAR DATA VISUALIZER")
    print("Thesis: Microwave-Based Non-Contact Vital Sign Monitoring")
    print("=" * 60 + "\n")
    
    # Batch processing
    if args.batch and args.folder:
        process_batch(args.folder, args.save_plots)
        return
    
    # Single file processing
    if not args.file:
        # Try to find files in default location
        default_path = Path(r"D:\Thesis\LD2410\data")
        if default_path.exists():
            json_files = list(default_path.glob("*.json"))
            if json_files:
                print(f"Found {len(json_files)} JSON files in {default_path}")
                print("\nAvailable files:")
                for i, f in enumerate(json_files[:10]):
                    print(f"  {i+1}. {f.name}")
                
                choice = input("\nEnter file number (or full path): ").strip()
                
                try:
                    idx = int(choice) - 1
                    args.file = str(json_files[idx])
                except:
                    args.file = choice
            else:
                print("[ERROR] No JSON files found. Use --file to specify path.")
                return
        else:
            print("[ERROR] Please provide a file path with --file")
            return
    
    # Load data
    session = load_json_data(args.file)
    
    if session is None:
        return
    
    # Determine output path
    if args.save_plots:
        if args.output:
            output_dir = Path(args.output)
        else:
            output_dir = Path(args.file).parent / "plots"
        output_dir.mkdir(exist_ok=True)
        base_name = Path(args.file).stem
    else:
        output_dir = None
        base_name = None
    
    # Generate plots
    if args.plot == 'raw' or args.plot == 'all':
        save_path = str(output_dir / f"{base_name}_raw.png") if output_dir else None
        plot_raw_signals(session, save_path)
    
    if args.plot == 'gates' or args.plot == 'all':
        save_path = str(output_dir / f"{base_name}_gates.png") if output_dir else None
        plot_gate_energies(session, 'stationary', save_path)
    
    if args.plot == 'respiration' or args.plot == 'all':
        save_path = str(output_dir / f"{base_name}_respiration.png") if output_dir else None
        resp_rate = plot_respiration_analysis(session, args.gate, save_path)
        print(f"\n[RESULT] Estimated Respiration Rate: {resp_rate:.1f} breaths/min")
    
    if args.plot == 'dashboard' or args.plot == 'all':
        save_path = str(output_dir / f"{base_name}_dashboard.png") if output_dir else None
        resp_rate = plot_dashboard(session, save_path)
        print(f"\n[RESULT] Estimated Respiration Rate: {resp_rate:.1f} breaths/min")


if __name__ == "__main__":
    main()
