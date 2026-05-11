"""
================================================================================
LD2410 Signal Processing & Feature Extraction Pipeline
================================================================================
Author: Yan Lin Htet
Thesis: Microwave-Based Non-Contact Vital Sign Monitoring
Institution: Asian Institute of Technology

Step 3 & 4 of Thesis Workflow:
- Signal Preprocessing (Kalman Filter, Bandpass Filter)
- Feature Extraction (Time-domain & Frequency-domain)
- Prepare data for model training

Usage:
    python ld2410_preprocessing.py --file data/session.json --output processed/
    python ld2410_preprocessing.py --folder data/ --output processed/ --batch
================================================================================
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, List, Tuple, Any
from dataclasses import dataclass, asdict
import argparse
import warnings
warnings.filterwarnings('ignore')

# Signal processing
from scipy import signal
from scipy.fft import fft, fftfreq
from scipy.stats import skew, kurtosis
from scipy.signal import find_peaks

# Plotting
import matplotlib.pyplot as plt


# ============================================================================
# KALMAN FILTER (From your thesis Chapter 3)
# ============================================================================

class KalmanFilter1D:
    """
    1D Kalman Filter for radar signal denoising.
    
    Based on thesis equations 3.1-3.7:
    - State prediction: x_k|k-1 = A * x_k-1|k-1
    - Covariance prediction: P_k|k-1 = A * P_k-1|k-1 * A^T + Q
    - Kalman gain: K_k = P_k|k-1 * H^T / (H * P_k|k-1 * H^T + R)
    - State update: x_k|k = x_k|k-1 + K_k * (z_k - H * x_k|k-1)
    - Covariance update: P_k|k = (I - K_k * H) * P_k|k-1
    """
    
    def __init__(self, process_variance: float = 1e-4, 
                 measurement_variance: float = 0.1,
                 initial_estimate: float = 0.0,
                 initial_error: float = 1.0):
        """
        Initialize Kalman Filter.
        
        Args:
            process_variance: Q - process noise covariance
            measurement_variance: R - measurement noise covariance
            initial_estimate: Initial state estimate
            initial_error: Initial error covariance
        """
        self.Q = process_variance      # Process noise
        self.R = measurement_variance  # Measurement noise
        self.x = initial_estimate      # State estimate
        self.P = initial_error         # Error covariance
        
        # For 1D case: A = 1, H = 1
        self.A = 1.0  # State transition
        self.H = 1.0  # Observation model
    
    def predict(self):
        """Prediction step."""
        # x_k|k-1 = A * x_k-1|k-1
        self.x = self.A * self.x
        # P_k|k-1 = A * P_k-1|k-1 * A^T + Q
        self.P = self.A * self.P * self.A + self.Q
    
    def update(self, measurement: float):
        """
        Update step with new measurement.
        
        Args:
            measurement: New observation z_k
            
        Returns:
            Updated state estimate
        """
        # Kalman gain: K = P * H^T / (H * P * H^T + R)
        K = self.P * self.H / (self.H * self.P * self.H + self.R)
        
        # State update: x = x + K * (z - H * x)
        self.x = self.x + K * (measurement - self.H * self.x)
        
        # Covariance update: P = (1 - K * H) * P
        self.P = (1 - K * self.H) * self.P
        
        return self.x
    
    def filter(self, measurements: np.ndarray) -> np.ndarray:
        """
        Filter entire signal.
        
        Args:
            measurements: Input signal array
            
        Returns:
            Filtered signal array
        """
        n = len(measurements)
        filtered = np.zeros(n)
        
        # Initialize with first measurement
        self.x = measurements[0]
        filtered[0] = self.x
        
        for i in range(1, n):
            self.predict()
            filtered[i] = self.update(measurements[i])
        
        return filtered


def kalman_filter_signal(data: np.ndarray, Q: float = 1e-4, R: float = 0.1) -> np.ndarray:
    """
    Apply Kalman filter to signal.
    
    Args:
        data: Input signal
        Q: Process noise variance
        R: Measurement noise variance
        
    Returns:
        Filtered signal
    """
    kf = KalmanFilter1D(process_variance=Q, measurement_variance=R)
    return kf.filter(data)


# ============================================================================
# BANDPASS FILTER
# ============================================================================

def bandpass_filter(data: np.ndarray, fs: float, 
                   lowcut: float = 0.1, highcut: float = 0.5,
                   order: int = 4) -> np.ndarray:
    """
    Apply Butterworth bandpass filter.
    
    Args:
        data: Input signal
        fs: Sample rate (Hz)
        lowcut: Low cutoff frequency (Hz) - 0.1 Hz = 6 breaths/min
        highcut: High cutoff frequency (Hz) - 0.5 Hz = 30 breaths/min
        order: Filter order
        
    Returns:
        Filtered signal
    """
    nyq = 0.5 * fs
    low = max(0.001, lowcut / nyq)
    high = min(0.999, highcut / nyq)
    
    if low >= high:
        low = 0.01
        high = 0.99
    
    b, a = signal.butter(order, [low, high], btype='band')
    filtered = signal.filtfilt(b, a, data)
    
    return filtered


def lowpass_filter(data: np.ndarray, fs: float, cutoff: float = 2.0, order: int = 4) -> np.ndarray:
    """Apply lowpass filter."""
    nyq = 0.5 * fs
    normalized_cutoff = min(0.99, cutoff / nyq)
    b, a = signal.butter(order, normalized_cutoff, btype='low')
    return signal.filtfilt(b, a, data)


# ============================================================================
# FEATURE EXTRACTION (From thesis Chapter 3.5)
# ============================================================================

@dataclass
class TimeFeatures:
    """Time-domain features (Equations 3.9-3.15)."""
    mean: float           # μ - DC level
    std: float            # σ - variability
    rms: float            # x_rms - effective energy
    skewness: float       # Sk - waveform asymmetry
    kurtosis: float       # Ku - peak sharpness
    zcr: float            # Zero crossing rate
    energy: float         # E - total energy
    peak_to_peak: float   # Max - Min
    variance: float       # σ²


@dataclass
class FrequencyFeatures:
    """Frequency-domain features (Equations 3.16-3.20)."""
    peak_frequency: float      # f_p - dominant frequency
    spectral_centroid: float   # f_c - center of gravity
    spectral_bandwidth: float  # B - energy spread
    spectral_entropy: float    # H - randomness
    resp_band_ratio: float     # R_resp - 0.1-0.5 Hz ratio
    heart_band_ratio: float    # R_heart - 0.8-2.0 Hz ratio
    total_power: float         # Total spectral power


@dataclass
class RespirationFeatures:
    """Respiration-specific features."""
    respiration_rate_bpm: float
    breath_interval_mean: float
    breath_interval_std: float
    inhalation_ratio: float
    signal_quality: float


def extract_time_features(x: np.ndarray) -> TimeFeatures:
    """
    Extract time-domain features from signal segment.
    
    Based on thesis equations 3.9-3.15.
    
    Args:
        x: Signal segment (1D array)
        
    Returns:
        TimeFeatures dataclass
    """
    n = len(x)
    
    # Mean (Eq. 3.9)
    mean_val = np.mean(x)
    
    # Standard deviation (Eq. 3.10)
    std_val = np.std(x, ddof=1) if n > 1 else 0.0
    
    # RMS (Eq. 3.11)
    rms_val = np.sqrt(np.mean(x**2))
    
    # Skewness (Eq. 3.12)
    skew_val = skew(x) if std_val > 0 else 0.0
    
    # Kurtosis (Eq. 3.13)
    kurt_val = kurtosis(x) if std_val > 0 else 0.0
    
    # Zero Crossing Rate (Eq. 3.14)
    zero_crossings = np.sum(np.diff(np.signbit(x)))
    zcr_val = zero_crossings / (n - 1) if n > 1 else 0.0
    
    # Energy (Eq. 3.15)
    energy_val = np.sum(x**2)
    
    # Additional features
    peak_to_peak = np.max(x) - np.min(x)
    variance = np.var(x)
    
    return TimeFeatures(
        mean=mean_val,
        std=std_val,
        rms=rms_val,
        skewness=skew_val,
        kurtosis=kurt_val,
        zcr=zcr_val,
        energy=energy_val,
        peak_to_peak=peak_to_peak,
        variance=variance
    )


def extract_frequency_features(x: np.ndarray, fs: float) -> FrequencyFeatures:
    """
    Extract frequency-domain features from signal segment.
    
    Based on thesis equations 3.16-3.20.
    
    Args:
        x: Signal segment
        fs: Sample rate (Hz)
        
    Returns:
        FrequencyFeatures dataclass
    """
    n = len(x)
    
    # Remove DC component
    x = x - np.mean(x)
    
    # Apply window
    window = signal.windows.hann(n)
    x_windowed = x * window
    
    # Compute FFT
    yf = fft(x_windowed)
    xf = fftfreq(n, 1/fs)
    
    # Take positive frequencies
    pos_mask = xf >= 0
    freqs = xf[pos_mask]
    psd = (2.0/n * np.abs(yf[pos_mask]))**2  # Power spectral density
    
    # Avoid division by zero
    total_power = np.sum(psd) + 1e-10
    psd_norm = psd / total_power
    
    # Peak frequency (Eq. 3.16)
    peak_idx = np.argmax(psd)
    peak_freq = freqs[peak_idx] if len(freqs) > 0 else 0.0
    
    # Spectral centroid (Eq. 3.17)
    spectral_centroid = np.sum(freqs * psd) / total_power
    
    # Spectral bandwidth (Eq. 3.18)
    spectral_bandwidth = np.sqrt(np.sum(((freqs - spectral_centroid)**2) * psd) / total_power)
    
    # Spectral entropy (Eq. 3.19)
    psd_norm_safe = np.clip(psd_norm, 1e-10, 1.0)
    spectral_entropy = -np.sum(psd_norm_safe * np.log(psd_norm_safe))
    
    # Band ratios (Eq. 3.20)
    resp_mask = (freqs >= 0.1) & (freqs <= 0.5)
    heart_mask = (freqs >= 0.8) & (freqs <= 2.0)
    
    resp_band_ratio = np.sum(psd[resp_mask]) / total_power if np.any(resp_mask) else 0.0
    heart_band_ratio = np.sum(psd[heart_mask]) / total_power if np.any(heart_mask) else 0.0
    
    return FrequencyFeatures(
        peak_frequency=peak_freq,
        spectral_centroid=spectral_centroid,
        spectral_bandwidth=spectral_bandwidth,
        spectral_entropy=spectral_entropy,
        resp_band_ratio=resp_band_ratio,
        heart_band_ratio=heart_band_ratio,
        total_power=total_power
    )


def extract_respiration_features(x: np.ndarray, fs: float) -> RespirationFeatures:
    """
    Extract respiration-specific features.
    
    Args:
        x: Signal segment (preferably bandpass filtered)
        fs: Sample rate
        
    Returns:
        RespirationFeatures dataclass
    """
    # Filter for respiration band
    x_filt = bandpass_filter(x, fs, 0.1, 0.5)
    
    # Find peaks (breath cycles)
    # Minimum distance between peaks: 1.5 seconds (40 breaths/min max)
    min_distance = int(1.5 * fs)
    peaks, properties = find_peaks(x_filt, distance=min_distance, prominence=0.1*np.std(x_filt))
    
    # Respiration rate from peak count
    duration = len(x) / fs
    if len(peaks) >= 2:
        resp_rate = (len(peaks) - 1) / duration * 60  # breaths per minute
    else:
        # Use FFT method
        freqs, mags = compute_fft(x_filt, fs)
        resp_mask = (freqs >= 0.1) & (freqs <= 0.5)
        if np.any(resp_mask):
            peak_idx = np.argmax(mags[resp_mask])
            resp_freq = freqs[resp_mask][peak_idx]
            resp_rate = resp_freq * 60
        else:
            resp_rate = 0.0
    
    # Breath intervals
    if len(peaks) >= 2:
        intervals = np.diff(peaks) / fs  # in seconds
        interval_mean = np.mean(intervals)
        interval_std = np.std(intervals)
    else:
        interval_mean = 0.0
        interval_std = 0.0
    
    # Inhalation/exhalation ratio (simplified)
    if len(peaks) >= 2:
        # Find troughs between peaks
        troughs = []
        for i in range(len(peaks) - 1):
            segment = x_filt[peaks[i]:peaks[i+1]]
            trough_idx = peaks[i] + np.argmin(segment)
            troughs.append(trough_idx)
        
        if len(troughs) > 0:
            # Ratio of rising to falling segments
            rise_times = [(troughs[i] - peaks[i]) / fs for i in range(min(len(troughs), len(peaks)-1))]
            fall_times = [(peaks[i+1] - troughs[i]) / fs for i in range(min(len(troughs), len(peaks)-1))]
            
            if np.mean(fall_times) > 0:
                inhalation_ratio = np.mean(rise_times) / np.mean(fall_times)
            else:
                inhalation_ratio = 1.0
        else:
            inhalation_ratio = 1.0
    else:
        inhalation_ratio = 1.0
    
    # Signal quality (based on periodicity)
    if len(peaks) >= 2 and interval_std > 0:
        # Lower coefficient of variation = more regular breathing = higher quality
        cv = interval_std / interval_mean if interval_mean > 0 else 1.0
        signal_quality = max(0, min(1, 1 - cv))
    else:
        signal_quality = 0.0
    
    return RespirationFeatures(
        respiration_rate_bpm=resp_rate,
        breath_interval_mean=interval_mean,
        breath_interval_std=interval_std,
        inhalation_ratio=inhalation_ratio,
        signal_quality=signal_quality
    )


def compute_fft(data: np.ndarray, fs: float) -> Tuple[np.ndarray, np.ndarray]:
    """Compute FFT and return frequencies and magnitudes."""
    n = len(data)
    data = data - np.mean(data)
    window = signal.windows.hann(n)
    yf = fft(data * window)
    xf = fftfreq(n, 1/fs)
    pos_mask = xf >= 0
    return xf[pos_mask], 2.0/n * np.abs(yf[pos_mask])


# ============================================================================
# SEGMENTATION
# ============================================================================

def segment_signal(data: np.ndarray, segment_length: int, overlap: float = 0.5) -> List[np.ndarray]:
    """
    Segment signal into overlapping windows.
    
    Args:
        data: Input signal
        segment_length: Length of each segment (samples)
        overlap: Overlap ratio (0.5 = 50%)
        
    Returns:
        List of signal segments
    """
    step = int(segment_length * (1 - overlap))
    segments = []
    
    for start in range(0, len(data) - segment_length + 1, step):
        segment = data[start:start + segment_length]
        segments.append(segment)
    
    return segments


# ============================================================================
# MAIN PROCESSING PIPELINE
# ============================================================================

class SignalProcessor:
    """Complete signal processing pipeline for LD2410 radar data."""
    
    def __init__(self, 
                 kalman_Q: float = 1e-4,
                 kalman_R: float = 0.1,
                 segment_seconds: float = 10.0,
                 overlap: float = 0.5):
        """
        Initialize processor.
        
        Args:
            kalman_Q: Kalman filter process noise
            kalman_R: Kalman filter measurement noise
            segment_seconds: Segment length in seconds
            overlap: Segment overlap ratio
        """
        self.kalman_Q = kalman_Q
        self.kalman_R = kalman_R
        self.segment_seconds = segment_seconds
        self.overlap = overlap
    
    def load_json(self, filepath: str) -> Dict:
        """Load JSON data file."""
        with open(filepath, 'r') as f:
            return json.load(f)
    
    def extract_signals(self, data: Dict) -> Dict:
        """
        Extract signal arrays from JSON data.
        
        Returns dict with:
        - timestamps, stationary_energy, moving_energy
        - stationary_gates (N x 9), moving_gates (N x 9)
        - sample_rate, metadata
        """
        samples = data.get('samples', [])
        info = data.get('session_info', {})
        
        n = len(samples)
        
        timestamps = np.array([s.get('t', 0) / 1000.0 for s in samples])
        stationary_energy = np.array([s.get('se', 0) for s in samples])
        moving_energy = np.array([s.get('me', 0) for s in samples])
        stationary_gates = np.array([s.get('sg', [0]*9) for s in samples])
        moving_gates = np.array([s.get('mg', [0]*9) for s in samples])
        
        # Calculate sample rate
        if n > 1 and timestamps[-1] > timestamps[0]:
            sample_rate = n / (timestamps[-1] - timestamps[0])
        else:
            sample_rate = info.get('actual_sample_rate_hz', 10)
        
        return {
            'timestamps': timestamps,
            'stationary_energy': stationary_energy,
            'moving_energy': moving_energy,
            'stationary_gates': stationary_gates,
            'moving_gates': moving_gates,
            'sample_rate': sample_rate,
            'metadata': info
        }
    
    def preprocess(self, signal_data: np.ndarray, fs: float) -> Dict[str, np.ndarray]:
        """
        Apply preprocessing pipeline.
        
        Returns dict with:
        - raw: Original signal
        - kalman: Kalman filtered
        - bandpass_resp: Bandpass for respiration (0.1-0.5 Hz)
        - bandpass_heart: Bandpass for heart rate (0.8-2.0 Hz)
        """
        # Kalman filter
        kalman_filtered = kalman_filter_signal(signal_data, self.kalman_Q, self.kalman_R)
        
        # Bandpass for respiration (0.1-0.5 Hz = 6-30 breaths/min)
        bandpass_resp = bandpass_filter(kalman_filtered, fs, 0.1, 0.5)
        
        # Bandpass for heart rate (0.8-2.0 Hz = 48-120 bpm)
        # Note: Heart rate detection is challenging with LD2410
        try:
            bandpass_heart = bandpass_filter(kalman_filtered, fs, 0.8, 2.0)
        except:
            bandpass_heart = np.zeros_like(signal_data)
        
        return {
            'raw': signal_data,
            'kalman': kalman_filtered,
            'bandpass_resp': bandpass_resp,
            'bandpass_heart': bandpass_heart
        }
    
    def extract_all_features(self, signal_data: np.ndarray, fs: float) -> Dict:
        """
        Extract all features from a signal segment.
        
        Returns dict with time, frequency, and respiration features.
        """
        time_feats = extract_time_features(signal_data)
        freq_feats = extract_frequency_features(signal_data, fs)
        resp_feats = extract_respiration_features(signal_data, fs)
        
        # Combine into single dict
        features = {}
        features.update({f'time_{k}': v for k, v in asdict(time_feats).items()})
        features.update({f'freq_{k}': v for k, v in asdict(freq_feats).items()})
        features.update({f'resp_{k}': v for k, v in asdict(resp_feats).items()})
        
        return features
    
    def process_file(self, filepath: str, gate_index: Optional[int] = None) -> Dict:
        """
        Process a single JSON file.
        
        Args:
            filepath: Path to JSON file
            gate_index: Which gate to analyze (auto-detect if None)
            
        Returns:
            Dict with preprocessed signals, features, and metadata
        """
        print(f"[INFO] Processing: {filepath}")
        
        # Load data
        data = self.load_json(filepath)
        signals = self.extract_signals(data)
        
        fs = signals['sample_rate']
        metadata = signals['metadata']
        
        # Determine which gate to use
        if gate_index is None:
            distance_m = metadata.get('distance_m', 0.5)
            gate_index = min(int(distance_m * 100 / 75), 8)
        
        print(f"[INFO] Using gate {gate_index}, sample rate {fs:.1f} Hz")
        
        # Get signal from selected gate
        raw_signal = signals['stationary_gates'][:, gate_index].astype(float)
        
        # Preprocess
        preprocessed = self.preprocess(raw_signal, fs)
        
        # Segment and extract features
        segment_samples = int(self.segment_seconds * fs)
        segments = segment_signal(preprocessed['kalman'], segment_samples, self.overlap)
        
        print(f"[INFO] Extracted {len(segments)} segments ({self.segment_seconds}s each, {self.overlap*100:.0f}% overlap)")
        
        # Extract features for each segment
        all_features = []
        for i, seg in enumerate(segments):
            features = self.extract_all_features(seg, fs)
            features['segment_index'] = i
            features['segment_start_sec'] = i * self.segment_seconds * (1 - self.overlap)
            all_features.append(features)
        
        # Overall respiration rate
        overall_resp = extract_respiration_features(preprocessed['kalman'], fs)
        
        print(f"[RESULT] Respiration Rate: {overall_resp.respiration_rate_bpm:.1f} BPM")
        print(f"[RESULT] Signal Quality: {overall_resp.signal_quality:.2f}")
        
        return {
            'filepath': filepath,
            'metadata': metadata,
            'sample_rate': fs,
            'gate_index': gate_index,
            'signals': {
                'timestamps': signals['timestamps'],
                'raw': raw_signal,
                'kalman': preprocessed['kalman'],
                'bandpass_resp': preprocessed['bandpass_resp'],
                'bandpass_heart': preprocessed['bandpass_heart']
            },
            'segments': segments,
            'features': all_features,
            'overall': {
                'respiration_rate_bpm': overall_resp.respiration_rate_bpm,
                'breath_interval_mean': overall_resp.breath_interval_mean,
                'signal_quality': overall_resp.signal_quality
            }
        }
    
    def save_features_csv(self, results: Dict, output_path: str):
        """Save extracted features to CSV."""
        df = pd.DataFrame(results['features'])
        
        # Add metadata columns
        df['session_id'] = results['metadata'].get('session_id', 'unknown')
        df['subject_id'] = results['metadata'].get('subject_id', 'unknown')
        df['distance_m'] = results['metadata'].get('distance_m', 0)
        df['posture'] = results['metadata'].get('posture', 'unknown')
        df['environment'] = results['metadata'].get('environment', 'unknown')
        df['gate_index'] = results['gate_index']
        
        # Add label (respiration rate) for supervised learning
        df['label_resp_rate'] = results['overall']['respiration_rate_bpm']
        
        df.to_csv(output_path, index=False)
        print(f"[OK] Features saved to: {output_path}")
        
        return df
    
    def save_processed_signals(self, results: Dict, output_path: str):
        """Save processed signals to NPZ file."""
        np.savez(
            output_path,
            timestamps=results['signals']['timestamps'],
            raw=results['signals']['raw'],
            kalman=results['signals']['kalman'],
            bandpass_resp=results['signals']['bandpass_resp'],
            bandpass_heart=results['signals']['bandpass_heart'],
            sample_rate=results['sample_rate'],
            gate_index=results['gate_index'],
            respiration_rate=results['overall']['respiration_rate_bpm']
        )
        print(f"[OK] Signals saved to: {output_path}")


def plot_preprocessing_results(results: Dict, save_path: Optional[str] = None):
    """Visualize preprocessing results."""
    signals = results['signals']
    t = signals['timestamps']
    fs = results['sample_rate']
    
    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
    
    # Raw signal
    axes[0].plot(t, signals['raw'], 'b-', linewidth=0.7, alpha=0.7)
    axes[0].set_ylabel('Energy')
    axes[0].set_title(f"Raw Signal - Gate {results['gate_index']}")
    axes[0].grid(True, alpha=0.3)
    
    # Kalman filtered
    axes[1].plot(t, signals['raw'], 'b-', linewidth=0.5, alpha=0.3, label='Raw')
    axes[1].plot(t, signals['kalman'], 'r-', linewidth=1, label='Kalman')
    axes[1].set_ylabel('Energy')
    axes[1].set_title('Kalman Filtered')
    axes[1].legend(loc='upper right')
    axes[1].grid(True, alpha=0.3)
    
    # Bandpass for respiration
    axes[2].plot(t, signals['bandpass_resp'], 'g-', linewidth=1)
    axes[2].set_ylabel('Amplitude')
    axes[2].set_title('Bandpass Filtered (0.1-0.5 Hz) - Respiration')
    axes[2].grid(True, alpha=0.3)
    
    # FFT
    freqs, mags = compute_fft(signals['kalman'], fs)
    freq_mask = freqs <= 2.0
    axes[3].plot(freqs[freq_mask], mags[freq_mask], 'b-', linewidth=1)
    axes[3].axvspan(0.1, 0.5, alpha=0.2, color='green', label='Respiration')
    axes[3].axvspan(0.8, 2.0, alpha=0.2, color='red', label='Heart Rate')
    axes[3].set_xlabel('Frequency (Hz)')
    axes[3].set_ylabel('Magnitude')
    axes[3].set_title(f"FFT Spectrum - Resp Rate: {results['overall']['respiration_rate_bpm']:.1f} BPM")
    axes[3].legend(loc='upper right')
    axes[3].grid(True, alpha=0.3)
    
    plt.suptitle(f"Signal Preprocessing - {results['metadata'].get('session_id', 'Unknown')}", fontsize=12)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[OK] Plot saved to: {save_path}")
    
    plt.show()


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="LD2410 Signal Preprocessing & Feature Extraction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process single file
  python ld2410_preprocessing.py --file data/session.json
  
  # Process and save outputs
  python ld2410_preprocessing.py --file data/session.json --output processed/
  
  # Batch process folder
  python ld2410_preprocessing.py --folder data/ --output processed/ --batch
  
  # Specify gate manually
  python ld2410_preprocessing.py --file data/session.json --gate 0
        """
    )
    
    parser.add_argument("--file", "-f", type=str, help="Input JSON file")
    parser.add_argument("--folder", type=str, help="Input folder with JSON files")
    parser.add_argument("--output", "-o", type=str, default="processed", help="Output directory")
    parser.add_argument("--gate", "-g", type=int, default=None, help="Gate index (0-8)")
    parser.add_argument("--batch", "-b", action="store_true", help="Batch process")
    parser.add_argument("--segment", "-s", type=float, default=10.0, help="Segment length (seconds)")
    parser.add_argument("--overlap", type=float, default=0.5, help="Segment overlap (0-1)")
    parser.add_argument("--no-plot", action="store_true", help="Skip plotting")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("LD2410 SIGNAL PREPROCESSING & FEATURE EXTRACTION")
    print("=" * 60 + "\n")
    
    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize processor
    processor = SignalProcessor(
        segment_seconds=args.segment,
        overlap=args.overlap
    )
    
    # Get files to process
    if args.batch and args.folder:
        json_files = list(Path(args.folder).glob("*.json"))
    elif args.file:
        json_files = [Path(args.file)]
    else:
        # Try default location
        default_path = Path(r"D:\Thesis\LD2410\data")
        if default_path.exists():
            json_files = list(default_path.glob("*.json"))
        else:
            print("[ERROR] Please specify --file or --folder")
            return
    
    if not json_files:
        print("[ERROR] No JSON files found")
        return
    
    print(f"[INFO] Found {len(json_files)} file(s) to process\n")
    
    # Process each file
    all_features = []
    
    for json_file in json_files:
        print("-" * 50)
        
        try:
            results = processor.process_file(str(json_file), args.gate)
            
            # Save outputs
            base_name = json_file.stem
            
            # Save features CSV
            csv_path = output_dir / f"{base_name}_features.csv"
            df = processor.save_features_csv(results, str(csv_path))
            all_features.append(df)
            
            # Save processed signals
            npz_path = output_dir / f"{base_name}_signals.npz"
            processor.save_processed_signals(results, str(npz_path))
            
            # Plot
            if not args.no_plot:
                plot_path = output_dir / f"{base_name}_preprocessing.png"
                plot_preprocessing_results(results, str(plot_path))
            
        except Exception as e:
            print(f"[ERROR] Failed to process {json_file}: {e}")
            import traceback
            traceback.print_exc()
    
    # Combine all features if batch
    if args.batch and len(all_features) > 1:
        combined = pd.concat(all_features, ignore_index=True)
        combined_path = output_dir / "all_features_combined.csv"
        combined.to_csv(combined_path, index=False)
        print(f"\n[OK] Combined features saved to: {combined_path}")
        print(f"     Total samples: {len(combined)}")
    
    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETE")
    print("=" * 60)
    print(f"\nOutput files in: {output_dir}")
    print("\nNext step: Run model training with:")
    print(f"  python ld2410_model_training.py --features {output_dir}/")


if __name__ == "__main__":
    main()
