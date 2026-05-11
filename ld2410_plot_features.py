"""
================================================================================
LD2410 Data Plotter - Plot Graphs from Processed Feature Files
================================================================================
Author: Yan Lin Htet
Thesis: Microwave-Based Non-Contact Vital Sign Monitoring

Description:
    Reads processed xlsx/csv files and creates plots for analysis.

Usage:
    python ld2410_plot_features.py --input processed/ --output plots/
    python ld2410_plot_features.py --input processed/all_features_combined.xlsx --output plots/

================================================================================
"""

import os
import argparse
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional

try:
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    HAS_LIBS = True
except ImportError as e:
    print(f"[ERROR] Missing library: {e}")
    print("Install with: pip install pandas matplotlib openpyxl")
    HAS_LIBS = False


def load_features_file(filepath: Path) -> Optional[pd.DataFrame]:
    """Load features from xlsx or csv file."""
    try:
        if filepath.suffix == '.xlsx':
            df = pd.read_excel(filepath)
        elif filepath.suffix == '.csv':
            df = pd.read_csv(filepath)
        else:
            print(f"[WARNING] Unsupported format: {filepath}")
            return None
        return df
    except Exception as e:
        print(f"[ERROR] Failed to load {filepath}: {e}")
        return None


def load_signal_npz(filepath: Path) -> Optional[Dict]:
    """Load signal data from npz file."""
    try:
        data = np.load(filepath, allow_pickle=True)
        return dict(data)
    except Exception as e:
        print(f"[ERROR] Failed to load {filepath}: {e}")
        return None


def plot_respiration_by_condition(df: pd.DataFrame, output_dir: Path):
    """
    Plot respiration rate grouped by experimental conditions.
    """
    # Try to find respiration rate column
    bpm_col = None
    for col in df.columns:
        if 'resp' in col.lower() or 'bpm' in col.lower() or 'breath' in col.lower():
            bpm_col = col
            break
    
    if bpm_col is None:
        print("[WARNING] No respiration rate column found")
        print(f"Available columns: {df.columns.tolist()}")
        return
    
    # Try to find condition columns
    posture_col = None
    room_col = None
    light_col = None
    distance_col = None
    
    for col in df.columns:
        col_lower = col.lower()
        if 'posture' in col_lower:
            posture_col = col
        elif 'room' in col_lower or 'environment' in col_lower:
            room_col = col
        elif 'light' in col_lower:
            light_col = col
        elif 'distance' in col_lower or 'dist' in col_lower:
            distance_col = col
    
    print(f"[INFO] Found columns:")
    print(f"  BPM: {bpm_col}")
    print(f"  Posture: {posture_col}")
    print(f"  Room: {room_col}")
    print(f"  Light: {light_col}")
    print(f"  Distance: {distance_col}")
    
    # Create plots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Respiration Rate by Experimental Conditions', fontsize=14, fontweight='bold')
    
    # 1. By Posture
    if posture_col:
        ax = axes[0, 0]
        df.boxplot(column=bpm_col, by=posture_col, ax=ax)
        ax.set_title('By Posture')
        ax.set_xlabel('Posture')
        ax.set_ylabel('Respiration Rate (BPM)')
        plt.sca(ax)
        plt.xticks(rotation=0)
    
    # 2. By Room Type
    if room_col:
        ax = axes[0, 1]
        df.boxplot(column=bpm_col, by=room_col, ax=ax)
        ax.set_title('By Room Type')
        ax.set_xlabel('Room')
        ax.set_ylabel('Respiration Rate (BPM)')
        plt.sca(ax)
        plt.xticks(rotation=0)
    
    # 3. By Light Condition
    if light_col:
        ax = axes[1, 0]
        df.boxplot(column=bpm_col, by=light_col, ax=ax)
        ax.set_title('By Light Condition')
        ax.set_xlabel('Light')
        ax.set_ylabel('Respiration Rate (BPM)')
        plt.sca(ax)
        plt.xticks(rotation=0)
    
    # 4. By Distance
    if distance_col:
        ax = axes[1, 1]
        df.boxplot(column=bpm_col, by=distance_col, ax=ax)
        ax.set_title('By Distance')
        ax.set_xlabel('Distance (m)')
        ax.set_ylabel('Respiration Rate (BPM)')
        plt.sca(ax)
        plt.xticks(rotation=0)
    
    plt.tight_layout()
    output_path = output_dir / "respiration_by_condition.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[OK] Saved: {output_path}")


def plot_all_conditions_bar(df: pd.DataFrame, output_dir: Path):
    """
    Create bar chart showing BPM for all conditions.
    """
    # Find relevant columns
    bpm_col = None
    for col in df.columns:
        if 'resp' in col.lower() or 'bpm' in col.lower():
            bpm_col = col
            break
    
    if bpm_col is None:
        return
    
    # Create condition label
    condition_cols = []
    for col in df.columns:
        col_lower = col.lower()
        if any(x in col_lower for x in ['posture', 'room', 'environment', 'light', 'distance']):
            condition_cols.append(col)
    
    if not condition_cols:
        print("[WARNING] No condition columns found for bar chart")
        return
    
    # Create combined condition label
    df['condition'] = df[condition_cols].astype(str).agg('_'.join, axis=1)
    
    # Sort and plot
    df_sorted = df.sort_values('condition')
    
    fig, ax = plt.subplots(figsize=(16, 8))
    
    x = range(len(df_sorted))
    bars = ax.bar(x, df_sorted[bpm_col], color='steelblue', edgecolor='navy', alpha=0.8)
    
    ax.set_xlabel('Experimental Condition', fontsize=12)
    ax.set_ylabel('Respiration Rate (BPM)', fontsize=12)
    ax.set_title('Respiration Rate for All Experimental Conditions', fontsize=14, fontweight='bold')
    
    # Rotate x labels
    ax.set_xticks(x)
    ax.set_xticklabels(df_sorted['condition'], rotation=90, ha='center', fontsize=8)
    
    # Add grid
    ax.grid(True, axis='y', alpha=0.3)
    ax.set_axisbelow(True)
    
    # Add value labels on bars
    for bar, val in zip(bars, df_sorted[bpm_col]):
        if pd.notna(val):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2, 
                   f'{val:.1f}', ha='center', va='bottom', fontsize=6, rotation=90)
    
    plt.tight_layout()
    output_path = output_dir / "all_conditions_bar.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[OK] Saved: {output_path}")


def plot_signal_from_npz(npz_path: Path, output_dir: Path):
    """
    Plot signal data from NPZ file.
    """
    data = load_signal_npz(npz_path)
    if data is None:
        return
    
    print(f"[INFO] NPZ keys: {list(data.keys())}")
    
    # Create figure
    n_signals = len(data.keys())
    fig, axes = plt.subplots(n_signals, 1, figsize=(14, 3*n_signals))
    if n_signals == 1:
        axes = [axes]
    
    for i, (key, signal) in enumerate(data.items()):
        ax = axes[i]
        if isinstance(signal, np.ndarray) and signal.ndim == 1:
            time = np.arange(len(signal)) / 10.0  # Assume 10 Hz
            ax.plot(time, signal, linewidth=0.5)
            ax.set_xlabel('Time (s)')
            ax.set_ylabel(key)
            ax.set_title(f'Signal: {key}')
            ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_path = output_dir / f"{npz_path.stem}_plot.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[OK] Saved: {output_path}")


def plot_features_distribution(df: pd.DataFrame, output_dir: Path):
    """
    Plot distribution of all numeric features.
    """
    # Get numeric columns only
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Limit to first 12 features for readability
    if len(numeric_cols) > 12:
        numeric_cols = numeric_cols[:12]
    
    n_cols = 3
    n_rows = (len(numeric_cols) + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 4*n_rows))
    axes = axes.flatten() if n_rows > 1 else [axes] if n_rows == 1 and n_cols == 1 else axes
    
    for i, col in enumerate(numeric_cols):
        ax = axes[i]
        df[col].hist(ax=ax, bins=20, edgecolor='black', alpha=0.7)
        ax.set_title(col, fontsize=10)
        ax.set_xlabel('')
        ax.grid(True, alpha=0.3)
    
    # Hide unused subplots
    for i in range(len(numeric_cols), len(axes)):
        axes[i].set_visible(False)
    
    plt.suptitle('Feature Distributions', fontsize=14, fontweight='bold')
    plt.tight_layout()
    output_path = output_dir / "feature_distributions.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[OK] Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Plot graphs from processed LD2410 data")
    parser.add_argument("--input", "-i", type=str, required=True,
                       help="Input file (xlsx/csv) or directory")
    parser.add_argument("--output", "-o", type=str, default="plots",
                       help="Output directory for plots")
    parser.add_argument("--plot-signals", action="store_true",
                       help="Also plot signal NPZ files")
    
    args = parser.parse_args()
    
    if not HAS_LIBS:
        return 1
    
    print("=" * 60)
    print("LD2410 Data Plotter")
    print("=" * 60 + "\n")
    
    input_path = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    if input_path.is_file():
        # Single file
        print(f"[INFO] Loading: {input_path}")
        df = load_features_file(input_path)
        if df is not None:
            print(f"[INFO] Loaded {len(df)} rows, {len(df.columns)} columns")
            print(f"[INFO] Columns: {df.columns.tolist()}")
            
            # Generate plots
            print("\n[STEP 1] Plotting respiration by condition...")
            plot_respiration_by_condition(df, output_dir)
            
            print("\n[STEP 2] Plotting all conditions bar chart...")
            plot_all_conditions_bar(df, output_dir)
            
            print("\n[STEP 3] Plotting feature distributions...")
            plot_features_distribution(df, output_dir)
    
    elif input_path.is_dir():
        # Directory - process all files
        print(f"[INFO] Scanning directory: {input_path}")
        
        # Look for combined file first
        combined_file = input_path / "all_features_combined.xlsx"
        if combined_file.exists():
            print(f"[INFO] Found combined file: {combined_file}")
            df = load_features_file(combined_file)
            if df is not None:
                print(f"[INFO] Loaded {len(df)} rows, {len(df.columns)} columns")
                
                plot_respiration_by_condition(df, output_dir)
                plot_all_conditions_bar(df, output_dir)
                plot_features_distribution(df, output_dir)
        
        # Process individual feature files
        xlsx_files = list(input_path.glob("*_features.xlsx"))
        print(f"[INFO] Found {len(xlsx_files)} individual feature files")
        
        # Process NPZ files if requested
        if args.plot_signals:
            npz_files = list(input_path.glob("*_signals.npz"))
            print(f"[INFO] Found {len(npz_files)} signal NPZ files")
            
            for npz_path in npz_files[:5]:  # Limit to first 5
                print(f"\n[PLOT] {npz_path.name}")
                plot_signal_from_npz(npz_path, output_dir)
    
    else:
        print(f"[ERROR] Path not found: {input_path}")
        return 1
    
    print(f"\n[DONE] Plots saved to: {output_dir}")
    return 0


if __name__ == "__main__":
    exit(main())
