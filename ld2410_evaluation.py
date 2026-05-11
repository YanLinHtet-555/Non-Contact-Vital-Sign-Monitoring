"""
================================================================================
LD2410 Model Evaluation & ESP32 Deployment
================================================================================
Author: Yan Lin Htet
Thesis: Microwave-Based Non-Contact Vital Sign Monitoring

Usage:
    python ld2410_evaluation.py --model models/ --features processed/all_features_combined.csv
    python ld2410_evaluation.py --model models/ --generate-esp32
================================================================================
"""

import numpy as np
import pandas as pd
import json
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict
import argparse
import warnings
warnings.filterwarnings('ignore')

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import matplotlib.pyplot as plt


def calculate_metrics(y_true, y_pred):
    """Calculate MAE, RMSE, R² metrics."""
    return {
        'MAE': mean_absolute_error(y_true, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
        'R2': r2_score(y_true, y_pred),
        'Max_Error': np.max(np.abs(y_true - y_pred))
    }


def evaluate_by_condition(df, y_true, y_pred):
    """Evaluate by distance, posture, environment."""
    results = []
    
    for col, prefix in [('distance_m', 'Distance'), ('posture', 'Posture'), 
                        ('environment', 'Environment'), ('subject_id', 'Subject')]:
        if col in df.columns:
            for val in df[col].unique():
                mask = df[col] == val
                if mask.sum() > 5:
                    m = calculate_metrics(y_true[mask], y_pred[mask])
                    results.append({
                        'Condition': f'{prefix}: {val}',
                        'N': mask.sum(),
                        'MAE': m['MAE'],
                        'RMSE': m['RMSE'],
                        'R2': m['R2']
                    })
    
    return pd.DataFrame(results)


def plot_evaluation(y_true, y_pred, model_name, save_path=None):
    """Create evaluation plots."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    metrics = calculate_metrics(y_true, y_pred)
    
    # 1. Scatter plot
    axes[0, 0].scatter(y_true, y_pred, alpha=0.5, s=20)
    axes[0, 0].plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
    axes[0, 0].set_xlabel('Actual (BPM)')
    axes[0, 0].set_ylabel('Predicted (BPM)')
    axes[0, 0].set_title(f'Predicted vs Actual (R² = {metrics["R2"]:.3f})')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Error distribution
    errors = y_pred - y_true
    axes[0, 1].hist(errors, bins=30, edgecolor='black', alpha=0.7)
    axes[0, 1].axvline(0, color='r', linestyle='--', lw=2)
    axes[0, 1].set_xlabel('Error (BPM)')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title(f'Error Distribution (MAE = {metrics["MAE"]:.2f} BPM)')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Absolute error
    abs_err = np.abs(errors)
    axes[1, 0].hist(abs_err, bins=30, edgecolor='black', alpha=0.7, color='coral')
    axes[1, 0].axvline(np.mean(abs_err), color='r', linestyle='--', lw=2)
    axes[1, 0].set_xlabel('Absolute Error (BPM)')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title(f'Absolute Error (RMSE = {metrics["RMSE"]:.2f} BPM)')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Metrics summary
    axes[1, 1].axis('off')
    text = f"""
    Model: {model_name}
    ─────────────────────
    Samples: {len(y_true)}
    
    MAE:       {metrics['MAE']:.3f} BPM
    RMSE:      {metrics['RMSE']:.3f} BPM
    R²:        {metrics['R2']:.3f}
    Max Error: {metrics['Max_Error']:.2f} BPM
    
    ─────────────────────
    Mean (Actual):    {np.mean(y_true):.1f} BPM
    Mean (Predicted): {np.mean(y_pred):.1f} BPM
    """
    axes[1, 1].text(0.1, 0.9, text, transform=axes[1, 1].transAxes, fontsize=12,
                   verticalalignment='top', fontfamily='monospace',
                   bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
    
    plt.suptitle(f'Model Evaluation: {model_name}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[OK] Plot saved: {save_path}")
    
    plt.show()
    return metrics


def generate_esp32_code(model_dir, output_dir):
    """Generate ESP32 TinyML deployment code."""
    model_dir = Path(model_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    tflite_path = model_dir / 'lstm_model.tflite'
    
    if not tflite_path.exists():
        print(f"[ERROR] TFLite model not found: {tflite_path}")
        print("        Run: python ld2410_model_training.py --lstm --export-tflite")
        return
    
    # Read model
    with open(tflite_path, 'rb') as f:
        model_data = f.read()
    
    # Generate C header
    header = f'''// TFLite Model for ESP32 - Auto-generated {datetime.now().strftime("%Y-%m-%d")}
// Model size: {len(model_data)} bytes ({len(model_data)/1024:.1f} KB)

#ifndef RESPIRATION_MODEL_H
#define RESPIRATION_MODEL_H

const unsigned int model_len = {len(model_data)};
alignas(8) const unsigned char model_data[] = {{
'''
    for i, b in enumerate(model_data):
        if i % 12 == 0:
            header += '\n    '
        header += f'0x{b:02x}, '
    header += '\n};\n\n#endif\n'
    
    with open(output_dir / 'respiration_model.h', 'w') as f:
        f.write(header)
    
    # Generate Arduino sketch
    sketch = '''// LD2410 TinyML Respiration Monitor for ESP32
// Thesis: Microwave-Based Non-Contact Vital Sign Monitoring

#include <TensorFlowLite_ESP32.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "respiration_model.h"

#define RADAR_RX 27
#define RADAR_TX 26
#define SEQUENCE_LENGTH 100

HardwareSerial RadarSerial(1);

constexpr int kTensorArenaSize = 16 * 1024;
uint8_t tensor_arena[kTensorArenaSize];

tflite::AllOpsResolver resolver;
const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

float signal_buffer[SEQUENCE_LENGTH];
int buffer_idx = 0;

void setup() {
    Serial.begin(115200);
    RadarSerial.begin(256000, SERIAL_8N1, RADAR_RX, RADAR_TX);
    
    Serial.println("\\nLD2410 TinyML Respiration Monitor");
    Serial.println("==================================\\n");
    
    model = tflite::GetModel(model_data);
    static tflite::MicroInterpreter static_interpreter(model, resolver, tensor_arena, kTensorArenaSize);
    interpreter = &static_interpreter;
    interpreter->AllocateTensors();
    
    input = interpreter->input(0);
    output = interpreter->output(0);
    
    Serial.printf("Model loaded. Arena: %d bytes\\n\\n", interpreter->arena_used_bytes());
}

void loop() {
    // Read radar energy (simplified)
    if (RadarSerial.available() > 20) {
        float energy = RadarSerial.read();  // Simplified - add proper parsing
        
        // Shift buffer
        for (int i = 0; i < SEQUENCE_LENGTH - 1; i++)
            signal_buffer[i] = signal_buffer[i + 1];
        signal_buffer[SEQUENCE_LENGTH - 1] = energy / 100.0f;
        
        buffer_idx++;
        
        // Run inference every 5 seconds
        if (buffer_idx >= 50) {
            buffer_idx = 0;
            
            for (int i = 0; i < SEQUENCE_LENGTH; i++)
                input->data.f[i] = signal_buffer[i];
            
            interpreter->Invoke();
            
            float resp_rate = output->data.f[0];
            Serial.printf("Respiration Rate: %.1f BPM\\n", resp_rate);
        }
    }
    delay(100);
}
'''
    
    with open(output_dir / 'LD2410_TinyML.ino', 'w') as f:
        f.write(sketch)
    
    print(f"[OK] ESP32 files saved to: {output_dir}")
    print(f"     - respiration_model.h ({len(model_data)/1024:.1f} KB)")
    print(f"     - LD2410_TinyML.ino")


def main():
    parser = argparse.ArgumentParser(description="LD2410 Model Evaluation")
    parser.add_argument("--model", "-m", type=str, required=True, help="Model directory")
    parser.add_argument("--features", "-f", type=str, help="Features CSV")
    parser.add_argument("--output", "-o", type=str, default="evaluation", help="Output dir")
    parser.add_argument("--generate-esp32", action="store_true", help="Generate ESP32 code")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("LD2410 MODEL EVALUATION")
    print("=" * 60 + "\n")
    
    model_dir = Path(args.model)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Evaluate if features provided
    if args.features:
        df = pd.read_csv(args.features)
        print(f"[INFO] Loaded {len(df)} samples\n")
        
        exclude = ['segment_index', 'segment_start_sec', 'session_id', 'subject_id',
                  'distance_m', 'posture', 'environment', 'gate_index', 
                  'label_resp_rate', 'resp_respiration_rate_bpm']
        feature_cols = [c for c in df.columns if c not in exclude and df[c].dtype in ['float64', 'int64']]
        
        X = np.nan_to_num(df[feature_cols].values)
        y_true = df.get('resp_respiration_rate_bpm', df.get('label_resp_rate')).values
        y_true = np.nan_to_num(y_true)
        
        # Load model
        model_path = model_dir / 'best_classical_model.joblib'
        if model_path.exists():
            model = joblib.load(model_path)
            scaler_path = model_dir / 'feature_scaler.joblib'
            if scaler_path.exists():
                scaler = joblib.load(scaler_path)
                X = scaler.transform(X)
            
            y_pred = model.predict(X)
            
            # Plot and metrics
            metrics = plot_evaluation(y_true, y_pred, "Best Classical Model", 
                                      str(output_dir / "evaluation_plot.png"))
            
            # By condition
            cond_df = evaluate_by_condition(df, y_true, y_pred)
            if len(cond_df) > 0:
                print("\n[RESULTS BY CONDITION]")
                print(cond_df.to_string(index=False))
                cond_df.to_csv(output_dir / "condition_results.csv", index=False)
            
            # Save metrics
            with open(output_dir / "metrics.json", 'w') as f:
                json.dump(metrics, f, indent=2)
    
    # Generate ESP32 code
    if args.generate_esp32:
        print("\n" + "-" * 40)
        generate_esp32_code(model_dir, output_dir / "esp32")
    
    print("\n" + "=" * 60)
    print("DONE!")
    print("=" * 60)


if __name__ == "__main__":
    main()
