"""
================================================================================
LD2410 Model Training - LSTM & Classical ML
================================================================================
Author: Yan Lin Htet
Thesis: Microwave-Based Non-Contact Vital Sign Monitoring
Institution: Asian Institute of Technology

Step 5 of Thesis Workflow:
- Train LSTM model for respiration rate estimation
- Train classical ML models (SVM, Random Forest, Gradient Boosting)
- Compare performance
- Export model for TinyML deployment

Usage:
    python ld2410_model_training.py --features processed/all_features_combined.csv
    python ld2410_model_training.py --signals processed/ --lstm
================================================================================
"""

import numpy as np
import pandas as pd
import json
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, List, Tuple, Any
import argparse
import warnings
warnings.filterwarnings('ignore')

# Plotting
import matplotlib.pyplot as plt

# Scikit-learn
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.svm import SVR, SVC
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LinearRegression, Ridge
import joblib

# TensorFlow/Keras (optional)
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras.models import Sequential, Model
    from tensorflow.keras.layers import LSTM, Dense, Dropout, Input, Bidirectional
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
    from tensorflow.keras.optimizers import Adam
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    print("[WARNING] TensorFlow not available. LSTM training disabled.")


# ============================================================================
# DATA PREPARATION
# ============================================================================

def load_features_csv(filepath: str) -> pd.DataFrame:
    """Load features from CSV file."""
    df = pd.read_csv(filepath)
    print(f"[INFO] Loaded {len(df)} samples from {filepath}")
    return df


def load_signals_npz(filepath: str) -> Dict:
    """Load processed signals from NPZ file."""
    data = np.load(filepath)
    return {key: data[key] for key in data.files}


def prepare_classical_ml_data(df: pd.DataFrame, 
                              target_col: str = 'resp_respiration_rate_bpm',
                              test_size: float = 0.2,
                              random_state: int = 42) -> Tuple:
    """
    Prepare data for classical ML training.
    
    Returns:
        X_train, X_test, y_train, y_test, feature_names, scaler
    """
    # Select feature columns (exclude metadata and target)
    exclude_cols = ['segment_index', 'segment_start_sec', 'session_id', 
                   'subject_id', 'distance_m', 'posture', 'environment',
                   'gate_index', 'label_resp_rate', target_col]
    
    feature_cols = [col for col in df.columns if col not in exclude_cols and df[col].dtype in ['float64', 'int64']]
    
    X = df[feature_cols].values
    y = df[target_col].values if target_col in df.columns else df['label_resp_rate'].values
    
    # Handle NaN/Inf
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"[INFO] Features: {len(feature_cols)}")
    print(f"[INFO] Train samples: {len(X_train)}, Test samples: {len(X_test)}")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, feature_cols, scaler


def prepare_lstm_data(signals_folder: str, 
                     sequence_length: int = 100,
                     test_size: float = 0.2) -> Tuple:
    """
    Prepare sequence data for LSTM training.
    
    Args:
        signals_folder: Folder containing NPZ files
        sequence_length: Length of input sequences
        test_size: Fraction for test set
        
    Returns:
        X_train, X_test, y_train, y_test, scaler
    """
    folder = Path(signals_folder)
    npz_files = list(folder.glob("*_signals.npz"))
    
    if not npz_files:
        raise ValueError(f"No NPZ files found in {folder}")
    
    all_sequences = []
    all_labels = []
    
    for npz_file in npz_files:
        data = np.load(npz_file)
        signal = data['kalman']  # Use Kalman filtered signal
        resp_rate = float(data['respiration_rate'])
        
        # Create sequences
        for i in range(0, len(signal) - sequence_length, sequence_length // 2):
            seq = signal[i:i + sequence_length]
            all_sequences.append(seq)
            all_labels.append(resp_rate)
    
    X = np.array(all_sequences)
    y = np.array(all_labels)
    
    # Reshape for LSTM: (samples, timesteps, features)
    X = X.reshape(X.shape[0], X.shape[1], 1)
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )
    
    # Scale
    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train.reshape(-1, 1)).reshape(X_train.shape)
    X_test = scaler.transform(X_test.reshape(-1, 1)).reshape(X_test.shape)
    
    print(f"[INFO] LSTM data prepared: {X_train.shape[0]} train, {X_test.shape[0]} test")
    print(f"[INFO] Sequence shape: {X_train.shape[1:]} (timesteps, features)")
    
    return X_train, X_test, y_train, y_test, scaler


# ============================================================================
# CLASSICAL ML MODELS
# ============================================================================

class ClassicalMLTrainer:
    """Train and evaluate classical ML models."""
    
    def __init__(self):
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None
    
    def train_all(self, X_train, X_test, y_train, y_test):
        """Train all classical ML models."""
        
        print("\n" + "=" * 50)
        print("TRAINING CLASSICAL ML MODELS")
        print("=" * 50)
        
        # Define models
        model_configs = {
            'Linear Regression': LinearRegression(),
            'Ridge Regression': Ridge(alpha=1.0),
            'SVR (RBF)': SVR(kernel='rbf', C=100, gamma='scale'),
            'SVR (Linear)': SVR(kernel='linear', C=100),
            'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42)
        }
        
        best_rmse = float('inf')
        
        for name, model in model_configs.items():
            print(f"\n[TRAINING] {name}...")
            
            # Train
            model.fit(X_train, y_train)
            
            # Predict
            y_pred_train = model.predict(X_train)
            y_pred_test = model.predict(X_test)
            
            # Evaluate
            train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
            test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
            test_mae = mean_absolute_error(y_test, y_pred_test)
            test_r2 = r2_score(y_test, y_pred_test)
            
            self.models[name] = model
            self.results[name] = {
                'train_rmse': train_rmse,
                'test_rmse': test_rmse,
                'test_mae': test_mae,
                'test_r2': test_r2,
                'y_pred': y_pred_test
            }
            
            print(f"    Train RMSE: {train_rmse:.3f}")
            print(f"    Test RMSE:  {test_rmse:.3f}")
            print(f"    Test MAE:   {test_mae:.3f}")
            print(f"    Test R²:    {test_r2:.3f}")
            
            if test_rmse < best_rmse:
                best_rmse = test_rmse
                self.best_model = model
                self.best_model_name = name
        
        print(f"\n[BEST MODEL] {self.best_model_name} (RMSE: {best_rmse:.3f})")
    
    def cross_validate(self, X, y, cv=5):
        """Perform cross-validation on best model."""
        if self.best_model is None:
            print("[ERROR] No model trained yet")
            return
        
        print(f"\n[CV] Cross-validating {self.best_model_name}...")
        
        scores = cross_val_score(self.best_model, X, y, cv=cv, scoring='neg_root_mean_squared_error')
        rmse_scores = -scores
        
        print(f"    CV RMSE: {rmse_scores.mean():.3f} ± {rmse_scores.std():.3f}")
        
        return rmse_scores
    
    def save_model(self, output_path: str):
        """Save best model."""
        if self.best_model is None:
            print("[ERROR] No model to save")
            return
        
        joblib.dump(self.best_model, output_path)
        print(f"[OK] Model saved to: {output_path}")
    
    def get_results_df(self) -> pd.DataFrame:
        """Get results as DataFrame."""
        rows = []
        for name, res in self.results.items():
            rows.append({
                'Model': name,
                'Train RMSE': res['train_rmse'],
                'Test RMSE': res['test_rmse'],
                'Test MAE': res['test_mae'],
                'Test R²': res['test_r2']
            })
        return pd.DataFrame(rows)


# ============================================================================
# LSTM MODEL (Based on Thesis Chapter 3.6)
# ============================================================================

def create_lstm_model(input_shape: Tuple, 
                     lstm_units: List[int] = [64, 32],
                     dense_units: List[int] = [64, 32],
                     dropout_rate: float = 0.2,
                     learning_rate: float = 0.001) -> 'keras.Model':
    """
    Create LSTM model for respiration rate estimation.
    
    Based on thesis Figure 3.4:
    - LSTM Layer 1: 64 units, tanh activation
    - LSTM Layer 2: 32 units, tanh activation
    - Dense Layer 1: 64 neurons, ReLU
    - Dense Layer 2: 32 neurons, ReLU
    - Output: 1 neuron, linear
    
    Args:
        input_shape: Shape of input (timesteps, features)
        lstm_units: Number of units in LSTM layers
        dense_units: Number of neurons in dense layers
        dropout_rate: Dropout rate
        learning_rate: Learning rate for Adam optimizer
        
    Returns:
        Compiled Keras model
    """
    if not TENSORFLOW_AVAILABLE:
        raise ImportError("TensorFlow not available")
    
    model = Sequential([
        # LSTM Layer 1
        LSTM(lstm_units[0], activation='tanh', return_sequences=True,
             input_shape=input_shape, name='lstm_1'),
        Dropout(dropout_rate),
        
        # LSTM Layer 2
        LSTM(lstm_units[1], activation='tanh', return_sequences=False, name='lstm_2'),
        Dropout(dropout_rate),
        
        # Dense Layer 1
        Dense(dense_units[0], activation='relu', name='dense_1'),
        Dropout(dropout_rate),
        
        # Dense Layer 2
        Dense(dense_units[1], activation='relu', name='dense_2'),
        
        # Output Layer
        Dense(1, activation='linear', name='output')
    ])
    
    # Compile with Adam optimizer (Equation 3.30)
    optimizer = Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
    
    return model


class LSTMTrainer:
    """Train and evaluate LSTM model."""
    
    def __init__(self, input_shape: Tuple):
        self.input_shape = input_shape
        self.model = None
        self.history = None
        self.results = {}
    
    def build_model(self, lstm_units=[64, 32], dense_units=[64, 32], 
                   dropout=0.2, learning_rate=0.001):
        """Build LSTM model."""
        self.model = create_lstm_model(
            self.input_shape,
            lstm_units=lstm_units,
            dense_units=dense_units,
            dropout_rate=dropout,
            learning_rate=learning_rate
        )
        print("\n[MODEL SUMMARY]")
        self.model.summary()
    
    def train(self, X_train, y_train, X_val, y_val,
             epochs=100, batch_size=32, patience=15):
        """Train LSTM model."""
        
        print("\n" + "=" * 50)
        print("TRAINING LSTM MODEL")
        print("=" * 50)
        
        # Callbacks
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=patience, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
        ]
        
        # Train
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        print(f"\n[OK] Training completed in {len(self.history.history['loss'])} epochs")
    
    def evaluate(self, X_test, y_test):
        """Evaluate LSTM model."""
        print("\n[EVALUATING LSTM]")
        
        y_pred = self.model.predict(X_test).flatten()
        
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        self.results = {
            'rmse': rmse,
            'mae': mae,
            'r2': r2,
            'y_pred': y_pred,
            'y_true': y_test
        }
        
        print(f"    Test RMSE: {rmse:.3f}")
        print(f"    Test MAE:  {mae:.3f}")
        print(f"    Test R²:   {r2:.3f}")
        
        return self.results
    
    def plot_training_history(self, save_path: Optional[str] = None):
        """Plot training history."""
        if self.history is None:
            print("[ERROR] No training history")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # Loss
        axes[0].plot(self.history.history['loss'], label='Train')
        axes[0].plot(self.history.history['val_loss'], label='Validation')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss (MSE)')
        axes[0].set_title('Training Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # MAE
        axes[1].plot(self.history.history['mae'], label='Train')
        axes[1].plot(self.history.history['val_mae'], label='Validation')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('MAE')
        axes[1].set_title('Mean Absolute Error')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"[OK] Training history saved to: {save_path}")
        
        plt.show()
    
    def plot_predictions(self, save_path: Optional[str] = None):
        """Plot predictions vs actual."""
        if not self.results:
            print("[ERROR] No results to plot")
            return
        
        y_true = self.results['y_true']
        y_pred = self.results['y_pred']
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Scatter plot
        axes[0].scatter(y_true, y_pred, alpha=0.5, s=20)
        axes[0].plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 
                    'r--', linewidth=2, label='Perfect Prediction')
        axes[0].set_xlabel('Actual Respiration Rate (BPM)')
        axes[0].set_ylabel('Predicted Respiration Rate (BPM)')
        axes[0].set_title(f'LSTM Predictions (R² = {self.results["r2"]:.3f})')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Error distribution
        errors = y_pred - y_true
        axes[1].hist(errors, bins=30, edgecolor='black', alpha=0.7)
        axes[1].axvline(x=0, color='r', linestyle='--', linewidth=2)
        axes[1].set_xlabel('Prediction Error (BPM)')
        axes[1].set_ylabel('Count')
        axes[1].set_title(f'Error Distribution (MAE = {self.results["mae"]:.2f} BPM)')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"[OK] Predictions plot saved to: {save_path}")
        
        plt.show()
    
    def save_model(self, output_path: str):
        """Save Keras model."""
        self.model.save(output_path)
        print(f"[OK] LSTM model saved to: {output_path}")
    
    def export_tflite(self, output_path: str, quantize: bool = True):
        """
        Export model to TensorFlow Lite format for ESP32 deployment.
        
        Args:
            output_path: Output .tflite file path
            quantize: Apply int8 quantization (smaller model)
        """
        print("\n[EXPORTING TO TFLITE]")
        
        # Convert to TFLite
        converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
        
        if quantize:
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            print("  Applying int8 quantization...")
        
        tflite_model = converter.convert()
        
        # Save
        with open(output_path, 'wb') as f:
            f.write(tflite_model)
        
        # Get size
        size_kb = len(tflite_model) / 1024
        print(f"[OK] TFLite model saved to: {output_path}")
        print(f"     Model size: {size_kb:.1f} KB")
        
        # Generate C header for ESP32
        header_path = output_path.replace('.tflite', '_model.h')
        self._generate_c_header(tflite_model, header_path)
    
    def _generate_c_header(self, model_data: bytes, output_path: str):
        """Generate C header file for embedding in ESP32."""
        with open(output_path, 'w') as f:
            f.write("// Auto-generated TFLite model for ESP32\n")
            f.write(f"// Generated: {datetime.now().isoformat()}\n\n")
            f.write("#ifndef TFLITE_MODEL_H\n")
            f.write("#define TFLITE_MODEL_H\n\n")
            f.write(f"const unsigned int model_len = {len(model_data)};\n")
            f.write("const unsigned char model_data[] = {\n")
            
            # Write bytes in hex format
            for i, byte in enumerate(model_data):
                if i % 12 == 0:
                    f.write("    ")
                f.write(f"0x{byte:02x}, ")
                if (i + 1) % 12 == 0:
                    f.write("\n")
            
            f.write("\n};\n\n")
            f.write("#endif // TFLITE_MODEL_H\n")
        
        print(f"[OK] C header saved to: {output_path}")


# ============================================================================
# COMPARISON AND VISUALIZATION
# ============================================================================

def compare_models(classical_results: Dict, lstm_results: Dict, save_path: Optional[str] = None):
    """Compare classical ML and LSTM results."""
    
    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)
    
    # Create comparison table
    rows = []
    
    for name, res in classical_results.items():
        rows.append({
            'Model': name,
            'Type': 'Classical ML',
            'RMSE': res['test_rmse'],
            'MAE': res['test_mae'],
            'R²': res['test_r2']
        })
    
    if lstm_results:
        rows.append({
            'Model': 'LSTM',
            'Type': 'Deep Learning',
            'RMSE': lstm_results['rmse'],
            'MAE': lstm_results['mae'],
            'R²': lstm_results['r2']
        })
    
    df = pd.DataFrame(rows)
    df = df.sort_values('RMSE')
    
    print("\n" + df.to_string(index=False))
    
    # Plot comparison
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    
    models = df['Model'].values
    colors = ['skyblue' if t == 'Classical ML' else 'salmon' for t in df['Type']]
    
    # RMSE
    axes[0].barh(models, df['RMSE'], color=colors)
    axes[0].set_xlabel('RMSE (BPM)')
    axes[0].set_title('Root Mean Square Error')
    axes[0].invert_yaxis()
    
    # MAE
    axes[1].barh(models, df['MAE'], color=colors)
    axes[1].set_xlabel('MAE (BPM)')
    axes[1].set_title('Mean Absolute Error')
    axes[1].invert_yaxis()
    
    # R²
    axes[2].barh(models, df['R²'], color=colors)
    axes[2].set_xlabel('R²')
    axes[2].set_title('Coefficient of Determination')
    axes[2].invert_yaxis()
    axes[2].set_xlim(0, 1)
    
    plt.suptitle('Model Performance Comparison', fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\n[OK] Comparison plot saved to: {save_path}")
    
    plt.show()
    
    return df


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="LD2410 Model Training - LSTM & Classical ML",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train classical ML models
  python ld2410_model_training.py --features processed/all_features_combined.csv
  
  # Train LSTM model
  python ld2410_model_training.py --signals processed/ --lstm
  
  # Train both and compare
  python ld2410_model_training.py --features processed/all_features_combined.csv --signals processed/ --lstm
  
  # Export for TinyML (ESP32)
  python ld2410_model_training.py --signals processed/ --lstm --export-tflite
        """
    )
    
    parser.add_argument("--features", "-f", type=str, help="Features CSV file")
    parser.add_argument("--signals", "-s", type=str, help="Signals folder (for LSTM)")
    parser.add_argument("--output", "-o", type=str, default="models", help="Output directory")
    parser.add_argument("--lstm", action="store_true", help="Train LSTM model")
    parser.add_argument("--export-tflite", action="store_true", help="Export LSTM to TFLite")
    parser.add_argument("--epochs", type=int, default=100, help="LSTM training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="LSTM batch size")
    parser.add_argument("--sequence-length", type=int, default=100, help="LSTM sequence length")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("LD2410 MODEL TRAINING")
    print("Thesis: Microwave-Based Non-Contact Vital Sign Monitoring")
    print("=" * 60)
    
    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    classical_results = {}
    lstm_results = {}
    
    # ===== CLASSICAL ML TRAINING =====
    if args.features:
        df = load_features_csv(args.features)
        
        X_train, X_test, y_train, y_test, feature_names, scaler = prepare_classical_ml_data(df)
        
        # Train classical models
        classical_trainer = ClassicalMLTrainer()
        classical_trainer.train_all(X_train, X_test, y_train, y_test)
        
        # Cross-validation
        X_all = np.vstack([X_train, X_test])
        y_all = np.concatenate([y_train, y_test])
        classical_trainer.cross_validate(X_all, y_all)
        
        # Save best model
        classical_trainer.save_model(str(output_dir / "best_classical_model.joblib"))
        
        # Save scaler
        joblib.dump(scaler, str(output_dir / "feature_scaler.joblib"))
        
        # Save results
        results_df = classical_trainer.get_results_df()
        results_df.to_csv(output_dir / "classical_ml_results.csv", index=False)
        
        classical_results = classical_trainer.results
    
    # ===== LSTM TRAINING =====
    if args.lstm and args.signals:
        if not TENSORFLOW_AVAILABLE:
            print("[ERROR] TensorFlow not available. Cannot train LSTM.")
        else:
            # Prepare LSTM data
            X_train, X_test, y_train, y_test, lstm_scaler = prepare_lstm_data(
                args.signals, 
                sequence_length=args.sequence_length
            )
            
            # Split validation from training
            X_train, X_val, y_train, y_val = train_test_split(
                X_train, y_train, test_size=0.2, random_state=42
            )
            
            # Create and train LSTM
            lstm_trainer = LSTMTrainer(input_shape=X_train.shape[1:])
            lstm_trainer.build_model()
            lstm_trainer.train(X_train, y_train, X_val, y_val,
                             epochs=args.epochs, batch_size=args.batch_size)
            
            # Evaluate
            lstm_results = lstm_trainer.evaluate(X_test, y_test)
            
            # Plot training history
            lstm_trainer.plot_training_history(str(output_dir / "lstm_training_history.png"))
            
            # Plot predictions
            lstm_trainer.plot_predictions(str(output_dir / "lstm_predictions.png"))
            
            # Save model
            lstm_trainer.save_model(str(output_dir / "lstm_model.keras"))
            
            # Export to TFLite for ESP32
            if args.export_tflite:
                lstm_trainer.export_tflite(str(output_dir / "lstm_model.tflite"), quantize=True)
    
    # ===== COMPARE MODELS =====
    if classical_results or lstm_results:
        comparison_df = compare_models(
            classical_results, 
            lstm_results,
            str(output_dir / "model_comparison.png")
        )
        comparison_df.to_csv(output_dir / "model_comparison.csv", index=False)
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"\nOutput files in: {output_dir}")
    print("\nNext steps:")
    print("  1. Review model comparison results")
    print("  2. If satisfied, deploy TFLite model to ESP32")
    print("  3. Run: python ld2410_evaluation.py --model models/")


if __name__ == "__main__":
    main()
