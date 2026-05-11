"""
================================================================================
LD2410 Model Evaluation & Plotting - Complete Visualization Suite
================================================================================
Author: Yan Lin Htet
Thesis: Microwave-Based Non-Contact Vital Sign Monitoring
Institution: Asian Institute of Technology

Description:
    Comprehensive plotting for model training results:
    - Training curves (loss, MAE over epochs)
    - Model comparison charts
    - Confusion matrix
    - Predictions vs Actual
    - Error distribution
    - Feature importance
    - Performance by experimental condition

Usage:
    python ld2410_model_plots.py --features processed/all_features_combined.xlsx --output plots/
    python ld2410_model_plots.py --features processed/all_features_combined.xlsx --models models/ --output plots/

================================================================================
"""

import numpy as np
import pandas as pd
import json
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, List, Tuple
import argparse
import warnings
warnings.filterwarnings('ignore')

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
import seaborn as sns

# Scikit-learn
from sklearn.model_selection import train_test_split, cross_val_score, learning_curve
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                            confusion_matrix, classification_report, 
                            accuracy_score, ConfusionMatrixDisplay)
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
import joblib

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


# ============================================================================
# DATA LOADING
# ============================================================================

def load_data(filepath: str) -> pd.DataFrame:
    """Load features from xlsx or csv file."""
    filepath = Path(filepath)
    if filepath.suffix == '.xlsx':
        df = pd.read_excel(filepath)
    elif filepath.suffix == '.csv':
        df = pd.read_csv(filepath)
    else:
        raise ValueError(f"Unsupported format: {filepath.suffix}")
    
    print(f"[INFO] Loaded {len(df)} samples from {filepath}")
    print(f"[INFO] Columns: {len(df.columns)}")
    return df


def prepare_data(df: pd.DataFrame) -> Tuple:
    """Prepare data for training and evaluation."""
    
    # Identify target column (respiration rate)
    target_col = None
    for col in df.columns:
        if 'resp_resp' in col.lower() or 'respiration_rate' in col.lower() or col == 'resp_resp':
            target_col = col
            break
    
    if target_col is None:
        # Use first column with 'resp' in name
        for col in df.columns:
            if 'resp' in col.lower():
                target_col = col
                break
    
    print(f"[INFO] Target column: {target_col}")
    
    # Identify condition columns
    condition_cols = []
    for col in ['posture', 'environment', 'distance', 'light_condition', 'gate']:
        if col in df.columns:
            condition_cols.append(col)
    
    print(f"[INFO] Condition columns: {condition_cols}")
    
    # Select feature columns (numeric, exclude metadata)
    exclude_patterns = ['segment', 'session', 'subject', 'index', 'label', 'file', 'Unnamed']
    feature_cols = []
    for col in df.columns:
        if col == target_col or col in condition_cols:
            continue
        if any(pat in col for pat in exclude_patterns):
            continue
        if df[col].dtype in ['float64', 'int64', 'float32', 'int32']:
            feature_cols.append(col)
    
    print(f"[INFO] Feature columns: {len(feature_cols)}")
    
    # Prepare X and y
    X = df[feature_cols].values
    y = df[target_col].values if target_col else np.zeros(len(df))
    
    # Handle NaN/Inf
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, feature_cols, condition_cols, df


# ============================================================================
# MODEL TRAINING WITH HISTORY
# ============================================================================

def train_models_with_history(X_train, X_test, y_train, y_test, feature_names):
    """Train multiple models and collect training history."""
    
    results = {}
    
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(alpha=1.0),
        'SVR (RBF)': SVR(kernel='rbf', C=100, gamma='scale'),
        'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42)
    }
    
    print("\n" + "=" * 60)
    print("TRAINING MODELS")
    print("=" * 60)
    
    for name, model in models.items():
        print(f"\n[TRAINING] {name}...")
        
        # Train
        model.fit(X_train, y_train)
        
        # Predict
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
        # Metrics
        train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
        test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
        train_mae = mean_absolute_error(y_train, y_pred_train)
        test_mae = mean_absolute_error(y_test, y_pred_test)
        train_r2 = r2_score(y_train, y_pred_train)
        test_r2 = r2_score(y_test, y_pred_test)
        
        # Feature importance (if available)
        feature_importance = None
        if hasattr(model, 'feature_importances_'):
            feature_importance = model.feature_importances_
        elif hasattr(model, 'coef_'):
            feature_importance = np.abs(model.coef_)
        
        results[name] = {
            'model': model,
            'y_pred_train': y_pred_train,
            'y_pred_test': y_pred_test,
            'train_rmse': train_rmse,
            'test_rmse': test_rmse,
            'train_mae': train_mae,
            'test_mae': test_mae,
            'train_r2': train_r2,
            'test_r2': test_r2,
            'feature_importance': feature_importance
        }
        
        print(f"    Train RMSE: {train_rmse:.4f}  |  Test RMSE: {test_rmse:.4f}")
        print(f"    Train MAE:  {train_mae:.4f}  |  Test MAE:  {test_mae:.4f}")
        print(f"    Train R²:   {train_r2:.4f}  |  Test R²:   {test_r2:.4f}")
    
    return results


# ============================================================================
# PLOTTING FUNCTIONS
# ============================================================================

def plot_model_comparison(results: Dict, output_dir: Path):
    """Plot model comparison bar charts."""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
    
    models = list(results.keys())
    x = np.arange(len(models))
    width = 0.35
    
    # Extract metrics
    train_rmse = [results[m]['train_rmse'] for m in models]
    test_rmse = [results[m]['test_rmse'] for m in models]
    train_mae = [results[m]['train_mae'] for m in models]
    test_mae = [results[m]['test_mae'] for m in models]
    train_r2 = [results[m]['train_r2'] for m in models]
    test_r2 = [results[m]['test_r2'] for m in models]
    
    # RMSE comparison
    ax = axes[0, 0]
    bars1 = ax.bar(x - width/2, train_rmse, width, label='Train', color='steelblue', alpha=0.8)
    bars2 = ax.bar(x + width/2, test_rmse, width, label='Test', color='coral', alpha=0.8)
    ax.set_ylabel('RMSE (BPM)')
    ax.set_title('Root Mean Square Error')
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # MAE comparison
    ax = axes[0, 1]
    ax.bar(x - width/2, train_mae, width, label='Train', color='steelblue', alpha=0.8)
    ax.bar(x + width/2, test_mae, width, label='Test', color='coral', alpha=0.8)
    ax.set_ylabel('MAE (BPM)')
    ax.set_title('Mean Absolute Error')
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # R² comparison
    ax = axes[1, 0]
    ax.bar(x - width/2, train_r2, width, label='Train', color='steelblue', alpha=0.8)
    ax.bar(x + width/2, test_r2, width, label='Test', color='coral', alpha=0.8)
    ax.set_ylabel('R² Score')
    ax.set_title('Coefficient of Determination')
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=45, ha='right')
    ax.legend()
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    
    # Summary table
    ax = axes[1, 1]
    ax.axis('off')
    
    # Create table data
    table_data = []
    for m in models:
        table_data.append([
            m[:15],  # Truncate long names
            f"{results[m]['test_rmse']:.3f}",
            f"{results[m]['test_mae']:.3f}",
            f"{results[m]['test_r2']:.3f}"
        ])
    
    table = ax.table(
        cellText=table_data,
        colLabels=['Model', 'RMSE', 'MAE', 'R²'],
        loc='center',
        cellLoc='center',
        colWidths=[0.4, 0.2, 0.2, 0.2]
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    ax.set_title('Test Set Performance Summary', fontsize=12, pad=20)
    
    plt.tight_layout()
    save_path = output_dir / "01_model_comparison.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[OK] Saved: {save_path}")


def plot_predictions_vs_actual(results: Dict, y_test: np.ndarray, output_dir: Path):
    """Plot predictions vs actual for all models."""
    
    n_models = len(results)
    n_cols = 3
    n_rows = (n_models + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
    axes = axes.flatten() if n_rows > 1 else [axes] if n_models == 1 else axes
    
    for i, (name, res) in enumerate(results.items()):
        ax = axes[i]
        y_pred = res['y_pred_test']
        
        ax.scatter(y_test, y_pred, alpha=0.5, s=20, c='steelblue')
        
        # Perfect prediction line
        min_val = min(y_test.min(), y_pred.min())
        max_val = max(y_test.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect')
        
        ax.set_xlabel('Actual (BPM)')
        ax.set_ylabel('Predicted (BPM)')
        ax.set_title(f'{name}\nR² = {res["test_r2"]:.3f}, RMSE = {res["test_rmse"]:.3f}')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Hide unused subplots
    for i in range(len(results), len(axes)):
        axes[i].set_visible(False)
    
    plt.suptitle('Predictions vs Actual Values', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_path = output_dir / "02_predictions_vs_actual.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[OK] Saved: {save_path}")


def plot_error_distribution(results: Dict, y_test: np.ndarray, output_dir: Path):
    """Plot error distribution for all models."""
    
    n_models = len(results)
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for i, (name, res) in enumerate(results.items()):
        if i >= 6:
            break
        ax = axes[i]
        errors = res['y_pred_test'] - y_test
        
        ax.hist(errors, bins=30, edgecolor='black', alpha=0.7, color='steelblue')
        ax.axvline(x=0, color='red', linestyle='--', linewidth=2)
        ax.axvline(x=errors.mean(), color='orange', linestyle='-', linewidth=2, label=f'Mean: {errors.mean():.2f}')
        
        ax.set_xlabel('Prediction Error (BPM)')
        ax.set_ylabel('Count')
        ax.set_title(f'{name}\nStd: {errors.std():.2f} BPM')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    for i in range(len(results), 6):
        axes[i].set_visible(False)
    
    plt.suptitle('Prediction Error Distribution', fontsize=16, fontweight='bold')
    plt.tight_layout()
    save_path = output_dir / "03_error_distribution.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[OK] Saved: {save_path}")


def plot_feature_importance(results: Dict, feature_names: List[str], output_dir: Path, top_n: int = 15):
    """Plot feature importance for models that support it."""
    
    # Find models with feature importance
    models_with_importance = {k: v for k, v in results.items() if v['feature_importance'] is not None}
    
    if not models_with_importance:
        print("[INFO] No models with feature importance")
        return
    
    n_models = len(models_with_importance)
    fig, axes = plt.subplots(1, n_models, figsize=(7*n_models, 8))
    if n_models == 1:
        axes = [axes]
    
    for i, (name, res) in enumerate(models_with_importance.items()):
        ax = axes[i]
        importance = res['feature_importance']
        
        # Get top N features
        indices = np.argsort(importance)[-top_n:]
        top_features = [feature_names[j] for j in indices]
        top_importance = importance[indices]
        
        ax.barh(range(len(top_features)), top_importance, color='steelblue', alpha=0.8)
        ax.set_yticks(range(len(top_features)))
        ax.set_yticklabels(top_features, fontsize=9)
        ax.set_xlabel('Importance')
        ax.set_title(f'{name}\nTop {top_n} Features')
        ax.grid(True, alpha=0.3, axis='x')
    
    plt.suptitle('Feature Importance Analysis', fontsize=16, fontweight='bold')
    plt.tight_layout()
    save_path = output_dir / "04_feature_importance.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[OK] Saved: {save_path}")


def plot_learning_curves(X, y, output_dir: Path):
    """Plot learning curves for selected models."""
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    models = [
        ('Ridge Regression', Ridge(alpha=1.0)),
        ('Random Forest', RandomForestRegressor(n_estimators=50, max_depth=8, random_state=42, n_jobs=-1)),
        ('Gradient Boosting', GradientBoostingRegressor(n_estimators=50, max_depth=4, random_state=42))
    ]
    
    train_sizes = np.linspace(0.1, 1.0, 10)
    
    for i, (name, model) in enumerate(models):
        ax = axes[i]
        
        train_sizes_abs, train_scores, test_scores = learning_curve(
            model, X, y, 
            train_sizes=train_sizes,
            cv=5,
            scoring='neg_root_mean_squared_error',
            n_jobs=-1
        )
        
        train_mean = -train_scores.mean(axis=1)
        train_std = train_scores.std(axis=1)
        test_mean = -test_scores.mean(axis=1)
        test_std = test_scores.std(axis=1)
        
        ax.fill_between(train_sizes_abs, train_mean - train_std, train_mean + train_std, alpha=0.2, color='blue')
        ax.fill_between(train_sizes_abs, test_mean - test_std, test_mean + test_std, alpha=0.2, color='orange')
        ax.plot(train_sizes_abs, train_mean, 'o-', color='blue', label='Training')
        ax.plot(train_sizes_abs, test_mean, 'o-', color='orange', label='Cross-validation')
        
        ax.set_xlabel('Training Set Size')
        ax.set_ylabel('RMSE (BPM)')
        ax.set_title(f'{name}')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('Learning Curves', fontsize=16, fontweight='bold')
    plt.tight_layout()
    save_path = output_dir / "05_learning_curves.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[OK] Saved: {save_path}")


def plot_confusion_matrix_binned(results: Dict, y_test: np.ndarray, output_dir: Path):
    """Plot confusion matrix with binned respiration rates."""
    
    # Bin respiration rates into categories
    def bin_respiration(y):
        bins = [0, 12, 16, 20, 100]
        labels = ['Low (<12)', 'Normal (12-16)', 'Elevated (16-20)', 'High (>20)']
        return pd.cut(y, bins=bins, labels=labels)
    
    # Get best model
    best_model = min(results.keys(), key=lambda k: results[k]['test_rmse'])
    y_pred = results[best_model]['y_pred_test']
    
    y_true_binned = bin_respiration(y_test)
    y_pred_binned = bin_respiration(y_pred)
    
    # Create confusion matrix
    labels = ['Low (<12)', 'Normal (12-16)', 'Elevated (16-20)', 'High (>20)']
    cm = confusion_matrix(y_true_binned, y_pred_binned, labels=labels)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Confusion matrix
    ax = axes[0]
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=labels, yticklabels=labels)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title(f'Confusion Matrix (Binned)\n{best_model}')
    
    # Normalized confusion matrix
    ax = axes[1]
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm_norm = np.nan_to_num(cm_norm)
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues', ax=ax,
                xticklabels=labels, yticklabels=labels)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title('Normalized Confusion Matrix')
    
    plt.suptitle('Classification Performance (Binned Respiration Rate)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    save_path = output_dir / "06_confusion_matrix.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[OK] Saved: {save_path}")


def plot_performance_by_condition(df: pd.DataFrame, results: Dict, condition_cols: List[str], output_dir: Path):
    """Plot model performance by experimental conditions."""
    
    if not condition_cols:
        print("[INFO] No condition columns found")
        return
    
    # Get best model
    best_model_name = min(results.keys(), key=lambda k: results[k]['test_rmse'])
    best_model = results[best_model_name]['model']
    
    # Identify target and features
    target_col = None
    for col in df.columns:
        if 'resp_resp' in col.lower() or 'respiration_rate' in col.lower():
            target_col = col
            break
    
    if target_col is None:
        print("[WARNING] Target column not found for condition analysis")
        return
    
    n_conditions = len(condition_cols)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for i, col in enumerate(condition_cols[:4]):
        ax = axes[i]
        
        if col not in df.columns:
            continue
        
        # Group by condition and calculate mean respiration rate
        grouped = df.groupby(col)[target_col].agg(['mean', 'std', 'count']).reset_index()
        
        x = range(len(grouped))
        ax.bar(x, grouped['mean'], yerr=grouped['std'], capsize=5, 
               color='steelblue', alpha=0.8, edgecolor='navy')
        
        ax.set_xticks(x)
        ax.set_xticklabels(grouped[col], rotation=45, ha='right')
        ax.set_xlabel(col.replace('_', ' ').title())
        ax.set_ylabel('Respiration Rate (BPM)')
        ax.set_title(f'Respiration Rate by {col.replace("_", " ").title()}')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add count labels
        for j, (_, row) in enumerate(grouped.iterrows()):
            ax.annotate(f'n={int(row["count"])}', 
                       xy=(j, row['mean'] + row['std'] + 0.5),
                       ha='center', fontsize=9)
    
    for i in range(len(condition_cols), 4):
        axes[i].set_visible(False)
    
    plt.suptitle('Respiration Rate by Experimental Conditions', fontsize=16, fontweight='bold')
    plt.tight_layout()
    save_path = output_dir / "07_performance_by_condition.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[OK] Saved: {save_path}")


def plot_residual_analysis(results: Dict, y_test: np.ndarray, output_dir: Path):
    """Plot residual analysis for best model."""
    
    best_model = min(results.keys(), key=lambda k: results[k]['test_rmse'])
    y_pred = results[best_model]['y_pred_test']
    residuals = y_test - y_pred
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Residuals vs Predicted
    ax = axes[0, 0]
    ax.scatter(y_pred, residuals, alpha=0.5, s=20)
    ax.axhline(y=0, color='red', linestyle='--', linewidth=2)
    ax.set_xlabel('Predicted (BPM)')
    ax.set_ylabel('Residual (BPM)')
    ax.set_title('Residuals vs Predicted')
    ax.grid(True, alpha=0.3)
    
    # Residuals vs Actual
    ax = axes[0, 1]
    ax.scatter(y_test, residuals, alpha=0.5, s=20)
    ax.axhline(y=0, color='red', linestyle='--', linewidth=2)
    ax.set_xlabel('Actual (BPM)')
    ax.set_ylabel('Residual (BPM)')
    ax.set_title('Residuals vs Actual')
    ax.grid(True, alpha=0.3)
    
    # Residual histogram
    ax = axes[1, 0]
    ax.hist(residuals, bins=30, edgecolor='black', alpha=0.7, color='steelblue', density=True)
    
    # Overlay normal distribution
    from scipy import stats
    x_range = np.linspace(residuals.min(), residuals.max(), 100)
    ax.plot(x_range, stats.norm.pdf(x_range, residuals.mean(), residuals.std()), 
            'r-', linewidth=2, label='Normal fit')
    ax.set_xlabel('Residual (BPM)')
    ax.set_ylabel('Density')
    ax.set_title(f'Residual Distribution\nMean: {residuals.mean():.3f}, Std: {residuals.std():.3f}')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Q-Q plot
    ax = axes[1, 1]
    stats.probplot(residuals, dist="norm", plot=ax)
    ax.set_title('Q-Q Plot (Normality Check)')
    ax.grid(True, alpha=0.3)
    
    plt.suptitle(f'Residual Analysis - {best_model}', fontsize=16, fontweight='bold')
    plt.tight_layout()
    save_path = output_dir / "08_residual_analysis.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[OK] Saved: {save_path}")


def plot_cross_validation_scores(X, y, output_dir: Path):
    """Plot cross-validation scores for all models."""
    
    models = {
        'Linear': LinearRegression(),
        'Ridge': Ridge(alpha=1.0),
        'SVR': SVR(kernel='rbf', C=100),
        'RF': RandomForestRegressor(n_estimators=50, max_depth=8, random_state=42, n_jobs=-1),
        'GB': GradientBoostingRegressor(n_estimators=50, max_depth=4, random_state=42)
    }
    
    cv_results = {}
    
    print("\n[INFO] Running cross-validation...")
    for name, model in models.items():
        scores = cross_val_score(model, X, y, cv=5, scoring='neg_root_mean_squared_error', n_jobs=-1)
        cv_results[name] = -scores
        print(f"  {name}: {-scores.mean():.3f} ± {scores.std():.3f}")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    positions = range(1, len(cv_results) + 1)
    bp = ax.boxplot([cv_results[m] for m in cv_results.keys()], 
                    positions=positions, 
                    patch_artist=True)
    
    colors = plt.cm.Set3(np.linspace(0, 1, len(cv_results)))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
    
    ax.set_xticklabels(cv_results.keys())
    ax.set_ylabel('RMSE (BPM)')
    ax.set_title('5-Fold Cross-Validation Results')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add mean values
    for i, (name, scores) in enumerate(cv_results.items(), 1):
        ax.annotate(f'{scores.mean():.2f}', 
                   xy=(i, scores.mean()), 
                   xytext=(0, 10),
                   textcoords='offset points',
                   ha='center', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    save_path = output_dir / "09_cross_validation.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[OK] Saved: {save_path}")


def create_summary_report(results: Dict, output_dir: Path):
    """Create summary report as image."""
    
    fig = plt.figure(figsize=(12, 8))
    
    # Title
    fig.suptitle('Model Training Summary Report', fontsize=18, fontweight='bold', y=0.98)
    
    # Create grid
    gs = gridspec.GridSpec(3, 2, figure=fig, height_ratios=[1, 2, 1])
    
    # Best model info
    ax1 = fig.add_subplot(gs[0, :])
    ax1.axis('off')
    
    best_model = min(results.keys(), key=lambda k: results[k]['test_rmse'])
    best_rmse = results[best_model]['test_rmse']
    best_mae = results[best_model]['test_mae']
    best_r2 = results[best_model]['test_r2']
    
    summary_text = f"""
    ═══════════════════════════════════════════════════════════════════
    BEST MODEL: {best_model}
    ═══════════════════════════════════════════════════════════════════
    
    Test RMSE:  {best_rmse:.4f} BPM
    Test MAE:   {best_mae:.4f} BPM  
    Test R²:    {best_r2:.4f}
    """
    
    ax1.text(0.5, 0.5, summary_text, transform=ax1.transAxes,
            fontsize=12, fontfamily='monospace',
            verticalalignment='center', horizontalalignment='center',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
    
    # Results table
    ax2 = fig.add_subplot(gs[1, :])
    ax2.axis('off')
    
    table_data = []
    for name, res in sorted(results.items(), key=lambda x: x[1]['test_rmse']):
        table_data.append([
            name,
            f"{res['train_rmse']:.4f}",
            f"{res['test_rmse']:.4f}",
            f"{res['train_mae']:.4f}",
            f"{res['test_mae']:.4f}",
            f"{res['test_r2']:.4f}"
        ])
    
    table = ax2.table(
        cellText=table_data,
        colLabels=['Model', 'Train RMSE', 'Test RMSE', 'Train MAE', 'Test MAE', 'R²'],
        loc='center',
        cellLoc='center'
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 2)
    
    # Highlight best row
    for i in range(len(table_data[0])):
        table[(1, i)].set_facecolor('lightgreen')
    
    # Footer
    ax3 = fig.add_subplot(gs[2, :])
    ax3.axis('off')
    
    footer_text = f"""
    Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
    Thesis: Microwave-Based Non-Contact Vital Sign Monitoring
    Author: Yan Lin Htet | Asian Institute of Technology
    """
    ax3.text(0.5, 0.5, footer_text, transform=ax3.transAxes,
            fontsize=10, verticalalignment='center', horizontalalignment='center',
            style='italic', color='gray')
    
    plt.tight_layout()
    save_path = output_dir / "00_summary_report.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[OK] Saved: {save_path}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="LD2410 Model Evaluation & Plotting")
    parser.add_argument("--features", "-f", type=str, required=True,
                       help="Features file (xlsx or csv)")
    parser.add_argument("--output", "-o", type=str, default="plots",
                       help="Output directory for plots")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("LD2410 MODEL EVALUATION & PLOTTING")
    print("=" * 60 + "\n")
    
    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    print("[STEP 1] Loading data...")
    df = load_data(args.features)
    
    # Prepare data
    print("\n[STEP 2] Preparing data...")
    X_train, X_test, y_train, y_test, feature_names, condition_cols, df_full = prepare_data(df)
    
    # Train models
    print("\n[STEP 3] Training models...")
    results = train_models_with_history(X_train, X_test, y_train, y_test, feature_names)
    
    # Generate all plots
    print("\n[STEP 4] Generating plots...")
    
    print("\n  Creating summary report...")
    create_summary_report(results, output_dir)
    
    print("  Creating model comparison...")
    plot_model_comparison(results, output_dir)
    
    print("  Creating predictions vs actual...")
    plot_predictions_vs_actual(results, y_test, output_dir)
    
    print("  Creating error distribution...")
    plot_error_distribution(results, y_test, output_dir)
    
    print("  Creating feature importance...")
    plot_feature_importance(results, feature_names, output_dir)
    
    print("  Creating learning curves...")
    X_all = np.vstack([X_train, X_test])
    y_all = np.concatenate([y_train, y_test])
    plot_learning_curves(X_all, y_all, output_dir)
    
    print("  Creating confusion matrix...")
    plot_confusion_matrix_binned(results, y_test, output_dir)
    
    print("  Creating performance by condition...")
    plot_performance_by_condition(df_full, results, condition_cols, output_dir)
    
    print("  Creating residual analysis...")
    plot_residual_analysis(results, y_test, output_dir)
    
    print("  Creating cross-validation plot...")
    plot_cross_validation_scores(X_all, y_all, output_dir)
    
    # Save results to CSV
    results_df = pd.DataFrame([
        {
            'Model': name,
            'Train_RMSE': res['train_rmse'],
            'Test_RMSE': res['test_rmse'],
            'Train_MAE': res['train_mae'],
            'Test_MAE': res['test_mae'],
            'Train_R2': res['train_r2'],
            'Test_R2': res['test_r2']
        }
        for name, res in results.items()
    ])
    results_df = results_df.sort_values('Test_RMSE')
    results_df.to_csv(output_dir / "model_results.csv", index=False)
    
    print("\n" + "=" * 60)
    print("PLOTTING COMPLETE!")
    print("=" * 60)
    print(f"\nAll plots saved to: {output_dir}/")
    print("\nGenerated files:")
    for f in sorted(output_dir.glob("*.png")):
        print(f"  - {f.name}")
    
    return 0


if __name__ == "__main__":
    exit(main())
