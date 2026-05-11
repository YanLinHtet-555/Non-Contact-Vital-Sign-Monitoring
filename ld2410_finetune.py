"""
================================================================================
LD2410 Model Fine-Tuning & Complete Visualization
================================================================================
Author: Yan Lin Htet
Thesis: Microwave-Based Non-Contact Vital Sign Monitoring
Institution: Asian Institute of Technology

Model Analysis:
- Ridge Regression: UNDERFITTING → Need more complexity
- Random Forest: OVERFITTING → Need regularization
- Gradient Boosting: SLIGHT OVERFIT → Fine-tune learning rate

This script:
1. Fine-tunes hyperparameters using GridSearchCV
2. Addresses overfitting/underfitting
3. Generates ALL training & evaluation plots

Usage:
    python ld2410_finetune.py --features processed/all_features_combined.csv --output results/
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
import seaborn as sns

from sklearn.model_selection import (train_test_split, cross_val_score, 
                                     GridSearchCV, learning_curve, KFold,
                                     validation_curve)
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                            confusion_matrix, make_scorer)
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.svm import SVR
from sklearn.ensemble import (RandomForestRegressor, GradientBoostingRegressor,
                             AdaBoostRegressor, ExtraTreesRegressor)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
import joblib

# Try importing XGBoost and LightGBM
try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except:
    HAS_XGB = False

try:
    from lightgbm import LGBMRegressor
    HAS_LGBM = True
except:
    HAS_LGBM = False

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.size'] = 10


# ============================================================================
# DATA LOADING & PREPARATION
# ============================================================================

def load_and_prepare_data(filepath: str, test_size: float = 0.2) -> Tuple:
    """Load and prepare data for training."""
    
    # Load data
    filepath = Path(filepath)
    if filepath.suffix == '.xlsx':
        df = pd.read_excel(filepath)
    else:
        df = pd.read_csv(filepath)
    
    print(f"[INFO] Loaded {len(df)} samples from {filepath}")
    
    # Find target column
    target_col = None
    for col in df.columns:
        if 'resp_resp' in col.lower() or 'respiration_rate' in col.lower():
            target_col = col
            break
    
    if target_col is None:
        for col in df.columns:
            if 'resp' in col.lower() and df[col].dtype in ['float64', 'int64']:
                target_col = col
                break
    
    print(f"[INFO] Target column: {target_col}")
    
    # Find condition columns (for later analysis)
    condition_cols = [c for c in ['posture', 'environment', 'distance', 'gate'] if c in df.columns]
    
    # Select feature columns
    exclude_patterns = ['segment', 'session', 'subject', 'index', 'label', 'file', 
                       'Unnamed', 'posture', 'environment', 'distance', 'gate']
    
    feature_cols = []
    for col in df.columns:
        if col == target_col:
            continue
        if any(pat in col.lower() for pat in exclude_patterns):
            continue
        if df[col].dtype in ['float64', 'int64', 'float32', 'int32']:
            feature_cols.append(col)
    
    print(f"[INFO] Features: {len(feature_cols)}")
    
    # Prepare X and y
    X = df[feature_cols].values
    y = df[target_col].values
    
    # Handle NaN/Inf
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"[INFO] Train: {len(X_train)}, Test: {len(X_test)}")
    
    return (X_train_scaled, X_test_scaled, y_train, y_test, 
            feature_cols, condition_cols, df, scaler)


# ============================================================================
# HYPERPARAMETER TUNING
# ============================================================================

def tune_ridge(X_train, y_train):
    """
    Fine-tune Ridge Regression.
    Problem: UNDERFITTING → Try different alpha values and polynomial features
    """
    print("\n" + "="*50)
    print("TUNING RIDGE REGRESSION (Underfitting fix)")
    print("="*50)
    
    param_grid = {
        'alpha': [0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0]
    }
    
    grid_search = GridSearchCV(
        Ridge(),
        param_grid,
        cv=5,
        scoring='neg_root_mean_squared_error',
        return_train_score=True,
        n_jobs=-1
    )
    
    grid_search.fit(X_train, y_train)
    
    print(f"  Best alpha: {grid_search.best_params_['alpha']}")
    print(f"  Best CV RMSE: {-grid_search.best_score_:.4f}")
    
    return grid_search.best_estimator_, grid_search.cv_results_


def tune_random_forest(X_train, y_train):
    """
    Fine-tune Random Forest.
    Problem: OVERFITTING → Increase regularization
    Solutions:
    - Reduce max_depth
    - Increase min_samples_split and min_samples_leaf
    - Reduce n_estimators
    - Use max_features
    """
    print("\n" + "="*50)
    print("TUNING RANDOM FOREST (Overfitting fix)")
    print("="*50)
    
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [3, 5, 7, 10, None],
        'min_samples_split': [5, 10, 20],
        'min_samples_leaf': [2, 5, 10],
        'max_features': ['sqrt', 'log2', 0.5]
    }
    
    # Use RandomizedSearchCV for faster search
    from sklearn.model_selection import RandomizedSearchCV
    
    random_search = RandomizedSearchCV(
        RandomForestRegressor(random_state=42, n_jobs=-1),
        param_grid,
        n_iter=50,
        cv=5,
        scoring='neg_root_mean_squared_error',
        return_train_score=True,
        random_state=42,
        n_jobs=-1
    )
    
    random_search.fit(X_train, y_train)
    
    print(f"  Best params: {random_search.best_params_}")
    print(f"  Best CV RMSE: {-random_search.best_score_:.4f}")
    
    return random_search.best_estimator_, random_search.cv_results_


def tune_gradient_boosting(X_train, y_train):
    """
    Fine-tune Gradient Boosting.
    Problem: SLIGHT OVERFIT → Fine-tune learning rate and regularization
    """
    print("\n" + "="*50)
    print("TUNING GRADIENT BOOSTING (Slight overfit fix)")
    print("="*50)
    
    param_grid = {
        'n_estimators': [50, 100, 200, 300],
        'max_depth': [2, 3, 4, 5],
        'learning_rate': [0.01, 0.05, 0.1, 0.2],
        'min_samples_split': [5, 10, 20],
        'min_samples_leaf': [2, 5, 10],
        'subsample': [0.7, 0.8, 0.9, 1.0]
    }
    
    from sklearn.model_selection import RandomizedSearchCV
    
    random_search = RandomizedSearchCV(
        GradientBoostingRegressor(random_state=42),
        param_grid,
        n_iter=50,
        cv=5,
        scoring='neg_root_mean_squared_error',
        return_train_score=True,
        random_state=42,
        n_jobs=-1
    )
    
    random_search.fit(X_train, y_train)
    
    print(f"  Best params: {random_search.best_params_}")
    print(f"  Best CV RMSE: {-random_search.best_score_:.4f}")
    
    return random_search.best_estimator_, random_search.cv_results_


def tune_svr(X_train, y_train):
    """Fine-tune SVR."""
    print("\n" + "="*50)
    print("TUNING SVR")
    print("="*50)
    
    param_grid = {
        'C': [0.1, 1, 10, 100],
        'gamma': ['scale', 'auto', 0.01, 0.1],
        'epsilon': [0.01, 0.1, 0.2]
    }
    
    grid_search = GridSearchCV(
        SVR(kernel='rbf'),
        param_grid,
        cv=5,
        scoring='neg_root_mean_squared_error',
        return_train_score=True,
        n_jobs=-1
    )
    
    grid_search.fit(X_train, y_train)
    
    print(f"  Best params: {grid_search.best_params_}")
    print(f"  Best CV RMSE: {-grid_search.best_score_:.4f}")
    
    return grid_search.best_estimator_, grid_search.cv_results_


# ============================================================================
# MODEL TRAINING & EVALUATION
# ============================================================================

def train_and_evaluate_all(X_train, X_test, y_train, y_test, feature_names, tune=True):
    """Train all models and return results."""
    
    results = {}
    
    if tune:
        print("\n" + "="*60)
        print("HYPERPARAMETER TUNING")
        print("="*60)
        
        # Tune models
        ridge_model, ridge_cv = tune_ridge(X_train, y_train)
        rf_model, rf_cv = tune_random_forest(X_train, y_train)
        gb_model, gb_cv = tune_gradient_boosting(X_train, y_train)
        svr_model, svr_cv = tune_svr(X_train, y_train)
        
        models = {
            'Ridge (Tuned)': ridge_model,
            'Random Forest (Tuned)': rf_model,
            'Gradient Boosting (Tuned)': gb_model,
            'SVR (Tuned)': svr_model
        }
        
        cv_results = {
            'Ridge (Tuned)': ridge_cv,
            'Random Forest (Tuned)': rf_cv,
            'Gradient Boosting (Tuned)': gb_cv,
            'SVR (Tuned)': svr_cv
        }
    else:
        models = {
            'Ridge': Ridge(alpha=1.0),
            'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42),
            'SVR': SVR(kernel='rbf', C=100)
        }
        cv_results = {}
    
    # Add baseline models for comparison
    models['Linear Ridge (Baseline)'] = Ridge(alpha=1.0)
    models['RF (Baseline)'] = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
    models['GB (Baseline)'] = GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42)
    
    print("\n" + "="*60)
    print("TRAINING & EVALUATION")
    print("="*60)
    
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
        
        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, 
                                   scoring='neg_root_mean_squared_error')
        cv_rmse = -cv_scores.mean()
        cv_std = cv_scores.std()
        
        # Feature importance
        feature_importance = None
        if hasattr(model, 'feature_importances_'):
            feature_importance = model.feature_importances_
        elif hasattr(model, 'coef_'):
            feature_importance = np.abs(model.coef_)
        
        # Overfitting indicator
        overfit_gap = train_rmse - test_rmse
        overfit_ratio = train_rmse / test_rmse if test_rmse > 0 else 0
        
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
            'cv_rmse': cv_rmse,
            'cv_std': cv_std,
            'feature_importance': feature_importance,
            'overfit_gap': overfit_gap,
            'overfit_ratio': overfit_ratio
        }
        
        print(f"    Train RMSE: {train_rmse:.4f}  |  Test RMSE: {test_rmse:.4f}")
        print(f"    CV RMSE:    {cv_rmse:.4f} ± {cv_std:.4f}")
        print(f"    Test R²:    {test_r2:.4f}")
        print(f"    Overfit Gap: {overfit_gap:.4f} (Train - Test)")
    
    return results, cv_results


# ============================================================================
# PLOTTING FUNCTIONS
# ============================================================================

def plot_01_model_comparison(results: Dict, output_dir: Path):
    """Plot comprehensive model comparison."""
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
    
    models = list(results.keys())
    x = np.arange(len(models))
    width = 0.35
    
    # Colors for tuned vs baseline
    colors = ['#2ecc71' if 'Tuned' in m else '#3498db' if 'Baseline' in m else '#e74c3c' for m in models]
    
    # 1. RMSE Comparison (Train vs Test)
    ax = axes[0, 0]
    train_rmse = [results[m]['train_rmse'] for m in models]
    test_rmse = [results[m]['test_rmse'] for m in models]
    
    bars1 = ax.bar(x - width/2, train_rmse, width, label='Train RMSE', color='steelblue', alpha=0.8)
    bars2 = ax.bar(x + width/2, test_rmse, width, label='Test RMSE', color='coral', alpha=0.8)
    
    ax.set_ylabel('RMSE (BPM)', fontsize=11)
    ax.set_title('Train vs Test RMSE', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace(' (', '\n(') for m in models], fontsize=9, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add gap annotations
    for i, (tr, te) in enumerate(zip(train_rmse, test_rmse)):
        gap = tr - te
        color = 'red' if gap < -0.5 else 'green' if abs(gap) < 0.3 else 'orange'
        ax.annotate(f'Δ={gap:.2f}', xy=(i, max(tr, te) + 0.1), ha='center', fontsize=8, color=color)
    
    # 2. CV RMSE with error bars
    ax = axes[0, 1]
    cv_rmse = [results[m]['cv_rmse'] for m in models]
    cv_std = [results[m]['cv_std'] for m in models]
    
    bars = ax.bar(x, cv_rmse, yerr=cv_std, capsize=5, color=colors, alpha=0.8, edgecolor='black')
    ax.set_ylabel('CV RMSE (BPM)', fontsize=11)
    ax.set_title('5-Fold Cross-Validation RMSE', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace(' (', '\n(') for m in models], fontsize=9, rotation=45, ha='right')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar, val in zip(bars, cv_rmse):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
               f'{val:.3f}', ha='center', fontsize=9, fontweight='bold')
    
    # 3. R² Score
    ax = axes[1, 0]
    train_r2 = [results[m]['train_r2'] for m in models]
    test_r2 = [results[m]['test_r2'] for m in models]
    
    ax.bar(x - width/2, train_r2, width, label='Train R²', color='steelblue', alpha=0.8)
    ax.bar(x + width/2, test_r2, width, label='Test R²', color='coral', alpha=0.8)
    
    ax.set_ylabel('R² Score', fontsize=11)
    ax.set_title('Coefficient of Determination', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace(' (', '\n(') for m in models], fontsize=9, rotation=45, ha='right')
    ax.legend()
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3, axis='y')
    
    # 4. Overfitting Analysis
    ax = axes[1, 1]
    overfit_gap = [results[m]['train_rmse'] - results[m]['test_rmse'] for m in models]
    
    colors_gap = ['green' if abs(g) < 0.3 else 'orange' if abs(g) < 0.7 else 'red' for g in overfit_gap]
    bars = ax.barh(models, overfit_gap, color=colors_gap, alpha=0.8, edgecolor='black')
    
    ax.axvline(x=0, color='black', linestyle='-', linewidth=2)
    ax.axvline(x=-0.3, color='green', linestyle='--', alpha=0.5)
    ax.axvline(x=0.3, color='green', linestyle='--', alpha=0.5)
    
    ax.set_xlabel('Train RMSE - Test RMSE', fontsize=11)
    ax.set_title('Overfitting Analysis\n(Negative = Overfit, Near 0 = Good)', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    
    # Add annotations
    ax.text(0.95, 0.95, 'Overfitting Zone →', transform=ax.transAxes, 
           ha='right', va='top', fontsize=9, color='red', style='italic')
    ax.text(0.05, 0.95, '← Underfitting Zone', transform=ax.transAxes, 
           ha='left', va='top', fontsize=9, color='blue', style='italic')
    
    plt.tight_layout()
    save_path = output_dir / "01_model_comparison.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[OK] Saved: {save_path}")


def plot_02_learning_curves(X, y, results: Dict, output_dir: Path):
    """Plot learning curves to diagnose overfitting/underfitting."""
    
    # Select key models
    model_names = ['Ridge (Tuned)', 'Random Forest (Tuned)', 'Gradient Boosting (Tuned)']
    model_names = [m for m in model_names if m in results]
    
    if not model_names:
        model_names = list(results.keys())[:3]
    
    fig, axes = plt.subplots(1, len(model_names), figsize=(6*len(model_names), 5))
    if len(model_names) == 1:
        axes = [axes]
    
    train_sizes = np.linspace(0.1, 1.0, 10)
    
    for i, name in enumerate(model_names):
        ax = axes[i]
        model = results[name]['model']
        
        train_sizes_abs, train_scores, val_scores = learning_curve(
            model, X, y,
            train_sizes=train_sizes,
            cv=5,
            scoring='neg_root_mean_squared_error',
            n_jobs=-1,
            random_state=42
        )
        
        train_mean = -train_scores.mean(axis=1)
        train_std = train_scores.std(axis=1)
        val_mean = -val_scores.mean(axis=1)
        val_std = val_scores.std(axis=1)
        
        # Plot
        ax.fill_between(train_sizes_abs, train_mean - train_std, train_mean + train_std, 
                       alpha=0.2, color='blue')
        ax.fill_between(train_sizes_abs, val_mean - val_std, val_mean + val_std, 
                       alpha=0.2, color='orange')
        ax.plot(train_sizes_abs, train_mean, 'o-', color='blue', linewidth=2, label='Training')
        ax.plot(train_sizes_abs, val_mean, 'o-', color='orange', linewidth=2, label='Cross-validation')
        
        # Annotations
        gap = train_mean[-1] - val_mean[-1]
        status = "Good fit" if abs(gap) < 0.3 else "Overfitting" if gap < 0 else "Underfitting"
        color = 'green' if abs(gap) < 0.3 else 'red'
        
        ax.set_xlabel('Training Set Size', fontsize=11)
        ax.set_ylabel('RMSE (BPM)', fontsize=11)
        ax.set_title(f'{name}\nFinal Gap: {gap:.3f} ({status})', fontsize=11, fontweight='bold', color=color)
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('Learning Curves - Diagnose Overfitting/Underfitting', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_path = output_dir / "02_learning_curves.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[OK] Saved: {save_path}")


def plot_03_predictions_vs_actual(results: Dict, y_test: np.ndarray, output_dir: Path):
    """Plot predictions vs actual for all models."""
    
    n_models = min(6, len(results))
    n_cols = 3
    n_rows = (n_models + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
    axes = axes.flatten()
    
    for i, (name, res) in enumerate(list(results.items())[:n_models]):
        ax = axes[i]
        y_pred = res['y_pred_test']
        
        # Scatter plot
        ax.scatter(y_test, y_pred, alpha=0.5, s=30, c='steelblue', edgecolor='navy')
        
        # Perfect line
        min_val = min(y_test.min(), y_pred.min())
        max_val = max(y_test.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect')
        
        # Fit line
        z = np.polyfit(y_test, y_pred, 1)
        p = np.poly1d(z)
        ax.plot([min_val, max_val], p([min_val, max_val]), 'g-', linewidth=1.5, alpha=0.7, label=f'Fit: y={z[0]:.2f}x+{z[1]:.2f}')
        
        ax.set_xlabel('Actual (BPM)', fontsize=10)
        ax.set_ylabel('Predicted (BPM)', fontsize=10)
        ax.set_title(f'{name}\nR²={res["test_r2"]:.3f}, RMSE={res["test_rmse"]:.3f}', fontsize=10, fontweight='bold')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    
    for i in range(n_models, len(axes)):
        axes[i].set_visible(False)
    
    plt.suptitle('Predictions vs Actual Values', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_path = output_dir / "03_predictions_vs_actual.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[OK] Saved: {save_path}")


def plot_04_error_distribution(results: Dict, y_test: np.ndarray, output_dir: Path):
    """Plot error distribution for all models."""
    
    n_models = min(6, len(results))
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for i, (name, res) in enumerate(list(results.items())[:n_models]):
        ax = axes[i]
        errors = res['y_pred_test'] - y_test
        
        # Histogram
        ax.hist(errors, bins=30, edgecolor='black', alpha=0.7, color='steelblue', density=True)
        
        # Fit normal distribution
        from scipy import stats
        mu, std = errors.mean(), errors.std()
        x_range = np.linspace(errors.min(), errors.max(), 100)
        ax.plot(x_range, stats.norm.pdf(x_range, mu, std), 'r-', linewidth=2, label=f'Normal fit')
        
        ax.axvline(x=0, color='green', linestyle='--', linewidth=2)
        ax.axvline(x=mu, color='orange', linestyle='-', linewidth=2, label=f'Mean: {mu:.2f}')
        
        ax.set_xlabel('Prediction Error (BPM)', fontsize=10)
        ax.set_ylabel('Density', fontsize=10)
        ax.set_title(f'{name}\nStd: {std:.3f}, Skew: {stats.skew(errors):.3f}', fontsize=10, fontweight='bold')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    
    for i in range(n_models, 6):
        axes[i].set_visible(False)
    
    plt.suptitle('Prediction Error Distribution', fontsize=14, fontweight='bold')
    plt.tight_layout()
    save_path = output_dir / "04_error_distribution.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[OK] Saved: {save_path}")


def plot_05_feature_importance(results: Dict, feature_names: List[str], output_dir: Path, top_n: int = 15):
    """Plot feature importance for tree-based models."""
    
    models_with_importance = {k: v for k, v in results.items() 
                            if v['feature_importance'] is not None}
    
    if not models_with_importance:
        print("[INFO] No models with feature importance")
        return
    
    n_models = min(3, len(models_with_importance))
    fig, axes = plt.subplots(1, n_models, figsize=(7*n_models, 8))
    if n_models == 1:
        axes = [axes]
    
    for i, (name, res) in enumerate(list(models_with_importance.items())[:n_models]):
        ax = axes[i]
        importance = res['feature_importance']
        
        # Get top N
        indices = np.argsort(importance)[-top_n:]
        top_features = [feature_names[j][:20] for j in indices]  # Truncate names
        top_importance = importance[indices]
        
        # Normalize
        top_importance = top_importance / top_importance.max()
        
        colors = plt.cm.RdYlGn(top_importance)
        ax.barh(range(len(top_features)), top_importance, color=colors, edgecolor='black')
        ax.set_yticks(range(len(top_features)))
        ax.set_yticklabels(top_features, fontsize=9)
        ax.set_xlabel('Normalized Importance', fontsize=10)
        ax.set_title(f'{name}\nTop {top_n} Features', fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
    
    plt.suptitle('Feature Importance Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()
    save_path = output_dir / "05_feature_importance.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[OK] Saved: {save_path}")


def plot_06_residual_analysis(results: Dict, y_test: np.ndarray, output_dir: Path):
    """Plot residual analysis for best model."""
    
    # Get best model
    best_name = min(results.keys(), key=lambda k: results[k]['test_rmse'])
    res = results[best_name]
    y_pred = res['y_pred_test']
    residuals = y_test - y_pred
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'Residual Analysis - {best_name}', fontsize=14, fontweight='bold')
    
    # 1. Residuals vs Predicted
    ax = axes[0, 0]
    ax.scatter(y_pred, residuals, alpha=0.5, s=30, c='steelblue')
    ax.axhline(y=0, color='red', linestyle='--', linewidth=2)
    ax.set_xlabel('Predicted (BPM)', fontsize=10)
    ax.set_ylabel('Residual (BPM)', fontsize=10)
    ax.set_title('Residuals vs Predicted', fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # 2. Residuals vs Actual
    ax = axes[0, 1]
    ax.scatter(y_test, residuals, alpha=0.5, s=30, c='coral')
    ax.axhline(y=0, color='red', linestyle='--', linewidth=2)
    ax.set_xlabel('Actual (BPM)', fontsize=10)
    ax.set_ylabel('Residual (BPM)', fontsize=10)
    ax.set_title('Residuals vs Actual', fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # 3. Residual histogram
    ax = axes[1, 0]
    from scipy import stats
    ax.hist(residuals, bins=30, edgecolor='black', alpha=0.7, color='steelblue', density=True)
    x_range = np.linspace(residuals.min(), residuals.max(), 100)
    ax.plot(x_range, stats.norm.pdf(x_range, residuals.mean(), residuals.std()), 
           'r-', linewidth=2, label='Normal fit')
    ax.set_xlabel('Residual (BPM)', fontsize=10)
    ax.set_ylabel('Density', fontsize=10)
    ax.set_title(f'Residual Distribution\nMean: {residuals.mean():.3f}, Std: {residuals.std():.3f}', 
                fontsize=11, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 4. Q-Q plot
    ax = axes[1, 1]
    stats.probplot(residuals, dist="norm", plot=ax)
    ax.set_title('Q-Q Plot (Normality Check)', fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = output_dir / "06_residual_analysis.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[OK] Saved: {save_path}")


def plot_07_confusion_matrix_binned(results: Dict, y_test: np.ndarray, output_dir: Path):
    """Plot confusion matrix with binned respiration rates."""
    
    def bin_respiration(y):
        bins = [0, 12, 16, 20, 100]
        labels = ['Low\n(<12)', 'Normal\n(12-16)', 'Elevated\n(16-20)', 'High\n(>20)']
        return pd.cut(y, bins=bins, labels=labels)
    
    best_name = min(results.keys(), key=lambda k: results[k]['test_rmse'])
    y_pred = results[best_name]['y_pred_test']
    
    y_true_binned = bin_respiration(y_test)
    y_pred_binned = bin_respiration(y_pred)
    
    labels = ['Low\n(<12)', 'Normal\n(12-16)', 'Elevated\n(16-20)', 'High\n(>20)']
    cm = confusion_matrix(y_true_binned, y_pred_binned, labels=labels)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Raw counts
    ax = axes[0]
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
               xticklabels=labels, yticklabels=labels)
    ax.set_xlabel('Predicted', fontsize=11)
    ax.set_ylabel('Actual', fontsize=11)
    ax.set_title(f'Confusion Matrix (Counts)\n{best_name}', fontsize=12, fontweight='bold')
    
    # Normalized
    ax = axes[1]
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm_norm = np.nan_to_num(cm_norm)
    sns.heatmap(cm_norm, annot=True, fmt='.2%', cmap='Greens', ax=ax,
               xticklabels=labels, yticklabels=labels)
    ax.set_xlabel('Predicted', fontsize=11)
    ax.set_ylabel('Actual', fontsize=11)
    ax.set_title('Confusion Matrix (Normalized)', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    save_path = output_dir / "07_confusion_matrix.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[OK] Saved: {save_path}")


def plot_08_cross_validation_boxplot(X, y, results: Dict, output_dir: Path):
    """Plot cross-validation score boxplot."""
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    cv_data = []
    names = []
    
    for name, res in results.items():
        model = res['model']
        scores = cross_val_score(model, X, y, cv=5, scoring='neg_root_mean_squared_error')
        cv_data.append(-scores)
        names.append(name.replace(' (', '\n('))
    
    bp = ax.boxplot(cv_data, labels=names, patch_artist=True)
    
    colors = plt.cm.Set3(np.linspace(0, 1, len(names)))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
    
    # Add mean markers
    means = [np.mean(d) for d in cv_data]
    ax.scatter(range(1, len(means)+1), means, color='red', s=100, zorder=5, marker='D', label='Mean')
    
    ax.set_ylabel('RMSE (BPM)', fontsize=11)
    ax.set_title('5-Fold Cross-Validation Results', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    ax.legend()
    
    # Add annotations
    for i, (mean, std) in enumerate(zip(means, [np.std(d) for d in cv_data]), 1):
        ax.annotate(f'{mean:.3f}±{std:.3f}', xy=(i, mean), xytext=(0, 15),
                   textcoords='offset points', ha='center', fontsize=9, fontweight='bold')
    
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    save_path = output_dir / "08_cross_validation.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[OK] Saved: {save_path}")


def plot_09_validation_curves(X, y, output_dir: Path):
    """Plot validation curves for hyperparameter analysis."""
    
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    # 1. Ridge - alpha
    ax = axes[0]
    param_range = np.logspace(-3, 3, 10)
    train_scores, val_scores = validation_curve(
        Ridge(), X, y, param_name='alpha', param_range=param_range,
        cv=5, scoring='neg_root_mean_squared_error', n_jobs=-1
    )
    
    train_mean = -train_scores.mean(axis=1)
    val_mean = -val_scores.mean(axis=1)
    
    ax.semilogx(param_range, train_mean, 'o-', color='blue', label='Training')
    ax.semilogx(param_range, val_mean, 'o-', color='orange', label='Cross-validation')
    ax.set_xlabel('Alpha (regularization)', fontsize=10)
    ax.set_ylabel('RMSE (BPM)', fontsize=10)
    ax.set_title('Ridge: Alpha Validation Curve', fontsize=11, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 2. Random Forest - max_depth
    ax = axes[1]
    param_range = [2, 3, 5, 7, 10, 15, 20, None]
    train_scores, val_scores = validation_curve(
        RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1), 
        X, y, param_name='max_depth', param_range=param_range,
        cv=5, scoring='neg_root_mean_squared_error', n_jobs=-1
    )
    
    train_mean = -train_scores.mean(axis=1)
    val_mean = -val_scores.mean(axis=1)
    
    x_labels = [str(p) if p is not None else 'None' for p in param_range]
    ax.plot(range(len(param_range)), train_mean, 'o-', color='blue', label='Training')
    ax.plot(range(len(param_range)), val_mean, 'o-', color='orange', label='Cross-validation')
    ax.set_xticks(range(len(param_range)))
    ax.set_xticklabels(x_labels)
    ax.set_xlabel('Max Depth', fontsize=10)
    ax.set_ylabel('RMSE (BPM)', fontsize=10)
    ax.set_title('Random Forest: Max Depth Validation', fontsize=11, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. Gradient Boosting - learning_rate
    ax = axes[2]
    param_range = [0.01, 0.05, 0.1, 0.2, 0.3, 0.5]
    train_scores, val_scores = validation_curve(
        GradientBoostingRegressor(n_estimators=50, max_depth=3, random_state=42), 
        X, y, param_name='learning_rate', param_range=param_range,
        cv=5, scoring='neg_root_mean_squared_error', n_jobs=-1
    )
    
    train_mean = -train_scores.mean(axis=1)
    val_mean = -val_scores.mean(axis=1)
    
    ax.plot(param_range, train_mean, 'o-', color='blue', label='Training')
    ax.plot(param_range, val_mean, 'o-', color='orange', label='Cross-validation')
    ax.set_xlabel('Learning Rate', fontsize=10)
    ax.set_ylabel('RMSE (BPM)', fontsize=10)
    ax.set_title('Gradient Boosting: Learning Rate', fontsize=11, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.suptitle('Hyperparameter Validation Curves', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_path = output_dir / "09_validation_curves.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[OK] Saved: {save_path}")


def plot_10_summary_report(results: Dict, output_dir: Path):
    """Create comprehensive summary report."""
    
    fig = plt.figure(figsize=(16, 12))
    gs = gridspec.GridSpec(3, 2, figure=fig, height_ratios=[1, 2, 1])
    
    # Title section
    ax_title = fig.add_subplot(gs[0, :])
    ax_title.axis('off')
    
    best_name = min(results.keys(), key=lambda k: results[k]['test_rmse'])
    best_res = results[best_name]
    
    title_text = f"""
    ╔══════════════════════════════════════════════════════════════════════════════╗
    ║                        MODEL TRAINING SUMMARY REPORT                          ║
    ╠══════════════════════════════════════════════════════════════════════════════╣
    ║  BEST MODEL: {best_name:<60} ║
    ║  Test RMSE:  {best_res['test_rmse']:<10.4f}    Test MAE: {best_res['test_mae']:<10.4f}    Test R²: {best_res['test_r2']:<10.4f} ║
    ║  CV RMSE:    {best_res['cv_rmse']:<10.4f} ± {best_res['cv_std']:.4f}                                           ║
    ╚══════════════════════════════════════════════════════════════════════════════╝
    """
    
    ax_title.text(0.5, 0.5, title_text, transform=ax_title.transAxes,
                 fontsize=11, fontfamily='monospace',
                 verticalalignment='center', horizontalalignment='center',
                 bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
    
    # Results table
    ax_table = fig.add_subplot(gs[1, :])
    ax_table.axis('off')
    
    table_data = []
    for name, res in sorted(results.items(), key=lambda x: x[1]['test_rmse']):
        overfit = "✓" if abs(res['train_rmse'] - res['test_rmse']) < 0.3 else "⚠" if abs(res['train_rmse'] - res['test_rmse']) < 0.7 else "✗"
        table_data.append([
            name[:25],
            f"{res['train_rmse']:.4f}",
            f"{res['test_rmse']:.4f}",
            f"{res['cv_rmse']:.4f}±{res['cv_std']:.3f}",
            f"{res['test_r2']:.4f}",
            overfit
        ])
    
    table = ax_table.table(
        cellText=table_data,
        colLabels=['Model', 'Train RMSE', 'Test RMSE', 'CV RMSE', 'R²', 'Fit'],
        loc='center',
        cellLoc='center',
        colWidths=[0.25, 0.12, 0.12, 0.18, 0.12, 0.08]
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 2)
    
    # Highlight best row
    for i in range(6):
        table[(1, i)].set_facecolor('lightgreen')
    
    # Footer
    ax_footer = fig.add_subplot(gs[2, :])
    ax_footer.axis('off')
    
    footer_text = f"""
    Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
    
    Legend: ✓ Good fit (gap < 0.3)  |  ⚠ Slight overfit (gap 0.3-0.7)  |  ✗ Overfit (gap > 0.7)
    
    Thesis: Microwave-Based Non-Contact Vital Sign Monitoring
    Author: Yan Lin Htet | Asian Institute of Technology
    """
    
    ax_footer.text(0.5, 0.5, footer_text, transform=ax_footer.transAxes,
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
    parser = argparse.ArgumentParser(
        description="LD2410 Model Fine-Tuning & Complete Visualization",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument("--features", "-f", type=str, required=True,
                       help="Features file (csv or xlsx)")
    parser.add_argument("--output", "-o", type=str, default="results",
                       help="Output directory")
    parser.add_argument("--no-tune", action="store_true",
                       help="Skip hyperparameter tuning")
    
    args = parser.parse_args()
    
    print("="*70)
    print("LD2410 MODEL FINE-TUNING & COMPLETE VISUALIZATION")
    print("Thesis: Microwave-Based Non-Contact Vital Sign Monitoring")
    print("="*70)
    
    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load and prepare data
    print("\n[STEP 1] Loading data...")
    (X_train, X_test, y_train, y_test, 
     feature_names, condition_cols, df, scaler) = load_and_prepare_data(args.features)
    
    # Train and evaluate models
    print("\n[STEP 2] Training & evaluating models...")
    results, cv_results = train_and_evaluate_all(
        X_train, X_test, y_train, y_test, feature_names,
        tune=not args.no_tune
    )
    
    # Generate all plots
    print("\n[STEP 3] Generating plots...")
    X_all = np.vstack([X_train, X_test])
    y_all = np.concatenate([y_train, y_test])
    
    print("  [1/10] Summary report...")
    plot_10_summary_report(results, output_dir)
    
    print("  [2/10] Model comparison...")
    plot_01_model_comparison(results, output_dir)
    
    print("  [3/10] Learning curves...")
    plot_02_learning_curves(X_all, y_all, results, output_dir)
    
    print("  [4/10] Predictions vs actual...")
    plot_03_predictions_vs_actual(results, y_test, output_dir)
    
    print("  [5/10] Error distribution...")
    plot_04_error_distribution(results, y_test, output_dir)
    
    print("  [6/10] Feature importance...")
    plot_05_feature_importance(results, feature_names, output_dir)
    
    print("  [7/10] Residual analysis...")
    plot_06_residual_analysis(results, y_test, output_dir)
    
    print("  [8/10] Confusion matrix...")
    plot_07_confusion_matrix_binned(results, y_test, output_dir)
    
    print("  [9/10] Cross-validation boxplot...")
    plot_08_cross_validation_boxplot(X_all, y_all, results, output_dir)
    
    print("  [10/10] Validation curves...")
    plot_09_validation_curves(X_all, y_all, output_dir)
    
    # Save results
    print("\n[STEP 4] Saving results...")
    
    # Save results CSV
    results_df = pd.DataFrame([
        {
            'Model': name,
            'Train_RMSE': res['train_rmse'],
            'Test_RMSE': res['test_rmse'],
            'CV_RMSE': res['cv_rmse'],
            'CV_Std': res['cv_std'],
            'Train_MAE': res['train_mae'],
            'Test_MAE': res['test_mae'],
            'Train_R2': res['train_r2'],
            'Test_R2': res['test_r2'],
            'Overfit_Gap': res['overfit_gap']
        }
        for name, res in results.items()
    ])
    results_df = results_df.sort_values('Test_RMSE')
    results_df.to_csv(output_dir / "model_results.csv", index=False)
    
    # Save best model
    best_name = results_df.iloc[0]['Model']
    best_model = results[best_name]['model']
    joblib.dump(best_model, output_dir / "best_model.joblib")
    joblib.dump(scaler, output_dir / "scaler.joblib")
    
    # Save hyperparameters
    if hasattr(best_model, 'get_params'):
        with open(output_dir / "best_model_params.json", 'w') as f:
            params = {k: str(v) if not isinstance(v, (int, float, bool, type(None))) else v 
                     for k, v in best_model.get_params().items()}
            json.dump(params, f, indent=2)
    
    print("\n" + "="*70)
    print("COMPLETE!")
    print("="*70)
    print(f"\nOutput directory: {output_dir}/")
    print("\nGenerated files:")
    for f in sorted(output_dir.glob("*")):
        print(f"  - {f.name}")
    
    print(f"\n🏆 BEST MODEL: {best_name}")
    print(f"   Test RMSE: {results[best_name]['test_rmse']:.4f}")
    print(f"   Test R²:   {results[best_name]['test_r2']:.4f}")


if __name__ == "__main__":
    main()
