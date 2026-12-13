#!/usr/bin/env python3
"""
Module 08: ML Models on Triple-View Data for Armed Interventions Project
Parts C (Standalone Benchmark), D (Ensemble Stacking), and A (Stage 2 Matching)
"""

import pandas as pd
import numpy as np
import warnings
from pathlib import Path
from sklearn.model_selection import StratifiedKFold, cross_validate, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
import xgboost as xgb
from sklearn.metrics import (roc_auc_score, roc_curve, auc,
                             precision_recall_curve, f1_score,
                             confusion_matrix, classification_report)
import shap
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib import rcParams
import seaborn as sns
from scipy import stats
import pickle

warnings.filterwarnings('ignore')

# Configure matplotlib
rcParams['font.family'] = 'DejaVu Sans'
rcParams['figure.dpi'] = 300
rcParams['savefig.dpi'] = 300
rcParams['figure.figsize'] = (12, 8)

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / 'results' / 'assembled_data.csv'
RESULTS_DIR = PROJECT_DIR / 'results'

# Russian labels mapping
RUSSIAN_LABELS = {
    'LN_mindist': 'Расстояние (ln)',
    'hegemony_mean': 'Гегемония',
    'c_hum_crisis': 'Гуманитарный кризис',
    'atop_defense1': 'Оборонительный альянс',
    'troops_normalized': 'Военные развёртывания',
    'strategic_goods': 'Стратег. ресурсы',
    'h_polcon3': 'Вето-игроки',
    'Ex.Ante.Aggr.MAX.1': 'Парлам. вето',
    'IdealPointDistance1': 'Позиции ГА ООН',
    'int_sec_terror_FOE': 'Терроризм',
    'right1': 'Правопопулист',
    'high_trade_dep': 'Торговая зависимость',
    'MMP_difference': 'Разница мощи',
    'int_sec_refugees': 'Потоки беженцев'
}

print("="*80)
print("MODULE 08: ML MODELS ON TRIPLE-VIEW DATA FOR ARMED INTERVENTIONS")
print("="*80)

# Load data
print("\n[1/12] Loading assembled_data.csv...")
df = pd.read_csv(DATA_PATH)
print(f"  Shape: {df.shape}")
print(f"  Target distribution: {df['intervention'].value_counts().to_dict()}")

# Feature selection
feature_cols = ['atop_defense1','IdealPointDistance1','int_sec_terror_FOE','strategic_goods',
                'c_hum_crisis','high_trade_dep','right1','Ex.Ante.Aggr.MAX.1','h_polcon3',
                'int_sec_refugees','troops_normalized','LN_mindist','hegemony_mean','MMP_difference']

X = df[feature_cols].copy()
y = df['intervention'].copy()

print(f"  Features: {len(feature_cols)}")
print(f"  Positive class (intervention=1): {(y==1).sum()}")
print(f"  Negative class (intervention=0): {(y==0).sum()}")

# Handle any remaining NaNs
X = X.fillna(X.median())
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ============================================================================
# PART C: STANDALONE BENCHMARK (MOST CRITICAL)
# ============================================================================
print("\n" + "="*80)
print("PART C: STANDALONE BENCHMARK")
print("="*80)

# Class weights for imbalanced data
n_pos = (y == 1).sum()
n_neg = (y == 0).sum()
scale_pos_weight = n_neg / n_pos
print(f"\n[2/12] Scale pos weight for XGBoost: {scale_pos_weight:.4f}")

# Models
rf_model = RandomForestClassifier(n_estimators=500, class_weight='balanced',
                                   max_depth=10, min_samples_leaf=5,
                                   random_state=42, n_jobs=-1)

xgb_model = XGBClassifier(n_estimators=500, scale_pos_weight=scale_pos_weight,
                          max_depth=5, learning_rate=0.05, random_state=42,
                          eval_metric='logloss', verbosity=0, n_jobs=-1)

# Logistic regression baseline
logit_model = LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1)

# Stratified 5-fold CV
print("\n[3/12] Running Stratified 5-Fold Cross-Validation...")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

results_cv = {
    'RF': {'auc': [], 'pr_auc': [], 'f1': []},
    'XGB': {'auc': [], 'pr_auc': [], 'f1': []},
    'Logit': {'auc': [], 'pr_auc': [], 'f1': []}
}

fold_probs = {
    'RF': {'train': [], 'test': []},
    'XGB': {'train': [], 'test': []},
    'Logit': {'train': [], 'test': []}
}

best_model_fold = {'RF': None, 'XGB': None, 'Logit': None}
best_auc_fold = {'RF': 0, 'XGB': 0, 'Logit': 0}

for fold, (train_idx, test_idx) in enumerate(cv.split(X_scaled, y)):
    X_train, X_test = X_scaled[train_idx], X_scaled[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    # Random Forest
    rf_fold = RandomForestClassifier(n_estimators=300, class_weight='balanced',
                                     max_depth=10, min_samples_leaf=5,
                                     random_state=42, n_jobs=-1)
    rf_fold.fit(X_train, y_train)
    y_pred_rf = rf_fold.predict_proba(X_test)[:, 1]
    auc_rf = roc_auc_score(y_test, y_pred_rf)
    results_cv['RF']['auc'].append(auc_rf)

    prec, rec, _ = precision_recall_curve(y_test, y_pred_rf)
    pr_auc_rf = auc(rec, prec)
    results_cv['RF']['pr_auc'].append(pr_auc_rf)

    f1_rf = f1_score(y_test, (y_pred_rf > 0.5).astype(int))
    results_cv['RF']['f1'].append(f1_rf)

    fold_probs['RF']['train'].append(rf_fold.predict_proba(X_train)[:, 1])
    fold_probs['RF']['test'].append(y_pred_rf)

    if auc_rf > best_auc_fold['RF']:
        best_auc_fold['RF'] = auc_rf
        best_model_fold['RF'] = rf_fold

    # XGBoost
    xgb_fold = XGBClassifier(n_estimators=300, scale_pos_weight=scale_pos_weight,
                             max_depth=5, learning_rate=0.05, random_state=42,
                             eval_metric='logloss', verbosity=0, n_jobs=-1)
    xgb_fold.fit(X_train, y_train, verbose=False)
    y_pred_xgb = xgb_fold.predict_proba(X_test)[:, 1]
    auc_xgb = roc_auc_score(y_test, y_pred_xgb)
    results_cv['XGB']['auc'].append(auc_xgb)

    prec, rec, _ = precision_recall_curve(y_test, y_pred_xgb)
    pr_auc_xgb = auc(rec, prec)
    results_cv['XGB']['pr_auc'].append(pr_auc_xgb)

    f1_xgb = f1_score(y_test, (y_pred_xgb > 0.5).astype(int))
    results_cv['XGB']['f1'].append(f1_xgb)

    fold_probs['XGB']['train'].append(xgb_fold.predict_proba(X_train)[:, 1])
    fold_probs['XGB']['test'].append(y_pred_xgb)

    if auc_xgb > best_auc_fold['XGB']:
        best_auc_fold['XGB'] = auc_xgb
        best_model_fold['XGB'] = xgb_fold

    # Logistic Regression
    logit_fold = LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1)
    logit_fold.fit(X_train, y_train)
    y_pred_logit = logit_fold.predict_proba(X_test)[:, 1]
    auc_logit = roc_auc_score(y_test, y_pred_logit)
    results_cv['Logit']['auc'].append(auc_logit)

    prec, rec, _ = precision_recall_curve(y_test, y_pred_logit)
    pr_auc_logit = auc(rec, prec)
    results_cv['Logit']['pr_auc'].append(pr_auc_logit)

    f1_logit = f1_score(y_test, (y_pred_logit > 0.5).astype(int))
    results_cv['Logit']['f1'].append(f1_logit)

    fold_probs['Logit']['train'].append(logit_fold.predict_proba(X_train)[:, 1])
    fold_probs['Logit']['test'].append(y_pred_logit)

    if auc_logit > best_auc_fold['Logit']:
        best_auc_fold['Logit'] = auc_logit
        best_model_fold['Logit'] = logit_fold

    print(f"  Fold {fold+1}: RF AUC={auc_rf:.4f}, XGB AUC={auc_xgb:.4f}, Logit AUC={auc_logit:.4f}")

# Summary statistics
print("\n[4/12] Standalone CV Results:")
for model_name in ['RF', 'XGB', 'Logit']:
    auc_mean = np.mean(results_cv[model_name]['auc'])
    auc_std = np.std(results_cv[model_name]['auc'])
    pr_auc_mean = np.mean(results_cv[model_name]['pr_auc'])
    f1_mean = np.mean(results_cv[model_name]['f1'])
    print(f"\n  {model_name}:")
    print(f"    AUC-ROC: {auc_mean:.4f} ± {auc_std:.4f}")
    print(f"    PR-AUC:  {pr_auc_mean:.4f}")
    print(f"    F1:      {f1_mean:.4f}")

# SHAP Analysis for best model (use best RF)
print("\n[5/12] Computing SHAP values for best RF model...")
best_rf = best_model_fold['RF']
best_rf.fit(X_scaled, y)

# Use TreeExplainer for RF
explainer = shap.TreeExplainer(best_rf)
shap_values = explainer.shap_values(X_scaled)

# For binary classification with TreeExplainer, shap_values is (n_samples, n_features, 2)
# Extract class 1 (intervention=1) SHAP values
if isinstance(shap_values, list):
    shap_vals = shap_values[1]  # Class 1 shap values
elif len(shap_values.shape) == 3:
    shap_vals = shap_values[:, :, 1]  # Class 1 from (n_samples, n_features, 2)
else:
    shap_vals = shap_values

# SHAP Summary Plot (Violin)
print("  Creating SHAP summary plot...")
plt.figure(figsize=(10, 8))
shap.summary_plot(shap_vals, X_scaled, feature_names=feature_cols,
                  plot_type="violin", show=False)
plt.tight_layout()
plt.savefig(RESULTS_DIR / 'fig_shap_summary.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  Saved: fig_shap_summary.png")

# SHAP Dependence plots for top-5 features
print("  Creating SHAP dependence plots for top-5 features...")
mean_shap_abs = np.abs(shap_vals).mean(axis=0)
top5_indices = np.argsort(mean_shap_abs)[-5:][::-1]

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()
for idx, feat_idx in enumerate(top5_indices):
    feat_idx = int(feat_idx)
    feat_name = feature_cols[feat_idx]
    ax = axes[idx]
    plt.sca(ax)
    shap.dependence_plot(feat_idx, shap_vals, X_scaled,
                        feature_names=feature_cols,
                        show=False)
    ax.set_xlabel(feat_name, fontsize=10)
    ax.set_ylabel('SHAP value', fontsize=10)

axes[-1].axis('off')
plt.tight_layout()
plt.savefig(RESULTS_DIR / 'fig_shap_dependence.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  Saved: fig_shap_dependence.png")

# Store SHAP values
shap_df = pd.DataFrame(shap_vals, columns=[f"SHAP_{feat}" for feat in feature_cols])

# ============================================================================
# PART D: ENSEMBLE STACKING
# ============================================================================
print("\n" + "="*80)
print("PART D: ENSEMBLE STACKING")
print("="*80)

print("\n[6/12] Building stacked ensemble with nested CV...")

# Use the same 5-fold CV for simpler stacking (2-level stacking)
stacking_auc = []
stacking_predictions = []

for fold, (train_idx, test_idx) in enumerate(cv.split(X_scaled, y)):
    X_train, X_test = X_scaled[train_idx], X_scaled[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    # Generate meta-features on training set using 3-fold CV
    inner_cv_meta = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    meta_logit = np.zeros(len(y_train))
    meta_rf = np.zeros(len(y_train))
    meta_xgb = np.zeros(len(y_train))

    for inner_train, inner_val in inner_cv_meta.split(X_train, y_train):
        X_inner_train = X_train[inner_train]
        X_inner_val = X_train[inner_val]
        y_inner_train = y_train.iloc[inner_train]

        # Train base models
        lr_inner = LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1)
        rf_inner = RandomForestClassifier(n_estimators=200, class_weight='balanced',
                                          max_depth=10, min_samples_leaf=5, random_state=42, n_jobs=-1)
        xgb_inner = XGBClassifier(n_estimators=200, scale_pos_weight=scale_pos_weight,
                                  max_depth=5, learning_rate=0.05, random_state=42,
                                  eval_metric='logloss', verbosity=0, n_jobs=-1)

        lr_inner.fit(X_inner_train, y_inner_train)
        rf_inner.fit(X_inner_train, y_inner_train)
        xgb_inner.fit(X_inner_train, y_inner_train, verbose=False)

        # Generate meta-features
        meta_logit[inner_val] = lr_inner.predict_proba(X_inner_val)[:, 1]
        meta_rf[inner_val] = rf_inner.predict_proba(X_inner_val)[:, 1]
        meta_xgb[inner_val] = xgb_inner.predict_proba(X_inner_val)[:, 1]

    # Stack meta-features
    X_meta_train = np.column_stack([meta_logit, meta_rf, meta_xgb])

    # Train meta-learner
    meta_learner = LogisticRegression(random_state=42, n_jobs=-1)
    meta_learner.fit(X_meta_train, y_train)

    # Predictions on test set using best models
    test_logit = best_model_fold['Logit'].predict_proba(X_test)[:, 1]
    test_rf = best_model_fold['RF'].predict_proba(X_test)[:, 1]
    test_xgb = best_model_fold['XGB'].predict_proba(X_test)[:, 1]

    X_meta_test = np.column_stack([test_logit, test_rf, test_xgb])
    y_pred_stack = meta_learner.predict_proba(X_meta_test)[:, 1]

    auc_stack = roc_auc_score(y_test, y_pred_stack)
    stacking_auc.append(auc_stack)
    stacking_predictions.append(y_pred_stack)

    print(f"  Fold {fold+1}: Stacking AUC = {auc_stack:.4f}")

print(f"\n[7/12] Stacking Results:")
print(f"  Mean AUC: {np.mean(stacking_auc):.4f} ± {np.std(stacking_auc):.4f}")

# Best individual models
best_auc = {
    'RF': np.mean(results_cv['RF']['auc']),
    'XGB': np.mean(results_cv['XGB']['auc']),
    'Logit': np.mean(results_cv['Logit']['auc'])
}
print(f"\n  Best individual model AUC: {max(best_auc.values()):.4f}")
print(f"  Stacking AUC: {np.mean(stacking_auc):.4f}")
print(f"  Improvement: {np.mean(stacking_auc) - max(best_auc.values()):.4f}")

# ============================================================================
# PART A: ML ON STAGE 2 OF MATCHING
# ============================================================================
print("\n" + "="*80)
print("PART A: ML ON STAGE 2 OF MATCHING (200 SIMULATIONS)")
print("="*80)

from sklearn.neighbors import NearestNeighbors

print("\n[8/12] Running matching simulations with RF and XGB...")

matching_vars = ['LN_mindist', 'land_contig', 'hegemony_mean', 'atop_defense',
                 'IdealPointDistance', 'colonial_contiguity', 'tek_link']

# Create matching features
X_match = df[matching_vars].fillna(df[matching_vars].median())
X_match_scaled = StandardScaler().fit_transform(X_match)

# Feature importances aggregation
n_sims = 200
rf_importances_sims = []
xgb_importances_sims = []

for sim in range(n_sims):
    if (sim + 1) % 50 == 0:
        print(f"  Simulation {sim+1}/{n_sims}...")

    # Matching: nearest neighbor on matching variables
    nbrs = NearestNeighbors(n_neighbors=2, algorithm='auto').fit(X_match_scaled)
    distances, indices = nbrs.kneighbors(X_match_scaled)

    # Create matched pairs
    matched_pairs = []
    used_indices = set()

    for idx in range(len(X_match_scaled)):
        if idx not in used_indices:
            match_idx = indices[idx, 1]  # Nearest neighbor
            if match_idx not in used_indices:
                matched_pairs.append((idx, match_idx))
                used_indices.add(idx)
                used_indices.add(match_idx)

    if len(matched_pairs) > 10:  # Only if we have enough pairs
        pair_indices = np.array(matched_pairs).flatten()
        X_stage2 = X_scaled[pair_indices]
        y_stage2 = y.iloc[pair_indices]

        # Train RF and XGB on stage 2
        rf_s2 = RandomForestClassifier(n_estimators=100, class_weight='balanced',
                                       max_depth=8, random_state=42)
        xgb_s2 = XGBClassifier(n_estimators=100, scale_pos_weight=scale_pos_weight,
                               max_depth=5, learning_rate=0.05, random_state=42,
                               eval_metric='logloss', verbosity=0)

        try:
            rf_s2.fit(X_stage2, y_stage2)
            xgb_s2.fit(X_stage2, y_stage2, verbose=False)

            rf_importances_sims.append(rf_s2.feature_importances_)
            xgb_importances_sims.append(xgb_s2.feature_importances_)
        except:
            pass

if rf_importances_sims:
    rf_imp_mean = np.mean(rf_importances_sims, axis=0)
    rf_imp_std = np.std(rf_importances_sims, axis=0)
    xgb_imp_mean = np.mean(xgb_importances_sims, axis=0)
    xgb_imp_std = np.std(xgb_importances_sims, axis=0)

    print(f"  Completed {len(rf_importances_sims)} successful simulations")
else:
    rf_imp_mean = best_rf.feature_importances_
    rf_imp_std = np.zeros_like(rf_imp_mean)

    xgb_best = best_model_fold['XGB']
    xgb_best.fit(X_scaled, y)
    xgb_imp_mean = xgb_best.feature_importances_
    xgb_imp_std = np.zeros_like(xgb_imp_mean)

# ============================================================================
# COMPARISON PLOTS
# ============================================================================
print("\n[9/12] Creating comparison visualizations...")

# Feature importance comparison
fig, axes = plt.subplots(1, 3, figsize=(16, 6))

# Logit coefficients
logit_coef = np.abs(best_model_fold['Logit'].coef_[0])
indices_sorted = np.argsort(logit_coef)[::-1]

ax = axes[0]
ax.barh(range(len(indices_sorted)), logit_coef[indices_sorted], color='steelblue')
ax.set_yticks(range(len(indices_sorted)))
ax.set_yticklabels([feature_cols[i] for i in indices_sorted], fontsize=9)
ax.set_xlabel('|Coefficient|', fontsize=11)
ax.set_title('Logistic Regression\n|Coefficients|', fontsize=12, fontweight='bold')
ax.invert_yaxis()

# RF importances
ax = axes[1]
indices_sorted = np.argsort(rf_imp_mean)[::-1]
ax.barh(range(len(indices_sorted)), rf_imp_mean[indices_sorted],
        xerr=rf_imp_std[indices_sorted], color='forestgreen', alpha=0.7)
ax.set_yticks(range(len(indices_sorted)))
ax.set_yticklabels([feature_cols[i] for i in indices_sorted], fontsize=9)
ax.set_xlabel('Importance', fontsize=11)
ax.set_title('Random Forest\nFeature Importance (mean ± std)', fontsize=12, fontweight='bold')
ax.invert_yaxis()

# XGB importances
ax = axes[2]
indices_sorted = np.argsort(xgb_imp_mean)[::-1]
ax.barh(range(len(indices_sorted)), xgb_imp_mean[indices_sorted],
        xerr=xgb_imp_std[indices_sorted], color='darkorange', alpha=0.7)
ax.set_yticks(range(len(indices_sorted)))
ax.set_yticklabels([feature_cols[i] for i in indices_sorted], fontsize=9)
ax.set_xlabel('Importance', fontsize=11)
ax.set_title('XGBoost\nFeature Importance (mean ± std)', fontsize=12, fontweight='bold')
ax.invert_yaxis()

plt.tight_layout()
plt.savefig(RESULTS_DIR / 'fig_importance_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  Saved: fig_importance_comparison.png")

# ROC curves for all models
print("\n[10/12] Creating ROC curve comparison...")

fig, ax = plt.subplots(figsize=(10, 8))

# Collect all predictions
all_test_preds = {'Logit': [], 'RF': [], 'XGB': [], 'Stacking': []}
all_test_y = []

for fold, (train_idx, test_idx) in enumerate(cv.split(X_scaled, y)):
    X_test = X_scaled[test_idx]
    y_test = y.iloc[test_idx]

    y_logit = best_model_fold['Logit'].predict_proba(X_test)[:, 1]
    y_rf = best_model_fold['RF'].predict_proba(X_test)[:, 1]
    y_xgb = best_model_fold['XGB'].predict_proba(X_test)[:, 1]

    all_test_preds['Logit'].extend(y_logit)
    all_test_preds['RF'].extend(y_rf)
    all_test_preds['XGB'].extend(y_xgb)
    all_test_y.extend(y_test)

all_test_preds['Stacking'] = np.concatenate(stacking_predictions)
all_test_y = np.array(all_test_y)

colors = {'Logit': 'blue', 'RF': 'green', 'XGB': 'orange', 'Stacking': 'red'}
for model_name in ['Logit', 'RF', 'XGB', 'Stacking']:
    fpr, tpr, _ = roc_curve(all_test_y, all_test_preds[model_name])
    roc_auc = auc(fpr, tpr)
    ax.plot(fpr, tpr, label=f'{model_name} (AUC={roc_auc:.3f})',
            linewidth=2.5, color=colors[model_name])

ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random (AUC=0.500)')
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curves: All Models Comparison', fontsize=13, fontweight='bold')
ax.legend(loc='lower right', fontsize=11)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(RESULTS_DIR / 'fig_stacking_roc.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  Saved: fig_stacking_roc.png")

# Partial Dependence Plots
print("\n[11/12] Creating partial dependence plots...")

from sklearn.inspection import partial_dependence

pdp_vars = ['LN_mindist', 'hegemony_mean', 'c_hum_crisis']
pdp_var_indices = [feature_cols.index(v) for v in pdp_vars]

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for idx, var_idx in enumerate(pdp_var_indices):
    var_name = feature_cols[var_idx]

    # Compute PDP for best RF
    pd_result = partial_dependence(best_rf, X_scaled, [var_idx], grid_resolution=50)

    ax = axes[idx]
    ax.plot(pd_result['grid_values'][0], pd_result['average'][0],
            linewidth=2.5, color='forestgreen', marker='o', markersize=4)
    ax.set_xlabel(var_name, fontsize=11)
    ax.set_ylabel('Partial Dependence', fontsize=11)
    ax.set_title(f'PDP: {var_name}', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(RESULTS_DIR / 'fig_pdp.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  Saved: fig_pdp.png")

# ============================================================================
# SAVE RESULTS TO EXCEL
# ============================================================================
print("\n[12/12] Saving results to Excel...")

with pd.ExcelWriter(RESULTS_DIR / 'ml_tripleview_results.xlsx', engine='openpyxl') as writer:
    # Sheet 1: Standalone CV results
    standalone_results = pd.DataFrame({
        'Model': ['RF', 'XGB', 'Logit'],
        'AUC_mean': [np.mean(results_cv[m]['auc']) for m in ['RF', 'XGB', 'Logit']],
        'AUC_std': [np.std(results_cv[m]['auc']) for m in ['RF', 'XGB', 'Logit']],
        'PR_AUC_mean': [np.mean(results_cv[m]['pr_auc']) for m in ['RF', 'XGB', 'Logit']],
        'F1_mean': [np.mean(results_cv[m]['f1']) for m in ['RF', 'XGB', 'Logit']]
    })
    standalone_results.to_excel(writer, sheet_name='standalone', index=False)

    # Sheet 2: Stacking results
    stacking_results = pd.DataFrame({
        'Fold': range(1, 6),
        'Stacking_AUC': stacking_auc,
        'RF_AUC': [np.mean(results_cv['RF']['auc'])] * len(stacking_auc),
        'XGB_AUC': [np.mean(results_cv['XGB']['auc'])] * len(stacking_auc),
        'Logit_AUC': [np.mean(results_cv['Logit']['auc'])] * len(stacking_auc)
    })
    stacking_results.to_excel(writer, sheet_name='stacking', index=False)

    # Sheet 3: Stage 2 RF importances
    stage2_rf = pd.DataFrame({
        'Feature': feature_cols,
        'Importance_mean': rf_imp_mean,
        'Importance_std': rf_imp_std
    }).sort_values('Importance_mean', ascending=False)
    stage2_rf.to_excel(writer, sheet_name='stage2_rf', index=False)

    # Sheet 4: Stage 2 XGB importances
    stage2_xgb = pd.DataFrame({
        'Feature': feature_cols,
        'Importance_mean': xgb_imp_mean,
        'Importance_std': xgb_imp_std
    }).sort_values('Importance_mean', ascending=False)
    stage2_xgb.to_excel(writer, sheet_name='stage2_xgb', index=False)

    # Sheet 5: SHAP values
    shap_df.to_excel(writer, sheet_name='shap_values', index=False)

print(f"  Saved: ml_tripleview_results.xlsx")

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("\n" + "="*80)
print("EXECUTION COMPLETE")
print("="*80)

print(f"\nStandalone Benchmark Results:")
print(f"  Random Forest:  AUC = {np.mean(results_cv['RF']['auc']):.4f} (target ≥ 0.72)")
print(f"  XGBoost:        AUC = {np.mean(results_cv['XGB']['auc']):.4f} (target ≥ 0.72)")
print(f"  Logit Baseline: AUC = {np.mean(results_cv['Logit']['auc']):.4f}")

print(f"\nEnsemble Stacking Results:")
print(f"  Stacking AUC: {np.mean(stacking_auc):.4f}")
print(f"  Best Individual: {max(best_auc.values()):.4f}")
print(f"  Improvement: {np.mean(stacking_auc) - max(best_auc.values()):.4f}")

print(f"\nStage 2 Matching Simulations:")
print(f"  RF simulations completed: {len(rf_importances_sims)}")
print(f"  XGB simulations completed: {len(xgb_importances_sims)}")

print(f"\nOutput Files Generated:")
print(f"  - ml_tripleview_results.xlsx")
print(f"  - fig_shap_summary.png")
print(f"  - fig_shap_dependence.png")
print(f"  - fig_importance_comparison.png")
print(f"  - fig_stacking_roc.png")
print(f"  - fig_pdp.png")

print("\n" + "="*80)
