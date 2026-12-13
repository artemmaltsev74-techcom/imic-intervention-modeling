#!/usr/bin/env python3
"""
Module 12: RF + XGBoost on Extended-View with OOS validation
ML Pipeline with temporal holdout, LOCO, Leave-RS-out, SHAP, and stacking.
"""

import pandas as pd
import numpy as np
import warnings
import gc
from pathlib import Path

warnings.filterwarnings('ignore')
np.random.seed(42)

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, auc, roc_curve, precision_recall_curve
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import shap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
rcParams['font.family'] = 'DejaVu Sans'

project_dir = Path(__file__).resolve().parent.parent
data_dir = project_dir / "results"
output_dir = project_dir / "results"

print("=" * 80)
print("MODULE 12: RF + XGBoost on Extended-View with OOS Validation")
print("=" * 80)

# ============================================================================
# A. LOAD DATA AND PREPARE FEATURES
# ============================================================================
print("\n[1/9] Loading data and preparing features...")

df = pd.read_csv(data_dir / "extended_view_assembled.csv", dtype={'year': np.int32, 'onset': bool})
print(f"  Loaded {len(df):,} observations")

df['onset'] = df['onset'].astype(int)
print(f"  Target distribution: {df['onset'].value_counts().to_dict()}")

predictors = [
    'LN_mindist', 'land_contig', 'cinc_rs', 'atop_defense', 'IdealPointDistance',
    'polity2_rs', 'h_polcon3_rs', 'MMP_rs', 'Troops_rs', 'colonial_contiguity',
    'tek_link', 'regime_distance', 'cinc_ratio'
]

print(f"  Using {len(predictors)} core predictors")

valid_idx = df[predictors + ['onset', 'year', 'i_case', 'i_triple_id', 'i_name_en']].notna().all(axis=1)
df = df[valid_idx].reset_index(drop=True)
print(f"  After ensuring valid data: {len(df):,} observations")

X = df[predictors].astype(np.float32).values
y = df['onset'].values.astype(np.int32)
years = df['year'].values.astype(np.int32)
conflict_ids = df['i_case'].values
intervention_ids = df['i_triple_id'].values
rs_names = df['i_name_en'].values

print(f"  Feature matrix: {X.shape}, Target distribution: {np.bincount(y)}")
print(f"  Years: {years.min()}-{years.max()}")
print(f"  Interventions: {len(np.unique(intervention_ids))}")
print(f"  Interveners: {len(np.unique(rs_names))}")

# ============================================================================
# B. TEMPORAL HOLDOUT (EXPANDING WINDOW)
# ============================================================================
print("\n[2/9] Temporal holdout validation (expanding window)...")

temporal_years = [2005, 2008, 2011, 2014, 2017, 2020]
temporal_results = []

for test_year in temporal_years:
    print(f"\n  Test year: {test_year}")

    train_mask = years <= test_year
    test_mask = years == (test_year + 1)

    if test_mask.sum() == 0:
        print(f"    Skipped (no data)")
        continue

    X_train, X_test = X[train_mask], X[test_mask]
    y_train, y_test = y[train_mask], y[test_mask]

    print(f"    Train: {len(y_train):,} ({y_train.sum()} positive)")
    print(f"    Test:  {len(y_test):,} ({y_test.sum()} positive)")

    if y_test.sum() == 0:
        print(f"    Skipped (no positive in test)")
        continue

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Random Forest
    print("    RF...", end=' ')
    rf = RandomForestClassifier(
        n_estimators=200, class_weight='balanced_subsample', max_depth=15,
        min_samples_leaf=10, random_state=42, n_jobs=-1, verbose=0
    )
    rf.fit(X_train, y_train)
    rf_pred = rf.predict_proba(X_test)[:, 1]
    rf_auc = roc_auc_score(y_test, rf_pred)
    precision, recall, _ = precision_recall_curve(y_test, rf_pred)
    rf_pr_auc = auc(recall, precision)
    print(f"AUC={rf_auc:.4f}")

    # XGBoost
    print("    XGB...", end=' ')
    pos_weight = (y_train == 0).sum() / max(1, (y_train == 1).sum())
    xgb_model = xgb.XGBClassifier(
        n_estimators=200, scale_pos_weight=pos_weight, max_depth=6,
        learning_rate=0.05, subsample=0.8, random_state=42, n_jobs=-1,
        verbosity=0, use_label_encoder=False, eval_metric='logloss', tree_method='hist'
    )
    xgb_model.fit(X_train, y_train, verbose=False)
    xgb_pred = xgb_model.predict_proba(X_test)[:, 1]
    xgb_auc = roc_auc_score(y_test, xgb_pred)
    precision, recall, _ = precision_recall_curve(y_test, xgb_pred)
    xgb_pr_auc = auc(recall, precision)
    print(f"AUC={xgb_auc:.4f}")

    # Logistic Regression
    print("    Logit...", end=' ')
    logit = LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1)
    logit.fit(X_train_scaled, y_train)
    logit_pred = logit.predict_proba(X_test_scaled)[:, 1]
    logit_auc = roc_auc_score(y_test, logit_pred)
    precision, recall, _ = precision_recall_curve(y_test, logit_pred)
    logit_pr_auc = auc(recall, precision)
    print(f"AUC={logit_auc:.4f}")

    temporal_results.append({
        'test_year': test_year,
        'train_size': len(y_train),
        'test_size': len(y_test),
        'test_positives': y_test.sum(),
        'rf_auc_roc': rf_auc,
        'rf_auc_pr': rf_pr_auc,
        'xgb_auc_roc': xgb_auc,
        'xgb_auc_pr': xgb_pr_auc,
        'logit_auc_roc': logit_auc,
        'logit_auc_pr': logit_pr_auc,
    })

    # Use the last fold with positive cases for stacking
    try:
        stacking_logit
    except NameError:
        stacking_logit = logit
        stacking_rf = rf
        stacking_xgb = xgb_model
        stacking_X_test_scaled = X_test_scaled
        stacking_X_test = X_test
        stacking_y_test = y_test

    del X_train, X_test, X_train_scaled, X_test_scaled, rf, xgb_model, logit
    gc.collect()

temporal_df = pd.DataFrame(temporal_results)
print(f"\nTemporal holdout summary:")
print(temporal_df[['test_year', 'test_size', 'test_positives', 'rf_auc_roc', 'xgb_auc_roc', 'logit_auc_roc']].to_string(index=False))

# ============================================================================
# C. LOCO - LEAVE-INTERVENTION-OUT (Top 20 interventions)
# ============================================================================
print("\n[3/9] LOCO validation (by intervention)...")

intervention_counts = pd.Series(intervention_ids).value_counts()
top_interventions = intervention_counts.head(20).index.values
print(f"  Top 20 interventions (out of {len(intervention_counts)} total)")

loco_results = []

for i, intervention in enumerate(top_interventions):
    train_mask = intervention_ids != intervention
    test_mask = intervention_ids == intervention

    X_train, X_test = X[train_mask], X[test_mask]
    y_train, y_test = y[train_mask], y[test_mask]

    if y_train.sum() == 0 or y_test.sum() == 0:
        continue

    print(f"  [{i+1}] Intervention {intervention} (test: n={len(y_test)}, pos={y_test.sum()})...", end=' ')

    # RF
    rf = RandomForestClassifier(
        n_estimators=150, class_weight='balanced_subsample', max_depth=15,
        min_samples_leaf=10, random_state=42, n_jobs=-1, verbose=0
    )
    rf.fit(X_train, y_train)
    rf_pred = rf.predict_proba(X_test)[:, 1]
    rf_auc = roc_auc_score(y_test, rf_pred)

    # XGBoost
    pos_weight = (y_train == 0).sum() / max(1, (y_train == 1).sum())
    xgb_model = xgb.XGBClassifier(
        n_estimators=150, scale_pos_weight=pos_weight, max_depth=6,
        learning_rate=0.05, subsample=0.8, random_state=42, n_jobs=-1,
        verbosity=0, use_label_encoder=False, eval_metric='logloss', tree_method='hist'
    )
    xgb_model.fit(X_train, y_train, verbose=False)
    xgb_pred = xgb_model.predict_proba(X_test)[:, 1]
    xgb_auc = roc_auc_score(y_test, xgb_pred)

    print(f"RF={rf_auc:.3f}, XGB={xgb_auc:.3f}")

    loco_results.append({
        'intervention_id': intervention,
        'test_size': len(y_test),
        'test_positives': y_test.sum(),
        'rf_auc_roc': rf_auc,
        'xgb_auc_roc': xgb_auc,
    })

    del X_train, X_test, rf, xgb_model
    gc.collect()

loco_df = pd.DataFrame(loco_results) if loco_results else pd.DataFrame()
if len(loco_df) > 0:
    print(f"\nLOCO: RF={loco_df['rf_auc_roc'].mean():.4f}, XGB={loco_df['xgb_auc_roc'].mean():.4f}")

# ============================================================================
# D. LEAVE-RS-OUT
# ============================================================================
print("\n[4/9] Leave-RS-out validation (top 5 interveners)...")

rs_counts = pd.Series(rs_names).value_counts()
top_rs = rs_counts.head(5).index.values
print(f"  Top 5 interveners: {rs_counts.head(5).values}")

leave_rs_results = []

for rs in top_rs:
    train_mask = rs_names != rs
    test_mask = rs_names == rs

    X_train, X_test = X[train_mask], X[test_mask]
    y_train, y_test = y[train_mask], y[test_mask]

    if y_train.sum() == 0 or y_test.sum() == 0:
        continue

    print(f"  {rs} (test: n={len(y_test)}, pos={y_test.sum()})...", end=' ')

    # RF
    rf = RandomForestClassifier(
        n_estimators=150, class_weight='balanced_subsample', max_depth=15,
        min_samples_leaf=10, random_state=42, n_jobs=-1, verbose=0
    )
    rf.fit(X_train, y_train)
    rf_pred = rf.predict_proba(X_test)[:, 1]
    rf_auc = roc_auc_score(y_test, rf_pred)

    # XGBoost
    pos_weight = (y_train == 0).sum() / max(1, (y_train == 1).sum())
    xgb_model = xgb.XGBClassifier(
        n_estimators=150, scale_pos_weight=pos_weight, max_depth=6,
        learning_rate=0.05, subsample=0.8, random_state=42, n_jobs=-1,
        verbosity=0, use_label_encoder=False, eval_metric='logloss', tree_method='hist'
    )
    xgb_model.fit(X_train, y_train, verbose=False)
    xgb_pred = xgb_model.predict_proba(X_test)[:, 1]
    xgb_auc = roc_auc_score(y_test, xgb_pred)

    print(f"RF={rf_auc:.3f}, XGB={xgb_auc:.3f}")

    leave_rs_results.append({
        'rs': rs,
        'test_size': len(y_test),
        'test_positives': y_test.sum(),
        'rf_auc_roc': rf_auc,
        'xgb_auc_roc': xgb_auc,
    })

    del X_train, X_test, rf, xgb_model
    gc.collect()

leave_rs_df = pd.DataFrame(leave_rs_results) if leave_rs_results else pd.DataFrame()
if len(leave_rs_df) > 0:
    print(f"\nLeave-RS-out: RF={leave_rs_df['rf_auc_roc'].mean():.4f}, XGB={leave_rs_df['xgb_auc_roc'].mean():.4f}")

# ============================================================================
# E. SHAP VALUES (using RandomForest instead)
# ============================================================================
print("\n[5/9] SHAP analysis (using Random Forest)...")

rf_best = RandomForestClassifier(
    n_estimators=150, class_weight='balanced_subsample', max_depth=15,
    min_samples_leaf=10, random_state=42, n_jobs=-1, verbose=0
)
print("  Training best model on full data...")
rf_best.fit(X, y)

# Sample for SHAP
sample_size = min(5000, len(X))
pos_idx = np.where(y == 1)[0]
neg_idx = np.where(y == 0)[0]

np.random.seed(42)
pos_sample = np.random.choice(pos_idx, size=min(len(pos_idx), max(10, sample_size//10)), replace=False)
neg_sample = np.random.choice(neg_idx, size=min(len(neg_idx), sample_size - len(pos_sample)), replace=False)
sample_idx = np.concatenate([pos_sample, neg_sample])

X_sample = X[sample_idx].astype(np.float32)
y_sample = y[sample_idx]

print(f"  Sample: {len(X_sample)} ({y_sample.sum()} positive)")

# SHAP with TreeExplainer (RF)
print("  Computing SHAP values...")
explainer = shap.TreeExplainer(rf_best)
shap_values = explainer.shap_values(X_sample)

# For binary classification, shap_values is a list [negative_class, positive_class]
# We want the positive class
if isinstance(shap_values, list):
    shap_values = shap_values[1]

feature_labels_ru = {
    'LN_mindist': 'Расстояние (ln)',
    'land_contig': 'Контигуальность',
    'cinc_rs': 'CINC интервента',
    'atop_defense': 'Оборонное обязательство',
    'IdealPointDistance': 'Идеальное расстояние',
    'polity2_rs': 'Polity2',
    'h_polcon3_rs': 'Ограничения главы',
    'MMP_rs': 'Множественность партий',
    'Troops_rs': 'Войска интервента',
    'colonial_contiguity': 'Историческая контигуальность',
    'tek_link': 'Технологические связи',
    'regime_distance': 'Расстояние режимов',
    'cinc_ratio': 'Отношение CINC',
}

feature_names_shap = [feature_labels_ru.get(col, col) for col in predictors]

print("  Creating SHAP summary plot...")
plt.figure(figsize=(12, 8))
shap.summary_plot(shap_values, X_sample, feature_names=feature_names_shap,
                  plot_type="beeswarm", show=False, max_display=13)
plt.tight_layout()
plt.savefig(output_dir / "fig_ev_shap_summary.png", dpi=300, bbox_inches='tight')
print(f"    Saved: fig_ev_shap_summary.png")
plt.close()

del explainer, shap_values, X_sample, y_sample
gc.collect()

# ============================================================================
# F. STACKING
# ============================================================================
print("\n[6/9] Ensemble stacking...")

stacking_logit_pred = stacking_logit.predict_proba(stacking_X_test_scaled)[:, 1]
stacking_rf_pred = stacking_rf.predict_proba(stacking_X_test)[:, 1]
stacking_xgb_pred = stacking_xgb.predict_proba(stacking_X_test)[:, 1]

X_stack = np.column_stack([stacking_logit_pred, stacking_rf_pred, stacking_xgb_pred])

meta_learner = LogisticRegression(random_state=42)
meta_learner.fit(X_stack, stacking_y_test)

stacking_pred = meta_learner.predict_proba(X_stack)[:, 1]
stacking_auc = roc_auc_score(stacking_y_test, stacking_pred)
precision, recall, _ = precision_recall_curve(stacking_y_test, stacking_pred)
stacking_pr_auc = auc(recall, precision)

print(f"  Stacking AUC-ROC: {stacking_auc:.4f}")
print(f"  Stacking AUC-PR: {stacking_pr_auc:.4f}")

# ROC curves
fpr_logit, tpr_logit, _ = roc_curve(stacking_y_test, stacking_logit_pred)
fpr_rf, tpr_rf, _ = roc_curve(stacking_y_test, stacking_rf_pred)
fpr_xgb, tpr_xgb, _ = roc_curve(stacking_y_test, stacking_xgb_pred)
fpr_stack, tpr_stack, _ = roc_curve(stacking_y_test, stacking_pred)

roc_logit = auc(fpr_logit, tpr_logit)
roc_rf = auc(fpr_rf, tpr_rf)
roc_xgb = auc(fpr_xgb, tpr_xgb)

stacking_df = pd.DataFrame({
    'model': ['Logistic Regression', 'Random Forest', 'XGBoost', 'Stacking'],
    'auc_roc': [roc_logit, roc_rf, roc_xgb, stacking_auc],
})

# ============================================================================
# G. PLOTS
# ============================================================================
print("\n[7/9] Creating visualizations...")

# Temporal
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
ax.plot(temporal_df['test_year'], temporal_df['rf_auc_roc'], 'o-',
        label='RF', linewidth=2, markersize=8, color='#2E86AB')
ax.plot(temporal_df['test_year'], temporal_df['xgb_auc_roc'], 's-',
        label='XGBoost', linewidth=2, markersize=8, color='#A23B72')
ax.plot(temporal_df['test_year'], temporal_df['logit_auc_roc'], '^-',
        label='Logit', linewidth=2, markersize=8, color='#F18F01')
ax.set_xlabel('Test Year', fontsize=11, fontweight='bold')
ax.set_ylabel('AUC-ROC', fontsize=11, fontweight='bold')
ax.set_title('Temporal Holdout: ROC-AUC', fontsize=12, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_ylim([0, 1])

ax = axes[1]
ax.plot(temporal_df['test_year'], temporal_df['rf_auc_pr'], 'o-',
        label='RF', linewidth=2, markersize=8, color='#2E86AB')
ax.plot(temporal_df['test_year'], temporal_df['xgb_auc_pr'], 's-',
        label='XGBoost', linewidth=2, markersize=8, color='#A23B72')
ax.plot(temporal_df['test_year'], temporal_df['logit_auc_pr'], '^-',
        label='Logit', linewidth=2, markersize=8, color='#F18F01')
ax.set_xlabel('Test Year', fontsize=11, fontweight='bold')
ax.set_ylabel('AUC-PR', fontsize=11, fontweight='bold')
ax.set_title('Temporal Holdout: PR-AUC', fontsize=12, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_ylim([0, 1])

plt.tight_layout()
plt.savefig(output_dir / "fig_ev_temporal_ml.png", dpi=300, bbox_inches='tight')
print(f"  Saved: fig_ev_temporal_ml.png")
plt.close()

# LOCO
if len(loco_df) > 0:
    fig, ax = plt.subplots(figsize=(12, 6))
    x_pos = np.arange(len(loco_df))
    width = 0.35
    ax.bar(x_pos - width/2, loco_df['rf_auc_roc'], width, label='RF',
           color='#2E86AB', alpha=0.8)
    ax.bar(x_pos + width/2, loco_df['xgb_auc_roc'], width, label='XGBoost',
           color='#A23B72', alpha=0.8)
    ax.set_xlabel('Intervention', fontsize=11, fontweight='bold')
    ax.set_ylabel('AUC-ROC', fontsize=11, fontweight='bold')
    ax.set_title('LOCO: AUC-ROC by Intervention', fontsize=12, fontweight='bold')
    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(c)[:10] for c in loco_df['intervention_id'].values], rotation=45, ha='right')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim([0, 1])
    plt.tight_layout()
    plt.savefig(output_dir / "fig_ev_loco_distribution.png", dpi=300, bbox_inches='tight')
    print(f"  Saved: fig_ev_loco_distribution.png")
    plt.close()

# Stacking ROC
fig, ax = plt.subplots(figsize=(10, 8))
ax.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Random', alpha=0.5)
ax.plot(fpr_logit, tpr_logit, label=f'Logit (AUC={roc_logit:.3f})',
        linewidth=2.5, color='#F18F01')
ax.plot(fpr_rf, tpr_rf, label=f'RF (AUC={roc_rf:.3f})',
        linewidth=2.5, color='#2E86AB')
ax.plot(fpr_xgb, tpr_xgb, label=f'XGBoost (AUC={roc_xgb:.3f})',
        linewidth=2.5, color='#A23B72')
ax.plot(fpr_stack, tpr_stack, label=f'Stacking (AUC={stacking_auc:.3f})',
        linewidth=3, color='#06A77D', linestyle='--')
ax.set_xlabel('False Positive Rate', fontsize=11, fontweight='bold')
ax.set_ylabel('True Positive Rate', fontsize=11, fontweight='bold')
ax.set_title('Stacking Ensemble: ROC Curves', fontsize=12, fontweight='bold')
ax.legend(loc='lower right', fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(output_dir / "fig_ev_stacking_roc.png", dpi=300, bbox_inches='tight')
print(f"  Saved: fig_ev_stacking_roc.png")
plt.close()

# ============================================================================
# H. SAVE RESULTS
# ============================================================================
print("\n[8/9] Saving results to Excel...")

excel_path = output_dir / "ev_ml_results.xlsx"
with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
    temporal_df.to_excel(writer, sheet_name='temporal_metrics', index=False)
    if len(loco_df) > 0:
        loco_df.to_excel(writer, sheet_name='loco_metrics', index=False)
    if len(leave_rs_df) > 0:
        leave_rs_df.to_excel(writer, sheet_name='leave_rs_metrics', index=False)
    stacking_df.to_excel(writer, sheet_name='stacking', index=False)

print(f"  Saved: ev_ml_results.xlsx")

# ============================================================================
# I. SUMMARY
# ============================================================================
print("\n[9/9] Final Summary")
print("=" * 80)

print("\nA. TEMPORAL HOLDOUT:")
print(f"  Years tested: {sorted(temporal_df['test_year'].values)}")
print(f"  RF AUC-ROC:     {temporal_df['rf_auc_roc'].mean():.4f} ± {temporal_df['rf_auc_roc'].std():.4f}")
print(f"  XGBoost AUC-ROC: {temporal_df['xgb_auc_roc'].mean():.4f} ± {temporal_df['xgb_auc_roc'].std():.4f}")
print(f"  Logit AUC-ROC:   {temporal_df['logit_auc_roc'].mean():.4f} ± {temporal_df['logit_auc_roc'].std():.4f}")

if len(loco_df) > 0:
    print("\nB. LOCO (Leave-Intervention-Out):")
    print(f"  Interventions tested: {len(loco_df)}")
    print(f"  RF AUC-ROC:     {loco_df['rf_auc_roc'].mean():.4f} ± {loco_df['rf_auc_roc'].std():.4f}")
    print(f"  XGBoost AUC-ROC: {loco_df['xgb_auc_roc'].mean():.4f} ± {loco_df['xgb_auc_roc'].std():.4f}")

if len(leave_rs_df) > 0:
    print("\nC. LEAVE-RS-OUT (Top Interveners):")
    print(f"  Interveners tested: {len(leave_rs_df)}")
    print(f"  RF AUC-ROC:     {leave_rs_df['rf_auc_roc'].mean():.4f} ± {leave_rs_df['rf_auc_roc'].std():.4f}")
    print(f"  XGBoost AUC-ROC: {leave_rs_df['xgb_auc_roc'].mean():.4f} ± {leave_rs_df['xgb_auc_roc'].std():.4f}")

print("\nD. STACKING ENSEMBLE:")
print(f"  AUC-ROC: {stacking_auc:.4f}")
print(f"  AUC-PR: {stacking_pr_auc:.4f}")

print("\nE. OUTPUT FILES:")
print(f"  ev_ml_results.xlsx")
print(f"  fig_ev_temporal_ml.png")
print(f"  fig_ev_loco_distribution.png")
print(f"  fig_ev_shap_summary.png (Random Forest-based SHAP)")
print(f"  fig_ev_stacking_roc.png")

print("\n" + "=" * 80)
print("MODULE 12 EXECUTION COMPLETE")
print("=" * 80)
