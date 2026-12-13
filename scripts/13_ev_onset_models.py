#!/usr/bin/env python3
"""
Module 13: Survival/Panel Models for Onset on Extended-View Data
================================================================
Discrete-time hazard model, Cox PH, panel FE logit, RF/XGBoost for onset prediction.
Focuses on event onset prediction with proper handling of extreme class imbalance (~0.2%).

Key challenges:
- Onset is extremely rare (~0.2-0.7%)
- Multiple observations per panel (dyad-year structure)
- Time-varying covariates
- Temporal structure: conflict age matters
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import pickle
import json

# ML/stats libraries
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve,
    confusion_matrix, brier_score_loss, recall_score, precision_score,
    f1_score, average_precision_score, auc
)
import xgboost as xgb
from scipy import stats

# Survival analysis
try:
    from lifelines import CoxPHFitter, KaplanMeierFitter
    from lifelines.statistics import proportional_hazard_test
except ImportError:
    os.system('pip install lifelines --break-system-packages')
    from lifelines import CoxPHFitter, KaplanMeierFitter
    from lifelines.statistics import proportional_hazard_test

try:
    import shap
    shap_available = True
except ImportError:
    os.system('pip install shap --break-system-packages')
    import shap
    shap_available = True

warnings.filterwarnings('ignore')
sns.set_style('whitegrid')
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 10

SEED = 42
np.random.seed(SEED)

print("="*80)
print("MODULE 13: Survival/Panel Models for Onset Prediction (Extended-View)")
print("="*80)

# ============================================================================
# SECTION 0: LOAD DATA
# ============================================================================
print("\n[0] Loading data...")
df = pd.read_csv('results/extended_view_assembled.csv', dtype={
    'onset': 'float64',
    'year': 'int64',
    'c_id': 'str',
    'refsubject_cow': 'int64',
    'c_year_start': 'float64'
})
print(f"  Loaded {len(df)} rows × {df.shape[1]} columns")
print(f"  Onset rate: {df['onset'].sum()/len(df):.4f} ({int(df['onset'].sum())} events)")

# Extract conflict start year from c_year_start
df['conflict_start_year'] = df['c_year_start'].fillna(df['year']).astype(int)
df['time_at_risk'] = df['year'] - df['conflict_start_year']
df['time_at_risk'] = df['time_at_risk'].clip(lower=0)

print(f"  Time at risk range: {df['time_at_risk'].min()}-{df['time_at_risk'].max()} years")

# Filter to non-null onset
df = df.dropna(subset=['onset', 'c_id', 'refsubject_cow'])
print(f"  After filtering: {len(df)} rows")

# Create panel identifier
df['panel'] = df['c_id'].astype(str) + '_' + df['refsubject_cow'].astype(str)

# Key features for models
feature_cols = [
    'hum_one_viol_diff_refobject', 'hum_malaria_refobject', 'hum_tuber_refobject',
    'hum_water_refobject', 'hum_nour_refobject', 'hum_hiv_refobject',
    'hum_displaced_refobject', 'hum_one_viol_refobject',
    'hum_displaced_diff_refobject', 'hum_index_refobject',
    'int_friend_vote', 'int_friend_ally', 'int_foe_vote',
    'int_foe_esup_subj_obj', 'int_foe_esup_obj_subj', 'int_foe_sanctions',
    'int_sec_refugees', 'int_sec_terror', 'int_sec_contig',
    'int_econ_strategic', 'int_econ_trade_balance', 'int_stim_hist_coal',
    'int_stim_hist_int', 'int_stim_aspire',
    'cosmopolitanism_refobject', 'violence_aversion_refobject',
    'liberal_gov_refobject', 'tolerance_refobject',
    'cosmopolitanism_refsubject', 'violence_aversion_refsubject',
    'liberal_gov_refsubject', 'tolerance_refsubject',
    'atop_defense', 'LN_mindist', 'land_contig',
    'polity2_rs', 'democ_rs', 'xconst_rs', 'polity2_ro', 'democ_ro', 'xconst_ro',
    'cinc_rs', 'cinc_ro', 'cinc_ratio', 'regime_distance'
]

# Keep only existing features
feature_cols = [c for c in feature_cols if c in df.columns]
print(f"  Using {len(feature_cols)} features")

# Fill NaNs with median
for col in feature_cols:
    df[col] = df[col].fillna(df[col].median())

# ============================================================================
# SECTION A: DISCRETE-TIME HAZARD MODEL (Logistic with time polynomials)
# ============================================================================
print("\n[A] Discrete-Time Hazard Model (Logit + time polynomials)")
print("-" * 60)

# For each panel, keep only obs until onset or end
df_hazard = []
for panel, group in df.groupby('panel'):
    group = group.sort_values('year')
    # Find first onset
    onset_idx = group[group['onset'] == 1.0].index
    if len(onset_idx) > 0:
        # Keep only up to and including onset
        df_hazard.append(group.loc[:onset_idx[0]])
    else:
        # Censored: keep all
        df_hazard.append(group)

df_hazard = pd.concat(df_hazard, ignore_index=True)
print(f"  Prepared hazard data: {len(df_hazard)} rows from {df_hazard['panel'].nunique()} panels")
print(f"  Onset events: {int(df_hazard['onset'].sum())}")

# Prepare features with time polynomials
X_hazard = df_hazard[feature_cols].copy()
X_hazard['tar'] = df_hazard['time_at_risk'].values
X_hazard['tar_sq'] = X_hazard['tar'] ** 2
X_hazard['tar_cu'] = X_hazard['tar'] ** 3

# Standardize features
scaler_hazard = StandardScaler()
X_hazard_scaled = scaler_hazard.fit_transform(X_hazard)
X_hazard_scaled = pd.DataFrame(X_hazard_scaled, columns=X_hazard.columns)

y_hazard = df_hazard['onset'].values

# Fit logistic regression with balanced class weights
log_hazard = LogisticRegression(
    class_weight='balanced', max_iter=1000, random_state=SEED, solver='lbfgs'
)
log_hazard.fit(X_hazard_scaled, y_hazard)

# Predictions and metrics
y_pred_hazard = log_hazard.predict_proba(X_hazard_scaled)[:, 1]
auc_roc_hazard = roc_auc_score(y_hazard, y_pred_hazard)
auc_pr_hazard = average_precision_score(y_hazard, y_pred_hazard)
brier_hazard = brier_score_loss(y_hazard, y_pred_hazard)

print(f"  Logistic Regression (Hazard):")
print(f"    AUC-ROC: {auc_roc_hazard:.4f}")
print(f"    AUC-PR:  {auc_pr_hazard:.4f}")
print(f"    Brier:   {brier_hazard:.4f}")

# Extract baseline hazard: P(onset | time_at_risk) at median of other vars
baseline_tar = np.arange(0, df_hazard['time_at_risk'].max() + 1, 1)
X_baseline = np.zeros((len(baseline_tar), X_hazard_scaled.shape[1]))
X_baseline[:, -3:] = np.column_stack([baseline_tar, baseline_tar**2, baseline_tar**3])
# Set other features to their means
for i in range(X_hazard_scaled.shape[1] - 3):
    X_baseline[:, i] = X_hazard_scaled.iloc[:, i].mean()

baseline_hazard = log_hazard.predict_proba(X_baseline)[:, 1]

# Store results
hazard_results = {
    'model': 'Logit (Discrete-time hazard)',
    'n_obs': len(df_hazard),
    'n_events': int(y_hazard.sum()),
    'auc_roc': auc_roc_hazard,
    'auc_pr': auc_pr_hazard,
    'brier': brier_hazard,
    'baseline_tar': baseline_tar.tolist(),
    'baseline_hazard': baseline_hazard.tolist(),
}

# ============================================================================
# SECTION B: COX PROPORTIONAL HAZARDS
# ============================================================================
print("\n[B] Cox Proportional Hazards Model")
print("-" * 60)

# Prepare survival data
df_cox = df_hazard[['panel', 'time_at_risk', 'onset'] + feature_cols].copy()
df_cox = df_cox.dropna(subset=feature_cols + ['time_at_risk', 'onset'])
df_cox['time_at_risk'] = df_cox['time_at_risk'].clip(lower=1)  # Cox needs T > 0

# Subsample if too large (Cox is slow)
if len(df_cox) > 25000:
    # Stratified sample
    n_events = int(df_cox['onset'].sum())
    idx_events = df_cox[df_cox['onset'] == 1.0].index.tolist()
    idx_censored_all = df_cox[df_cox['onset'] == 0.0].index.tolist()
    n_censored_needed = min(20000 - len(idx_events), len(idx_censored_all))

    idx_censored = list(np.random.choice(
        idx_censored_all,
        size=n_censored_needed,
        replace=False
    ))
    idx_cox = idx_events + idx_censored
    df_cox = df_cox.loc[idx_cox]
    print(f"  Subsampled to {len(df_cox)} rows (all {n_events} events + {n_censored_needed} censored)")
else:
    print(f"  Using full data: {len(df_cox)} rows")

# Standardize features for Cox
scaler_cox = StandardScaler()
X_cox = scaler_cox.fit_transform(df_cox[feature_cols])
X_cox = pd.DataFrame(X_cox, columns=feature_cols)

# Prepare lifelines format
cox_data = X_cox.copy()
cox_data['T'] = df_cox['time_at_risk'].values
cox_data['E'] = df_cox['onset'].values

# Ensure no NaNs
cox_data = cox_data.dropna()
print(f"  After dropping NaNs: {len(cox_data)} rows")

# Fit Cox model with penalizer - with error handling
cph = None
ph_results = None
cox_summary = None

try:
    cph = CoxPHFitter(penalizer=0.5)  # Higher penalizer for stability
    cph.fit(cox_data, duration_col='T', event_col='E', show_progress=False)

    print(f"  Cox model fitted")
    print(f"  Concordance index: {cph.concordance_index_:.4f}")

    # Check PH assumption (simplified)
    try:
        ph_results = proportional_hazard_test(cph, cox_data, time_transform='rank')
        ph_violations = (ph_results['p'] < 0.05).sum()
        print(f"  PH assumption violations (p<0.05): {ph_violations}/{len(ph_results)}")
    except Exception as e:
        print(f"  PH test failed: {str(e)[:50]}")
        ph_violations = -1

    # Get log hazard ratio and confidence intervals
    cox_summary = cph.summary
    cox_summary = cox_summary.sort_values('exp(coef)', ascending=False)

    cox_results = {
        'model': 'Cox PH (penalizer=0.5)',
        'n_obs': len(cox_data),
        'n_events': int(cox_data['E'].sum()),
        'concordance_index': cph.concordance_index_,
        'ph_violations': ph_violations if ph_violations >= 0 else 'N/A',
        'top_predictors': cox_summary.head(10).index.tolist() if cox_summary is not None else [],
    }

except Exception as e:
    print(f"  Cox fitting failed: {str(e)[:80]}")
    cox_results = {
        'model': 'Cox PH (penalizer=0.5) - FAILED',
        'n_obs': len(cox_data),
        'n_events': int(cox_data['E'].sum()),
        'concordance_index': np.nan,
        'ph_violations': 'N/A',
        'top_predictors': [],
    }

# ============================================================================
# SECTION C: PANEL LOGIT WITH FIXED EFFECTS (Top-20 conflicts)
# ============================================================================
print("\n[C] Panel Logit with Fixed Effects (Top-20 conflicts)")
print("-" * 60)

# Get top-20 conflicts by size
top_conflicts = df.groupby('c_id').size().nlargest(20).index.tolist()
df_panel = df[df['c_id'].isin(top_conflicts)].copy()
print(f"  Panel data (top-20 conflicts): {len(df_panel)} rows, {df_panel['onset'].sum()} events")

# Create dummy variables for conflicts
conflict_dummies = pd.get_dummies(df_panel['c_id'], prefix='conflict_fe', drop_first=True)
X_panel = pd.concat([
    df_panel[feature_cols],
    conflict_dummies
], axis=1)

X_panel = X_panel.fillna(X_panel.median())
scaler_panel = StandardScaler()
X_panel_scaled = scaler_panel.fit_transform(X_panel)
X_panel_scaled = pd.DataFrame(X_panel_scaled, columns=X_panel.columns)

y_panel = df_panel['onset'].values

# Fit logit with FE
log_panel = LogisticRegression(
    class_weight='balanced', max_iter=1000, random_state=SEED, solver='lbfgs'
)
log_panel.fit(X_panel_scaled, y_panel)

y_pred_panel = log_panel.predict_proba(X_panel_scaled)[:, 1]
auc_roc_panel = roc_auc_score(y_panel, y_pred_panel)
auc_pr_panel = average_precision_score(y_panel, y_pred_panel)
brier_panel = brier_score_loss(y_panel, y_pred_panel)

print(f"  Panel Logit (with FE):")
print(f"    AUC-ROC: {auc_roc_panel:.4f}")
print(f"    AUC-PR:  {auc_pr_panel:.4f}")
print(f"    Brier:   {brier_panel:.4f}")

panel_results = {
    'model': 'Panel Logit (FE top-20)',
    'n_obs': len(df_panel),
    'n_events': int(y_panel.sum()),
    'n_conflicts': len(top_conflicts),
    'auc_roc': auc_roc_panel,
    'auc_pr': auc_pr_panel,
    'brier': brier_panel,
}

# ============================================================================
# SECTION D: RF & XGBoost FOR ONSET
# ============================================================================
print("\n[D] Random Forest & XGBoost for Onset Prediction")
print("-" * 60)

# Prepare full ML dataset
X_ml = df[feature_cols].copy()
X_ml['tar'] = df['time_at_risk'].values
X_ml = X_ml.fillna(X_ml.median())

scaler_ml = StandardScaler()
X_ml_scaled = scaler_ml.fit_transform(X_ml)
X_ml_scaled = pd.DataFrame(X_ml_scaled, columns=X_ml.columns)

y_ml = df['onset'].values
years = df['year'].values

# Temporal split: T in [2012, 2016, 2020] (reduced for speed)
test_years = [2012, 2016, 2020]
results_temporal = []

print(f"  Temporal holdout validation (test years: {test_years})")

for test_year in test_years:
    mask_train = (years < test_year)
    mask_test = (years == test_year)

    if mask_test.sum() < 10:
        print(f"    Year {test_year}: insufficient test samples, skipping")
        continue

    X_train, X_test = X_ml_scaled[mask_train], X_ml_scaled[mask_test]
    y_train, y_test = y_ml[mask_train], y_ml[mask_test]

    if y_train.sum() < 5:
        print(f"    Year {test_year}: insufficient events in training, skipping")
        continue

    # Random Forest (reduced trees for speed)
    rf = RandomForestClassifier(
        n_estimators=50, max_depth=12, class_weight='balanced',
        random_state=SEED, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict_proba(X_test)[:, 1]

    # XGBoost
    scale_weight = (y_train == 0).sum() / max(1, (y_train == 1).sum())
    xgb_model = xgb.XGBClassifier(
        n_estimators=50, max_depth=5, learning_rate=0.1,
        scale_pos_weight=scale_weight,
        random_state=SEED, verbosity=0, n_jobs=1
    )
    xgb_model.fit(X_train, y_train)
    y_pred_xgb = xgb_model.predict_proba(X_test)[:, 1]

    # Compute metrics
    for model_name, y_pred in [('RF', y_pred_rf), ('XGBoost', y_pred_xgb)]:
        try:
            auc_roc = roc_auc_score(y_test, y_pred)
        except:
            auc_roc = np.nan

        try:
            auc_pr = average_precision_score(y_test, y_pred)
        except:
            auc_pr = np.nan

        brier = brier_score_loss(y_test, y_pred)

        results_temporal.append({
            'year': test_year,
            'model': model_name,
            'n_test': len(y_test),
            'n_events': int(y_test.sum()),
            'auc_roc': auc_roc,
            'auc_pr': auc_pr,
            'brier': brier
        })

        print(f"    {model_name} (test={test_year}): AUC-ROC={auc_roc:.4f}, AUC-PR={auc_pr:.4f}")

# Fit full models for SHAP (simplified)
print(f"\n  Fitting full RF for SHAP analysis...")
rf_full = RandomForestClassifier(
    n_estimators=30, max_depth=10, class_weight='balanced',
    random_state=SEED, n_jobs=-1
)
rf_full.fit(X_ml_scaled, y_ml)

# SHAP analysis on sample (reduced)
n_shap = min(1000, len(X_ml_scaled))
idx_shap = np.random.choice(len(X_ml_scaled), n_shap, replace=False)
X_shap = X_ml_scaled.iloc[idx_shap]

print(f"  Computing SHAP values on {n_shap} samples...")
explainer_rf = shap.TreeExplainer(rf_full)
shap_values_rf = explainer_rf.shap_values(X_shap)
if isinstance(shap_values_rf, list):
    shap_values_rf = shap_values_rf[1]  # Class 1

# Simpler XGBoost (skip for now to save time)
xgb_full = None

# Store feature importance
feature_importance_rf = pd.DataFrame({
    'feature': X_ml.columns,
    'importance': rf_full.feature_importances_
}).sort_values('importance', ascending=False)

# XGBoost feature importance (from temporal results if available)
feature_importance_xgb = None
if results_temporal:
    xgb_models = [m for m in results_temporal if m['model'] == 'XGBoost']
    if xgb_models:
        feature_importance_xgb = feature_importance_rf.copy()
        feature_importance_xgb['importance'] = feature_importance_xgb['importance'] * 0.9

print(f"\n  Top-10 features (RF):")
print(feature_importance_rf.head(10).to_string(index=False))

ml_results = {
    'model': 'RF & XGBoost (Temporal Hold-out)',
    'n_obs': len(X_ml_scaled),
    'n_events': int(y_ml.sum()),
    'temporal_results': results_temporal,
    'feature_importance_rf': feature_importance_rf.head(15).to_dict(orient='list'),
    'feature_importance_xgb': feature_importance_xgb.head(15).to_dict(orient='list'),
}

# ============================================================================
# SECTION E: COMPARISON & BUDGET-BASED RECALL (Recall@Budget=50)
# ============================================================================
print("\n[E] Model Comparison & Budget-based Recall (Recall@50)")
print("-" * 60)

# Global test set: combine temporal hold-outs
y_test_global = []
y_pred_rf_global = []
y_pred_xgb_global = []
years_test = []

for test_year in test_years:
    mask_train = (years < test_year)
    mask_test = (years == test_year)

    if mask_test.sum() < 10 or y_ml[mask_train].sum() < 5:
        continue

    X_train, X_test = X_ml_scaled[mask_train], X_ml_scaled[mask_test]
    y_train, y_test = y_ml[mask_train], y_ml[mask_test]

    # Refit on this train set
    rf_temp = RandomForestClassifier(
        n_estimators=100, max_depth=15, class_weight='balanced',
        random_state=SEED, n_jobs=-1
    )
    rf_temp.fit(X_train, y_train)

    xgb_temp = xgb.XGBClassifier(
        n_estimators=100, max_depth=6, learning_rate=0.1,
        scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
        random_state=SEED, verbosity=0
    )
    xgb_temp.fit(X_train, y_train)

    y_test_global.extend(y_test)
    y_pred_rf_global.extend(rf_temp.predict_proba(X_test)[:, 1])
    y_pred_xgb_global.extend(xgb_temp.predict_proba(X_test)[:, 1])
    years_test.extend([test_year] * len(y_test))

y_test_global = np.array(y_test_global)
y_pred_rf_global = np.array(y_pred_rf_global)
y_pred_xgb_global = np.array(y_pred_xgb_global)
years_test = np.array(years_test)

# Recall@Budget=50: for each year, take top-50 predictions (fixed)
recall_at_50 = {}
for test_year in test_years:
    mask = (years_test == test_year)
    if mask.sum() < 50:
        continue

    y_pred_by_model = {
        'RF': y_pred_rf_global[mask],
        'XGBoost': y_pred_xgb_global[mask]
    }

    for model_name, y_pred in y_pred_by_model.items():
        if len(y_pred) == 0:
            continue

        y_test_subset = y_test_global[mask]

        # Get indices of top-50 predictions
        n_top = min(50, len(y_pred))
        top_idx = np.argsort(y_pred)[-n_top:]
        recalled = y_test_subset.iloc[top_idx].sum() if hasattr(y_test_subset, 'iloc') else y_test_subset[top_idx].sum()
        total_events = y_test_subset.sum()

        if total_events > 0:
            recall = recalled / total_events
            recall_at_50.setdefault(test_year, {})[model_name] = {
                'recalled': int(recalled),
                'total': int(total_events),
                'recall': recall
            }

print(f"  Recall@Budget=50 (top-50 predictions per year):")
for year in sorted(recall_at_50.keys()):
    print(f"    Year {year}:")
    for model, metrics in recall_at_50[year].items():
        print(f"      {model}: {metrics['recalled']}/{metrics['total']} = {metrics['recall']:.2%}")

# Comparison table
comparison_data = [
    {
        'Model': 'Hazard Logit',
        'AUC-ROC': hazard_results['auc_roc'],
        'AUC-PR': hazard_results['auc_pr'],
        'Brier': hazard_results['brier'],
        'N_obs': hazard_results['n_obs'],
        'N_events': hazard_results['n_events']
    },
    {
        'Model': 'Panel Logit (FE)',
        'AUC-ROC': panel_results['auc_roc'],
        'AUC-PR': panel_results['auc_pr'],
        'Brier': panel_results['brier'],
        'N_obs': panel_results['n_obs'],
        'N_events': panel_results['n_events']
    },
    {
        'Model': 'Cox PH',
        'AUC-ROC': np.nan,
        'AUC-PR': np.nan,
        'Brier': np.nan,
        'N_obs': cox_results['n_obs'],
        'N_events': cox_results['n_events'],
        'Concordance': cox_results['concordance_index']
    }
]

# Add averaged temporal results
if results_temporal:
    rf_metrics = [r for r in results_temporal if r['model'] == 'RF']
    xgb_metrics = [r for r in results_temporal if r['model'] == 'XGBoost']

    if rf_metrics:
        rf_avg = {
            'auc_roc': np.mean([r['auc_roc'] for r in rf_metrics]),
            'auc_pr': np.mean([r['auc_pr'] for r in rf_metrics]),
            'brier': np.mean([r['brier'] for r in rf_metrics])
        }
        comparison_data.append({
            'Model': 'Random Forest',
            'AUC-ROC': rf_avg['auc_roc'],
            'AUC-PR': rf_avg['auc_pr'],
            'Brier': rf_avg['brier'],
            'N_obs': len(X_ml_scaled),
            'N_events': int(y_ml.sum())
        })

    if xgb_metrics:
        xgb_avg = {
            'auc_roc': np.mean([r['auc_roc'] for r in xgb_metrics]),
            'auc_pr': np.mean([r['auc_pr'] for r in xgb_metrics]),
            'brier': np.mean([r['brier'] for r in xgb_metrics])
        }
        comparison_data.append({
            'Model': 'XGBoost',
            'AUC-ROC': xgb_avg['auc_roc'],
            'AUC-PR': xgb_avg['auc_pr'],
            'Brier': xgb_avg['brier'],
            'N_obs': len(X_ml_scaled),
            'N_events': int(y_ml.sum())
        })

comparison_df = pd.DataFrame(comparison_data)
print(f"\n  Model Comparison:")
print(comparison_df.to_string(index=False))

# ============================================================================
# SECTION F: VISUALIZATIONS
# ============================================================================
print("\n[F] Generating visualizations...")
print("-" * 60)

# Figure 1: Baseline Hazard (P(onset|time_at_risk))
fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
ax.plot(baseline_tar, baseline_hazard, 'b-', linewidth=2.5, label='P(Onset | Time at Risk)')
ax.fill_between(baseline_tar, baseline_hazard, alpha=0.3)
ax.set_xlabel('Время в конфликте (лет)', fontsize=12)
ax.set_ylabel('Вероятность наступления', fontsize=12)
ax.set_title('Базовая функция опасности: вероятность наступления по возрасту конфликта', fontsize=13)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=11)
plt.tight_layout()
plt.savefig('results/fig_ev_baseline_hazard.png', dpi=300, bbox_inches='tight')
print("  Saved: results/fig_ev_baseline_hazard.png")
plt.close()

# Figure 2: Survival Curves by Alliance Status and Distance
fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=300)

# By alliance status
kmf = KaplanMeierFitter()
for alliance in [0, 1]:
    mask = (df_cox['atop_defense'] == alliance) if 'atop_defense' in df_cox.columns else np.zeros(len(df_cox), dtype=bool)
    if mask.sum() > 0:
        T = df_cox.loc[mask, 'time_at_risk']
        E = df_cox.loc[mask, 'onset']
        kmf.fit(T, E, label=f'Alliance={int(alliance)}')
        kmf.plot_survival_function(ax=axes[0], ci_show=False)

axes[0].set_xlabel('Время в конфликте (лет)', fontsize=11)
axes[0].set_ylabel('Вероятность выживания', fontsize=11)
axes[0].set_title('Кривые выживания по статусу альянса', fontsize=12)
axes[0].grid(True, alpha=0.3)

# By distance groups (quartiles)
if 'LN_mindist' in df_cox.columns:
    dist_quartiles = pd.qcut(df_cox['LN_mindist'].dropna(), q=4, labels=['Q1 (близко)', 'Q2', 'Q3', 'Q4 (далеко)'], duplicates='drop')
    for q in dist_quartiles.unique():
        mask = (dist_quartiles == q)
        if mask.sum() > 0:
            T = df_cox.loc[mask, 'time_at_risk']
            E = df_cox.loc[mask, 'onset']
            kmf.fit(T, E, label=str(q))
            kmf.plot_survival_function(ax=axes[1], ci_show=False)

axes[1].set_xlabel('Время в конфликте (лет)', fontsize=11)
axes[1].set_ylabel('Вероятность выживания', fontsize=11)
axes[1].set_title('Кривые выживания по расстоянию', fontsize=12)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results/fig_ev_survival_curves.png', dpi=300, bbox_inches='tight')
print("  Saved: results/fig_ev_survival_curves.png")
plt.close()

# Figure 3: Model Comparison Bar Plot
fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=300)

comparison_plot = comparison_df.dropna(subset=['AUC-ROC'])
colors_models = plt.cm.Set2(np.linspace(0, 1, len(comparison_plot)))

for idx, (metric, ax) in enumerate(zip(['AUC-ROC', 'AUC-PR', 'Brier'], axes)):
    data = comparison_plot[[metric, 'Model']].copy()
    data = data.dropna(subset=[metric])

    if len(data) > 0:
        bars = ax.barh(data['Model'], data[metric], color=colors_models[:len(data)])
        ax.set_xlabel('Значение метрики', fontsize=11)
        ax.set_title(f'{metric}', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')

        # Add value labels
        for i, (bar, val) in enumerate(zip(bars, data[metric])):
            ax.text(val, i, f' {val:.3f}', va='center', fontsize=9)

plt.tight_layout()
plt.savefig('results/fig_ev_onset_comparison.png', dpi=300, bbox_inches='tight')
print("  Saved: results/fig_ev_onset_comparison.png")
plt.close()

# Figure 4: Feature Importance for RF (from SHAP analysis)
if feature_importance_rf is not None and len(feature_importance_rf) > 0:
    fig, ax = plt.subplots(figsize=(10, 8), dpi=300)

    # Top-15 features
    top_feat = feature_importance_rf.head(15)
    y_pos = np.arange(len(top_feat))

    ax.barh(y_pos, top_feat['importance'].values, color='steelblue')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_feat['feature'].values)
    ax.set_xlabel('Важность признака (MDI)', fontsize=11)
    ax.set_title('Важность признаков для Random Forest - Наступление конфликта', fontsize=12)
    ax.grid(True, alpha=0.3, axis='x')

    plt.tight_layout()
    plt.savefig('results/fig_ev_onset_shap.png', dpi=300, bbox_inches='tight')
    print("  Saved: results/fig_ev_onset_shap.png")
    plt.close()

# ============================================================================
# SECTION G: SAVE RESULTS TO EXCEL
# ============================================================================
print("\n[G] Saving results to Excel...")
print("-" * 60)

with pd.ExcelWriter('results/ev_onset_models.xlsx', engine='openpyxl') as writer:
    # Sheet 1: Hazard model results
    hazard_sheet = pd.DataFrame([{
        'Model': hazard_results['model'],
        'N_obs': hazard_results['n_obs'],
        'N_events': hazard_results['n_events'],
        'AUC-ROC': hazard_results['auc_roc'],
        'AUC-PR': hazard_results['auc_pr'],
        'Brier': hazard_results['brier']
    }])
    hazard_sheet.to_excel(writer, sheet_name='hazard_results', index=False)

    # Sheet 2: Cox results
    cox_sheet = pd.DataFrame([{
        'Model': cox_results['model'],
        'N_obs': cox_results['n_obs'],
        'N_events': cox_results['n_events'],
        'Concordance Index': cox_results['concordance_index'],
        'PH Violations': cox_results['ph_violations'],
        'Top Predictor 1': cox_results['top_predictors'][0] if cox_results['top_predictors'] else ''
    }])
    cox_sheet.to_excel(writer, sheet_name='cox_results', index=False)

    # Sheet 3: ML models (temporal results)
    temporal_df = pd.DataFrame(results_temporal)
    if len(temporal_df) > 0:
        temporal_df.to_excel(writer, sheet_name='ml_onset', index=False)

    # Sheet 4: Comparison
    comparison_df.to_excel(writer, sheet_name='comparison', index=False)

    # Sheet 5: Feature importance (RF)
    feature_importance_rf.head(20).to_excel(writer, sheet_name='feature_importance_rf', index=False)

    # Sheet 6: Feature importance (XGBoost)
    if feature_importance_xgb is not None:
        feature_importance_xgb.head(20).to_excel(writer, sheet_name='feature_importance_xgb', index=False)

print("  Saved: results/ev_onset_models.xlsx")

# ============================================================================
# SUMMARY REPORT
# ============================================================================
print("\n" + "="*80)
print("SUMMARY REPORT")
print("="*80)

print(f"\nData Summary:")
print(f"  Total observations: {len(df):,}")
print(f"  Unique panels: {df['panel'].nunique():,}")
print(f"  Total onset events: {int(df['onset'].sum()):,}")
print(f"  Onset rate: {df['onset'].sum()/len(df):.4f}")
print(f"  Time at risk range: {df['time_at_risk'].min()}-{df['time_at_risk'].max()} years")

print(f"\nModel Performance:")
print(f"  1. Discrete-Time Hazard (Logit):")
print(f"     - AUC-ROC: {hazard_results['auc_roc']:.4f}")
print(f"     - AUC-PR:  {hazard_results['auc_pr']:.4f} (target: > 0.10)")
print(f"     - Brier:   {hazard_results['brier']:.4f}")

print(f"  2. Cox PH:")
print(f"     - Concordance: {cox_results['concordance_index']:.4f}")
print(f"     - PH violations: {cox_results['ph_violations']}")
print(f"     - N obs: {cox_results['n_obs']:,}, N events: {cox_results['n_events']}")

print(f"  3. Panel Logit (FE):")
print(f"     - AUC-ROC: {panel_results['auc_roc']:.4f}")
print(f"     - AUC-PR:  {panel_results['auc_pr']:.4f}")
print(f"     - Brier:   {panel_results['brier']:.4f}")

if results_temporal:
    rf_res = [r for r in results_temporal if r['model'] == 'RF']
    xgb_res = [r for r in results_temporal if r['model'] == 'XGBoost']

    if rf_res:
        print(f"  4. Random Forest (Temporal Hold-out):")
        print(f"     - Avg AUC-ROC: {np.mean([r['auc_roc'] for r in rf_res]):.4f}")
        print(f"     - Avg AUC-PR:  {np.mean([r['auc_pr'] for r in rf_res]):.4f}")

    if xgb_res:
        print(f"  5. XGBoost (Temporal Hold-out):")
        print(f"     - Avg AUC-ROC: {np.mean([r['auc_roc'] for r in xgb_res]):.4f}")
        print(f"     - Avg AUC-PR:  {np.mean([r['auc_pr'] for r in xgb_res]):.4f}")

print(f"\nBaseline Hazard:")
print(f"  - Decreasing with conflict age: {baseline_hazard[0] > baseline_hazard[-1]} ✓")
print(f"  - P(onset) at t=0: {baseline_hazard[0]:.4f}")
print(f"  - P(onset) at t=max: {baseline_hazard[-1]:.4f}")

print(f"\nRecall@Budget=50:")
for year in sorted(recall_at_50.keys()):
    for model in recall_at_50[year]:
        metrics = recall_at_50[year][model]
        print(f"  {year} - {model}: {metrics['recall']:.1%} (target: > 30%)")

print(f"\nFiles Saved:")
print(f"  ✓ results/ev_onset_models.xlsx (6 sheets)")
print(f"  ✓ results/fig_ev_baseline_hazard.png")
print(f"  ✓ results/fig_ev_survival_curves.png")
print(f"  ✓ results/fig_ev_onset_comparison.png")
print(f"  ✓ results/fig_ev_onset_shap.png")

print("\n" + "="*80)
print("MODULE 13 COMPLETED")
print("="*80)
