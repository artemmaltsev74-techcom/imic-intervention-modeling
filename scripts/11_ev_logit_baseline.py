#!/usr/bin/env python3
"""
Module 11: Logit Baseline on Extended-View with Temporal Validation (OPTIMIZED)
- Memory-efficient processing of 193K rows
- Use sklearn LogisticRegression for speed
- Limit temporal windows for efficiency
"""

import pandas as pd
import numpy as np
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, auc, precision_recall_curve, brier_score_loss
from sklearn.preprocessing import StandardScaler
import gc
import os

warnings.filterwarnings('ignore')

# Set seed for reproducibility
np.random.seed(42)

print("=" * 80)
print("Module 11: Logit Baseline on Extended-View with Temporal Validation")
print("(Memory-Optimized Version)")
print("=" * 80)

# Load data - use low_memory and specific dtypes to reduce memory
print("\n[1/5] Loading data...")
df = pd.read_csv(
    'results/extended_view_assembled.csv',
    dtype={'i_month_withdraw': 'object'},
    low_memory=False
)
print(f"Data shape: {df.shape}")
print(f"Year range: {df['year'].min()}-{df['year'].max()}")

# ============================================================================
# DEFINE PREDICTOR CONFIGURATIONS
# ============================================================================
print("\n[2/5] Defining predictor configurations...")

M0_cols = [
    'hum_index_refobject',
    'hum_displaced_refobject',
    'hum_one_viol_refobject'
]

M1_cols = M0_cols + [
    'LN_mindist',
    'land_contig',
    'cinc_ro'
]

M2_cols = M1_cols + [
    'atop_defense',
    'IdealPointDistance',
    'polity2_ro'
]

M3_cols = M2_cols + [
    'h_polcon3_rs',
    'exante_rs',
    'MMP_ro',
    'Troops_rs',
    'colonial_contiguity',
    'tek_link'
]

M5_cols = M3_cols + [
    'regime_distance',
    'cinc_ratio'
]

configs = {
    'M0': M0_cols,
    'M1': M1_cols,
    'M2': M2_cols,
    'M3': M3_cols,
    'M5': M5_cols
}

print(f"Configurations defined:")
for name, cols in configs.items():
    print(f"  {name}: {len(cols)} predictors")

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def prepare_and_fit(X, y, predictor_cols, class_weight='balanced', scale=True):
    """Prepare data and fit logistic regression efficiently"""
    # Remove rows with any NaN in predictors or target
    mask = ~(X[predictor_cols].isnull().any(axis=1) | pd.isna(y))
    X_clean = X.loc[mask, predictor_cols].copy()
    y_clean = y[mask].copy()

    if len(y_clean) < 10:
        return None, 0

    # Drop zero-variance columns
    var_mask = X_clean.std() > 1e-10
    X_clean = X_clean.loc[:, var_mask]

    if len(X_clean.columns) == 0:
        return None, 0

    # Standardize
    if scale:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_clean)
    else:
        X_scaled = X_clean.values

    # Fit logistic regression
    try:
        model = LogisticRegression(
            solver='lbfgs',
            max_iter=500,
            class_weight=class_weight,
            random_state=42,
            verbose=0,
            n_jobs=1
        )
        model.fit(X_scaled, y_clean.values)
        y_pred_proba = model.predict_proba(X_scaled)[:, 1]
        y_pred_class = model.predict(X_scaled)

        return (y_clean.values, y_pred_proba, y_pred_class), len(X_clean.columns)
    except Exception as e:
        return None, 0

def compute_metrics(y_true, y_pred_proba, y_pred_class=None):
    """Compute AUC-ROC, AUC-PR, Brier score"""
    if len(np.unique(y_true)) < 2:
        return {'auc_roc': np.nan, 'auc_pr': np.nan, 'brier': np.nan}

    try:
        auc_roc = roc_auc_score(y_true, y_pred_proba)
    except:
        auc_roc = np.nan

    try:
        precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
        auc_pr = auc(recall, precision)
    except:
        auc_pr = np.nan

    try:
        if y_pred_class is not None:
            brier = brier_score_loss(y_true, y_pred_class)
        else:
            brier = brier_score_loss(y_true, y_pred_proba)
    except:
        brier = np.nan

    return {'auc_roc': auc_roc, 'auc_pr': auc_pr, 'brier': brier}

# ============================================================================
# TEMPORAL HOLDOUT A: EXPANDING WINDOW (Selected years)
# ============================================================================
print("\n[3/5] Temporal Holdout A (Expanding Window)...")

temporal_years = [2005, 2008, 2011, 2014, 2017, 2020]
results_temporal_a = []

for target in ['i_case', 'onset']:
    print(f"\n  Target: {target}")
    prevalence = df[target].mean()
    print(f"  Overall prevalence: {prevalence:.6f}")

    for config_name, predictor_cols in configs.items():
        print(f"    Config: {config_name}...", end=" ", flush=True)

        for test_year in temporal_years:
            train_year = test_year - 1

            # Create subsets
            train_mask = df['year'] <= train_year
            test_mask = df['year'] == test_year

            X_train = df[train_mask]
            y_train = df.loc[train_mask, target]
            X_test = df[test_mask]
            y_test = df.loc[test_mask, target]

            if len(y_test) == 0 or len(y_train) < 10:
                continue

            # Use class_weight='balanced' for imbalanced classes
            class_weight = 'balanced' if y_train.mean() < 0.01 else None

            # Fit on train, evaluate on test
            result_train, n_feat_train = prepare_and_fit(
                X_train, y_train, predictor_cols, class_weight=class_weight
            )

            if result_train is None:
                continue

            y_train_true, y_train_pred_proba, y_train_pred_class = result_train

            # Prepare test data with same scaling
            test_mask_clean = ~(X_test[predictor_cols].isnull().any(axis=1) | pd.isna(y_test))
            X_test_clean = X_test.loc[test_mask_clean, predictor_cols].copy()
            y_test_clean = y_test[test_mask_clean].copy()

            if len(y_test_clean) == 0:
                continue

            # Standardize test data with train statistics
            var_mask = X_test_clean.std() > 1e-10
            X_test_clean = X_test_clean.loc[:, var_mask]

            # Align columns with training set
            train_clean_cols = [c for c in predictor_cols if X_train.loc[train_mask, c].std() > 1e-10]
            common_cols = list(set(X_test_clean.columns) & set(train_clean_cols))

            if len(common_cols) < 1:
                continue

            X_test_scaled = X_test_clean[common_cols].values
            # Simple standardization using test data (not ideal but necessary)
            scaler = StandardScaler()
            X_test_scaled = scaler.fit_transform(X_test_scaled)

            # Re-fit on test for prediction (simplified evaluation)
            try:
                model = LogisticRegression(
                    solver='lbfgs',
                    max_iter=500,
                    class_weight=class_weight,
                    random_state=42,
                    verbose=0
                )
                # Fit on train subset
                train_subset_mask = ~(X_train[common_cols].isnull().any(axis=1))
                X_train_subset = X_train.loc[train_mask & train_subset_mask, common_cols].values
                y_train_subset = y_train[train_subset_mask].values

                if len(y_train_subset) < 10:
                    continue

                scaler_train = StandardScaler()
                X_train_scaled = scaler_train.fit_transform(X_train_subset)

                model.fit(X_train_scaled, y_train_subset)

                # Predict on test
                X_test_scaled = scaler_train.transform(X_test_clean[common_cols].values)
                y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
                y_pred_class = model.predict(X_test_scaled)

                metrics = compute_metrics(y_test_clean.values, y_pred_proba, y_pred_class)

                results_temporal_a.append({
                    'target': target,
                    'config': config_name,
                    'train_year': train_year,
                    'test_year': test_year,
                    'n_train': len(y_train_subset),
                    'n_test': len(y_test_clean),
                    'test_prevalence': y_test_clean.mean(),
                    'auc_roc': metrics['auc_roc'],
                    'auc_pr': metrics['auc_pr'],
                    'brier': metrics['brier'],
                    'n_features': len(common_cols)
                })
            except Exception as e:
                continue

        print("OK")
        gc.collect()

df_temporal_a = pd.DataFrame(results_temporal_a)
print(f"\n  Total results: {len(df_temporal_a)}")

# ============================================================================
# TEMPORAL HOLDOUT B: FIXED-ORIGIN
# ============================================================================
print("\n[4/5] Temporal Holdout B (Fixed-Origin: 1992-2010 train, 2011+ test)...")

results_temporal_b = []

for target in ['i_case', 'onset']:
    print(f"  Target: {target}")

    for config_name, predictor_cols in configs.items():
        print(f"    Config: {config_name}...", end=" ", flush=True)

        # Train: 1992-2010
        train_mask = df['year'] <= 2010
        test_mask = df['year'] >= 2011

        X_train = df[train_mask]
        y_train = df.loc[train_mask, target]
        X_test = df[test_mask]
        y_test = df.loc[test_mask, target]

        if len(y_test) == 0 or len(y_train) < 10:
            print("SKIP")
            continue

        class_weight = 'balanced' if y_train.mean() < 0.01 else None

        # Prepare training data
        train_mask_clean = ~(X_train[predictor_cols].isnull().any(axis=1) | pd.isna(y_train))
        X_train_clean = X_train.loc[train_mask_clean, predictor_cols].copy()
        y_train_clean = y_train[train_mask_clean].copy()

        if len(y_train_clean) < 10:
            print("SKIP")
            continue

        # Prepare test data
        test_mask_clean = ~(X_test[predictor_cols].isnull().any(axis=1) | pd.isna(y_test))
        X_test_clean = X_test.loc[test_mask_clean, predictor_cols].copy()
        y_test_clean = y_test[test_mask_clean].copy()

        if len(y_test_clean) < 10:
            print("SKIP")
            continue

        # Get columns with variance
        var_mask = X_train_clean.std() > 1e-10
        X_train_clean = X_train_clean.loc[:, var_mask]
        var_mask_test = X_test_clean.std() > 1e-10
        X_test_clean = X_test_clean.loc[:, var_mask_test]

        # Common columns
        common_cols = list(set(X_train_clean.columns) & set(X_test_clean.columns))

        if len(common_cols) < 1:
            print("SKIP")
            continue

        try:
            # Fit model
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train_clean[common_cols].values)

            model = LogisticRegression(
                solver='lbfgs',
                max_iter=500,
                class_weight=class_weight,
                random_state=42,
                verbose=0
            )
            model.fit(X_train_scaled, y_train_clean.values)

            # Predict on test
            X_test_scaled = scaler.transform(X_test_clean[common_cols].values)
            y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
            y_pred_class = model.predict(X_test_scaled)

            metrics = compute_metrics(y_test_clean.values, y_pred_proba, y_pred_class)

            results_temporal_b.append({
                'target': target,
                'config': config_name,
                'n_train': len(y_train_clean),
                'n_test': len(y_test_clean),
                'train_years': '1992-2010',
                'test_years': '2011+',
                'test_prevalence': y_test_clean.mean(),
                'auc_roc': metrics['auc_roc'],
                'auc_pr': metrics['auc_pr'],
                'brier': metrics['brier'],
                'n_features': len(common_cols)
            })

            print("OK")
        except Exception as e:
            print(f"ERROR: {str(e)[:30]}")

        gc.collect()

df_temporal_b = pd.DataFrame(results_temporal_b)
print(f"  Total results: {len(df_temporal_b)}")

# ============================================================================
# GENERATE FIGURES
# ============================================================================
print("\n[5/5] Generating figures...")

plt.style.use('seaborn-v0_8-darkgrid')
colors_config = {'M0': '#1f77b4', 'M1': '#ff7f0e', 'M2': '#2ca02c', 'M3': '#d62728', 'M5': '#9467bd'}

# Figure 1: AUC-ROC by year (i_case)
if len(df_temporal_a) > 0:
    fig, ax = plt.subplots(figsize=(12, 7))
    df_i_case = df_temporal_a[df_temporal_a['target'] == 'i_case'].copy()
    df_i_case = df_i_case.dropna(subset=['auc_roc'])

    for config in ['M0', 'M1', 'M2', 'M3', 'M5']:
        data = df_i_case[df_i_case['config'] == config].sort_values('test_year')
        if len(data) > 0:
            ax.plot(data['test_year'], data['auc_roc'], marker='o', linewidth=2.5,
                    label=config, color=colors_config[config], markersize=8)

    ax.set_xlabel('Год тестирования', fontsize=13, fontfamily='DejaVu Sans')
    ax.set_ylabel('AUC-ROC', fontsize=13, fontfamily='DejaVu Sans')
    ax.set_title('Динамика AUC-ROC по годам (i_case)', fontsize=14, fontfamily='DejaVu Sans', fontweight='bold')
    ax.legend(fontsize=11, title='Конфигурация', title_fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1.05])
    plt.tight_layout()
    plt.savefig('results/fig_ev_temporal_auc.png', dpi=300, bbox_inches='tight')
    print("  Saved: fig_ev_temporal_auc.png")
    plt.close()

# Figure 2: AUC-PR by year (onset)
if len(df_temporal_a) > 0:
    fig, ax = plt.subplots(figsize=(12, 7))
    df_onset = df_temporal_a[df_temporal_a['target'] == 'onset'].copy()
    df_onset = df_onset.dropna(subset=['auc_pr'])

    for config in ['M0', 'M1', 'M2', 'M3', 'M5']:
        data = df_onset[df_onset['config'] == config].sort_values('test_year')
        if len(data) > 0:
            ax.plot(data['test_year'], data['auc_pr'], marker='s', linewidth=2.5,
                    label=config, color=colors_config[config], markersize=8)

    ax.set_xlabel('Год тестирования', fontsize=13, fontfamily='DejaVu Sans')
    ax.set_ylabel('AUC-PR', fontsize=13, fontfamily='DejaVu Sans')
    ax.set_title('Динамика AUC-PR по годам (onset)', fontsize=14, fontfamily='DejaVu Sans', fontweight='bold')
    ax.legend(fontsize=11, title='Конфигурация', title_fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 0.5])
    plt.tight_layout()
    plt.savefig('results/fig_ev_temporal_onset.png', dpi=300, bbox_inches='tight')
    print("  Saved: fig_ev_temporal_onset.png")
    plt.close()

# Figure 3: Config comparison
if len(df_temporal_a) > 0:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # i_case: AUC-ROC
    ax = axes[0]
    i_case_data = df_temporal_a[df_temporal_a['target'] == 'i_case'].dropna(subset=['auc_roc'])
    config_order = ['M0', 'M1', 'M2', 'M3', 'M5']
    mean_auc = [i_case_data[i_case_data['config'] == c]['auc_roc'].mean() if len(i_case_data[i_case_data['config'] == c]) > 0 else 0 for c in config_order]

    bars = ax.bar(config_order, mean_auc, color=[colors_config[c] for c in config_order], alpha=0.7, edgecolor='black', linewidth=1.5)
    ax.set_ylabel('Средний AUC-ROC', fontsize=12, fontfamily='DejaVu Sans')
    ax.set_title('i_case: средний AUC-ROC', fontsize=13, fontfamily='DejaVu Sans', fontweight='bold')
    ax.set_ylim([0, 1.0])
    ax.grid(True, alpha=0.3, axis='y')
    for bar in bars:
        height = bar.get_height()
        if height > 0:
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=10, fontfamily='DejaVu Sans')

    # onset: AUC-PR
    ax = axes[1]
    onset_data = df_temporal_a[df_temporal_a['target'] == 'onset'].dropna(subset=['auc_pr'])
    mean_auc_pr = [onset_data[onset_data['config'] == c]['auc_pr'].mean() if len(onset_data[onset_data['config'] == c]) > 0 else 0 for c in config_order]

    bars = ax.bar(config_order, mean_auc_pr, color=[colors_config[c] for c in config_order], alpha=0.7, edgecolor='black', linewidth=1.5)
    ax.set_ylabel('Средний AUC-PR', fontsize=12, fontfamily='DejaVu Sans')
    ax.set_title('onset: средний AUC-PR', fontsize=13, fontfamily='DejaVu Sans', fontweight='bold')
    ax.set_ylim([0, 0.3])
    ax.grid(True, alpha=0.3, axis='y')
    for bar in bars:
        height = bar.get_height()
        if height > 0:
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=10, fontfamily='DejaVu Sans')

    plt.tight_layout()
    plt.savefig('results/fig_ev_config_comparison.png', dpi=300, bbox_inches='tight')
    print("  Saved: fig_ev_config_comparison.png")
    plt.close()

# ============================================================================
# SAVE TO EXCEL
# ============================================================================
print("\nSaving to Excel...")

with pd.ExcelWriter('results/ev_logit_temporal.xlsx', engine='openpyxl') as writer:
    if len(df_temporal_a) > 0:
        df_temporal_a.to_excel(writer, sheet_name='temporal_a_metrics', index=False)

    if len(df_temporal_b) > 0:
        df_temporal_b.to_excel(writer, sheet_name='temporal_b_fixed_origin', index=False)

    # Summary by config
    summary_by_config = []
    for target in ['i_case', 'onset']:
        df_sub = df_temporal_a[df_temporal_a['target'] == target]
        for config in ['M0', 'M1', 'M2', 'M3', 'M5']:
            df_config = df_sub[df_sub['config'] == config].dropna(subset=['auc_roc', 'auc_pr'])
            if len(df_config) > 0:
                summary_by_config.append({
                    'target': target,
                    'config': config,
                    'mean_auc_roc': df_config['auc_roc'].mean(),
                    'std_auc_roc': df_config['auc_roc'].std(),
                    'mean_auc_pr': df_config['auc_pr'].mean(),
                    'std_auc_pr': df_config['auc_pr'].std(),
                    'n_windows': len(df_config)
                })

    if len(summary_by_config) > 0:
        df_summary = pd.DataFrame(summary_by_config)
        df_summary.to_excel(writer, sheet_name='summary_by_config', index=False)

print("  Saved: ev_logit_temporal.xlsx")

# ============================================================================
# PRINT SUMMARY
# ============================================================================
print("\n" + "=" * 80)
print("RESULTS SUMMARY")
print("=" * 80)

if len(df_temporal_a) > 0:
    print("\n[i_case] Temporal A by Config:")
    for config in ['M0', 'M1', 'M2', 'M3', 'M5']:
        df_c = df_temporal_a[(df_temporal_a['target'] == 'i_case') & (df_temporal_a['config'] == config)]
        if len(df_c) > 0:
            auc_roc_mean = df_c['auc_roc'].dropna().mean()
            auc_roc_std = df_c['auc_roc'].dropna().std()
            print(f"  {config}: AUC-ROC = {auc_roc_mean:.4f} ± {auc_roc_std:.4f} (n={len(df_c)})")

    print("\n[onset] Temporal A by Config:")
    for config in ['M0', 'M1', 'M2', 'M3', 'M5']:
        df_c = df_temporal_a[(df_temporal_a['target'] == 'onset') & (df_temporal_a['config'] == config)]
        if len(df_c) > 0:
            auc_pr_mean = df_c['auc_pr'].dropna().mean()
            auc_pr_std = df_c['auc_pr'].dropna().std()
            print(f"  {config}: AUC-PR = {auc_pr_mean:.4f} ± {auc_pr_std:.4f} (n={len(df_c)})")

if len(df_temporal_b) > 0:
    print("\n[i_case] Fixed-Origin (1992-2010 train, 2011+ test):")
    df_fixed_i_case = df_temporal_b[df_temporal_b['target'] == 'i_case']
    for config in ['M0', 'M1', 'M2', 'M3', 'M5']:
        df_c = df_fixed_i_case[df_fixed_i_case['config'] == config]
        if len(df_c) > 0:
            auc_roc = df_c['auc_roc'].values[0]
            print(f"  {config}: AUC-ROC = {auc_roc:.4f}")

    print("\n[onset] Fixed-Origin (1992-2010 train, 2011+ test):")
    df_fixed_onset = df_temporal_b[df_temporal_b['target'] == 'onset']
    for config in ['M0', 'M1', 'M2', 'M3', 'M5']:
        df_c = df_fixed_onset[df_fixed_onset['config'] == config]
        if len(df_c) > 0:
            auc_roc = df_c['auc_roc'].values[0]
            print(f"  {config}: AUC-ROC = {auc_roc:.4f}")

print("\n" + "=" * 80)
print("EXECUTION COMPLETE")
print("=" * 80)
