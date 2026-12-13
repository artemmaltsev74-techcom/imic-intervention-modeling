"""
Module 02: Baseline Logistic Regression M5
Estimates logistic regression with method cascade and comprehensive metrics
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm
from sklearn.metrics import (
    roc_auc_score, precision_recall_curve, auc, confusion_matrix,
    precision_score, recall_score, f1_score, roc_curve
)
from sklearn.model_selection import StratifiedKFold
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Set seed for reproducibility
np.random.seed(42)

# Load data
print("Loading data...")
df = pd.read_csv('results/assembled_data.csv')
print(f"Data shape: {df.shape}")

# Define variables
dependent_var = 'intervention'
independent_vars = [
    'atop_defense1', 'IdealPointDistance1', 'int_sec_terror_FOE',
    'strategic_goods', 'c_hum_crisis', 'high_trade_dep', 'right1',
    'Ex.Ante.Aggr.MAX.1', 'h_polcon3', 'troops_normalized',
    'int_sec_refugees', 'LN_mindist', 'hegemony_mean', 'MMP_difference'
]

# Prepare data
y = df[dependent_var].values
X = df[independent_vars].copy()

print(f"\nDependent variable '{dependent_var}' - value counts:")
print(df[dependent_var].value_counts())

# Check for zero-variance columns
print("\nChecking for zero-variance columns...")
zero_var_cols = [col for col in X.columns if X[col].var() == 0]
if zero_var_cols:
    print(f"Dropping zero-variance columns: {zero_var_cols}")
    X = X.drop(columns=zero_var_cols)

print(f"Features shape after cleaning: {X.shape}")

# Add constant
X = sm.add_constant(X)
print(f"Features shape after adding constant: {X.shape}")

# Fit logistic regression with method cascade
print("\nFitting Logistic Regression (M5)...")
logit_model = sm.Logit(y, X)

try:
    # Try Newton method first
    print("Attempting fit with method='newton'...")
    results = logit_model.fit(method='newton', maxiter=1000)
except:
    try:
        # Fall back to BFGS
        print("Newton failed, attempting fit with method='bfgs'...")
        results = logit_model.fit(method='bfgs', maxiter=1000)
    except:
        try:
            # Fall back to LBFGS
            print("BFGS failed, attempting fit with method='lbfgs'...")
            results = logit_model.fit(method='lbfgs', maxiter=1000)
        except:
            # Final fallback to Nelder-Mead
            print("LBFGS failed, attempting fit with method='nm'...")
            results = logit_model.fit(method='nm', maxiter=1000)

print("\nModel fitting complete!")
print(results.summary())

# Extract model statistics
print("\n" + "="*60)
print("MODEL STATISTICS")
print("="*60)

# Model fit metrics
aic = results.aic
bic = results.bic
pseudo_r2 = results.prsquared
llf = results.llf

print(f"AIC: {aic:.4f}")
print(f"BIC: {bic:.4f}")
print(f"Pseudo R²: {pseudo_r2:.6f}")
print(f"Log-Likelihood: {llf:.4f}")

# Get predictions for classification metrics
y_pred_proba = results.predict(X)
y_pred = (y_pred_proba >= 0.5).astype(int)

# Compute classification metrics
roc_auc = roc_auc_score(y, y_pred_proba)
precision, recall, _ = precision_recall_curve(y, y_pred_proba)
pr_auc = auc(recall, precision)
precision_05 = precision_score(y, y_pred)
recall_05 = recall_score(y, y_pred)
f1_05 = f1_score(y, y_pred)
tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()

print(f"\nClassification Metrics (threshold=0.5):")
print(f"ROC-AUC: {roc_auc:.6f}")
print(f"PR-AUC: {pr_auc:.6f}")
print(f"Precision: {precision_05:.6f}")
print(f"Recall: {recall_05:.6f}")
print(f"F1-Score: {f1_05:.6f}")
print(f"\nConfusion Matrix:")
print(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")

# Stratified 5-fold CV
print(f"\nPerforming Stratified 5-Fold Cross-Validation...")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_auc_scores = []

for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    # Fit on fold
    try:
        fold_model = sm.Logit(y_train, X_train).fit(method='newton', maxiter=1000, disp=0)
    except:
        try:
            fold_model = sm.Logit(y_train, X_train).fit(method='bfgs', maxiter=1000, disp=0)
        except:
            fold_model = sm.Logit(y_train, X_train).fit(method='lbfgs', maxiter=1000, disp=0)

    # Predict on fold
    y_pred_fold = fold_model.predict(X_test)
    fold_auc = roc_auc_score(y_test, y_pred_fold)
    cv_auc_scores.append(fold_auc)
    print(f"Fold {fold+1}: AUC={fold_auc:.6f}")

mean_cv_auc = np.mean(cv_auc_scores)
std_cv_auc = np.std(cv_auc_scores)
print(f"\nMean CV AUC: {mean_cv_auc:.6f} (+/- {std_cv_auc:.6f})")

# Extract coefficient information
print("\n" + "="*60)
print("COEFFICIENTS")
print("="*60)

coef_data = []
for idx, var_name in enumerate(results.model.exog_names):
    coef = results.params[idx]
    se = results.bse[idx]
    z = results.tvalues[idx]
    pval = results.pvalues[idx]
    ci_low = results.conf_int().iloc[idx, 0]
    ci_high = results.conf_int().iloc[idx, 1]
    odds_ratio = np.exp(coef)

    coef_data.append({
        'variable': var_name,
        'coef': coef,
        'se': se,
        'z': z,
        'pvalue': pval,
        'ci_low': ci_low,
        'ci_high': ci_high,
        'odds_ratio': odds_ratio
    })

    if var_name != 'const':
        sig = '***' if pval < 0.01 else '**' if pval < 0.05 else '*' if pval < 0.1 else ''
        print(f"{var_name:30s}: coef={coef:8.4f}, se={se:8.4f}, p={pval:.4f} {sig}")

coef_df = pd.DataFrame(coef_data)

# Save results to CSV files
print("\n" + "="*60)
print("SAVING RESULTS")
print("="*60)

# Save coefficients
coef_df.to_csv('results/baseline_m5_results.csv', index=False)
print("Saved: results/baseline_m5_results.csv")

# Save metrics
metrics_data = {
    'metric': [
        'AIC', 'BIC', 'Pseudo_R2', 'Log_Likelihood',
        'ROC_AUC', 'PR_AUC', 'Precision', 'Recall', 'F1_Score',
        'TN', 'FP', 'FN', 'TP',
        'CV_Mean_AUC', 'CV_Std_AUC'
    ],
    'value': [
        aic, bic, pseudo_r2, llf,
        roc_auc, pr_auc, precision_05, recall_05, f1_05,
        tn, fp, fn, tp,
        mean_cv_auc, std_cv_auc
    ]
}
metrics_df = pd.DataFrame(metrics_data)
metrics_df.to_csv('results/baseline_m5_metrics.csv', index=False)
print("Saved: results/baseline_m5_metrics.csv")

# Create visualization with Russian labels
print("\nCreating visualization...")

# Russian label mapping
russian_labels = {
    'LN_mindist': 'Расстояние (ln)',
    'hegemony_mean': 'Гегемония (средняя)',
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

# Prepare data for plotting (exclude constant)
plot_data = coef_df[coef_df['variable'] != 'const'].copy()
plot_data['russian_label'] = plot_data['variable'].map(russian_labels)
plot_data = plot_data.sort_values('coef')

# Create figure
fig, ax = plt.subplots(figsize=(10, 8), dpi=300)

# Plot coefficients with confidence intervals
y_pos = np.arange(len(plot_data))
ax.barh(y_pos, plot_data['coef'], xerr=[plot_data['coef'] - plot_data['ci_low'],
                                          plot_data['ci_high'] - plot_data['coef']],
        capsize=5, alpha=0.8, color=['red' if x < 0 else 'blue' for x in plot_data['coef']])

# Formatting
ax.set_yticks(y_pos)
ax.set_yticklabels(plot_data['russian_label'], fontname='DejaVu Sans', fontsize=10)
ax.set_xlabel('Коэффициент', fontname='DejaVu Sans', fontsize=11)
ax.set_title('Логистическая регрессия M5: Коэффициенты и 95% ДИ',
             fontname='DejaVu Sans', fontsize=12, fontweight='bold')
ax.axvline(x=0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
ax.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('results/fig_baseline_coefficients.png', dpi=300, bbox_inches='tight')
print("Saved: results/fig_baseline_coefficients.png")
plt.close()

print("\n" + "="*60)
print("ALL RESULTS SAVED SUCCESSFULLY!")
print("="*60)
print(f"\nExpected Performance:")
print(f"Pseudo-R²: {pseudo_r2:.6f} (expected ~0.17-0.18)")
print(f"ROC-AUC: {roc_auc:.6f} (expected ~0.67-0.68)")
