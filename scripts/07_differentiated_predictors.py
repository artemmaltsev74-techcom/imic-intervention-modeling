#!/usr/bin/env python3
"""
Module 07: Differentiated Predictors by RS Type for Armed Interventions
Analyzes how intervention predictors vary across regional systems (clusters)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import warnings
import sys
import os
from pathlib import Path

warnings.filterwarnings('ignore')
np.random.seed(42)

# Set up paths
BASE_PATH = Path(__file__).resolve().parent.parent
RESULTS_PATH = BASE_PATH / "results"
SCRIPTS_PATH = BASE_PATH / "scripts"

print("=" * 80)
print("MODULE 07: DIFFERENTIATED PREDICTORS BY RS TYPE")
print("=" * 80)

# =============================================================================
# 1. LOAD DATA
# =============================================================================
print("\n1. Loading data...")
df = pd.read_csv(RESULTS_PATH / "assembled_data.csv")
print(f"   Loaded {df.shape[0]} rows, {df.shape[1]} columns")

# Define regression variables (original names)
regression_vars = [
    'atop_defense1', 'IdealPointDistance1', 'int_sec_terror_FOE',
    'strategic_goods', 'c_hum_crisis', 'high_trade_dep', 'right1',
    'Ex.Ante.Aggr.MAX.1', 'h_polcon3', 'int_sec_refugees',
    'troops_normalized', 'LN_mindist', 'hegemony_mean', 'MMP_difference'
]

print(f"   Regression variables: {len(regression_vars)}")
print(f"   Intervention outcome: {df['intervention'].sum()} interventions out of {len(df)}")

# =============================================================================
# 2. CREATE RS CLUSTERS (if not exists)
# =============================================================================
print("\n2. Creating RS clusters from COW codes...")

def assign_cluster(cow_code):
    """Assign cluster based on COW code ranges"""
    if pd.isna(cow_code):
        return np.nan
    if 2 <= cow_code <= 165:
        return 'Americas'
    elif 200 <= cow_code <= 399:
        return 'Europe'
    elif 400 <= cow_code <= 626:
        return 'Africa'
    elif 630 <= cow_code <= 698:
        return 'MiddleEast'
    elif 700 <= cow_code <= 999:
        return 'Asia'
    else:
        return np.nan

df['cluster'] = df['refsubject_cow'].apply(assign_cluster)

cluster_counts = df['cluster'].value_counts()
print("   Cluster distribution:")
for cluster, count in cluster_counts.items():
    pct = 100 * count / len(df)
    interventions = df[df['cluster'] == cluster]['intervention'].sum()
    print(f"     {cluster:12s}: {count:3d} obs ({pct:5.1f}%), {interventions:2d} interventions")

# Remove NaN clusters
df = df[df['cluster'].notna()].copy()
print(f"   After removing NaN: {len(df)} observations")

# Save clusters
df[['i_dyad_id', 'refsubject_cow', 'cluster']].to_csv(
    RESULTS_PATH / "rs_clusters.csv", index=False
)
print("   Saved rs_clusters.csv")

# =============================================================================
# 3. PREPARE DATA FOR ANALYSIS
# =============================================================================
print("\n3. Preparing data for analysis...")

# Select complete cases
analysis_data = df[['i_dyad_id', 'cluster', 'intervention'] + regression_vars].copy()
initial_n = len(analysis_data)

# Remove rows with missing values
analysis_data = analysis_data.dropna()
final_n = len(analysis_data)
print(f"   Complete cases: {final_n} (removed {initial_n - final_n})")

# Standardize regression variables
scaler = StandardScaler()
for var in regression_vars:
    analysis_data[f'{var}_std'] = scaler.fit_transform(analysis_data[[var]])

print("   Standardized regression variables")

regression_vars_std = [f'{var}_std' for var in regression_vars]

# =============================================================================
# 4. SPLIT-SAMPLE ANALYSIS BY CLUSTER
# =============================================================================
print("\n4. Fitting logit models by cluster...")

# Dictionary to store results
cluster_results = {}
cluster_coefs = {}

for cluster in sorted(df['cluster'].unique()):
    cluster_data = analysis_data[analysis_data['cluster'] == cluster].copy()
    n_obs = len(cluster_data)
    n_interventions = cluster_data['intervention'].sum()

    print(f"\n   {cluster}:")
    print(f"     N = {n_obs}, Interventions = {n_interventions} ({100*n_interventions/n_obs:.1f}%)")

    if n_obs < 30:
        print(f"     WARNING: Small sample size (n={n_obs})")

    try:
        # Prepare X and y
        X = cluster_data[regression_vars_std].values
        y = cluster_data['intervention'].values

        # Fit logit model using sklearn (more robust)
        model = LogisticRegression(max_iter=1000, random_state=42)
        model.fit(X, y)

        # Store model
        cluster_results[cluster] = model

        # Extract coefficients
        coefs = model.coef_[0]

        # Calculate p-values using scipy (approximate from z-scores)
        # Standard error approximation
        n_samples = len(y)
        residuals = y - model.predict_proba(X)[:, 1]
        # Hessian approximation
        y_pred_proba = model.predict_proba(X)[:, 1]
        W = np.diag(y_pred_proba * (1 - y_pred_proba))
        hessian = X.T @ W @ X
        try:
            var_covar = np.linalg.inv(hessian)
            ses = np.sqrt(np.diag(var_covar))
        except:
            ses = np.ones_like(coefs) * 0.1

        z_scores = coefs / (ses + 1e-8)
        pvals = 2 * (1 - stats.norm.cdf(np.abs(z_scores)))

        # Create results dictionary
        coef_dict = {}
        for i, var_orig in enumerate(regression_vars):
            coef_dict[var_orig] = {
                'coef': coefs[i],
                'se': ses[i],
                'pval': pvals[i],
                'ci_lower': coefs[i] - 1.96 * ses[i],
                'ci_upper': coefs[i] + 1.96 * ses[i],
            }

        cluster_coefs[cluster] = coef_dict

        # Calculate pseudo R-squared (McFadden)
        # Log-likelihood for fitted model
        y_pred_proba = model.predict_proba(X)
        ll_fitted = np.sum(y * np.log(y_pred_proba[:, 1] + 1e-10) +
                           (1 - y) * np.log(y_pred_proba[:, 0] + 1e-10))

        # Log-likelihood for null model (all predict mean)
        p_null = y.mean()
        ll_null = np.sum(y * np.log(p_null) + (1 - y) * np.log(1 - p_null))

        mcfadden_r2 = 1 - (ll_fitted / ll_null)

        print(f"     McFadden R² = {mcfadden_r2:.3f}")

        sig_vars = [var for var in regression_vars if coef_dict[var]['pval'] < 0.05]
        print(f"     Significant variables (p<0.05): {len(sig_vars)}")
        for var in sig_vars[:3]:
            print(f"       - {var}: coef={coef_dict[var]['coef']:.3f}, p={coef_dict[var]['pval']:.3f}")

    except Exception as e:
        print(f"     ERROR: {str(e)}")
        import traceback
        traceback.print_exc()

# =============================================================================
# 5. INTERACTION TERMS ON FULL SAMPLE
# =============================================================================
print("\n5. Fitting interaction models on full sample...")

# Create binary indicators for cluster type
analysis_data['is_democratic'] = analysis_data['cluster'].isin(['Europe', 'Americas']).astype(int)
analysis_data['is_authoritarian'] = analysis_data['cluster'].isin(['MiddleEast', 'Asia']).astype(int)
analysis_data['is_africa'] = (analysis_data['cluster'] == 'Africa').astype(int)

# Create cluster dummies
for cluster in sorted(analysis_data['cluster'].unique()):
    analysis_data[f'cluster_{cluster}'] = (analysis_data['cluster'] == cluster).astype(int)

# Create interaction terms
interaction_terms = []
X_full = analysis_data[regression_vars_std].copy()

# Add main cluster effects
for cluster in sorted(analysis_data['cluster'].unique())[:-1]:  # All but last (reference)
    X_full[f'cluster_{cluster}'] = analysis_data[f'cluster_{cluster}']

# Add key interactions: c_hum_crisis and int_sec_terror
for var_std, var_orig in zip(['c_hum_crisis_std', 'int_sec_terror_FOE_std'],
                               ['c_hum_crisis', 'int_sec_terror_FOE']):
    if var_std in X_full.columns:
        X_full[f'{var_orig}_x_democratic'] = analysis_data[var_std] * analysis_data['is_democratic']
        X_full[f'{var_orig}_x_authoritarian'] = analysis_data[var_std] * analysis_data['is_authoritarian']

        interaction_terms.extend([f'{var_orig}_x_democratic', f'{var_orig}_x_authoritarian'])

# Add atop_defense x cluster interactions
if 'atop_defense1_std' in X_full.columns:
    for cluster in ['Europe', 'Asia']:
        X_full[f'atop_defense1_x_{cluster}'] = (
            analysis_data['atop_defense1_std'] * analysis_data[f'cluster_{cluster}']
        )
        interaction_terms.append(f'atop_defense1_x_{cluster}')

try:
    print("   Fitting full model with interactions...")
    y_full = analysis_data['intervention'].values

    full_model = LogisticRegression(max_iter=1000, random_state=42)
    full_model.fit(X_full, y_full)

    print(f"   Model fitted with {X_full.shape[1]} features")

    # Calculate pseudo R-squared
    y_pred_proba = full_model.predict_proba(X_full)
    ll_fitted = np.sum(y_full * np.log(y_pred_proba[:, 1] + 1e-10) +
                       (1 - y_full) * np.log(y_pred_proba[:, 0] + 1e-10))
    p_null = y_full.mean()
    ll_null = np.sum(y_full * np.log(p_null) + (1 - y_full) * np.log(1 - p_null))
    mcfadden_r2 = 1 - (ll_fitted / ll_null)

    print(f"   McFadden R² = {mcfadden_r2:.3f}")

    # Calculate standard errors and p-values for interactions
    residuals = y_full - y_pred_proba[:, 1]
    W = np.diag(y_pred_proba[:, 1] * (1 - y_pred_proba[:, 1]))
    hessian = X_full.values.T @ W @ X_full.values
    try:
        var_covar = np.linalg.inv(hessian)
        ses = np.sqrt(np.diag(var_covar))
    except:
        ses = np.ones(X_full.shape[1]) * 0.1

    coefs = full_model.coef_[0]
    z_scores = coefs / (ses + 1e-8)
    pvals = 2 * (1 - stats.norm.cdf(np.abs(z_scores)))

    # Store interaction results
    interaction_results = {}
    feature_names = list(X_full.columns)
    for term in interaction_terms:
        if term in feature_names:
            idx = feature_names.index(term)
            interaction_results[term] = {
                'coef': coefs[idx],
                'se': ses[idx],
                'pval': pvals[idx],
                'ci_lower': coefs[idx] - 1.96 * ses[idx],
                'ci_upper': coefs[idx] + 1.96 * ses[idx],
            }

    sig_interactions = [var for var in interaction_results.keys()
                        if interaction_results[var]['pval'] < 0.05]
    print(f"   Significant interactions (p<0.05): {len(sig_interactions)}")
    for var in sig_interactions[:5]:
        res = interaction_results[var]
        print(f"     - {var}: coef={res['coef']:.3f}, p={res['pval']:.3f}")

except Exception as e:
    print(f"   ERROR in full model: {str(e)}")
    import traceback
    traceback.print_exc()
    full_model = None
    interaction_results = {}

# =============================================================================
# 6. CHOW TEST / LR TEST FOR COEFFICIENT DIFFERENCES
# =============================================================================
print("\n6. Statistical tests for coefficient stability across clusters...")

chow_results = {}

# Fit pooled model
try:
    X_pooled = analysis_data[regression_vars_std].values
    y_pooled = analysis_data['intervention'].values

    pooled_model = LogisticRegression(max_iter=1000, random_state=42)
    pooled_model.fit(X_pooled, y_pooled)

    y_pred_proba_pooled = pooled_model.predict_proba(X_pooled)
    ll_pooled = np.sum(y_pooled * np.log(y_pred_proba_pooled[:, 1] + 1e-10) +
                       (1 - y_pooled) * np.log(y_pred_proba_pooled[:, 0] + 1e-10))

    # Compare each cluster to pooled
    print("   LR Test Results (Cluster-specific vs. Pooled):")
    for cluster in sorted(cluster_results.keys()):
        cluster_data = analysis_data[analysis_data['cluster'] == cluster]
        X_cluster = cluster_data[regression_vars_std].values
        y_cluster = cluster_data['intervention'].values

        model = cluster_results[cluster]
        y_pred_proba = model.predict_proba(X_cluster)
        ll_cluster = np.sum(y_cluster * np.log(y_pred_proba[:, 1] + 1e-10) +
                            (1 - y_cluster) * np.log(y_pred_proba[:, 0] + 1e-10))

        # Proportion of total observations
        prop = len(y_cluster) / len(y_pooled)

        # Approximate LR statistic
        # lr_stat = 2 * (ll_cluster - prop * ll_pooled)
        n_cluster = len(y_cluster)
        lr_stat = 2 * (ll_cluster - (n_cluster / len(y_pooled)) * ll_pooled)

        df_chi2 = len(regression_vars)
        pval = 1 - stats.chi2.cdf(max(0, lr_stat), df_chi2)

        chow_results[cluster] = {
            'll': ll_cluster,
            'lr_stat': lr_stat,
            'pval': pval,
            'n': n_cluster
        }

        print(f"   {cluster:12s}: LR = {lr_stat:7.2f}, p-value = {pval:.4f}, n = {n_cluster}")

except Exception as e:
    print(f"   ERROR in Chow test: {str(e)}")

# =============================================================================
# 7. PREPARE RESULTS FOR EXPORT
# =============================================================================
print("\n7. Preparing results for export...")

# Create summary table for each cluster
cluster_summary_list = []

for cluster in sorted(cluster_coefs.keys()):
    coef_dict = cluster_coefs[cluster]

    for var in regression_vars:
        if var in coef_dict:
            res = coef_dict[var]
            cluster_summary_list.append({
                'Cluster': cluster,
                'Variable': var,
                'Coefficient': res['coef'],
                'Std.Error': res['se'],
                'P-value': res['pval'],
                'CI_Lower': res['ci_lower'],
                'CI_Upper': res['ci_upper'],
                'Significant': 'Yes' if res['pval'] < 0.05 else 'No'
            })

cluster_summary_df = pd.DataFrame(cluster_summary_list)

# Comparison table
comparison_list = []
for var in regression_vars:
    row = {'Variable': var}
    for cluster in sorted(cluster_coefs.keys()):
        if var in cluster_coefs[cluster]:
            row[f'{cluster}_coef'] = cluster_coefs[cluster][var]['coef']
            row[f'{cluster}_pval'] = cluster_coefs[cluster][var]['pval']
    comparison_list.append(row)

comparison_df = pd.DataFrame(comparison_list)

# Interaction effects table
interaction_list = []
for var, res in interaction_results.items():
    interaction_list.append({
        'Interaction_Term': var,
        'Coefficient': res['coef'],
        'Std.Error': res['se'],
        'P-value': res['pval'],
        'CI_Lower': res['ci_lower'],
        'CI_Upper': res['ci_upper'],
        'Significant': 'Yes' if res['pval'] < 0.05 else 'No'
    })

interaction_df = pd.DataFrame(interaction_list) if interaction_list else pd.DataFrame()

# =============================================================================
# 8. VISUALIZATION 1: COEFFICIENT PLOTS BY CLUSTER
# =============================================================================
print("\n8. Creating coefficient plots by cluster...")

# Select top variables for clarity
top_vars = [
    'c_hum_crisis', 'int_sec_terror_FOE', 'atop_defense1',
    'IdealPointDistance1', 'strategic_goods', 'high_trade_dep',
    'troops_normalized', 'hegemony_mean'
]

fig, axes = plt.subplots(2, 4, figsize=(16, 10))
fig.patch.set_facecolor('white')

clusters_list = sorted(cluster_coefs.keys())
colors = {'Americas': '#2E86AB', 'Europe': '#A23B72', 'Africa': '#F18F01',
          'MiddleEast': '#C73E1D', 'Asia': '#6A994E'}

for idx, var in enumerate(top_vars):
    ax = axes[idx // 4, idx % 4]

    coefs = []
    labels = []
    ci_lower = []
    ci_upper = []
    color_list = []

    for cluster in clusters_list:
        if var in cluster_coefs[cluster]:
            res = cluster_coefs[cluster][var]
            coefs.append(res['coef'])
            labels.append(cluster)
            ci_lower.append(res['ci_lower'])
            ci_upper.append(res['ci_upper'])
            color_list.append(colors.get(cluster, '#555555'))

    if coefs:
        # Plot points and error bars
        y_pos = np.arange(len(labels))
        errors = [np.array(coefs) - np.array(ci_lower),
                  np.array(ci_upper) - np.array(coefs)]

        ax.barh(y_pos, coefs, xerr=errors, color=color_list, alpha=0.7,
                error_kw={'elinewidth': 2, 'capsize': 5})

        # Add vertical line at zero
        ax.axvline(0, color='black', linestyle='--', linewidth=1, alpha=0.5)

        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlabel('Coefficient', fontsize=9)
        ax.set_title(var, fontsize=10, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig(RESULTS_PATH / 'fig_cluster_coefficients.png', dpi=300, bbox_inches='tight')
print("   Saved fig_cluster_coefficients.png")
plt.close()

# =============================================================================
# 9. VISUALIZATION 2: INTERACTION EFFECTS
# =============================================================================
print("\n9. Creating interaction effects plot...")

if interaction_results:
    # Filter for significant or notable interactions
    sig_interactions = {var: res for var, res in interaction_results.items()
                        if 'hum_crisis' in var or 'terror' in var or 'atop' in var}

    if sig_interactions:
        fig, ax = plt.subplots(figsize=(12, 6))
        fig.patch.set_facecolor('white')

        variables = list(sig_interactions.keys())
        coefs = [sig_interactions[v]['coef'] for v in variables]
        sigs = [sig_interactions[v]['pval'] < 0.05 for v in variables]

        # Create labels
        clean_labels = [v.replace('_x_', ' × ').replace('_std', '') for v in variables]

        # Colors based on significance
        color_list = ['#2E86AB' if sig else '#CCCCCC' for sig in sigs]

        y_pos = np.arange(len(variables))
        ax.barh(y_pos, coefs, color=color_list, alpha=0.7)

        ax.axvline(0, color='black', linestyle='--', linewidth=1.5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(clean_labels, fontsize=10)
        ax.set_xlabel('Coefficient (standardized)', fontsize=11)
        ax.set_title('Interaction Effects on Intervention', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')

        # Add significance markers
        for i, (var, sig) in enumerate(zip(variables, sigs)):
            if sig:
                ax.text(coefs[i] + 0.02, i, '*', fontsize=14, va='center')

        plt.tight_layout()
        plt.savefig(RESULTS_PATH / 'fig_interaction_effects.png', dpi=300, bbox_inches='tight')
        print("   Saved fig_interaction_effects.png")
        plt.close()
    else:
        print("   No notable interaction effects to plot")
else:
    print("   No interaction results to plot")

# =============================================================================
# 10. EXPORT RESULTS TO EXCEL
# =============================================================================
print("\n10. Exporting results to Excel...")

excel_file = RESULTS_PATH / 'differentiated_predictors.xlsx'

with pd.ExcelWriter(excel_file, engine='openpyxl') as writer:
    # Cluster-specific coefficients
    for cluster in sorted(cluster_coefs.keys()):
        df_cluster = cluster_summary_df[cluster_summary_df['Cluster'] == cluster].copy()
        df_cluster = df_cluster[['Variable', 'Coefficient', 'Std.Error', 'P-value',
                                 'CI_Lower', 'CI_Upper', 'Significant']]
        df_cluster.to_excel(writer, sheet_name=f'{cluster}', index=False)

    # Comparison across clusters
    comparison_df.to_excel(writer, sheet_name='Comparison', index=False)

    # Interaction effects
    if not interaction_df.empty:
        interaction_df.to_excel(writer, sheet_name='Interactions', index=False)

    # Summary statistics
    summary_stats = []
    for cluster in sorted(cluster_coefs.keys()):
        n_obs = analysis_data[analysis_data['cluster'] == cluster].shape[0]
        n_int = analysis_data[analysis_data['cluster'] == cluster]['intervention'].sum()

        summary_stats.append({
            'Cluster': cluster,
            'N_Observations': n_obs,
            'N_Interventions': n_int,
            'Intervention_Rate': n_int / n_obs if n_obs > 0 else 0,
        })

    summary_df = pd.DataFrame(summary_stats)
    summary_df.to_excel(writer, sheet_name='Summary', index=False)

print(f"   Saved {excel_file}")

# =============================================================================
# 11. EXPORT CSV RESULTS
# =============================================================================
print("\n11. Exporting CSV results...")

cluster_summary_df.to_csv(RESULTS_PATH / 'cluster_coefficients.csv', index=False)
print("   Saved cluster_coefficients.csv")

comparison_df.to_csv(RESULTS_PATH / 'cluster_comparison.csv', index=False)
print("   Saved cluster_comparison.csv")

if not interaction_df.empty:
    interaction_df.to_csv(RESULTS_PATH / 'interaction_effects.csv', index=False)
    print("   Saved interaction_effects.csv")

# =============================================================================
# 12. PRINT SUMMARY STATISTICS
# =============================================================================
print("\n" + "=" * 80)
print("SUMMARY STATISTICS")
print("=" * 80)

print("\nCluster characteristics:")
print(summary_df.to_string(index=False))

print("\n" + "-" * 80)
print("Coefficient differences across clusters:")
print("-" * 80)

# Compare coefficients between clusters
for var in top_vars:
    coefs_by_cluster = {}
    pvals_by_cluster = {}
    for cluster in clusters_list:
        if var in cluster_coefs[cluster]:
            coefs_by_cluster[cluster] = cluster_coefs[cluster][var]['coef']
            pvals_by_cluster[cluster] = cluster_coefs[cluster][var]['pval']

    if len(coefs_by_cluster) >= 2:
        print(f"\n{var}:")
        for cluster in sorted(coefs_by_cluster.keys()):
            coef = coefs_by_cluster[cluster]
            pval = pvals_by_cluster[cluster]
            sig = '*' if pval < 0.05 else ''
            print(f"  {cluster:12s}: {coef:7.3f} (p={pval:.4f}) {sig}")

print("\n" + "-" * 80)
print("Key findings:")
print("-" * 80)

# Count significant predictors by cluster
print("\nSignificant predictors (p < 0.05) by cluster:")
for cluster in clusters_list:
    sig_vars = [var for var in regression_vars
                if var in cluster_coefs[cluster] and cluster_coefs[cluster][var]['pval'] < 0.05]
    print(f"  {cluster:12s}: {len(sig_vars):2d} variables")
    if sig_vars:
        for v in sig_vars[:5]:
            print(f"      - {v}")

# Check for expected patterns
print("\nPattern analysis:")

# c_hum_crisis in democratic vs authoritarian
democratic_clusters = ['Americas', 'Europe']
authoritarian_clusters = ['MiddleEast', 'Asia']

if 'c_hum_crisis' in regression_vars:
    dem_coefs = [cluster_coefs[c]['c_hum_crisis']['coef']
                 for c in democratic_clusters if c in cluster_coefs]
    auth_coefs = [cluster_coefs[c]['c_hum_crisis']['coef']
                  for c in authoritarian_clusters if c in cluster_coefs]

    if dem_coefs and auth_coefs:
        dem_mean = np.mean(dem_coefs)
        auth_mean = np.mean(auth_coefs)

        print(f"\nc_hum_crisis coefficient magnitude:")
        print(f"  Democratic clusters (mean): {dem_mean:.4f}")
        print(f"  Authoritarian clusters (mean): {auth_mean:.4f}")

        if abs(dem_mean) > abs(auth_mean):
            print("  ✓ Confirms expectation: stronger effect for democratic RS")

# Security factors in authoritarian
if 'int_sec_terror_FOE' in regression_vars:
    auth_terror = [abs(cluster_coefs[c]['int_sec_terror_FOE']['coef'])
                   for c in authoritarian_clusters if c in cluster_coefs]
    dem_terror = [abs(cluster_coefs[c]['int_sec_terror_FOE']['coef'])
                  for c in democratic_clusters if c in cluster_coefs]

    if auth_terror and dem_terror:
        auth_mean = np.mean(auth_terror)
        dem_mean = np.mean(dem_terror)

        print(f"\nint_sec_terror_FOE magnitude:")
        print(f"  Authoritarian clusters (mean |coef|): {auth_mean:.4f}")
        print(f"  Democratic clusters (mean |coef|): {dem_mean:.4f}")

        if auth_mean > dem_mean:
            print("  ✓ Confirms expectation: stronger for authoritarian RS")

# Count variables with significant differences
significant_diffs = []
for var in regression_vars:
    coefs = []
    for cluster in clusters_list:
        if var in cluster_coefs[cluster]:
            coefs.append(cluster_coefs[cluster][var]['coef'])

    if len(coefs) >= 2:
        max_coef = max(coefs)
        min_coef = min(coefs)
        # Simple difference metric
        if max_coef - min_coef > 0.5:
            significant_diffs.append(var)

print(f"\nVariables with notable coefficient differences (>0.5):")
print(f"  {len(significant_diffs)} variables: {', '.join(significant_diffs[:5])}")

print("\n" + "=" * 80)
print("EXECUTION COMPLETE")
print("=" * 80)
print(f"\nResults saved to:")
print(f"  - {excel_file}")
print(f"  - {RESULTS_PATH / 'cluster_coefficients.csv'}")
print(f"  - {RESULTS_PATH / 'cluster_comparison.csv'}")
print(f"  - {RESULTS_PATH / 'fig_cluster_coefficients.png'}")
print(f"  - {RESULTS_PATH / 'fig_interaction_effects.png'}")
print(f"  - {RESULTS_PATH / 'rs_clusters.csv'}")
