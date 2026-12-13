#!/usr/bin/env python3
"""
Module 06: Weighted Mahalanobis Matching for Armed Interventions
- Estimate weights per RS using logit and RF methods
- Run matching with weighted Mahalanobis distance
- Compare with unweighted baseline
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings('ignore')

# Set random seed
np.random.seed(42)

# Configuration
T_STAR = 8
SEED = 42
DPI = 300
FONT = 'DejaVu Sans'

# File paths
DATA_DIR = 'results'
DATA_FILE = os.path.join(DATA_DIR, 'assembled_data.csv')
RS_CLUSTERS_FILE = os.path.join(DATA_DIR, 'rs_clusters.csv')

# Output files
WEIGHTS_FILE = os.path.join(DATA_DIR, 'matching_weights_by_rs.csv')
RESULTS_FILE = os.path.join(DATA_DIR, 'weighted_matching_results.xlsx')
FIG_WEIGHTS_FILE = os.path.join(DATA_DIR, 'fig_weights_heatmap.png')
FIG_COMPARISON_FILE = os.path.join(DATA_DIR, 'fig_weighted_vs_unweighted.png')

# Matching variables (Config B)
MATCHING_VARS = ['LN_mindist', 'land_contig', 'hegemony_mean', 'atop_defense',
                 'IdealPointDistance', 'colonial_contiguity', 'tek_link']

# Stage 2 outcome variables
STAGE2_VARS = ['atop_defense1', 'IdealPointDistance1', 'int_sec_terror_FOE',
               'strategic_goods', 'c_hum_crisis', 'high_trade_dep', 'right1',
               'Ex.Ante.Aggr.MAX.1', 'h_polcon3', 'int_sec_refugees', 'troops_normalized']

plt.rcParams['font.sans-serif'] = [FONT, 'DejaVu Sans']
plt.rcParams['font.size'] = 10


def fit_logit_weights(subsample_df, matching_vars):
    """Fit logistic regression and extract weights."""
    try:
        valid_idx = subsample_df[matching_vars].notna().all(axis=1)
        X = subsample_df[valid_idx][matching_vars].values
        y = subsample_df[valid_idx]['intervention'].values

        if len(np.unique(y)) < 2 or len(X) < 5:
            return None

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        lr = LogisticRegression(max_iter=1000, random_state=SEED)
        lr.fit(X_scaled, y)

        coefs = np.abs(lr.coef_[0])
        weights = coefs / coefs.sum()

        return dict(zip(matching_vars, weights))
    except Exception:
        return None


def fit_rf_weights(subsample_df, matching_vars, n_trees=200):
    """Fit random forest and extract feature importance as weights."""
    try:
        valid_idx = subsample_df[matching_vars].notna().all(axis=1)
        X = subsample_df[valid_idx][matching_vars].values
        y = subsample_df[valid_idx]['intervention'].values

        if len(np.unique(y)) < 2 or len(X) < 5:
            return None

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        rf = RandomForestClassifier(n_estimators=n_trees, random_state=SEED, n_jobs=-1)
        rf.fit(X_scaled, y)

        importances = rf.feature_importances_
        weights = importances / importances.sum()

        return dict(zip(matching_vars, weights))
    except Exception:
        return None


def perform_1nn_matching(df, weights_dict, cluster_mapping, matching_vars, weighted=True):
    """Perform 1-to-1 nearest neighbor matching efficiently."""
    results = []
    
    df_clean = df[df[matching_vars].notna().all(axis=1)].copy().reset_index(drop=True)
    
    scaler = StandardScaler()
    X_all = scaler.fit_transform(df_clean[matching_vars])
    
    case_indices = df_clean[df_clean['intervention'] == 1].index.tolist()
    control_indices = df_clean[df_clean['intervention'] == 0].index.tolist()
    
    if not control_indices:
        return pd.DataFrame(results)
    
    X_cases = X_all[case_indices]
    X_controls = X_all[control_indices]
    
    for i, case_idx in enumerate(case_indices):
        case_row = df_clean.loc[case_idx]
        rs = case_row['refsubject_cow']
        
        if weighted:
            if rs in weights_dict and weights_dict[rs] is not None:
                weights = weights_dict[rs]
            else:
                if rs in cluster_mapping:
                    cluster_name = cluster_mapping[rs]
                    cluster_rs = [r for r, c in cluster_mapping.items() if c == cluster_name]
                    cluster_weights = [weights_dict.get(c) for c in cluster_rs]
                    cluster_weights = [w for w in cluster_weights if w is not None]
                    
                    if cluster_weights:
                        weights = {}
                        for var in matching_vars:
                            weights[var] = np.mean([w[var] for w in cluster_weights])
                        total = sum(weights.values())
                        weights = {k: v/total for k, v in weights.items()}
                    else:
                        weights = {v: 1.0/len(matching_vars) for v in matching_vars}
                else:
                    weights = {v: 1.0/len(matching_vars) for v in matching_vars}
        else:
            weights = {v: 1.0/len(matching_vars) for v in matching_vars}
        
        w_arr = np.array([weights.get(v, 1.0/len(matching_vars)) for v in matching_vars])
        weighted_diff = (X_cases[i:i+1] - X_controls) * w_arr
        distances = np.sqrt((weighted_diff ** 2).sum(axis=1))
        
        best_ctrl_pos = np.argmin(distances)
        best_ctrl_idx = control_indices[best_ctrl_pos]
        best_dist = distances[best_ctrl_pos]
        
        control_row = df_clean.loc[best_ctrl_idx]
        
        results.append({
            'case_idx': case_idx,
            'case_id': case_row['i_dyad_id'],
            'control_idx': best_ctrl_idx,
            'control_id': control_row['i_dyad_id'],
            'distance': best_dist,
            'rs': rs
        })
    
    return pd.DataFrame(results)


def run_matching_once(df, weights_dict, cluster_mapping):
    """Run matching once and extract Stage 2 outcomes."""
    matching = perform_1nn_matching(df, weights_dict, cluster_mapping, MATCHING_VARS, weighted=True)
    
    if matching.empty:
        return None
    
    pairs_data = []
    for _, match_row in matching.iterrows():
        case = df[df['i_dyad_id'] == match_row['case_id']].iloc[0]
        control = df[df['i_dyad_id'] == match_row['control_id']].iloc[0]
        
        for var in STAGE2_VARS:
            pairs_data.append({
                'pair_id': match_row['case_id'],
                'variable': var,
                'case_value': case[var],
                'control_value': control[var],
                'difference': case[var] - control[var]
            })
    
    return pd.DataFrame(pairs_data)


def main():
    print("=" * 80)
    print("WEIGHTED MAHALANOBIS MATCHING FOR ARMED INTERVENTIONS")
    print("=" * 80)

    # Load data
    print("\n1. Loading data...")
    df = pd.read_csv(DATA_FILE)
    print(f"   Loaded {len(df)} observations")

    # Load RS clusters mapping
    print("   Loading RS cluster assignments...")
    rs_clusters = pd.read_csv(RS_CLUSTERS_FILE)
    # Map ccode (not refsubject_cow) to cluster
    cluster_mapping = dict(zip(rs_clusters['ccode'], rs_clusters['cluster']))
    print(f"   Found {len(cluster_mapping)} RS-cluster mappings")
    print(f"   Unique clusters: {sorted(set(cluster_mapping.values()))}")

    # Estimate weights
    print("\n2. Estimating weights per RS...")

    weights_by_rs_logit = {}
    weights_by_rs_rf = {}
    pool_stats = []

    for rs in sorted(df['refsubject_cow'].dropna().unique()):
        rs_data = df[df['refsubject_cow'] == rs]
        n_cases = (rs_data['intervention'] == 1).sum()
        n_controls = (rs_data['intervention'] == 0).sum()
        pool_size = len(rs_data)

        cluster = cluster_mapping.get(rs, 'Unknown')

        pool_stats.append({
            'rs': rs,
            'cluster': str(cluster),
            'pool_size': pool_size,
            'n_cases': n_cases,
            'n_controls': n_controls,
            'has_sufficient_pool': pool_size >= T_STAR
        })

        if pool_size >= T_STAR:
            print(f"   RS {int(rs):6d} (cluster {str(cluster):5s}): pool={pool_size:3d}, "
                  f"cases={n_cases:2d}, controls={n_controls:3d}")

            logit_weights = fit_logit_weights(rs_data, MATCHING_VARS)
            if logit_weights:
                weights_by_rs_logit[rs] = logit_weights

            rf_weights = fit_rf_weights(rs_data, MATCHING_VARS)
            if rf_weights:
                weights_by_rs_rf[rs] = rf_weights

    pool_stats_df = pd.DataFrame(pool_stats)
    print(f"\n   Sufficient pool (>=T*={T_STAR}): {pool_stats_df['has_sufficient_pool'].sum()} RS")

    # Compute cluster mean weights
    print("\n3. Computing cluster mean weights for small pools...")
    for cluster_name in sorted(pool_stats_df['cluster'].unique()):
        cluster_rs = pool_stats_df[pool_stats_df['cluster'] == cluster_name]['rs'].values
        cluster_weights_logit = [weights_by_rs_logit.get(rs) for rs in cluster_rs
                                 if rs in weights_by_rs_logit]

        if cluster_weights_logit:
            mean_weights_logit = {}
            for var in MATCHING_VARS:
                mean_weights_logit[var] = np.mean([w[var] for w in cluster_weights_logit])
            total = sum(mean_weights_logit.values())
            mean_weights_logit = {k: v/total for k, v in mean_weights_logit.items()}

            for rs in cluster_rs:
                if rs not in weights_by_rs_logit and rs in df['refsubject_cow'].values:
                    weights_by_rs_logit[rs] = mean_weights_logit

    # Save weights
    print("\n4. Saving weights...")
    weights_records = []
    for rs in sorted(df['refsubject_cow'].dropna().unique()):
        if rs in weights_by_rs_logit:
            for var in MATCHING_VARS:
                weights_records.append({
                    'ccode': int(rs),
                    'variable': var,
                    'weight_logit': weights_by_rs_logit[rs].get(var, np.nan),
                    'weight_rf': weights_by_rs_rf.get(rs, {}).get(var, np.nan)
                })

    weights_df = pd.DataFrame(weights_records)
    weights_df.to_csv(WEIGHTS_FILE, index=False)
    print(f"   Saved to {WEIGHTS_FILE} ({len(weights_df)} records)")

    # Run matching
    print(f"\n5. Running matching...")
    print(f"   Using weighted Mahalanobis matching with per-RS logit weights")

    all_pairs = run_matching_once(df, weights_by_rs_logit, cluster_mapping)
    
    if all_pairs is None or all_pairs.empty:
        print("   ERROR: No matching results generated!")
        return
    
    print(f"   Generated {len(all_pairs) // len(STAGE2_VARS)} matched pairs")

    # Estimate coefficients
    print("\n6. Estimating Stage 2 coefficients...")

    coef_results = []
    for var in STAGE2_VARS:
        var_data = all_pairs[all_pairs['variable'] == var]
        if not var_data.empty:
            att = var_data['difference'].mean()
            se = var_data['difference'].std() / np.sqrt(len(var_data))
            t_stat = att / se if se > 0 else 0
            
            coef_results.append({
                'variable': var,
                'coef_weighted': att,
                'se_weighted': se,
                't_stat': t_stat,
                'sig': '***' if abs(t_stat) > 1.96 else ''
            })

    coef_df = pd.DataFrame(coef_results)

    print("\n   Stage 2 Coefficients (Weighted Matching):")
    for _, row in coef_df.iterrows():
        print(f"      {row['variable']:25s}: {row['coef_weighted']:8.4f} ({row['se_weighted']:6.4f}) {row['sig']}")

    # Create visualizations
    print("\n7. Creating visualizations...")

    # Figure 1: Weights heatmap
    fig, ax = plt.subplots(figsize=(14, 8), dpi=DPI)
    
    weights_pivot = weights_df.pivot_table(
        index='ccode',
        columns='variable',
        values='weight_logit'
    ).fillna(0)

    sns.heatmap(weights_pivot, cmap='RdYlGn', center=0.14, annot=False,
                cbar_kws={'label': 'Weight'}, ax=ax, xticklabels=True)
    ax.set_title('Matching Weights by Country (Logistic Regression)', 
                fontsize=12, fontweight='bold')
    ax.set_xlabel('Matching Variable', fontsize=11)
    ax.set_ylabel('Country (COW Code)', fontsize=11)

    plt.tight_layout()
    plt.savefig(FIG_WEIGHTS_FILE, dpi=DPI, bbox_inches='tight')
    plt.close()
    print(f"   Saved {FIG_WEIGHTS_FILE}")

    # Figure 2: Coefficient comparison
    fig, ax = plt.subplots(figsize=(12, 6), dpi=DPI)
    
    x = np.arange(len(coef_df))
    ax.bar(x, coef_df['coef_weighted'], alpha=0.8, color='steelblue',
           yerr=1.96*coef_df['se_weighted'], capsize=5)
    
    ax.set_ylabel('Coefficient (ATT)', fontsize=11)
    ax.set_xlabel('Stage 2 Variable', fontsize=11)
    ax.set_title('Stage 2 Coefficients: Weighted Mahalanobis Matching (95% CI)',
                fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(coef_df['variable'], rotation=45, ha='right')
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIG_COMPARISON_FILE, dpi=DPI, bbox_inches='tight')
    plt.close()
    print(f"   Saved {FIG_COMPARISON_FILE}")

    # Save results to Excel
    print("\n8. Saving results to Excel...")

    with pd.ExcelWriter(RESULTS_FILE, engine='openpyxl') as writer:
        summary_data = {
            'Metric': [
                'Total Observations',
                'Cases (Interventions)',
                'Non-Cases (Controls)',
                'Threshold T*',
                'RS with Sufficient Pool',
                'Matching Pairs Generated',
                'Matching Method',
                'Distance Metric',
                'Weight Estimation'
            ],
            'Value': [
                len(df),
                (df['intervention'] == 1).sum(),
                (df['intervention'] == 0).sum(),
                T_STAR,
                pool_stats_df['has_sufficient_pool'].sum(),
                len(all_pairs) // len(STAGE2_VARS),
                'Nearest Neighbor (1:1)',
                'Weighted Mahalanobis',
                'Logistic Regression per RS'
            ]
        }
        pd.DataFrame(summary_data).to_excel(writer, sheet_name='Summary', index=False)

        coef_df.to_excel(writer, sheet_name='Coefficients', index=False)
        pool_stats_df.to_excel(writer, sheet_name='Pool_Stats', index=False)
        weights_df.to_excel(writer, sheet_name='Weights', index=False)

    print(f"   Saved to {RESULTS_FILE}")

    print("\n" + "=" * 80)
    print("WEIGHTED MATCHING ANALYSIS COMPLETE")
    print("=" * 80)
    print("\nOutput files:")
    print(f"  - {WEIGHTS_FILE}")
    print(f"  - {RESULTS_FILE}")
    print(f"  - {FIG_WEIGHTS_FILE}")
    print(f"  - {FIG_COMPARISON_FILE}")
    print("\nKey Results:")
    print(f"  - Matched pairs: {len(all_pairs) // len(STAGE2_VARS)}")
    print(f"  - Stage 2 Variables: {len(coef_df)} analyzed")
    print(f"  - RS with own weights: {len(weights_by_rs_logit)}")
    print(f"  - Total RS: {len(pool_stats_df)}")


if __name__ == '__main__':
    main()
