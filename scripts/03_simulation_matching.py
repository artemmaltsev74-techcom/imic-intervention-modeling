#!/usr/bin/env python3
"""
Module 03: Simulation Matching with 1000 simulations per configuration
Implements probabilistic matching and multiple regression configurations
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.spatial.distance import mahalanobis
from scipy.stats import chi2
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import openpyxl
from openpyxl.utils.dataframe import dataframe_to_rows

warnings.filterwarnings('ignore')

# Set random seeds
np.random.seed(42)

# Configuration
BASE_DIR = Path(__file__).parent.parent
DATA_FILE = BASE_DIR / 'results' / 'assembled_data.csv'
OUTPUT_DIR = BASE_DIR / 'results'
SCRIPT_DIR = BASE_DIR / 'scripts'

# Russian label mapping
RUSSIAN_LABELS = {
    'atop_defense1': 'Оборонительный альянс',
    'IdealPointDistance1': 'Позиции ГА ООН',
    'int_sec_terror_FOE': 'Терроризм',
    'strategic_goods': 'Стратег. ресурсы',
    'c_hum_crisis': 'Гуманитарный кризис',
    'high_trade_dep': 'Торговая зависимость',
    'right1': 'Правопопулист',
    'Ex.Ante.Aggr.MAX.1': 'Парлам. вето',
    'h_polcon3': 'Вето-игроки',
    'int_sec_refugees': 'Потоки беженцев',
    'troops_normalized': 'Военные развёртывания'
}

def one_simulation(df, matching_vars, regression_vars, n_controls=20, seed=None):
    """
    One stochastic simulation of matching and logit estimation.

    Parameters:
    -----------
    df : DataFrame
        Full dataset
    matching_vars : list
        Variables for Mahalanobis distance matching
    regression_vars : list
        Variables for logit regression (Stage 2)
    n_controls : int
        Number of controls to match per case
    seed : int, optional
        Random seed for this simulation

    Returns:
    --------
    dict with keys: coef, se, pval, converged
    """
    if seed is not None:
        np.random.seed(seed)

    # Create a copy
    work_df = df.copy()

    # Identify cases
    cases_idx = work_df[work_df['intervention'] == 1].index.tolist()

    matched_data = []

    for case_idx in cases_idx:
        case_row = work_df.loc[case_idx]
        refsubject = case_row['refsubject_cow']

        # Find non-cases with same refsubject_cow
        non_cases = work_df[
            (work_df['refsubject_cow'] == refsubject) &
            (work_df['intervention'] == 0)
        ].copy()

        if len(non_cases) == 0:
            continue

        # Include the case itself
        matched_data.append(case_row)

        # Compute Mahalanobis distance from case to each non-case
        if len(non_cases) == 1:
            # If only one non-case, automatically select it
            matched_data.append(non_cases.iloc[0])
            continue

        # Check if matching variables exist and are numeric
        # Use only matching_vars that are available and have no NaN in case
        available_vars = [v for v in matching_vars if v in case_row.index]
        available_vars = [v for v in available_vars if not pd.isna(case_row[v])]

        if len(available_vars) == 0:
            # Fall back: just randomly sample
            n_to_sample = min(n_controls, len(non_cases))
            sampled_indices = np.random.choice(len(non_cases), size=n_to_sample, replace=True)
            for idx in sampled_indices:
                matched_data.append(non_cases.iloc[idx])
            continue

        case_vals = case_row[available_vars].values.astype(float)
        non_case_vals = non_cases[available_vars].values.astype(float)

        # Remove rows with NaN in non_cases
        non_nan_mask = ~np.isnan(non_case_vals).any(axis=1)
        if non_nan_mask.sum() == 0:
            # No valid non-cases - skip
            continue

        non_case_vals = non_case_vals[non_nan_mask]
        valid_non_cases = non_cases[non_nan_mask]

        # Compute covariance matrix for Mahalanobis distance
        try:
            if len(non_case_vals) == 1:
                # Only one valid control - use it
                matched_data.append(valid_non_cases.iloc[0])
                continue

            cov_matrix = np.cov(non_case_vals.T)

            # Handle singular covariance matrix
            if cov_matrix.ndim == 0:
                # Single dimension - use as variance
                distances = np.abs(non_case_vals.flatten() - case_vals[0]) / np.sqrt(cov_matrix + 1e-10)
            else:
                # Check condition number
                cond = np.linalg.cond(cov_matrix)
                if cond > 1e10:
                    # Use pseudo-inverse for ill-conditioned matrix
                    inv_cov = np.linalg.pinv(cov_matrix)
                else:
                    inv_cov = np.linalg.inv(cov_matrix)

                distances = np.array([
                    np.sqrt(mahalanobis(case_vals, row, inv_cov))
                    for row in non_case_vals
                ])
        except (np.linalg.LinAlgError, ValueError):
            # Use Euclidean distance as fallback
            distances = np.linalg.norm(non_case_vals - case_vals, axis=1)

        # Convert distances to probabilities: p = 1/(d + epsilon)
        distances = np.nan_to_num(distances, nan=np.inf)  # Replace NaN with inf
        probs = 1.0 / (distances + 1e-6)
        probs = np.nan_to_num(probs, nan=0)  # Replace any remaining NaN with 0

        # Handle case where all probabilities are 0 or NaN
        if probs.sum() <= 0:
            # Uniform probabilities as fallback
            probs = np.ones(len(valid_non_cases)) / len(valid_non_cases)
        else:
            probs = probs / probs.sum()  # Normalize

        # Sample controls with replacement according to probabilities
        n_to_sample = min(n_controls, len(valid_non_cases))
        sampled_indices = np.random.choice(
            len(valid_non_cases),
            size=n_to_sample,
            replace=True,
            p=probs
        )

        for idx in sampled_indices:
            matched_data.append(valid_non_cases.iloc[idx])

    if len(matched_data) == 0:
        return {'coef': {}, 'se': {}, 'pval': {}, 'converged': False}

    matched_df = pd.DataFrame(matched_data)

    # Drop rows with missing values in regression variables or intervention
    matched_df = matched_df.dropna(subset=['intervention'] + regression_vars)

    if len(matched_df) < 5:
        return {'coef': {}, 'se': {}, 'pval': {}, 'converged': False}

    # Prepare data for regression
    y = matched_df['intervention'].values
    X = matched_df[regression_vars].copy()

    # Drop zero-variance columns
    var_mask = X.std() > 1e-10
    X = X[var_mask[var_mask].index]

    if len(X.columns) == 0:
        return {'coef': {}, 'se': {}, 'pval': {}, 'converged': False}

    # Add constant
    X = sm.add_constant(X)

    # Fit logit model with method cascade
    model = None
    for method in ['newton', 'bfgs', 'lbfgs', 'nm']:
        try:
            model = sm.Logit(y, X).fit(disp=0, maxiter=300, method=method)
            if model.mle_retvals is not None and model.mle_retvals.get('converged'):
                break
        except Exception as e:
            continue

    if model is None:
        return {'coef': {}, 'se': {}, 'pval': {}, 'converged': False}

    # Extract results
    converged = model.mle_retvals['converged'] if (hasattr(model, 'mle_retvals') and model.mle_retvals is not None) else True

    result_dict = {
        'coef': dict(zip(model.params.index, model.params.values)),
        'se': dict(zip(model.bse.index, model.bse.values)),
        'pval': dict(zip(model.pvalues.index, model.pvalues.values)),
        'converged': converged
    }

    return result_dict


def run_simulations(df, matching_vars, regression_vars, n_sims=1000, n_controls=20, config_name=''):
    """
    Run multiple simulations and collect results.
    """
    results = []
    converged_count = 0

    for sim_idx in range(n_sims):
        # Set seed for each simulation
        seed = 42 + sim_idx

        result = one_simulation(df, matching_vars, regression_vars, n_controls, seed=seed)

        if result['converged']:
            converged_count += 1

        result['sim_idx'] = sim_idx
        result['config'] = config_name
        results.append(result)

        if (sim_idx + 1) % 100 == 0:
            print(f"  [{config_name}] Completed {sim_idx + 1}/{n_sims} simulations...")

    return results, converged_count


def deterministic_matching(df, matching_vars, regression_vars, n_controls=20):
    """
    Deterministic matching: nearest N by Mahalanobis distance (no stochasticity).
    """
    cases_idx = df[df['intervention'] == 1].index.tolist()
    matched_data = []

    for case_idx in cases_idx:
        case_row = df.loc[case_idx]
        refsubject = case_row['refsubject_cow']

        non_cases = df[
            (df['refsubject_cow'] == refsubject) &
            (df['intervention'] == 0)
        ].copy()

        if len(non_cases) == 0:
            continue

        matched_data.append(case_row)

        if len(non_cases) == 1:
            matched_data.append(non_cases.iloc[0])
            continue

        # Use only matching_vars that are available and have no NaN in case
        available_vars = [v for v in matching_vars if v in case_row.index]
        available_vars = [v for v in available_vars if not pd.isna(case_row[v])]

        if len(available_vars) == 0:
            # Fall back: just take first N
            n_to_take = min(n_controls, len(non_cases))
            for i in range(n_to_take):
                matched_data.append(non_cases.iloc[i])
            continue

        case_vals = case_row[available_vars].values.astype(float)
        non_case_vals = non_cases[available_vars].values.astype(float)

        # Remove rows with NaN
        non_nan_mask = ~np.isnan(non_case_vals).any(axis=1)
        if non_nan_mask.sum() == 0:
            continue

        non_case_vals = non_case_vals[non_nan_mask]
        valid_non_cases = non_cases[non_nan_mask]

        try:
            if len(non_case_vals) == 1:
                matched_data.append(valid_non_cases.iloc[0])
                continue

            cov_matrix = np.cov(non_case_vals.T)
            if cov_matrix.ndim == 0:
                distances = np.abs(non_case_vals.flatten() - case_vals[0]) / np.sqrt(cov_matrix + 1e-10)
            else:
                cond = np.linalg.cond(cov_matrix)
                if cond > 1e10:
                    inv_cov = np.linalg.pinv(cov_matrix)
                else:
                    inv_cov = np.linalg.inv(cov_matrix)

                distances = np.array([
                    np.sqrt(mahalanobis(case_vals, row, inv_cov))
                    for row in non_case_vals
                ])
        except (np.linalg.LinAlgError, ValueError):
            # Euclidean distance fallback
            distances = np.linalg.norm(non_case_vals - case_vals, axis=1)

        # Select nearest N
        nearest_indices = np.argsort(distances)[:min(n_controls, len(valid_non_cases))]
        for idx in nearest_indices:
            matched_data.append(valid_non_cases.iloc[idx])

    if len(matched_data) == 0:
        return {'coef': {}, 'se': {}, 'pval': {}, 'converged': False}

    matched_df = pd.DataFrame(matched_data)
    matched_df = matched_df.dropna(subset=['intervention'] + regression_vars)

    if len(matched_df) < 5:
        return {'coef': {}, 'se': {}, 'pval': {}, 'converged': False}

    y = matched_df['intervention'].values
    X = matched_df[regression_vars].copy()
    var_mask = X.std() > 1e-10
    X = X[var_mask[var_mask].index]

    if len(X.columns) == 0:
        return {'coef': {}, 'se': {}, 'pval': {}, 'converged': False}

    X = sm.add_constant(X)

    model = None
    for method in ['newton', 'bfgs', 'lbfgs', 'nm']:
        try:
            model = sm.Logit(y, X).fit(disp=0, maxiter=300, method=method)
            break
        except:
            continue

    if model is None:
        return {'coef': {}, 'se': {}, 'pval': {}, 'converged': False}

    converged = model.mle_retvals['converged'] if (hasattr(model, 'mle_retvals') and model.mle_retvals is not None) else True

    return {
        'coef': dict(zip(model.params.index, model.params.values)),
        'se': dict(zip(model.bse.index, model.bse.values)),
        'pval': dict(zip(model.pvalues.index, model.pvalues.values)),
        'converged': converged
    }


def compute_summary_stats(results_list, regression_vars):
    """
    Compute summary statistics across simulations.
    """
    # Collect coefficients, SEs, p-values for each variable
    coef_dict = {var: [] for var in regression_vars}
    se_dict = {var: [] for var in regression_vars}
    pval_dict = {var: [] for var in regression_vars}

    for result in results_list:
        if not result['converged'] or not result['coef']:
            continue

        for var in regression_vars:
            if var in result['coef']:
                coef_dict[var].append(result['coef'][var])
                se_dict[var].append(result['se'].get(var, np.nan))
                pval_dict[var].append(result['pval'].get(var, np.nan))

    # Compute stats
    summary = {}
    for var in regression_vars:
        if len(coef_dict[var]) == 0:
            summary[var] = {
                'mean': np.nan, 'median': np.nan, 'std': np.nan,
                'ci_2.5': np.nan, 'ci_97.5': np.nan,
                'share_sig': np.nan, 'share_positive': np.nan, 'share_negative': np.nan,
                'n_converged': 0
            }
        else:
            coefs = np.array(coef_dict[var])
            pvals = np.array(pval_dict[var])

            summary[var] = {
                'mean': np.nanmean(coefs),
                'median': np.nanmedian(coefs),
                'std': np.nanstd(coefs),
                'ci_2.5': np.nanpercentile(coefs, 2.5),
                'ci_97.5': np.nanpercentile(coefs, 97.5),
                'share_sig': np.mean(pvals < 0.05),
                'share_positive': np.mean(coefs > 0),
                'share_negative': np.mean(coefs < 0),
                'n_converged': len(coefs)
            }

    return summary


def main():
    print("="*80)
    print("MODULE 03: SIMULATION MATCHING WITH 1000 SIMULATIONS")
    print("="*80)

    # Load data
    print("\n1. Loading data...")
    df = pd.read_csv(DATA_FILE)
    print(f"   Loaded {len(df)} rows, {len(df[df['intervention']==1])} cases")

    # Define configurations
    n_sims = 1000
    n_controls = 20

    regression_vars = [
        'atop_defense1', 'IdealPointDistance1', 'int_sec_terror_FOE', 'strategic_goods',
        'c_hum_crisis', 'high_trade_dep', 'right1', 'Ex.Ante.Aggr.MAX.1',
        'h_polcon3', 'int_sec_refugees', 'troops_normalized'
    ]

    configs = {
        'Config_A': {
            'matching': ['LN_mindist', 'land_contig', 'hegemony_mean'],
            'label': 'Minimal (3 vars)'
        },
        'Config_B': {
            'matching': ['LN_mindist', 'land_contig', 'hegemony_mean', 'atop_defense',
                        'IdealPointDistance', 'colonial_contiguity', 'tek_link'],
            'label': 'Extended (7 vars)'
        },
        'Config_C': {
            'matching': ['LN_mindist', 'land_contig', 'hegemony_mean', 'atop_defense',
                        'IdealPointDistance', 'colonial_contiguity', 'tek_link',
                        'polity2_ro', 'MMP_subject', 'troops_normalized'],
            'label': 'Full (10 vars)'
        }
    }

    # Storage for all results
    all_results = {}
    summaries = {}
    deterministic_results = {}
    all_coefs_list = []

    # Run simulations for each configuration
    for config_name, config_info in configs.items():
        print(f"\n2. Running {n_sims} simulations for {config_name} ({config_info['label']})...")

        results, converged_count = run_simulations(
            df,
            config_info['matching'],
            regression_vars,
            n_sims=n_sims,
            n_controls=n_controls,
            config_name=config_name
        )

        print(f"   Converged: {converged_count}/{n_sims} ({100*converged_count/n_sims:.1f}%)")

        all_results[config_name] = results

        # Compute summary statistics
        summary = compute_summary_stats(results, regression_vars)
        summaries[config_name] = summary

        # Deterministic matching for comparison
        print(f"   Running deterministic matching...")
        determ_result = deterministic_matching(
            df,
            config_info['matching'],
            regression_vars,
            n_controls=n_controls
        )
        deterministic_results[config_name] = determ_result

        # Collect all coefficients for later analysis
        for result in results:
            if result['converged'] and result['coef']:
                for var in regression_vars:
                    if var in result['coef']:
                        all_coefs_list.append({
                            'variable': var,
                            'config': config_name,
                            'coefficient': result['coef'][var],
                            'se': result['se'].get(var, np.nan),
                            'pval': result['pval'].get(var, np.nan),
                            'sim_idx': result['sim_idx']
                        })

    # Prepare output summaries as DataFrames
    summary_dfs = {}
    for config_name, summary in summaries.items():
        df_summary = pd.DataFrame(summary).T
        df_summary['variable'] = df_summary.index
        df_summary = df_summary[['variable', 'mean', 'median', 'std', 'ci_2.5', 'ci_97.5',
                                  'share_sig', 'share_positive', 'share_negative', 'n_converged']]
        summary_dfs[config_name] = df_summary

    # All coefficients DataFrame
    df_all_coefs = pd.DataFrame(all_coefs_list)

    # Calculate model performance metrics
    print("\n3. Computing full-sample performance metrics...")

    metrics_data = []
    for config_name in configs.keys():
        # Get all predictions (cases + matched non-cases get predictions, non-matched non-cases get 0)
        pred_df = df.copy()
        pred_df['pred_prob'] = 0.0
        pred_df['pred_binary'] = 0

        # For a rough estimate, use median coefficient from simulations
        results_for_config = all_results[config_name]
        converged_results = [r for r in results_for_config if r['converged'] and r['coef']]

        if converged_results:
            # Use first converged result for predictions
            result = converged_results[0]

            # Simple prediction on matched sample
            for var in regression_vars:
                if var not in pred_df.columns:
                    pred_df[var] = 0.0

            # Logit prediction
            X = pred_df[regression_vars].fillna(0)
            X = sm.add_constant(X)

            # Use median coefficients
            median_coefs = {}
            for var in regression_vars:
                coefs_for_var = [r['coef'].get(var, 0) for r in converged_results]
                median_coefs[var] = np.median(coefs_for_var) if coefs_for_var else 0

            const_coefs = [r['coef'].get('const', 0) for r in converged_results]
            median_coefs['const'] = np.median(const_coefs) if const_coefs else 0

            # Compute linear predictor
            linear_pred = X['const'] * median_coefs['const']
            for var in regression_vars:
                linear_pred += X[var] * median_coefs[var]

            # Convert to probability
            pred_df['pred_prob'] = 1 / (1 + np.exp(-linear_pred))
            pred_df['pred_binary'] = (pred_df['pred_prob'] > 0.5).astype(int)

        # Calculate metrics
        y_true = pred_df['intervention'].values
        y_pred_prob = pred_df['pred_prob'].values
        y_pred_binary = pred_df['pred_binary'].values

        try:
            roc_auc = roc_auc_score(y_true, y_pred_prob)
        except:
            roc_auc = np.nan

        try:
            precision, recall, _ = precision_recall_curve(y_true, y_pred_prob)
            pr_auc = auc(recall, precision)
        except:
            pr_auc = np.nan

        try:
            precision = np.sum((y_pred_binary == 1) & (y_true == 1)) / np.sum(y_pred_binary == 1) if np.sum(y_pred_binary) > 0 else np.nan
        except:
            precision = np.nan

        try:
            recall = np.sum((y_pred_binary == 1) & (y_true == 1)) / np.sum(y_true == 1) if np.sum(y_true) > 0 else np.nan
        except:
            recall = np.nan

        metrics_data.append({
            'config': config_name,
            'ROC_AUC': roc_auc,
            'PR_AUC': pr_auc,
            'Precision': precision,
            'Recall': recall,
            'N_cases': np.sum(y_true),
            'N_total': len(y_true)
        })

    df_metrics = pd.DataFrame(metrics_data)

    # Pool statistics
    print("\n4. Computing pool statistics...")
    pool_data = []
    for config_name, config_info in configs.items():
        for _, row in df.iterrows():
            if row['intervention'] == 1:
                refsubject = row['refsubject_cow']
                pool_size = len(df[(df['refsubject_cow'] == refsubject) & (df['intervention'] == 0)])
                pool_data.append({
                    'config': config_name,
                    'pool_size': pool_size,
                    'n_controls_matched': min(pool_size, n_controls)
                })

    df_pools = pd.DataFrame(pool_data)

    # Covariance condition numbers
    print("\n5. Computing condition numbers...")
    cond_numbers = []
    for config_name, config_info in configs.items():
        matching_vars = config_info['matching']

        # Non-missing data
        data_clean = df[['intervention'] + matching_vars].dropna()

        if len(data_clean) > len(matching_vars):
            X = data_clean[matching_vars].values
            try:
                cov = np.cov(X.T)
                cond = np.linalg.cond(cov)
            except:
                cond = np.nan
        else:
            cond = np.nan

        cond_numbers.append({
            'config': config_name,
            'n_matching_vars': len(matching_vars),
            'condition_number': cond
        })

    df_cond = pd.DataFrame(cond_numbers)

    # Save all results to Excel
    print("\n6. Saving results to Excel...")
    output_file = OUTPUT_DIR / 'simulation_results_all.xlsx'

    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        summary_dfs['Config_A'].to_excel(writer, sheet_name='summary_A', index=False)
        summary_dfs['Config_B'].to_excel(writer, sheet_name='summary_B', index=False)
        summary_dfs['Config_C'].to_excel(writer, sheet_name='summary_C', index=False)
        df_all_coefs.to_excel(writer, sheet_name='all_coefficients', index=False)
        df_metrics.to_excel(writer, sheet_name='metrics', index=False)
        df_pools.to_excel(writer, sheet_name='pool_stats', index=False)
        df_cond.to_excel(writer, sheet_name='condition_numbers', index=False)

    print(f"   Saved to {output_file}")

    # Create visualizations
    print("\n7. Creating visualizations...")

    # Set plot style
    plt.style.use('seaborn-v0_8-darkgrid')
    sns.set_palette("husl")

    # 1. Violin plots for Config B
    print("   - Violin plot (Config B)...")
    config_b_data = df_all_coefs[df_all_coefs['config'] == 'Config_B'].copy()
    config_b_data['variable_label'] = config_b_data['variable'].map(RUSSIAN_LABELS)

    fig, ax = plt.subplots(figsize=(14, 8))
    sns.violinplot(data=config_b_data, x='variable_label', y='coefficient', ax=ax)
    ax.axhline(y=0, color='red', linestyle='--', alpha=0.5)
    ax.set_xlabel('Переменная', fontsize=12, fontfamily='DejaVu Sans')
    ax.set_ylabel('Коэффициент', fontsize=12, fontfamily='DejaVu Sans')
    ax.set_title('Распределение коэффициентов (Config B, 1000 симуляций)',
                 fontsize=14, fontfamily='DejaVu Sans', fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'fig_violin_coefficients.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("     Saved: fig_violin_coefficients.png")

    # 2. Stability heatmap (share of significant simulations)
    print("   - Stability heatmap...")
    stability_data = []
    for config in configs.keys():
        config_vars = summary_dfs[config]
        for _, row in config_vars.iterrows():
            stability_data.append({
                'config': config,
                'variable': RUSSIAN_LABELS.get(row['variable'], row['variable']),
                'share_sig': row['share_sig'] * 100
            })

    df_stability = pd.DataFrame(stability_data)
    pivot_stability = df_stability.pivot(index='variable', columns='config', values='share_sig')

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(pivot_stability, annot=True, fmt='.1f', cmap='RdYlGn', vmin=0, vmax=100, ax=ax,
                cbar_kws={'label': 'Доля значимых симуляций (%)'})
    ax.set_title('Стабильность результатов: доля p < 0.05',
                 fontsize=14, fontfamily='DejaVu Sans', fontweight='bold')
    ax.set_xlabel('Конфигурация', fontsize=12, fontfamily='DejaVu Sans')
    ax.set_ylabel('Переменная', fontsize=12, fontfamily='DejaVu Sans')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'fig_stability_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("     Saved: fig_stability_heatmap.png")

    # 3. Probability vs Deterministic
    print("   - Probability vs Deterministic...")
    comparison_data = []
    for config in configs.keys():
        config_summ = summary_dfs[config]
        determ = deterministic_results[config]

        for _, row in config_summ.iterrows():
            var = row['variable']
            sim_median = row['median']
            determ_coef = determ['coef'].get(var, np.nan)

            comparison_data.append({
                'config': config,
                'variable': RUSSIAN_LABELS.get(var, var),
                'sim_median': sim_median,
                'determ_coef': determ_coef
            })

    df_comparison = pd.DataFrame(comparison_data)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for idx, config in enumerate(configs.keys()):
        data = df_comparison[df_comparison['config'] == config].dropna()
        ax = axes[idx]
        ax.scatter(data['determ_coef'], data['sim_median'], s=100, alpha=0.6)

        # Add regression line
        if len(data) > 1:
            z = np.polyfit(data['determ_coef'], data['sim_median'], 1)
            p = np.poly1d(z)
            x_line = np.linspace(data['determ_coef'].min(), data['determ_coef'].max(), 100)
            ax.plot(x_line, p(x_line), "r--", alpha=0.8)

        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.3)
        ax.axvline(x=0, color='gray', linestyle='--', alpha=0.3)
        ax.set_xlabel('Детерминированное', fontsize=10, fontfamily='DejaVu Sans')
        ax.set_ylabel('Вероятностное (медиана)', fontsize=10, fontfamily='DejaVu Sans')
        ax.set_title(configs[config]['label'], fontsize=11, fontfamily='DejaVu Sans', fontweight='bold')
        ax.grid(True, alpha=0.3)

    plt.suptitle('Сравнение вероятностного и детерминированного подходов',
                 fontsize=13, fontfamily='DejaVu Sans', fontweight='bold')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'fig_prob_vs_determ.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("     Saved: fig_prob_vs_determ.png")

    # 4. Coefficient comparison if baseline exists
    print("   - Checking for baseline comparison...")
    baseline_file = OUTPUT_DIR / 'baseline_m5_results.csv'
    if baseline_file.exists():
        print("     Found baseline, creating comparison plot...")
        df_baseline = pd.read_csv(baseline_file)

        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        for idx, config in enumerate(configs.keys()):
            config_summ = summary_dfs[config]
            ax = axes[idx]

            variables_to_plot = []
            baseline_coefs = []
            sim_medians = []

            for var in regression_vars:
                if var in df_baseline['variable'].values:
                    baseline_row = df_baseline[df_baseline['variable'] == var]
                    if not baseline_row.empty:
                        baseline_coef = baseline_row['coef'].values[0]

                        sim_row = config_summ[config_summ['variable'] == var]
                        if not sim_row.empty:
                            sim_median = sim_row['median'].values[0]

                            if not np.isnan(baseline_coef) and not np.isnan(sim_median):
                                variables_to_plot.append(RUSSIAN_LABELS.get(var, var))
                                baseline_coefs.append(baseline_coef)
                                sim_medians.append(sim_median)

            if variables_to_plot:
                x = np.arange(len(variables_to_plot))
                width = 0.35

                ax.bar(x - width/2, baseline_coefs, width, label='Baseline M5', alpha=0.8)
                ax.bar(x + width/2, sim_medians, width, label='Config', alpha=0.8)

                ax.set_xlabel('Переменная', fontsize=10, fontfamily='DejaVu Sans')
                ax.set_ylabel('Коэффициент', fontsize=10, fontfamily='DejaVu Sans')
                ax.set_title(configs[config]['label'], fontsize=11, fontfamily='DejaVu Sans', fontweight='bold')
                ax.set_xticks(x)
                ax.set_xticklabels(variables_to_plot, rotation=45, ha='right', fontsize=9)
                ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
                ax.legend()
                ax.grid(True, alpha=0.3, axis='y')

        plt.suptitle('Сравнение с базовой моделью (M5)',
                     fontsize=13, fontfamily='DejaVu Sans', fontweight='bold')
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'fig_coef_comparison_baseline.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("     Saved: fig_coef_comparison_baseline.png")
    else:
        print("     Baseline file not found, skipping comparison plot")

    # Summary statistics
    print("\n" + "="*80)
    print("SUMMARY STATISTICS")
    print("="*80)

    for config in configs.keys():
        print(f"\n{config} ({configs[config]['label']}):")
        print(f"  Convergence rate: {len([r for r in all_results[config] if r['converged']])}/1000")

        summ = summaries[config]
        print(f"  Key findings:")

        # Most significant variables
        sig_vars = [(var, summ[var]['share_sig']) for var in regression_vars
                    if summ[var]['share_sig'] > 0.5]
        sig_vars.sort(key=lambda x: -x[1])

        if sig_vars:
            print(f"    Variables significant in >50% of simulations:")
            for var, sig_share in sig_vars[:3]:
                print(f"      - {var}: {sig_share*100:.1f}%")

    print(f"\nPerformance metrics:")
    print(df_metrics.to_string(index=False))

    print(f"\nCondition numbers:")
    print(df_cond.to_string(index=False))

    print("\n" + "="*80)
    print("COMPLETED: All outputs saved to results/")
    print("="*80)


if __name__ == '__main__':
    main()
