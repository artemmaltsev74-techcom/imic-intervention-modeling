#!/usr/bin/env python3
"""
Module 10: Extended-View Panel Assembly for armed interventions project.

Load extended_view.csv and merge with external dyadic and monadic data sources.
Construct onset variable, derive key variables, handle missings, and output.
"""

import pandas as pd
import numpy as np
import os
from pathlib import Path
import warnings
import gc

warnings.filterwarnings('ignore')

# Set up paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / 'data'
RESULTS_DIR = BASE_DIR / 'results'
RESULTS_DIR.mkdir(exist_ok=True)

print("="*80)
print("MODULE 10: Extended-View Panel Assembly")
print("="*80)

# ============================================================================
# 1. LOAD AND INSPECT EXTENDED_VIEW.CSV
# ============================================================================
print("\n[1] Loading extended_view.csv...")
df_base = pd.read_csv(DATA_DIR / 'extended_view.csv', encoding='utf-8', low_memory=False)

print(f"  Shape: {df_base.shape}")
print(f"  Columns: {len(df_base.columns)}")
print(f"\n  Column names (first 20):")
print(df_base.columns.tolist()[:20])

# Strip quotes from column names if present
df_base.columns = df_base.columns.str.strip('"')

# Key columns check
key_cols = ['refsubject_cow', 'refobject_cow', 'year', 'c_id', 'i_case']
print(f"\n  Key columns present: {all(col in df_base.columns for col in key_cols)}")

# ============================================================================
# 2. CONSTRUCT ONSET VARIABLE
# ============================================================================
print("\n[2] Constructing onset variable...")

# Ensure key columns are proper dtype
df_base['refsubject_cow'] = pd.to_numeric(df_base['refsubject_cow'], errors='coerce')
df_base['refobject_cow'] = pd.to_numeric(df_base['refobject_cow'], errors='coerce')
df_base['year'] = pd.to_numeric(df_base['year'], errors='coerce')
df_base['i_case'] = pd.to_numeric(df_base['i_case'], errors='coerce')

# Sort by conflict and year to identify onsets
df_base = df_base.sort_values(['c_id', 'refsubject_cow', 'refobject_cow', 'year']).reset_index(drop=True)

# Create lag of i_case within groups
df_base['i_case_lag'] = df_base.groupby(['c_id', 'refsubject_cow', 'refobject_cow'])['i_case'].shift(1)

# Onset = i_case==1 and (lag(i_case)==0 or lag is null)
df_base['onset'] = ((df_base['i_case'] == 1) &
                     ((df_base['i_case_lag'] == 0) | (df_base['i_case_lag'].isna())))

# Drop the lag column
df_base = df_base.drop(columns=['i_case_lag'])

print(f"  i_case prevalence: {df_base['i_case'].sum()} / {len(df_base)} = {100*df_base['i_case'].mean():.2f}%")
print(f"  Onset prevalence: {df_base['onset'].sum()} / {len(df_base)} = {100*df_base['onset'].mean():.2f}%")

# ============================================================================
# 3. MERGE DYADIC SOURCES
# ============================================================================
print("\n[3] Merging dyadic sources...")

# testdata1
print("  Loading testdata1...")
df_test = pd.read_csv(DATA_DIR / 'testdata1.csv', encoding='latin-1', low_memory=False)
df_test.columns = df_test.columns.str.strip('"')
df_test['ccode1'] = pd.to_numeric(df_test['ccode1'], errors='coerce')
df_test['ccode2'] = pd.to_numeric(df_test['ccode2'], errors='coerce')
df_test['year'] = pd.to_numeric(df_test['year'], errors='coerce')
print(f"    shape {df_test.shape}")

df_base = df_base.merge(df_test,
                        left_on=['refsubject_cow', 'refobject_cow', 'year'],
                        right_on=['ccode1', 'ccode2', 'year'],
                        how='left')
df_base = df_base.drop(columns=['ccode1', 'ccode2'], errors='ignore')
del df_test
gc.collect()

# AgreementScores
print("  Loading AgreementScores...")
df_agree = pd.read_csv(DATA_DIR / 'AgreementScores.csv', encoding='latin-1', low_memory=False)
df_agree.columns = df_agree.columns.str.strip('"')
df_agree['ccode1'] = pd.to_numeric(df_agree['ccode1'], errors='coerce')
df_agree['ccode2'] = pd.to_numeric(df_agree['ccode2'], errors='coerce')
df_agree['year'] = pd.to_numeric(df_agree['year'], errors='coerce')
print(f"    shape {df_agree.shape}")

df_base = df_base.merge(df_agree,
                        left_on=['refsubject_cow', 'refobject_cow', 'year'],
                        right_on=['ccode1', 'ccode2', 'year'],
                        how='left')
df_base = df_base.drop(columns=['ccode1', 'ccode2'], errors='ignore')
del df_agree
gc.collect()

# direct_contiguity
print("  Loading direct_contiguity...")
df_contig = pd.read_csv(DATA_DIR / 'direct_contiguity.csv', encoding='latin-1', low_memory=False)
df_contig.columns = df_contig.columns.str.strip('"')
df_contig['ccode1'] = pd.to_numeric(df_contig['ccode1'], errors='coerce')
df_contig['ccode2'] = pd.to_numeric(df_contig['ccode2'], errors='coerce')
df_contig['year'] = pd.to_numeric(df_contig['year'], errors='coerce')
print(f"    shape {df_contig.shape}")

df_base = df_base.merge(df_contig,
                        left_on=['refsubject_cow', 'refobject_cow', 'year'],
                        right_on=['ccode1', 'ccode2', 'year'],
                        how='left')
df_base = df_base.drop(columns=['ccode1', 'ccode2'], errors='ignore')
del df_contig
gc.collect()

# ============================================================================
# 4. MERGE MONADIC SOURCES
# ============================================================================
print("\n[4] Merging monadic sources...")

# polity5_interventions
print("  Loading polity5_interventions...")
df_polity = pd.read_csv(DATA_DIR / 'polity5_interventions.csv', encoding='latin-1', low_memory=False)
df_polity.columns = df_polity.columns.str.strip('"')
df_polity['ccode'] = pd.to_numeric(df_polity['ccode'], errors='coerce')
df_polity['year'] = pd.to_numeric(df_polity['year'], errors='coerce')
print(f"    shape {df_polity.shape}")

# Merge for refsubject (RS)
df_rs_polity = df_polity[['ccode', 'year', 'polity2', 'democ', 'xconst']].copy()
df_rs_polity.columns = ['refsubject_cow', 'year', 'polity2_rs', 'democ_rs', 'xconst_rs']
df_rs_polity['refsubject_cow'] = pd.to_numeric(df_rs_polity['refsubject_cow'], errors='coerce')
df_rs_polity['year'] = pd.to_numeric(df_rs_polity['year'], errors='coerce')

df_base = df_base.merge(df_rs_polity, on=['refsubject_cow', 'year'], how='left')

# Merge for refobject (RO)
df_ro_polity = df_polity[['ccode', 'year', 'polity2', 'democ', 'xconst']].copy()
df_ro_polity.columns = ['refobject_cow', 'year', 'polity2_ro', 'democ_ro', 'xconst_ro']
df_ro_polity['refobject_cow'] = pd.to_numeric(df_ro_polity['refobject_cow'], errors='coerce')
df_ro_polity['year'] = pd.to_numeric(df_ro_polity['year'], errors='coerce')

df_base = df_base.merge(df_ro_polity, on=['refobject_cow', 'year'], how='left')
del df_polity, df_rs_polity, df_ro_polity
gc.collect()

# NMC_DATASET
print("  Loading NMC_DATASET...")
df_nmc = pd.read_csv(DATA_DIR / 'NMC_DATASET.csv', encoding='latin-1', low_memory=False)
df_nmc.columns = df_nmc.columns.str.strip('"')
df_nmc['ccode'] = pd.to_numeric(df_nmc['ccode'], errors='coerce')
df_nmc['year'] = pd.to_numeric(df_nmc['year'], errors='coerce')
print(f"    shape {df_nmc.shape}")

# Merge for RS
df_rs_nmc = df_nmc[['ccode', 'year', 'milper', 'cinc']].copy()
df_rs_nmc.columns = ['refsubject_cow', 'year', 'milper_rs', 'cinc_rs']
df_rs_nmc['refsubject_cow'] = pd.to_numeric(df_rs_nmc['refsubject_cow'], errors='coerce')
df_rs_nmc['year'] = pd.to_numeric(df_rs_nmc['year'], errors='coerce')

df_base = df_base.merge(df_rs_nmc, on=['refsubject_cow', 'year'], how='left')

# Merge for RO
df_ro_nmc = df_nmc[['ccode', 'year', 'milper', 'cinc']].copy()
df_ro_nmc.columns = ['refobject_cow', 'year', 'milper_ro', 'cinc_ro']
df_ro_nmc['refobject_cow'] = pd.to_numeric(df_ro_nmc['refobject_cow'], errors='coerce')
df_ro_nmc['year'] = pd.to_numeric(df_ro_nmc['year'], errors='coerce')

df_base = df_base.merge(df_ro_nmc, on=['refobject_cow', 'year'], how='left')
del df_nmc, df_rs_nmc, df_ro_nmc
gc.collect()

# MMP.csv
print("  Loading MMP...")
df_mmp = pd.read_csv(DATA_DIR / 'MMP.csv', encoding='latin-1', low_memory=False)
df_mmp.columns = df_mmp.columns.str.strip('"')
df_mmp['ccode'] = pd.to_numeric(df_mmp['ccode'], errors='coerce')
df_mmp['year1'] = pd.to_numeric(df_mmp['year1'], errors='coerce')
df_mmp['MMP'] = pd.to_numeric(df_mmp['MMP'], errors='coerce')
print(f"    shape {df_mmp.shape}")

# Merge for RS
df_rs_mmp = df_mmp[['ccode', 'year1', 'MMP']].copy()
df_rs_mmp.columns = ['refsubject_cow', 'year', 'MMP_rs']
df_rs_mmp['refsubject_cow'] = pd.to_numeric(df_rs_mmp['refsubject_cow'], errors='coerce')
df_rs_mmp['year'] = pd.to_numeric(df_rs_mmp['year'], errors='coerce')

df_base = df_base.merge(df_rs_mmp, on=['refsubject_cow', 'year'], how='left')

# Merge for RO
df_ro_mmp = df_mmp[['ccode', 'year1', 'MMP']].copy()
df_ro_mmp.columns = ['refobject_cow', 'year', 'MMP_ro']
df_ro_mmp['refobject_cow'] = pd.to_numeric(df_ro_mmp['refobject_cow'], errors='coerce')
df_ro_mmp['year'] = pd.to_numeric(df_ro_mmp['year'], errors='coerce')

df_base = df_base.merge(df_ro_mmp, on=['refobject_cow', 'year'], how='left')
del df_mmp, df_rs_mmp, df_ro_mmp
gc.collect()

# ExAnte_data
print("  Loading ExAnte_data...")
df_exante = pd.read_csv(DATA_DIR / 'ExAnte_data.csv', encoding='latin-1', low_memory=False)
df_exante.columns = df_exante.columns.str.strip('"')
df_exante['ccode'] = pd.to_numeric(df_exante['ccode'], errors='coerce')
df_exante['year'] = pd.to_numeric(df_exante['year'], errors='coerce')
print(f"    shape {df_exante.shape}")

# Merge for RS
if 'Ex.Ante.Aggr.MAX.1' in df_exante.columns:
    df_rs_exante = df_exante[['ccode', 'year', 'Ex.Ante.Aggr.MAX.1']].copy()
    df_rs_exante.columns = ['refsubject_cow', 'year', 'exante_rs']
    df_rs_exante['refsubject_cow'] = pd.to_numeric(df_rs_exante['refsubject_cow'], errors='coerce')
    df_rs_exante['year'] = pd.to_numeric(df_rs_exante['year'], errors='coerce')
    df_base = df_base.merge(df_rs_exante, on=['refsubject_cow', 'year'], how='left')
    del df_rs_exante
del df_exante
gc.collect()

# QoG
print("  Loading QoG...")
df_qog = pd.read_csv(DATA_DIR / 'qog_std_ts_jan24.csv', encoding='latin-1', low_memory=False)
df_qog.columns = df_qog.columns.str.strip('"')
df_qog['ccode'] = pd.to_numeric(df_qog['ccode'], errors='coerce')
df_qog['year'] = pd.to_numeric(df_qog['year'], errors='coerce')
print(f"    shape {df_qog.shape}")

# Merge for RS
if 'h_polcon3' in df_qog.columns:
    df_rs_qog = df_qog[['ccode', 'year', 'h_polcon3']].copy()
    df_rs_qog.columns = ['refsubject_cow', 'year', 'h_polcon3_rs']
    df_rs_qog['refsubject_cow'] = pd.to_numeric(df_rs_qog['refsubject_cow'], errors='coerce')
    df_rs_qog['year'] = pd.to_numeric(df_rs_qog['year'], errors='coerce')
    df_base = df_base.merge(df_rs_qog, on=['refsubject_cow', 'year'], how='left')
    del df_rs_qog
del df_qog
gc.collect()

# IMDT
print("  Loading IMDT...")
df_imdt = pd.read_csv(DATA_DIR / 'IMDT_12_01_24.csv', encoding='latin-1', low_memory=False)
df_imdt.columns = df_imdt.columns.str.strip('"')
df_imdt['ccode1'] = pd.to_numeric(df_imdt['ccode1'], errors='coerce')
df_imdt['year'] = pd.to_numeric(df_imdt['year'], errors='coerce')
print(f"    shape {df_imdt.shape}")

if 'Troops' in df_imdt.columns:
    df_imdt['Troops'] = pd.to_numeric(df_imdt['Troops'], errors='coerce')
    df_imdt_agg = df_imdt.groupby(['ccode1', 'year'], as_index=False)['Troops'].sum()
    df_imdt_agg.columns = ['refsubject_cow', 'year', 'Troops_rs']
    df_imdt_agg['refsubject_cow'] = pd.to_numeric(df_imdt_agg['refsubject_cow'], errors='coerce')
    df_imdt_agg['year'] = pd.to_numeric(df_imdt_agg['year'], errors='coerce')
    df_base = df_base.merge(df_imdt_agg, on=['refsubject_cow', 'year'], how='left')
    del df_imdt_agg
del df_imdt
gc.collect()

# RWPL
print("  Loading RWPL...")
df_rwpl = pd.read_csv(DATA_DIR / 'dyadicdataRWPL.csv', encoding='latin-1', low_memory=False)
df_rwpl.columns = df_rwpl.columns.str.strip('"')
df_rwpl['ccode1'] = pd.to_numeric(df_rwpl['ccode1'], errors='coerce')
df_rwpl['year'] = pd.to_numeric(df_rwpl['year'], errors='coerce')
print(f"    shape {df_rwpl.shape}")

if 'right1' in df_rwpl.columns:
    df_rwpl['right1'] = pd.to_numeric(df_rwpl['right1'], errors='coerce')
    df_base = df_base.merge(df_rwpl[['ccode1', 'year', 'right1']],
                            left_on=['refsubject_cow', 'year'],
                            right_on=['ccode1', 'year'],
                            how='left')
    df_base = df_base.drop(columns=['ccode1'], errors='ignore')
del df_rwpl
gc.collect()

# ============================================================================
# 5. MERGE STATIC DYADIC SOURCES
# ============================================================================
print("\n[5] Merging static dyadic sources...")

# colonial_ties
print("  Loading colonial_ties...")
df_colonial = pd.read_csv(DATA_DIR / 'colonial_ties.csv', encoding='latin-1', low_memory=False)
df_colonial.columns = df_colonial.columns.str.strip('"')
df_colonial['ccode1'] = pd.to_numeric(df_colonial['ccode1'], errors='coerce')
df_colonial['ccode2'] = pd.to_numeric(df_colonial['ccode2'], errors='coerce')
df_colonial['last_year'] = pd.to_numeric(df_colonial['last_year'], errors='coerce')
print(f"    shape {df_colonial.shape}")

# Merge: keep if last_year >= year
df_base_temp = df_base.merge(df_colonial,
                             left_on=['refsubject_cow', 'refobject_cow'],
                             right_on=['ccode1', 'ccode2'],
                             how='left')
df_base_temp['colonial_contiguity'] = np.where(
    df_base_temp['last_year'] >= df_base_temp['year'],
    df_base_temp['colonial_contiguity'],
    np.nan
)
df_base = df_base_temp.drop(columns=['ccode1', 'ccode2', 'last_year'], errors='ignore')
del df_base_temp, df_colonial
gc.collect()

# tek_dyadic
print("  Loading tek_dyadic...")
df_tek = pd.read_csv(DATA_DIR / 'tek_dyadic.csv', encoding='latin-1', low_memory=False)
df_tek.columns = df_tek.columns.str.strip('"')
df_tek['ccode1'] = pd.to_numeric(df_tek['ccode1'], errors='coerce')
df_tek['ccode2'] = pd.to_numeric(df_tek['ccode2'], errors='coerce')
print(f"    shape {df_tek.shape}")

df_base = df_base.merge(df_tek,
                        left_on=['refsubject_cow', 'refobject_cow'],
                        right_on=['ccode1', 'ccode2'],
                        how='left')
df_base = df_base.drop(columns=['ccode1', 'ccode2'], errors='ignore')
del df_tek
gc.collect()

print(f"  After merges: shape {df_base.shape}")

# ============================================================================
# 6. CONSTRUCT DERIVED VARIABLES
# ============================================================================
print("\n[6] Constructing derived variables...")

# regime_distance = |polity2_rs - polity2_ro|
if 'polity2_rs' in df_base.columns and 'polity2_ro' in df_base.columns:
    df_base['regime_distance'] = (df_base['polity2_rs'] - df_base['polity2_ro']).abs()
    print(f"  regime_distance: {df_base['regime_distance'].notna().sum()} non-null")

# cinc_ratio = cinc_rs / (cinc_ro + 1e-10)
if 'cinc_rs' in df_base.columns and 'cinc_ro' in df_base.columns:
    df_base['cinc_ratio'] = df_base['cinc_rs'] / (df_base['cinc_ro'] + 1e-10)
    print(f"  cinc_ratio: {df_base['cinc_ratio'].notna().sum()} non-null")

# MMP_difference = MMP_rs - MMP_ro
if 'MMP_rs' in df_base.columns and 'MMP_ro' in df_base.columns:
    df_base['MMP_difference'] = df_base['MMP_rs'] - df_base['MMP_ro']
    print(f"  MMP_difference: {df_base['MMP_difference'].notna().sum()} non-null")

# ============================================================================
# 7. HANDLE MISSINGS (simplified - median imputation by year)
# ============================================================================
print("\n[7] Handling missings...")

# Identify numeric columns for imputation
exclude_cols = {'c_id', 'i_extended_id', 'i_dyad_id', 'i_triple_id',
                'c_month_start', 'c_month_end', 'i_month_start', 'i_month_end',
                'i_year_start', 'i_year_end', 'i_month_withdraw', 'i_year_withdraw',
                'c_year_start'}
numeric_cols = [col for col in df_base.columns
                if df_base[col].dtype in ['float64', 'int64', 'int32', 'int16']
                and col not in exclude_cols and 'name' not in col.lower()
                and 'id' not in col.lower()]

print(f"  Numeric columns for imputation: {len(numeric_cols)}")

# Binary columns: fill with 0
binary_cols = ['atop_defense', 'dcaanyv1', 'land_contig', 'colonial_contiguity',
               'tek_link', 'int_friend_vote', 'int_friend_ally', 'int_foe_vote',
               'int_foe_esup_subj_obj', 'int_foe_esup_obj_subj', 'int_foe_sanctions',
               'int_sec_refugees', 'int_sec_terror', 'int_sec_contig',
               'int_econ_strategic', 'int_econ_trade_balance', 'int_stim_hist_coal',
               'int_stim_hist_int', 'int_stim_aspire']

for col in binary_cols:
    if col in df_base.columns:
        df_base[col] = df_base[col].fillna(0)

# Median imputation by year for numeric columns
for col in numeric_cols:
    if df_base[col].isna().sum() > 0:
        medians = df_base.groupby('year')[col].transform('median')
        df_base[col] = df_base[col].fillna(medians)

# Final forward fill for remaining nulls
df_base = df_base.fillna(method='ffill', limit=5)
# Only fill numeric columns with median
numeric_cols_only = df_base.select_dtypes(include=['float64', 'int64']).columns
for col in numeric_cols_only:
    if df_base[col].isna().sum() > 0:
        df_base[col] = df_base[col].fillna(df_base[col].median())

print(f"  Imputation complete. Remaining nulls: {df_base.isna().sum().sum()}")

# ============================================================================
# 8. FINAL STATISTICS
# ============================================================================
print("\n[8] Final statistics:")
print(f"  Total rows: {len(df_base)}")
print(f"  Total conflicts (c_id): {df_base['c_id'].nunique()}")
print(f"  Total refsubjects (RS): {df_base['refsubject_cow'].nunique()}")
print(f"  Year range: {df_base['year'].min():.0f} - {df_base['year'].max():.0f}")
print(f"  i_case prevalence: {df_base['i_case'].sum():.0f} ({100*df_base['i_case'].mean():.2f}%)")
print(f"  Onset prevalence: {df_base['onset'].sum():.0f} ({100*df_base['onset'].mean():.2f}%)")

# Onset by year (sample years)
print(f"\n  Onset by year (sample years):")
onset_by_year = df_base.groupby('year')['onset'].agg(['sum', 'count', 'mean'])
for yr in [1992, 2000, 2010, 2016]:
    if yr in onset_by_year.index:
        row = onset_by_year.loc[yr]
        print(f"    {int(yr)}: {row['sum']:.0f} / {int(row['count'])} ({100*row['mean']:.2f}%)")

# Coverage stats
print(f"\n  Coverage for key variables (1992-2019):")
df_1992_2019 = df_base[(df_base['year'] >= 1992) & (df_base['year'] <= 2019)]
if len(df_1992_2019) > 0:
    for col in ['LN_mindist', 'atop_defense', 'polity2_rs', 'cinc_rs', 'regime_distance']:
        if col in df_1992_2019.columns:
            cov = 100 * df_1992_2019[col].notna().sum() / len(df_1992_2019)
            print(f"    {col}: {cov:.1f}%")

# ============================================================================
# 9. SAVE RESULTS
# ============================================================================
print("\n[9] Saving results...")

# Main assembly
df_base.to_csv(RESULTS_DIR / 'extended_view_assembled.csv', index=False)
print(f"  Saved: extended_view_assembled.csv ({len(df_base)} rows)")

# Descriptive statistics
numeric_for_desc = [col for col in df_base.columns if df_base[col].dtype in ['float64', 'int64']]
desc_stats = df_base[numeric_for_desc].describe().T
desc_stats.to_csv(RESULTS_DIR / 'extended_view_descriptive.csv')
print(f"  Saved: extended_view_descriptive.csv")

# Onset statistics
onset_stats = df_base.groupby(['year', 'c_id'], as_index=False).agg({
    'onset': 'sum',
    'i_case': 'sum',
    'refsubject_cow': 'count'
})
onset_stats.columns = ['year', 'c_id', 'onset_count', 'i_case_count', 'n_obs']
onset_stats.to_csv(RESULTS_DIR / 'extended_view_onset_stats.csv', index=False)
print(f"  Saved: extended_view_onset_stats.csv")

print("\n" + "="*80)
print("MODULE 10 COMPLETE")
print("="*80)
