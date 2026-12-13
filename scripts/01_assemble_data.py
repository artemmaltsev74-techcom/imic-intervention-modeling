#!/usr/bin/env python3
"""
Модуль 01: Сборка данных для симуляционного мэтчинга (triple-view).
Результат: results/assembled_data.csv, results/pool_stats.csv
"""

import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

SEED = 42
np.random.seed(SEED)

DATA = os.path.join(os.path.dirname(__file__), '..', 'data')
RESULTS = os.path.join(os.path.dirname(__file__), '..', 'results')
os.makedirs(RESULTS, exist_ok=True)

def load(name, **kw):
    path = os.path.join(DATA, name)
    if name.endswith('.xlsx'):
        return pd.read_excel(path, **kw)
    return pd.read_csv(path, **kw)

print("=" * 60)
print("ЭТАП 01: СБОРКА ДАННЫХ ДЛЯ TRIPLE-VIEW")
print("=" * 60)

# ──────────────────────────────────────────────────────────
# 1. Загрузка базового датасета
# ──────────────────────────────────────────────────────────
df = load('interventions_copy.csv', encoding='latin-1')
# Clean BOM artefact column name
df.columns = [c.replace('X.U.FEFF.', '') for c in df.columns]
if 'Unnamed: 0' in df.columns:
    df.drop('Unnamed: 0', axis=1, inplace=True)
# Ensure numeric keys
for c in ['refsubject_cow', 'refobject_cow', 'c_year_start']:
    df[c] = pd.to_numeric(df[c], errors='coerce')
print(f"[1] interventions_copy: {df.shape[0]} строк, {df.shape[1]} столбцов")
print(f"    i_case: {df['i_case'].value_counts().to_dict()}")

# ──────────────────────────────────────────────────────────
# 2. Merge interests_agg.csv
# ──────────────────────────────────────────────────────────
interests = load('interests_agg.csv')
interest_cols = ['i_triple_id', 'int_econ_trade_share_rs_ro', 'int_econ_strategic',
                 'int_sec_terror', 'int_sec_refugees', 'hegemony_mean']
# c_hum_crisis is already in interventions_copy
avail_interest = [c for c in interest_cols if c in interests.columns]
missing_interest = [c for c in interest_cols if c not in interests.columns and c != 'i_triple_id']
if missing_interest:
    print(f"    [!] Не найдены в interests_agg: {missing_interest}")

df = df.merge(interests[avail_interest], on='i_triple_id', how='left', suffixes=('', '_int'))
print(f"[2] + interests_agg: {df.shape[0]} строк")

# ──────────────────────────────────────────────────────────
# 3. Merge all_strategic_mid_variables_v2.csv
# ──────────────────────────────────────────────────────────
strat = load('all_strategic_mid_variables_v2.csv')
strat_cols = ['i_triple_id', 'rival_rs_ro', 'counter_interv_rival']
avail_strat = [c for c in strat_cols if c in strat.columns]
df = df.merge(strat[avail_strat], on='i_triple_id', how='left')
print(f"[3] + strategic_mid: {df.shape[0]} строк")

# ──────────────────────────────────────────────────────────
# 4. Merge testdata1.csv (LN_mindist, atop_defense, dcaanyv1)
# ──────────────────────────────────────────────────────────
td1 = load('testdata1.csv')
td1.columns = [c.strip('"').strip() for c in td1.columns]
# Ensure numeric types
for c in ['ccode1', 'ccode2', 'year']:
    td1[c] = pd.to_numeric(td1[c], errors='coerce')
td1_cols = ['ccode1', 'ccode2', 'year', 'LN_mindist', 'atop_defense', 'dcaanyv1']
td1_avail = [c for c in td1_cols if c in td1.columns]
df = df.merge(td1[td1_avail],
              left_on=['refsubject_cow', 'refobject_cow', 'c_year_start'],
              right_on=['ccode1', 'ccode2', 'year'], how='left')
df.drop(['ccode1', 'ccode2', 'year'], axis=1, errors='ignore', inplace=True)
print(f"[4] + testdata1 (LN_mindist, atop_defense, dcaanyv1): {df.shape[0]} строк, LN_mindist non-null: {df['LN_mindist'].notna().sum()}")

# ──────────────────────────────────────────────────────────
# 5. Merge AgreementScores.csv (IdealPointDistance)
# ──────────────────────────────────────────────────────────
agree = load('AgreementScores.csv')
agree.columns = [c.strip('"').strip() for c in agree.columns]
for c in ['ccode1', 'ccode2', 'year']:
    agree[c] = pd.to_numeric(agree[c], errors='coerce')
df = df.merge(agree[['ccode1', 'ccode2', 'year', 'IdealPointDistance']],
              left_on=['refsubject_cow', 'refobject_cow', 'c_year_start'],
              right_on=['ccode1', 'ccode2', 'year'], how='left')
df.drop(['ccode1', 'ccode2', 'year'], axis=1, errors='ignore', inplace=True)
print(f"[5] + AgreementScores (IdealPointDistance): non-null: {df['IdealPointDistance'].notna().sum()}")

# ──────────────────────────────────────────────────────────
# 6. Merge IMDT (total troops) → aggregate by ccode1, year
# ──────────────────────────────────────────────────────────
imdt = load('IMDT_12_01_24.csv')
imdt.columns = [c.strip('"').strip() for c in imdt.columns]
imdt['ccode1'] = pd.to_numeric(imdt['ccode1'], errors='coerce')
imdt['year'] = pd.to_numeric(imdt['year'], errors='coerce')
imdt['Troops'] = pd.to_numeric(imdt['Troops'], errors='coerce')
troops_agg = imdt.groupby(['ccode1', 'year'])['Troops'].sum().reset_index()
troops_agg.rename(columns={'Troops': 'total_troops'}, inplace=True)
df = df.merge(troops_agg, left_on=['refsubject_cow', 'c_year_start'],
              right_on=['ccode1', 'year'], how='left')
df.drop(['ccode1', 'year'], axis=1, errors='ignore', inplace=True)
print(f"[6] + IMDT (total_troops): non-null: {df['total_troops'].notna().sum()}")

# ──────────────────────────────────────────────────────────
# 7. Merge NMC (milper, cinc) → troops_normalized
# ──────────────────────────────────────────────────────────
nmc = load('NMC_DATASET.csv')
nmc.columns = [c.strip('"').strip() for c in nmc.columns]
nmc['ccode'] = pd.to_numeric(nmc['ccode'], errors='coerce')
nmc['year'] = pd.to_numeric(nmc['year'], errors='coerce')
nmc['milper'] = pd.to_numeric(nmc['milper'], errors='coerce')
nmc['cinc'] = pd.to_numeric(nmc['cinc'], errors='coerce')
df = df.merge(nmc[['ccode', 'year', 'milper', 'cinc']],
              left_on=['refsubject_cow', 'c_year_start'],
              right_on=['ccode', 'year'], how='left')
df.drop(['ccode', 'year'], axis=1, errors='ignore', inplace=True)

# troops_normalized = total_troops / (milper * 1000)
df['troops_normalized'] = np.where(
    (df['milper'].notna()) & (df['milper'] > 0) & (df['total_troops'].notna()),
    df['total_troops'] / (df['milper'] * 1000),
    np.nan
)
print(f"[7] + NMC (milper, cinc): milper non-null: {df['milper'].notna().sum()}, troops_normalized non-null: {df['troops_normalized'].notna().sum()}")

# ──────────────────────────────────────────────────────────
# 8. Merge dyadicdataRWPL.csv (right1)
# ──────────────────────────────────────────────────────────
rwpl = load('dyadicdataRWPL.csv')
rwpl.columns = [c.strip('"').strip() for c in rwpl.columns]
rwpl['ccode1'] = pd.to_numeric(rwpl['ccode1'], errors='coerce')
rwpl['year'] = pd.to_numeric(rwpl['year'], errors='coerce')
rwpl['right1'] = pd.to_numeric(rwpl['right1'], errors='coerce')
# RWPL is dyadic but we only need monadic by RS
rwpl_mono = rwpl.drop_duplicates(subset=['ccode1', 'year'])[['ccode1', 'year', 'right1']]
df = df.merge(rwpl_mono, left_on=['refsubject_cow', 'c_year_start'],
              right_on=['ccode1', 'year'], how='left')
df.drop(['ccode1', 'year'], axis=1, errors='ignore', inplace=True)
print(f"[8] + RWPL (right1): non-null: {df['right1'].notna().sum()}")

# ──────────────────────────────────────────────────────────
# 9. Merge ExAnte_data.csv
# ──────────────────────────────────────────────────────────
exante = load('ExAnte_data.csv')
exante.columns = [c.strip('"').strip() for c in exante.columns]
exante['ccode'] = pd.to_numeric(exante['ccode'], errors='coerce')
exante['year'] = pd.to_numeric(exante['year'], errors='coerce')
df = df.merge(exante[['ccode', 'year', 'Ex.Ante.Aggr.MAX.1']],
              left_on=['refsubject_cow', 'c_year_start'],
              right_on=['ccode', 'year'], how='left')
df.drop(['ccode', 'year'], axis=1, errors='ignore', inplace=True)
print(f"[9] + ExAnte: non-null: {df['Ex.Ante.Aggr.MAX.1'].notna().sum()}")

# ──────────────────────────────────────────────────────────
# 10. Merge qog (h_polcon3)
# ──────────────────────────────────────────────────────────
qog = load('qog_std_ts_jan24.csv')
qog.columns = [c.strip('"').strip() for c in qog.columns]
qog['ccode'] = pd.to_numeric(qog['ccode'], errors='coerce')
qog['year'] = pd.to_numeric(qog['year'], errors='coerce')
df = df.merge(qog[['ccode', 'year', 'h_polcon3']],
              left_on=['refsubject_cow', 'c_year_start'],
              right_on=['ccode', 'year'], how='left', suffixes=('', '_qog'))
df.drop(['ccode', 'year'], axis=1, errors='ignore', inplace=True)
# If h_polcon3 came from institutional_constraints, prefer _qog
if 'h_polcon3_qog' in df.columns:
    df['h_polcon3'] = df['h_polcon3_qog'].fillna(df.get('h_polcon3', np.nan))
    df.drop('h_polcon3_qog', axis=1, errors='ignore', inplace=True)
print(f"[10] + QoG (h_polcon3): non-null: {df['h_polcon3'].notna().sum()}")

# ──────────────────────────────────────────────────────────
# 11. Merge MMP.csv (MMP_subject, MMP_object → MMP_difference)
# ──────────────────────────────────────────────────────────
mmp = load('MMP.csv')
mmp.columns = [c.strip('"').strip() for c in mmp.columns]
mmp['ccode'] = pd.to_numeric(mmp['ccode'], errors='coerce')
mmp['year1'] = pd.to_numeric(mmp['year1'], errors='coerce')
mmp['MMP'] = pd.to_numeric(mmp['MMP'], errors='coerce')

# Subject MMP
df = df.merge(mmp[['ccode', 'year1', 'MMP']].rename(columns={'MMP': 'MMP_subject'}),
              left_on=['refsubject_cow', 'c_year_start'],
              right_on=['ccode', 'year1'], how='left')
df.drop(['ccode', 'year1'], axis=1, errors='ignore', inplace=True)

# Object MMP
df = df.merge(mmp[['ccode', 'year1', 'MMP']].rename(columns={'MMP': 'MMP_object'}),
              left_on=['refobject_cow', 'c_year_start'],
              right_on=['ccode', 'year1'], how='left')
df.drop(['ccode', 'year1'], axis=1, errors='ignore', inplace=True)

df['MMP_difference'] = df['MMP_subject'] - df['MMP_object']
print(f"[11] + MMP: MMP_subject non-null: {df['MMP_subject'].notna().sum()}, MMP_object non-null: {df['MMP_object'].notna().sum()}")

# ──────────────────────────────────────────────────────────
# 12. Merge polity5 (polity2_ro for object)
# ──────────────────────────────────────────────────────────
polity = load('polity5_interventions.csv')
polity['ccode'] = pd.to_numeric(polity['ccode'], errors='coerce')
polity['year'] = pd.to_numeric(polity['year'], errors='coerce')
df = df.merge(polity[['ccode', 'year', 'polity2']].rename(columns={'polity2': 'polity2_ro'}),
              left_on=['refobject_cow', 'c_year_start'],
              right_on=['ccode', 'year'], how='left')
df.drop(['ccode', 'year'], axis=1, errors='ignore', inplace=True)
print(f"[12] + Polity5 (polity2_ro): non-null: {df['polity2_ro'].notna().sum()}")

# ──────────────────────────────────────────────────────────
# 13. Merge direct_contiguity (land_contig)
# ──────────────────────────────────────────────────────────
contig = load('direct_contiguity.csv')
contig['ccode1'] = pd.to_numeric(contig['ccode1'], errors='coerce')
contig['ccode2'] = pd.to_numeric(contig['ccode2'], errors='coerce')
contig['year'] = pd.to_numeric(contig['year'], errors='coerce')
df = df.merge(contig[['ccode1', 'ccode2', 'year', 'land_contig']],
              left_on=['refsubject_cow', 'refobject_cow', 'c_year_start'],
              right_on=['ccode1', 'ccode2', 'year'], how='left')
df.drop(['ccode1', 'ccode2', 'year'], axis=1, errors='ignore', inplace=True)
df['land_contig'] = df['land_contig'].fillna(0).astype(int)
print(f"[13] + direct_contiguity (land_contig): sum: {df['land_contig'].sum()}")

# ──────────────────────────────────────────────────────────
# 14. Merge colonial_ties (colonial_contiguity)
# ──────────────────────────────────────────────────────────
colonial = load('colonial_ties.csv')
colonial['ccode1'] = pd.to_numeric(colonial['ccode1'], errors='coerce')
colonial['ccode2'] = pd.to_numeric(colonial['ccode2'], errors='coerce')
# Filter: colonial link active if last_year >= c_year_start
# Merge and then filter
df = df.merge(colonial[['ccode1', 'ccode2', 'colonial_contiguity', 'last_year']],
              left_on=['refsubject_cow', 'refobject_cow'],
              right_on=['ccode1', 'ccode2'], how='left')
df.drop(['ccode1', 'ccode2'], axis=1, errors='ignore', inplace=True)
# Colonial link valid only if last_year >= c_year_start
df['colonial_contiguity'] = np.where(
    df['last_year'].notna() & (df['last_year'] >= df['c_year_start']),
    df['colonial_contiguity'], 0
)
df['colonial_contiguity'] = df['colonial_contiguity'].fillna(0).astype(int)
df.drop('last_year', axis=1, errors='ignore', inplace=True)
print(f"[14] + colonial_ties: sum: {df['colonial_contiguity'].sum()}")

# ──────────────────────────────────────────────────────────
# 15. Merge tek_dyadic (tek_link)
# ──────────────────────────────────────────────────────────
tek = load('tek_dyadic.csv')
tek['ccode1'] = pd.to_numeric(tek['ccode1'], errors='coerce')
tek['ccode2'] = pd.to_numeric(tek['ccode2'], errors='coerce')
df = df.merge(tek[['ccode1', 'ccode2', 'tek_link']],
              left_on=['refsubject_cow', 'refobject_cow'],
              right_on=['ccode1', 'ccode2'], how='left')
df.drop(['ccode1', 'ccode2'], axis=1, errors='ignore', inplace=True)
df['tek_link'] = df['tek_link'].fillna(0).astype(int)
print(f"[15] + tek_dyadic (tek_link): sum: {df['tek_link'].sum()}")

# ──────────────────────────────────────────────────────────
# 16. Merge i_side_final from i_side_for_interns.xlsx
# ──────────────────────────────────────────────────────────
i_side_df = load('i_side_for_interns.xlsx')
i_side_df = i_side_df[['i_dyad_id', 'i_side_final']].dropna(subset=['i_side_final'])
i_side_df['i_side_final'] = i_side_df['i_side_final'].astype(int)

# Also try i_side_csv for additional coverage
i_side_csv = load('i_side_csv.csv')
i_side_csv2 = i_side_csv[['i_dyad_id', 'i_side_final']].dropna(subset=['i_side_final'])
i_side_csv2['i_side_final'] = i_side_csv2['i_side_final'].astype(int)
# Combine, preferring xlsx version
i_side_all = pd.concat([i_side_df, i_side_csv2]).drop_duplicates(subset='i_dyad_id', keep='first')

# Merge - use i_dyad_id
i_dyad_col = 'i_dyad_id'
df = df.merge(i_side_all, on=i_dyad_col, how='left', suffixes=('', '_new'))
# Prefer new i_side_final over old bias
if 'i_side_final_new' in df.columns:
    df['i_side_final'] = df['i_side_final_new']
    df.drop('i_side_final_new', axis=1, errors='ignore', inplace=True)
elif 'i_side_final' not in df.columns:
    # Fall back to bias column
    df['i_side_final'] = df.get('bias', np.nan)

print(f"[16] + i_side_final: non-null: {df['i_side_final'].notna().sum()}, values: {df['i_side_final'].value_counts().to_dict()}")

# ──────────────────────────────────────────────────────────
# 17. Merge is_pivot_new_final from interventions_main.xlsx
# ──────────────────────────────────────────────────────────
main_xlsx = load('interventions_main.xlsx')
pivot_df = main_xlsx[['i_triple_id', 'is_pivot_new_final']].dropna(subset=['i_triple_id'])
# Clean is_pivot_new_final: convert to numeric
pivot_df['is_pivot_new_final'] = pd.to_numeric(pivot_df['is_pivot_new_final'], errors='coerce')

df = df.merge(pivot_df, on='i_triple_id', how='left', suffixes=('', '_xlsx'))
if 'is_pivot_new_final_xlsx' in df.columns:
    df['is_pivot_new_final'] = df['is_pivot_new_final_xlsx'].fillna(df.get('is_pivot_new_final', np.nan))
    df.drop('is_pivot_new_final_xlsx', axis=1, errors='ignore', inplace=True)

print(f"[17] + is_pivot_new_final: non-null: {df['is_pivot_new_final'].notna().sum()}, values: {df['is_pivot_new_final'].value_counts().to_dict()}")

# ──────────────────────────────────────────────────────────
# 18. Merge institutional_constraints.csv (for Ex.Ante if missing)
# ──────────────────────────────────────────────────────────
inst = load('institutional_constraints.csv')
if 'Ex.Ante.Aggr.MAX.1' in inst.columns and df['Ex.Ante.Aggr.MAX.1'].isna().sum() > 100:
    inst_merge = inst[['i_triple_id', 'Ex.Ante.Aggr.MAX.1']].rename(
        columns={'Ex.Ante.Aggr.MAX.1': 'ExAnte_inst'})
    df = df.merge(inst_merge, on='i_triple_id', how='left')
    df['Ex.Ante.Aggr.MAX.1'] = df['Ex.Ante.Aggr.MAX.1'].fillna(df['ExAnte_inst'])
    df.drop('ExAnte_inst', axis=1, errors='ignore', inplace=True)
    print(f"[18] + institutional_constraints补充 Ex.Ante: non-null: {df['Ex.Ante.Aggr.MAX.1'].notna().sum()}")

# Also get h_polcon3 and checks from inst if available
if 'h_polcon3' in inst.columns:
    inst_h = inst[['i_triple_id', 'h_polcon3']].rename(columns={'h_polcon3': 'h_polcon3_inst'})
    df = df.merge(inst_h, on='i_triple_id', how='left')
    df['h_polcon3'] = df['h_polcon3'].fillna(df['h_polcon3_inst'])
    df.drop('h_polcon3_inst', axis=1, errors='ignore', inplace=True)

print(f"    h_polcon3 final non-null: {df['h_polcon3'].notna().sum()}")
print(f"    Ex.Ante final non-null: {df['Ex.Ante.Aggr.MAX.1'].notna().sum()}")

# ══════════════════════════════════════════════════════════
# ПЕРЕКОДИРОВКА ПО СТОРОНЕ (i_side)
# ══════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("ПЕРЕКОДИРОВКА ПО СТОРОНЕ")
print("=" * 60)

i_side = df['i_side_final']

# atop_defense1: +1 if i_side=3 and atop_defense=1, -1 if i_side=1 and atop_defense=1, 0 otherwise
df['atop_defense1'] = 0
mask_gov = (i_side == 3) & (df['atop_defense'] == 1)
mask_reb = (i_side == 1) & (df['atop_defense'] == 1)
df.loc[mask_gov, 'atop_defense1'] = 1
df.loc[mask_reb, 'atop_defense1'] = -1

# IdealPointDistance1: IdealPointDistance * (-1) if i_side=1
df['IdealPointDistance1'] = df['IdealPointDistance'].copy()
df.loc[i_side == 1, 'IdealPointDistance1'] = -df.loc[i_side == 1, 'IdealPointDistance']

# int_sec_terror_FOE: int_sec_terror only when i_side=1, 0 otherwise
df['int_sec_terror_FOE'] = 0
df.loc[i_side == 1, 'int_sec_terror_FOE'] = df.loc[i_side == 1, 'int_sec_terror']

# MMP_difference: 0 when i_side=2 or i_side=3
df.loc[i_side.isin([2, 3]), 'MMP_difference'] = 0

# high_trade_dep: 1 if int_econ_trade_share_rs_ro > 0.1
df['high_trade_dep'] = (df['int_econ_trade_share_rs_ro'] > 0.1).astype(int)

# strategic_goods = int_econ_strategic
df['strategic_goods'] = df['int_econ_strategic']

# intervention: 1 if i_case=1 AND is_pivot_new_final=1, else 0
df['intervention'] = ((df['i_case'] == 1) & (df['is_pivot_new_final'] == 1)).astype(int)

print(f"atop_defense1: {df['atop_defense1'].value_counts().to_dict()}")
print(f"intervention: {df['intervention'].value_counts().to_dict()}")
print(f"high_trade_dep: {df['high_trade_dep'].value_counts().to_dict()}")

# ══════════════════════════════════════════════════════════
# УТРОЕНИЕ НОН-КЕЙСОВ БЕЗ i_side_final
# ══════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("УТРОЕНИЕ НОН-КЕЙСОВ БЕЗ i_side_final")
print("=" * 60)

has_side = df['i_side_final'].notna()
no_side = df['i_side_final'].isna()

# Non-cases without i_side → triple
noncases_no_side = df[no_side & (df['i_case'] == 0)].copy()
cases_and_noncases_with_side = df[has_side | (df['i_case'] == 1)].copy()

print(f"Строк с i_side: {has_side.sum()}")
print(f"Нон-кейсов без i_side для утроения: {len(noncases_no_side)}")

tripled_parts = []
for side_val in [1, 2, 3]:
    part = noncases_no_side.copy()
    part['i_side_final'] = side_val

    # Re-code side-dependent vars for this side
    atop = part['atop_defense'].fillna(0)
    part['atop_defense1'] = 0
    if side_val == 3:
        part.loc[atop == 1, 'atop_defense1'] = 1
    elif side_val == 1:
        part.loc[atop == 1, 'atop_defense1'] = -1

    part['IdealPointDistance1'] = part['IdealPointDistance'].copy()
    if side_val == 1:
        part['IdealPointDistance1'] = -part['IdealPointDistance']

    part['int_sec_terror_FOE'] = 0
    if side_val == 1:
        part['int_sec_terror_FOE'] = part['int_sec_terror']

    if side_val in [2, 3]:
        part['MMP_difference'] = 0

    part['intervention'] = 0  # non-cases
    tripled_parts.append(part)

df_tripled = pd.concat(tripled_parts, ignore_index=True)
print(f"Утроенные нон-кейсы: {len(df_tripled)} строк")

# Combine
df_final = pd.concat([cases_and_noncases_with_side, df_tripled], ignore_index=True)
print(f"Итого после утроения: {df_final.shape[0]} строк")

# ══════════════════════════════════════════════════════════
# ЗАПОЛНЕНИЕ ПРОПУСКОВ
# ══════════════════════════════════════════════════════════
fill_zero = ['hegemony_mean', 'IdealPointDistance', 'IdealPointDistance1',
             'h_polcon3', 'MMP_difference', 'right1', 'Ex.Ante.Aggr.MAX.1',
             'LN_mindist', 'troops_normalized', 'strategic_goods', 'c_hum_crisis',
             'int_sec_terror_FOE', 'high_trade_dep', 'int_sec_refugees',
             'land_contig', 'colonial_contiguity', 'tek_link']

for c in fill_zero:
    if c in df_final.columns:
        n_missing = df_final[c].isna().sum()
        if n_missing > 0:
            df_final[c] = df_final[c].fillna(0)
            print(f"  {c}: заполнено {n_missing} NaN → 0")

# ══════════════════════════════════════════════════════════
# СОХРАНЕНИЕ
# ══════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("СОХРАНЕНИЕ РЕЗУЛЬТАТОВ")
print("=" * 60)

# Save assembled data
out_path = os.path.join(RESULTS, 'assembled_data.csv')
df_final.to_csv(out_path, index=False)
print(f"Сохранено: {out_path}")

# Pool stats
pool_stats = df_final.groupby('refsubject_cow').agg(
    n_total=('intervention', 'count'),
    n_cases=('intervention', 'sum'),
).reset_index()
pool_stats['n_noncases'] = pool_stats['n_total'] - pool_stats['n_cases']
pool_stats['ratio'] = pool_stats['n_noncases'] / pool_stats['n_cases'].replace(0, np.nan)

# Add country names
name_map = df_final.drop_duplicates('refsubject_cow')[['refsubject_cow', 'refsubject_en']].dropna()
pool_stats = pool_stats.merge(name_map, on='refsubject_cow', how='left')
pool_stats = pool_stats.rename(columns={'refsubject_cow': 'ccode', 'refsubject_en': 'name'})
pool_stats = pool_stats[['ccode', 'name', 'n_cases', 'n_noncases', 'ratio', 'n_total']]
pool_stats = pool_stats.sort_values('n_cases', ascending=False)

pool_path = os.path.join(RESULTS, 'pool_stats.csv')
pool_stats.to_csv(pool_path, index=False)
print(f"Сохранено: {pool_path}")

# ══════════════════════════════════════════════════════════
# ИТОГОВАЯ СТАТИСТИКА
# ══════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("ИТОГОВАЯ СТАТИСТИКА")
print("=" * 60)
print(f"N строк: {len(df_final)}")
print(f"N интервенций (intervention=1): {df_final['intervention'].sum()}")
print(f"N нон-кейсов (intervention=0): {(df_final['intervention']==0).sum()}")
print(f"N уникальных РС: {df_final['refsubject_cow'].nunique()}")
print(f"Доля интервенций: {df_final['intervention'].mean():.3f}")
print(f"Медианный размер пула: {pool_stats[pool_stats['n_cases']>0]['n_noncases'].median():.1f}")

# Key variables check
key_vars = ['LN_mindist', 'hegemony_mean', 'c_hum_crisis', 'atop_defense1',
            'IdealPointDistance1', 'troops_normalized', 'strategic_goods',
            'h_polcon3', 'Ex.Ante.Aggr.MAX.1', 'int_sec_terror_FOE',
            'right1', 'high_trade_dep', 'MMP_difference', 'int_sec_refugees',
            'land_contig', 'colonial_contiguity', 'tek_link', 'polity2_ro',
            'MMP_subject', 'intervention']

print("\nКлючевые переменные:")
for v in key_vars:
    if v in df_final.columns:
        na = df_final[v].isna().sum()
        print(f"  {v}: non-null={df_final[v].notna().sum()}, NaN={na}, mean={df_final[v].mean():.4f}")
    else:
        print(f"  {v}: [ОТСУТСТВУЕТ]")
