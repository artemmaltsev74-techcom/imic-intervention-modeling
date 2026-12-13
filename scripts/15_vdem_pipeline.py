from pathlib import Path
#!/usr/bin/env python3
"""
Модуль 15 (V-Dem): Полный пайплайн интеграции переменных V-Dem.

Блоки:
  A0. Извлечение V-Dem, мердж, покрытие
  A.  Диагностика + описательная статистика
  B.  Воспроизведение базовых моделей Чернова (логит)
  C.  Симуляционный мэтчинг: конфигурации D5, D6
  D.  Расширенные интеракции M_inst5–M_inst7
  E.  Подвыборки по типу вмешательства + парадокс парламента
  F.  Итоговая сводная таблица (сопоставление с Черновым)
"""

import pandas as pd
import numpy as np
import os
import warnings
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

warnings.filterwarnings('ignore')
np.random.seed(42)

# ── Пути ──────────────────────────────────────────────────
BASE = os.path.join(os.path.dirname(__file__), '..')
DATA = os.path.join(BASE, 'data')
RESULTS = os.path.join(BASE, 'results')
os.makedirs(RESULTS, exist_ok=True)

VDEM_CSV = os.environ.get("VDEM_CSV_PATH", str(Path(__file__).resolve().parent.parent / "data" / "V-Dem-CY-Core-v16.csv"))
ASSEMBLED = os.path.join(RESULTS, 'assembled_data.csv')

print("=" * 70)
print("V-DEM ADDENDUM PIPELINE v1.1")
print("=" * 70)

# ═══════════════════════════════════════════════════════════
# БЛОК A0: ИЗВЛЕЧЕНИЕ V-DEM И МЕРДЖ
# ═══════════════════════════════════════════════════════════
print("\n" + "▓" * 70)
print("БЛОК A0: ИЗВЛЕЧЕНИЕ ПЕРЕМЕННЫХ V-DEM")
print("▓" * 70)

# Целевые переменные V-Dem
VDEM_VARS = {
    'v2xlg_legcon': 'vdem_legcon',       # Независимость законодат. власти
    'v2x_jucon':    'vdem_jucon',        # Независимость судебной власти
    'v2x_polyarchy':'vdem_polyarchy',    # Электоральная конкуренция
    'v2x_cspart':   'vdem_cspart',       # Свобода ассоциаций
    'v2x_liberal':  'vdem_liberal',      # Либеральная демократия
    'v2x_corr':     'vdem_corr',         # Коррупция
}

# Загрузка V-Dem (только нужные столбцы)
read_cols = ['COWcode', 'year', 'country_name'] + list(VDEM_VARS.keys())
print(f"Загрузка V-Dem ({VDEM_CSV})...")
vdem_raw = pd.read_csv(VDEM_CSV, usecols=read_cols)
vdem_raw = vdem_raw.rename(columns={'COWcode': 'ccode'})
vdem_raw = vdem_raw.rename(columns=VDEM_VARS)
vdem_raw['ccode'] = pd.to_numeric(vdem_raw['ccode'], errors='coerce')
vdem_raw['year'] = pd.to_numeric(vdem_raw['year'], errors='coerce')

# Фильтр по нашему временному диапазону
vdem = vdem_raw[(vdem_raw['year'] >= 1945) & (vdem_raw['year'] <= 2023)].copy()
vdem = vdem.drop_duplicates(subset=['ccode', 'year'])
print(f"V-Dem после фильтра 1945-2023: {vdem.shape[0]} строк, {vdem['ccode'].nunique()} стран")

# Покрытие
vdem_cols = list(VDEM_VARS.values())
coverage = []
for col in vdem_cols:
    nn = vdem[col].notna().sum()
    coverage.append({'variable': col, 'n_nonnull': nn, 'n_total': len(vdem),
                     'pct_coverage': round(100 * nn / len(vdem), 1),
                     'year_min': vdem.loc[vdem[col].notna(), 'year'].min(),
                     'year_max': vdem.loc[vdem[col].notna(), 'year'].max()})
    print(f"  {col}: {nn} non-null ({coverage[-1]['pct_coverage']}%), "
          f"годы: {coverage[-1]['year_min']}-{coverage[-1]['year_max']}")

cov_df = pd.DataFrame(coverage)
cov_df.to_csv(os.path.join(RESULTS, 'vdem_coverage_report.csv'), index=False)
print(f"Сохранено: vdem_coverage_report.csv")

# Сохраняем институциональный датасет V-Dem
vdem_out = vdem[['ccode', 'year'] + vdem_cols].copy()
vdem_out.to_csv(os.path.join(DATA, 'qog_vdem_institutional.csv'), index=False)
print(f"Сохранено: data/qog_vdem_institutional.csv ({vdem_out.shape[0]} строк)")

# ═══════════════════════════════════════════════════════════
# МЕРДЖ С ОСНОВНЫМ ДАТАСЕТОМ
# ═══════════════════════════════════════════════════════════
print("\n" + "▓" * 70)
print("БЛОК A0b: МЕРДЖ V-DEM С ASSEMBLED_DATA")
print("▓" * 70)

df = pd.read_csv(ASSEMBLED)
print(f"assembled_data: {df.shape[0]} строк, intervention=1: {df['intervention'].sum()}")

# Мердж по COW-коду и году
df = df.merge(vdem_out, left_on=['refsubject_cow', 'c_year_start'],
              right_on=['ccode', 'year'], how='left')
df.drop(['ccode', 'year'], axis=1, errors='ignore', inplace=True)

for col in vdem_cols:
    nn = df[col].notna().sum()
    nn_cases = df.loc[df['intervention'] == 1, col].notna().sum()
    print(f"  {col}: {nn}/{len(df)} ({100*nn/len(df):.1f}%), "
          f"из них cases: {nn_cases}/{df['intervention'].sum()}")

# Стандартизация V-Dem переменных
for col in vdem_cols:
    mean_val = df[col].mean()
    std_val = df[col].std()
    df[f'{col}_z'] = (df[col] - mean_val) / std_val if std_val > 0 else 0

print(f"\nМердж завершён: {df.shape[0]} строк, {df.shape[1]} столбцов")

# ═══════════════════════════════════════════════════════════
# БЛОК A: ДИАГНОСТИКА
# ═══════════════════════════════════════════════════════════
print("\n" + "▓" * 70)
print("БЛОК A: ДИАГНОСТИКА V-DEM ПЕРЕМЕННЫХ")
print("▓" * 70)

# Корреляционная матрица: V-Dem + h_polcon3 + Ex.Ante + polity2_ro
corr_vars = vdem_cols + ['h_polcon3', 'Ex.Ante.Aggr.MAX.1']
if 'polity2_ro' in df.columns:
    corr_vars.append('polity2_ro')

corr_data = df[corr_vars].dropna(how='all')
corr_matrix = corr_data.corr()
print("\nКорреляционная матрица (V-Dem + институциональные):")
print(corr_matrix.round(3).to_string())

# Сохранение корреляционной матрицы — визуализация
fig, ax = plt.subplots(figsize=(12, 10))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
            center=0, vmin=-1, vmax=1, ax=ax, square=True,
            linewidths=0.5, cbar_kws={'shrink': 0.8})
ax.set_title('Корреляционная матрица: V-Dem + институциональные переменные', fontsize=14)
plt.tight_layout()
fig.savefig(os.path.join(RESULTS, 'vdem_correlation_matrix.png'), dpi=200)
plt.close()
print("Сохранено: vdem_correlation_matrix.png")

# Описательные статистики по кейсам / нон-кейсам
desc_rows = []
for col in vdem_cols:
    cases = df.loc[df['intervention'] == 1, col].dropna()
    noncases = df.loc[df['intervention'] == 0, col].dropna()
    if len(cases) > 2 and len(noncases) > 2:
        t_stat, t_p = stats.ttest_ind(cases, noncases, equal_var=False)
        u_stat, u_p = stats.mannwhitneyu(cases, noncases, alternative='two-sided')
    else:
        t_stat = t_p = u_stat = u_p = np.nan
    desc_rows.append({
        'variable': col,
        'cases_n': len(cases), 'cases_mean': cases.mean(), 'cases_std': cases.std(),
        'noncases_n': len(noncases), 'noncases_mean': noncases.mean(), 'noncases_std': noncases.std(),
        'diff': cases.mean() - noncases.mean(),
        't_stat': t_stat, 't_pvalue': t_p,
        'mwu_stat': u_stat, 'mwu_pvalue': u_p
    })

desc_df = pd.DataFrame(desc_rows)
print("\nОписательные статистики V-Dem (cases vs noncases):")
for _, row in desc_df.iterrows():
    sig = '***' if row['t_pvalue'] < 0.001 else '**' if row['t_pvalue'] < 0.01 else '*' if row['t_pvalue'] < 0.05 else ''
    print(f"  {row['variable']}: cases={row['cases_mean']:.3f}±{row['cases_std']:.3f} "
          f"noncases={row['noncases_mean']:.3f}±{row['noncases_std']:.3f} "
          f"diff={row['diff']:+.3f} t={row['t_stat']:.2f}{sig}")

desc_df.to_csv(os.path.join(RESULTS, 'vdem_descriptive_stats.csv'), index=False)

# ═══════════════════════════════════════════════════════════
# БЛОК B: ВИЗУАЛИЗАЦИИ (VIOLIN + SCATTER)
# ═══════════════════════════════════════════════════════════
print("\n" + "▓" * 70)
print("БЛОК B: ДЕСКРИПТИВНЫЕ ВИЗУАЛИЗАЦИИ V-DEM")
print("▓" * 70)

# Violin plots: 4 переменных × кейсы/нон-кейсы
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for idx, col in enumerate(['vdem_legcon', 'vdem_jucon', 'vdem_polyarchy', 'vdem_cspart']):
    ax = axes[idx // 2, idx % 2]
    plot_data = df[[col, 'intervention']].dropna()
    plot_data['group'] = plot_data['intervention'].map({0: 'Нон-кейсы', 1: 'Интервенции'})
    parts = ax.violinplot(
        [plot_data.loc[plot_data['intervention']==0, col].values,
         plot_data.loc[plot_data['intervention']==1, col].values],
        positions=[0, 1], showmeans=True, showmedians=True
    )
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Нон-кейсы', 'Интервенции'])
    ax.set_title(col)
    ax.set_ylabel('Значение (0–1)')
plt.suptitle('V-Dem переменные: кейсы vs нон-кейсы', fontsize=14, y=1.02)
plt.tight_layout()
fig.savefig(os.path.join(RESULTS, 'vdem_violin_plots.png'), dpi=200, bbox_inches='tight')
plt.close()
print("Сохранено: vdem_violin_plots.png")

# Scatterplot: legcon vs jucon, цвет = intervention
fig, ax = plt.subplots(figsize=(10, 8))
scatter_data = df[['vdem_legcon', 'vdem_jucon', 'intervention']].dropna()
colors = scatter_data['intervention'].map({0: 'steelblue', 1: 'crimson'})
ax.scatter(scatter_data.loc[scatter_data['intervention']==0, 'vdem_legcon'],
           scatter_data.loc[scatter_data['intervention']==0, 'vdem_jucon'],
           c='steelblue', alpha=0.3, s=30, label='Нон-кейсы')
ax.scatter(scatter_data.loc[scatter_data['intervention']==1, 'vdem_legcon'],
           scatter_data.loc[scatter_data['intervention']==1, 'vdem_jucon'],
           c='crimson', alpha=0.7, s=60, label='Интервенции', edgecolors='black', linewidths=0.5)
ax.set_xlabel('vdem_legcon (Независимость парламента)')
ax.set_ylabel('vdem_jucon (Независимость суда)')
ax.set_title('Два измерения разделения властей (V-Dem)')
ax.legend()
r_val = scatter_data[['vdem_legcon', 'vdem_jucon']].corr().iloc[0, 1]
ax.annotate(f'r = {r_val:.3f}', xy=(0.05, 0.95), xycoords='axes fraction', fontsize=12)
plt.tight_layout()
fig.savefig(os.path.join(RESULTS, 'vdem_legcon_vs_jucon.png'), dpi=200)
plt.close()
print("Сохранено: vdem_legcon_vs_jucon.png")

# Polyarchy vs polity2_ro: корреляция
if 'polity2_ro' in df.columns:
    poly_data = df[['vdem_polyarchy', 'polity2_ro']].dropna()
    r_poly, p_poly = stats.pearsonr(poly_data['vdem_polyarchy'], poly_data['polity2_ro'])
    print(f"\nvdem_polyarchy vs polity2_ro: r={r_poly:.3f}, p={p_poly:.4f}")

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(poly_data['polity2_ro'], poly_data['vdem_polyarchy'], alpha=0.3, s=20)
    ax.set_xlabel('polity2_ro (Polity5)')
    ax.set_ylabel('vdem_polyarchy (V-Dem)')
    ax.set_title(f'Polity5 vs V-Dem Polyarchy (r={r_poly:.3f})')
    plt.tight_layout()
    fig.savefig(os.path.join(RESULTS, 'vdem_polyarchy_vs_polity2.png'), dpi=200)
    plt.close()
    print("Сохранено: vdem_polyarchy_vs_polity2.png")

# ═══════════════════════════════════════════════════════════
# БЛОК C: ВОСПРОИЗВЕДЕНИЕ БАЗОВЫХ МОДЕЛЕЙ ЧЕРНОВА (ЛОГИТ)
# ═══════════════════════════════════════════════════════════
print("\n" + "▓" * 70)
print("БЛОК C: ЛОГИТ-МОДЕЛИ С V-DEM (ПО ЧЕРНОВУ)")
print("▓" * 70)

import statsmodels.api as sm
from statsmodels.discrete.discrete_model import Logit

# Внешние факторы (структурные)
external = ['atop_defense1', 'colonial_contiguity', 'land_contig']

# GDP proxy: используем cinc или hegemony_mean как прокси экономического потенциала
gdp_proxy = 'hegemony_mean'

# Модель M_vdem1: базовая (4 V-Dem переменных + external + GDP proxy)
print("\n── M_vdem1: базовая модель Чернова ──")
m1_vars = ['vdem_jucon', 'vdem_legcon', 'vdem_polyarchy', 'vdem_cspart'] + external + [gdp_proxy]
m1_data = df[['intervention'] + m1_vars].dropna()
print(f"   N = {len(m1_data)} (cases={m1_data['intervention'].sum()})")

X1 = sm.add_constant(m1_data[m1_vars])
y1 = m1_data['intervention']
try:
    model1 = Logit(y1, X1).fit(disp=0, maxiter=200)
    print(model1.summary2().tables[1].to_string())
    m1_results = model1.summary2().tables[1].reset_index()
    m1_results.to_csv(os.path.join(RESULTS, 'vdem_logit_m1_base.csv'), index=False)
except Exception as e:
    print(f"   ОШИБКА: {e}")
    model1 = None

# Модель M_vdem2: с h_polcon3 и Ex.Ante (проверка замещения)
print("\n── M_vdem2: V-Dem + h_polcon3 + Ex.Ante ──")
m2_vars = m1_vars + ['h_polcon3', 'Ex.Ante.Aggr.MAX.1']
m2_data = df[['intervention'] + m2_vars].dropna()
print(f"   N = {len(m2_data)} (cases={m2_data['intervention'].sum()})")

X2 = sm.add_constant(m2_data[m2_vars])
y2 = m2_data['intervention']
try:
    model2 = Logit(y2, X2).fit(disp=0, maxiter=200)
    print(model2.summary2().tables[1].to_string())
    m2_results = model2.summary2().tables[1].reset_index()
    m2_results.to_csv(os.path.join(RESULTS, 'vdem_logit_m2_full.csv'), index=False)
except Exception as e:
    print(f"   ОШИБКА: {e}")
    model2 = None

# Модель M_vdem3: с расширенными контролями (int_sec_refugees, strategic_goods, c_hum_crisis)
print("\n── M_vdem3: расширенная (+ int_sec_refugees, strategic_goods, c_hum_crisis) ──")
m3_vars = ['vdem_jucon', 'vdem_legcon', 'vdem_polyarchy', 'vdem_cspart'] + \
          external + [gdp_proxy, 'int_sec_refugees', 'strategic_goods', 'c_hum_crisis']
m3_data = df[['intervention'] + m3_vars].dropna()
print(f"   N = {len(m3_data)} (cases={m3_data['intervention'].sum()})")

X3 = sm.add_constant(m3_data[m3_vars])
y3 = m3_data['intervention']
try:
    model3 = Logit(y3, X3).fit(disp=0, maxiter=200)
    print(model3.summary2().tables[1].to_string())
    m3_results = model3.summary2().tables[1].reset_index()
    m3_results.to_csv(os.path.join(RESULTS, 'vdem_logit_m3_extended.csv'), index=False)
except Exception as e:
    print(f"   ОШИБКА: {e}")
    model3 = None

# ═══════════════════════════════════════════════════════════
# БЛОК D: СИМУЛЯЦИОННЫЙ МЭТЧИНГ (КОНФИГУРАЦИИ D5, D6)
# ═══════════════════════════════════════════════════════════
print("\n" + "▓" * 70)
print("БЛОК D: СИМУЛЯЦИОННЫЙ МЭТЧИНГ С V-DEM")
print("▓" * 70)

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

def simulation_matching(df_pool, match_vars, stage2_vars, config_name, n_sim=500):
    """
    Симуляционный мэтчинг: для каждого RS (refsubject_cow) с cases:
    Stage 1: мэтч кейс с нон-кейсом по match_vars (ближайший сосед)
    Stage 2: логит на matched sample по stage2_vars
    Итерируем n_sim раз и собираем распределение коэффициентов.
    """
    from sklearn.neighbors import NearestNeighbors

    # Подготовка
    all_vars = list(set(match_vars + stage2_vars))
    work = df_pool[['refsubject_cow', 'intervention'] + all_vars].dropna().copy()
    scaler = StandardScaler()
    work[match_vars] = scaler.fit_transform(work[match_vars])

    # Пулы по RS
    rs_list = work.loc[work['intervention'] == 1, 'refsubject_cow'].unique()
    coef_records = []

    for sim_i in range(n_sim):
        matched_pairs = []
        for rs in rs_list:
            pool = work[work['refsubject_cow'] == rs]
            cases = pool[pool['intervention'] == 1]
            noncases = pool[pool['intervention'] == 0]

            if len(cases) == 0 or len(noncases) == 0:
                continue

            # Для каждого кейса — случайный ближайший сосед (с заменой)
            nn = NearestNeighbors(n_neighbors=min(3, len(noncases)), metric='euclidean')
            nn.fit(noncases[match_vars].values)
            for _, case_row in cases.iterrows():
                distances, indices = nn.kneighbors([case_row[match_vars].values])
                # Случайный из 3 ближайших
                chosen_idx = np.random.choice(indices[0])
                matched_noncase = noncases.iloc[chosen_idx]
                matched_pairs.append(case_row)
                matched_pairs.append(matched_noncase)

        if len(matched_pairs) < 20:
            continue

        matched_df = pd.DataFrame(matched_pairs)
        # Stage 2: логит
        X_s2 = matched_df[stage2_vars].values
        y_s2 = matched_df['intervention'].values
        try:
            lr = LogisticRegression(penalty='l2', C=1.0, max_iter=500, random_state=sim_i)
            lr.fit(X_s2, y_s2)
            coefs = dict(zip(stage2_vars, lr.coef_[0]))
            coefs['sim_id'] = sim_i
            coefs['n_matched'] = len(matched_df)
            coef_records.append(coefs)
        except:
            pass

    if not coef_records:
        print(f"  [{config_name}] Нет валидных симуляций!")
        return None

    coef_df = pd.DataFrame(coef_records)
    # Суммарная таблица
    summary_rows = []
    for var in stage2_vars:
        vals = coef_df[var].dropna()
        ci_lo, ci_hi = np.percentile(vals, [2.5, 97.5])
        pct_pos = (vals > 0).mean()
        sig = 'значим' if ci_lo > 0 or ci_hi < 0 else 'незначим'
        summary_rows.append({
            'config': config_name, 'variable': var,
            'mean_coef': vals.mean(), 'median_coef': vals.median(),
            'std_coef': vals.std(), 'ci_025': ci_lo, 'ci_975': ci_hi,
            'pct_positive': pct_pos, 'n_sim': len(vals), 'significance': sig
        })
        print(f"  {var}: β={vals.mean():.3f} [{ci_lo:.3f}, {ci_hi:.3f}] "
              f"{'*' if sig == 'значим' else ''}")

    return pd.DataFrame(summary_rows)


# Config D5: V-Dem дезагрегированный мэтчинг
print("\n── Config D5: V-Dem дезагрегированный мэтчинг ──")
d5_match = ['LN_mindist', 'hegemony_mean', 'vdem_polyarchy']
d5_stage2 = ['vdem_jucon', 'vdem_legcon', 'vdem_cspart',
             'atop_defense1', 'c_hum_crisis', 'strategic_goods', 'int_sec_refugees']

d5_result = simulation_matching(df, d5_match, d5_stage2, 'D5_vdem_disagg', n_sim=500)
if d5_result is not None:
    d5_result.to_csv(os.path.join(RESULTS, 'vdem_matching_d5.csv'), index=False)
    print("Сохранено: vdem_matching_d5.csv")

# Config D6: V-Dem с интеракциями (по Чернову)
print("\n── Config D6: V-Dem с интеракциями (по Чернову) ──")
# Создаём интеракции
df['external_factors'] = (df['atop_defense1'].abs() + df['colonial_contiguity'] + df['land_contig']).clip(0, 3) / 3
df['legcon_x_external'] = df['vdem_legcon'] * df['external_factors']
df['cspart_x_external'] = df['vdem_cspart'] * df['external_factors']

d6_match = ['LN_mindist', 'hegemony_mean']
d6_stage2 = ['vdem_jucon', 'vdem_legcon', 'vdem_polyarchy', 'vdem_cspart',
             'atop_defense1', 'c_hum_crisis', 'strategic_goods',
             'legcon_x_external', 'cspart_x_external']

d6_result = simulation_matching(df, d6_match, d6_stage2, 'D6_vdem_interact', n_sim=500)
if d6_result is not None:
    d6_result.to_csv(os.path.join(RESULTS, 'vdem_matching_d6.csv'), index=False)
    print("Сохранено: vdem_matching_d6.csv")

# ═══════════════════════════════════════════════════════════
# БЛОК E: РАСШИРЕННЫЕ ИНТЕРАКЦИИ (M_inst5–M_inst7)
# ═══════════════════════════════════════════════════════════
print("\n" + "▓" * 70)
print("БЛОК E: РАСШИРЕННЫЕ ИНТЕРАКЦИИ ПО ЧЕРНОВУ")
print("▓" * 70)

base_controls = external + [gdp_proxy, 'c_hum_crisis', 'strategic_goods', 'int_sec_refugees']

# M_inst5: legcon × external_factors
print("\n── M_inst5: vdem_legcon × external_factors ──")
m5_vars = ['vdem_legcon', 'external_factors', 'legcon_x_external'] + base_controls
m5_data = df[['intervention'] + m5_vars].dropna()
print(f"   N = {len(m5_data)} (cases={m5_data['intervention'].sum()})")
X5 = sm.add_constant(m5_data[m5_vars])
y5 = m5_data['intervention']
try:
    model5 = Logit(y5, X5).fit(disp=0, maxiter=200)
    print(model5.summary2().tables[1].to_string())
    model5.summary2().tables[1].reset_index().to_csv(
        os.path.join(RESULTS, 'vdem_logit_m_inst5.csv'), index=False)
except Exception as e:
    print(f"   ОШИБКА: {e}")

# M_inst6: cspart × c_hum_crisis
print("\n── M_inst6: vdem_cspart × c_hum_crisis (rally-around-the-flag) ──")
df['cspart_x_humcrisis'] = df['vdem_cspart'] * df['c_hum_crisis']
m6_vars = ['vdem_cspart', 'c_hum_crisis', 'cspart_x_humcrisis'] + \
          [v for v in base_controls if v not in ['c_hum_crisis']] + external
m6_vars = list(dict.fromkeys(m6_vars))  # удалить дубли
m6_data = df[['intervention'] + m6_vars].dropna()
print(f"   N = {len(m6_data)} (cases={m6_data['intervention'].sum()})")
X6 = sm.add_constant(m6_data[m6_vars])
y6 = m6_data['intervention']
try:
    model6 = Logit(y6, X6).fit(disp=0, maxiter=200)
    print(model6.summary2().tables[1].to_string())
    model6.summary2().tables[1].reset_index().to_csv(
        os.path.join(RESULTS, 'vdem_logit_m_inst6.csv'), index=False)
except Exception as e:
    print(f"   ОШИБКА: {e}")

# M_inst7: jucon × hegemony_mean
print("\n── M_inst7: vdem_jucon × hegemony_mean ──")
df['jucon_x_hegemony'] = df['vdem_jucon'] * df['hegemony_mean']
m7_vars = ['vdem_jucon', 'hegemony_mean', 'jucon_x_hegemony'] + \
          [v for v in base_controls if v not in ['hegemony_mean']]
m7_vars = list(dict.fromkeys(m7_vars))
m7_data = df[['intervention'] + m7_vars].dropna()
print(f"   N = {len(m7_data)} (cases={m7_data['intervention'].sum()})")
X7 = sm.add_constant(m7_data[m7_vars])
y7 = m7_data['intervention']
try:
    model7 = Logit(y7, X7).fit(disp=0, maxiter=200)
    print(model7.summary2().tables[1].to_string())
    model7.summary2().tables[1].reset_index().to_csv(
        os.path.join(RESULTS, 'vdem_logit_m_inst7.csv'), index=False)
except Exception as e:
    print(f"   ОШИБКА: {e}")

# ═══════════════════════════════════════════════════════════
# БЛОК F: ПОДВЫБОРКИ ПО ТИПУ ВМЕШАТЕЛЬСТВА
# ═══════════════════════════════════════════════════════════
print("\n" + "▓" * 70)
print("БЛОК F: ПОДВЫБОРКИ ПО ТИПУ ВМЕШАТЕЛЬСТВА (i_side)")
print("▓" * 70)

if 'i_side_final' in df.columns:
    side_dist = df.loc[df['intervention'] == 1, 'i_side_final'].value_counts()
    print(f"Распределение i_side среди кейсов: {side_dist.to_dict()}")

    sub_results = []
    for side_val, side_label in [(1, 'против_правительства'), (3, 'за_правительство')]:
        # Подвыборка: кейсы с данным i_side + все нон-кейсы
        mask = (df['i_side_final'] == side_val) | (df['intervention'] == 0)
        sub = df[mask].copy()
        sub_cases = sub['intervention'].sum()
        print(f"\n  i_side={side_val} ({side_label}): N={len(sub)}, cases={sub_cases}")

        if sub_cases < 10:
            print(f"    Слишком мало кейсов, пропускаем")
            continue

        sub_vars = ['vdem_jucon', 'vdem_legcon', 'vdem_polyarchy', 'vdem_cspart'] + \
                   external + [gdp_proxy]
        sub_data = sub[['intervention'] + sub_vars].dropna()

        if sub_data['intervention'].sum() < 5:
            continue

        X_sub = sm.add_constant(sub_data[sub_vars])
        y_sub = sub_data['intervention']
        try:
            model_sub = Logit(y_sub, X_sub).fit(disp=0, maxiter=200)
            coefs = model_sub.summary2().tables[1].reset_index()
            coefs['subsample'] = side_label
            sub_results.append(coefs)
            print(f"    Ключевые V-Dem коэффициенты:")
            for v in ['vdem_jucon', 'vdem_legcon', 'vdem_polyarchy', 'vdem_cspart']:
                if v in coefs['index'].values if 'index' in coefs.columns else coefs.iloc[:,0].values:
                    row = coefs[coefs.iloc[:,0] == v].iloc[0]
                    print(f"      {v}: β={row.iloc[1]:.3f}, p={row.iloc[4]:.4f}")
        except Exception as e:
            print(f"    ОШИБКА: {e}")

    if sub_results:
        all_sub = pd.concat(sub_results, ignore_index=True)
        all_sub.to_csv(os.path.join(RESULTS, 'vdem_logit_subsamples.csv'), index=False)
        print("Сохранено: vdem_logit_subsamples.csv")

# Парадокс парламента: legcon × hegemony_mean
print("\n── Проверка «парадокса парламента»: legcon × hegemony_mean ──")
df['legcon_x_hegemony'] = df['vdem_legcon'] * df['hegemony_mean']
pp_vars = ['vdem_legcon', 'hegemony_mean', 'legcon_x_hegemony'] + \
          [v for v in base_controls if v not in ['hegemony_mean']]
pp_vars = list(dict.fromkeys(pp_vars))
pp_data = df[['intervention'] + pp_vars].dropna()
print(f"   N = {len(pp_data)} (cases={pp_data['intervention'].sum()})")
Xpp = sm.add_constant(pp_data[pp_vars])
ypp = pp_data['intervention']
try:
    model_pp = Logit(ypp, Xpp).fit(disp=0, maxiter=200)
    print(model_pp.summary2().tables[1].to_string())
    model_pp.summary2().tables[1].reset_index().to_csv(
        os.path.join(RESULTS, 'vdem_logit_parliament_paradox.csv'), index=False)
except Exception as e:
    print(f"   ОШИБКА: {e}")

# ═══════════════════════════════════════════════════════════
# БЛОК G: ИТОГОВАЯ СВОДНАЯ ТАБЛИЦА
# ═══════════════════════════════════════════════════════════
print("\n" + "▓" * 70)
print("БЛОК G: ИТОГОВАЯ СВОДНАЯ ТАБЛИЦА (СОПОСТАВЛЕНИЕ С ЧЕРНОВЫМ)")
print("▓" * 70)

# Собираем результаты из всех моделей
summary_table = []

def extract_coef(model, var_name):
    """Извлечь β, SE, p из модели statsmodels"""
    if model is None:
        return np.nan, np.nan, np.nan
    try:
        idx = list(model.params.index)
        if var_name in idx:
            return model.params[var_name], model.bse[var_name], model.pvalues[var_name]
    except:
        pass
    return np.nan, np.nan, np.nan

def sig_stars(p):
    if pd.isna(p): return ''
    if p < 0.001: return '***'
    if p < 0.01: return '**'
    if p < 0.05: return '*'
    if p < 0.1: return '†'
    return ''

chernov_results = {
    'vdem_legcon':  {'esd': '+1.83***', 'imi': '+1.35***'},
    'vdem_jucon':   {'esd': '-1.55***', 'imi': '-1.36***'},
    'vdem_polyarchy':{'esd': 'н/з',     'imi': '-2.07***'},
    'vdem_cspart':  {'esd': '-1.04***', 'imi': '+2.23***'},
    'legcon_x_external': {'esd': '-1.84**', 'imi': '-2.04***'},
}

key_vdem = ['vdem_legcon', 'vdem_jucon', 'vdem_polyarchy', 'vdem_cspart']
for var in key_vdem:
    row = {
        'factor': var,
        'chernov_esd': chernov_results.get(var, {}).get('esd', ''),
        'chernov_imi': chernov_results.get(var, {}).get('imi', ''),
    }
    # M_vdem1 (наш базовый логит)
    if model1 is not None:
        b, se, p = extract_coef(model1, var)
        row['logit_M1_beta'] = f"{b:+.3f}{sig_stars(p)}" if not pd.isna(b) else ''
        row['logit_M1_p'] = p
    # M_vdem3 (расширенный)
    if model3 is not None:
        b, se, p = extract_coef(model3, var)
        row['logit_M3_beta'] = f"{b:+.3f}{sig_stars(p)}" if not pd.isna(b) else ''
        row['logit_M3_p'] = p
    # Sim matching D5
    if d5_result is not None and var in d5_result['variable'].values:
        d5_row = d5_result[d5_result['variable'] == var].iloc[0]
        row['sim_D5_beta'] = f"{d5_row['mean_coef']:+.3f}"
        row['sim_D5_sig'] = d5_row['significance']
    # Sim matching D6
    if d6_result is not None and var in d6_result['variable'].values:
        d6_row = d6_result[d6_result['variable'] == var].iloc[0]
        row['sim_D6_beta'] = f"{d6_row['mean_coef']:+.3f}"
        row['sim_D6_sig'] = d6_row['significance']

    summary_table.append(row)

# Интеракция legcon × external
row_int = {
    'factor': 'legcon × external',
    'chernov_esd': chernov_results.get('legcon_x_external', {}).get('esd', ''),
    'chernov_imi': chernov_results.get('legcon_x_external', {}).get('imi', ''),
}
try:
    b, se, p = extract_coef(model5, 'legcon_x_external')
    row_int['logit_M1_beta'] = f"{b:+.3f}{sig_stars(p)}" if not pd.isna(b) else ''
    row_int['logit_M1_p'] = p
except:
    pass
if d6_result is not None and 'legcon_x_external' in d6_result['variable'].values:
    d6i = d6_result[d6_result['variable'] == 'legcon_x_external'].iloc[0]
    row_int['sim_D6_beta'] = f"{d6i['mean_coef']:+.3f}"
    row_int['sim_D6_sig'] = d6i['significance']
summary_table.append(row_int)

summary_df = pd.DataFrame(summary_table)
print("\n" + "=" * 90)
print("ИТОГОВАЯ СВОДНАЯ ТАБЛИЦА: НАШИ РЕЗУЛЬТАТЫ vs ЧЕРНОВ (2024)")
print("=" * 90)
print(summary_df.to_string(index=False))
summary_df.to_csv(os.path.join(RESULTS, 'vdem_synthesis_vs_chernov.csv'), index=False)
print("\nСохранено: vdem_synthesis_vs_chernov.csv")

# Визуализация сводной таблицы
fig, ax = plt.subplots(figsize=(14, 6))
x_labels = key_vdem
x_pos = np.arange(len(x_labels))

# Извлечь числовые β из наших моделей
our_betas_m1 = []
our_betas_d5 = []
for var in key_vdem:
    if model1 is not None:
        b, _, _ = extract_coef(model1, var)
        our_betas_m1.append(b if not pd.isna(b) else 0)
    else:
        our_betas_m1.append(0)
    if d5_result is not None and var in d5_result['variable'].values:
        our_betas_d5.append(d5_result.loc[d5_result['variable']==var, 'mean_coef'].values[0])
    else:
        our_betas_d5.append(0)

# Чернов ИМИ (парсим числа)
chernov_betas = [1.35, -1.36, -2.07, 2.23]

width = 0.25
bars1 = ax.bar(x_pos - width, chernov_betas, width, label='Чернов ИМИ (~100K)', color='steelblue', alpha=0.8)
bars2 = ax.bar(x_pos, our_betas_m1, width, label='Наш логит M1 (N≈580)', color='crimson', alpha=0.8)
bars3 = ax.bar(x_pos + width, our_betas_d5, width, label='Наш sim.match D5 (N≈580)', color='forestgreen', alpha=0.8)

ax.set_xlabel('Институциональный фактор V-Dem')
ax.set_ylabel('Коэффициент β')
ax.set_title('Сопоставление результатов: Чернов (2024) vs наша выборка стержневых субъектов')
ax.set_xticks(x_pos)
ax.set_xticklabels(['legcon\n(парламент)', 'jucon\n(суд)', 'polyarchy\n(выборы)', 'cspart\n(общество)'])
ax.legend()
ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
fig.savefig(os.path.join(RESULTS, 'vdem_synthesis_comparison.png'), dpi=200)
plt.close()
print("Сохранено: vdem_synthesis_comparison.png")

# ═══════════════════════════════════════════════════════════
# СОХРАНЕНИЕ ОБОГАЩЁННОГО ДАТАСЕТА
# ═══════════════════════════════════════════════════════════
out_path = os.path.join(RESULTS, 'assembled_data_vdem.csv')
df.to_csv(out_path, index=False)
print(f"\nОбогащённый датасет сохранён: {out_path} ({df.shape[0]} строк, {df.shape[1]} столбцов)")

print("\n" + "=" * 70)
print("V-DEM ADDENDUM PIPELINE ЗАВЕРШЁН")
print("=" * 70)
