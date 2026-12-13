#!/usr/bin/env python3
"""
ГИБРИДНЫЙ МЭТЧИНГ С ПОЛНЫМ НАБОРОМ ИНСТИТУЦИОНАЛЬНЫХ ПРЕДИКТОРОВ (H10–H13)
Цель: однозначные направления эффектов для ВСЕХ институциональных переменных.

H10: базовый + Ex.Ante, h_polcon3, polity2_ro
H11: базовый + V-Dem (legcon, jucon, polyarchy, cspart)
H12: полный (V-Dem + Ex.Ante + h_polcon3 + polity2)
H13: V-Dem + интеракции (legcon×external, cspart×hum_crisis, jucon×hegemony)
"""

import pandas as pd
import numpy as np
import os, time, warnings
warnings.filterwarnings('ignore')
np.random.seed(42)

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RESULTS = os.path.join(BASE, 'results')
DATA = os.path.join(BASE, 'data')

print("=" * 80)
print("ГИБРИДНЫЙ МЭТЧИНГ H10–H13: ИНСТИТУЦИОНАЛЬНЫЕ ПРЕДИКТОРЫ")
print("=" * 80)

# ── Загрузка и мердж ──
df = pd.read_csv(os.path.join(RESULTS, 'assembled_data.csv'))
vdem = pd.read_csv(os.path.join(DATA, 'qog_vdem_institutional.csv'))
df = df.merge(vdem, left_on=['refsubject_cow', 'c_year_start'],
              right_on=['ccode', 'year'], how='left')
df.drop(['ccode', 'year'], axis=1, errors='ignore', inplace=True)
df['int_sec_refugees'] = df['int_sec_refugees'] / 1e6

# Производные
df['external_factors'] = (df['atop_defense1'].abs() + df['colonial_contiguity'] + df['land_contig']).clip(0, 3) / 3
df['legcon_x_external'] = df['vdem_legcon'] * df['external_factors']
df['cspart_x_humcrisis'] = df['vdem_cspart'] * df['c_hum_crisis']
df['jucon_x_hegemony'] = df['vdem_jucon'] * df['hegemony_mean']

print(f"Данные: {len(df)} строк, intervention=1: {df['intervention'].sum()}")

# ── Кластеры (из H5) ──
CLUSTER_MAP = {}
nato = [2, 200, 220, 255, 900]
for cow in df['refsubject_cow'].dropna().unique():
    c = int(cow)
    if c in nato: CLUSTER_MAP[cow] = 'NATO_core'
    elif c == 365: CLUSTER_MAP[cow] = 'Post_Soviet'
    elif c in [640, 630, 670, 651]: CLUSTER_MAP[cow] = 'Middle_East'
    elif 400 <= c <= 626: CLUSTER_MAP[cow] = 'Africa'
    else: CLUSTER_MAP[cow] = 'Other'

# ── Конфигурация ──
MATCH_VARS = ['LN_mindist', 'atop_defense', 'IdealPointDistance', 'hegemony_mean']
T_STAR = 7
N_SIM = 500
BASE_S2 = ['atop_defense1', 'IdealPointDistance1', 'int_sec_terror_FOE',
           'int_sec_refugees', 'strategic_goods', 'high_trade_dep',
           'c_hum_crisis', 'right1', 'hegemony_mean', 'MMP_difference']


def get_pool(rs, noncases):
    """Адаптивный пул: individual → cluster → global."""
    pool = noncases[noncases['refsubject_cow'] == rs]
    if len(pool) >= T_STAR:
        return pool
    cl = CLUSTER_MAP.get(rs, 'Other')
    cl_rs = [r for r, c in CLUSTER_MAP.items() if c == cl]
    pool2 = noncases[noncases['refsubject_cow'].isin(cl_rs)]
    if len(pool2) >= T_STAR:
        return pool2
    return noncases


def run_config(df, stage2_vars, name, n_sim=N_SIM):
    """Run hybrid matching for one configuration."""
    # Prepare working data
    all_needed = MATCH_VARS + stage2_vars + ['intervention', 'refsubject_cow']
    all_needed = list(set(all_needed))
    work = df.dropna(subset=MATCH_VARS + ['intervention', 'refsubject_cow']).copy()
    for v in stage2_vars:
        work[v] = pd.to_numeric(work[v], errors='coerce').fillna(0)
    work['intervention'] = work['intervention'].astype(int)

    cases = work[work['intervention'] == 1].reset_index(drop=True)
    noncases = work[work['intervention'] == 0].reset_index(drop=True)
    rs_list = cases['refsubject_cow'].unique()

    print(f"\n  [{name}] N={len(work)}, cases={len(cases)}, noncases={len(noncases)}, "
          f"RS={len(rs_list)}, vars={len(stage2_vars)}")

    # Precompute matching data per RS
    match_data = {}
    for rs in rs_list:
        pool = get_pool(rs, noncases)
        pool_mv = pool[MATCH_VARS].values
        if len(pool_mv) < 2:
            continue
        cov = np.cov(pool_mv, rowvar=False)
        if cov.ndim < 2:
            continue
        cov += np.eye(len(MATCH_VARS)) * 0.01
        try:
            cov_inv = np.linalg.inv(cov)
        except:
            cov_inv = np.eye(len(MATCH_VARS))
        match_data[rs] = {
            'pool': pool,
            'pool_mv': pool_mv,
            'cov_inv': cov_inv,
            'pool_s2': pool[stage2_vars].values
        }

    all_coefs = []
    all_pvals = []
    t0 = time.time()

    for sim in range(n_sim):
        if sim % 100 == 0 and sim > 0:
            print(f"    sim {sim}/{n_sim} ({time.time()-t0:.0f}с, conv={len(all_coefs)})")

        # Stage 1: matching
        case_rows = []
        noncase_rows = []

        for rs in rs_list:
            if rs not in match_data:
                continue
            md = match_data[rs]
            rs_cases = cases[cases['refsubject_cow'] == rs]
            pool = md['pool']
            pool_mv = md['pool_mv']
            cov_inv = md['cov_inv']

            for _, crow in rs_cases.iterrows():
                cvec = np.array(crow[MATCH_VARS].values, dtype=np.float64).reshape(1, -1)
                diff = pool_mv.astype(np.float64) - cvec
                raw = np.sum(diff @ cov_inv * diff, axis=1)
                dists = np.sqrt(np.abs(raw))
                dists = np.where(np.isfinite(dists), dists, 1e10)
                inv_d = 1.0 / (dists + 1e-8)
                probs = inv_d / inv_d.sum()

                n_sel = min(5, len(pool))
                try:
                    idx = np.random.choice(len(pool), size=n_sel, replace=True, p=probs)
                except:
                    idx = np.random.choice(len(pool), size=n_sel, replace=True)

                case_rows.append(crow[stage2_vars].values)
                for i in idx:
                    noncase_rows.append(md['pool_s2'][i])

        if len(case_rows) < 5 or len(noncase_rows) < 10:
            continue

        # Assemble matched data
        X_cases = np.array(case_rows)
        X_noncases = np.array(noncase_rows)
        X = np.vstack([X_cases, X_noncases])
        y = np.concatenate([np.ones(len(X_cases)), np.zeros(len(X_noncases))])

        if y.sum() < 3 or (len(y) - y.sum()) < 3:
            continue

        # Replace NaN/Inf
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        # Stage 2: sklearn L2 logit
        try:
            scaler = StandardScaler()
            X_sc = scaler.fit_transform(X)
            lr = LogisticRegression(penalty='l2', C=1.0, max_iter=1000, solver='lbfgs',
                                    random_state=sim)
            lr.fit(X_sc, y)
            # Rescale to original
            coefs_orig = lr.coef_[0] / scaler.scale_
            all_coefs.append(dict(zip(stage2_vars, coefs_orig)))
        except:
            continue

        # statsmodels p-values (every 5th sim)
        if sim % 5 == 0:
            try:
                X_df = pd.DataFrame(X, columns=stage2_vars)
                X_sm = sm.add_constant(X_df)
                mod = sm.Logit(y, X_sm).fit(disp=0, maxiter=200, method='bfgs')
                if np.all(np.isfinite(mod.params)) and np.all(np.abs(mod.params[1:]) < 50):
                    all_pvals.append({v: mod.pvalues.get(v, np.nan) for v in stage2_vars})
            except:
                pass

    elapsed = time.time() - t0
    n_conv = len(all_coefs)
    n_pv = len(all_pvals)
    print(f"  [{name}] Done {elapsed:.0f}s. Converged: {n_conv}/{n_sim} ({100*n_conv/n_sim:.1f}%), "
          f"p-values: {n_pv}")

    if n_conv < 10:
        print(f"  [{name}] Too few converged!")
        return None

    coefs_df = pd.DataFrame(all_coefs)
    pvals_df = pd.DataFrame(all_pvals) if all_pvals else pd.DataFrame()

    # Summary
    rows = []
    for var in stage2_vars:
        if var not in coefs_df.columns:
            continue
        vals = coefs_df[var].dropna()
        ci_lo, ci_hi = np.percentile(vals, [2.5, 97.5])
        med = vals.median()
        pct_pos = (vals > 0).mean() * 100
        sig_ci = 'значим' if (ci_lo > 0 or ci_hi < 0) else 'незначим'
        pct_sig = 0
        if var in pvals_df.columns:
            pv = pvals_df[var].dropna()
            pct_sig = (pv < 0.05).mean() * 100 if len(pv) > 0 else 0

        if sig_ci == 'значим':
            d = '+' if med > 0 else '−'
        else:
            d = '(+)' if pct_pos > 65 else '(−)' if pct_pos < 35 else '?'

        rows.append({
            'config': name, 'variable': var,
            'median_beta': round(med, 4), 'mean_beta': round(vals.mean(), 4),
            'sd_beta': round(vals.std(), 4),
            'ci_025': round(ci_lo, 4), 'ci_975': round(ci_hi, 4),
            'pct_positive': round(pct_pos, 1), 'pct_sig_p05': round(pct_sig, 1),
            'sig_95ci': sig_ci, 'direction': d, 'n_sim': len(vals)
        })

        star = '***' if pct_sig > 50 else '**' if pct_sig > 25 else '*' if sig_ci == 'значим' else ''
        print(f"    {var:30s}: β={med:+.4f} [{ci_lo:+.4f},{ci_hi:+.4f}] "
              f"dir={d:3s} %pos={pct_pos:.0f}% p<.05={pct_sig:.0f}% {star}")

    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════
# RUN H10–H13
# ═══════════════════════════════════════════════════════════

print("\n" + "▓" * 80)
print("H10: БАЗОВЫЙ + Ex.Ante, h_polcon3, polity2_ro")
print("▓" * 80)
h10 = run_config(df, BASE_S2 + ['Ex.Ante.Aggr.MAX.1', 'h_polcon3', 'polity2_ro'], 'H10')

print("\n" + "▓" * 80)
print("H11: БАЗОВЫЙ + V-DEM (legcon, jucon, polyarchy, cspart)")
print("▓" * 80)
h11 = run_config(df, BASE_S2 + ['vdem_legcon', 'vdem_jucon', 'vdem_polyarchy', 'vdem_cspart'], 'H11')

print("\n" + "▓" * 80)
print("H12: ПОЛНЫЙ (V-DEM + Ex.Ante + h_polcon3 + polity2)")
print("▓" * 80)
h12 = run_config(df, BASE_S2 + ['vdem_legcon', 'vdem_jucon', 'vdem_polyarchy', 'vdem_cspart',
                                 'Ex.Ante.Aggr.MAX.1', 'h_polcon3', 'polity2_ro'], 'H12')

print("\n" + "▓" * 80)
print("H13: V-DEM + ИНТЕРАКЦИИ")
print("▓" * 80)
h13 = run_config(df, BASE_S2 + ['vdem_legcon', 'vdem_jucon', 'vdem_polyarchy', 'vdem_cspart',
                                 'legcon_x_external', 'cspart_x_humcrisis', 'jucon_x_hegemony'], 'H13')


# ═══════════════════════════════════════════════════════════
# СВОДКА
# ═══════════════════════════════════════════════════════════
print("\n" + "▓" * 80)
print("ИТОГОВАЯ СВОДНАЯ ТАБЛИЦА")
print("▓" * 80)

results = []
for r in [h10, h11, h12, h13]:
    if r is not None:
        results.append(r)

if results:
    full = pd.concat(results, ignore_index=True)
    full.to_csv(os.path.join(RESULTS, 'hybrid_institutional_H10_H13.csv'), index=False)

    # Focus on institutional vars
    inst_vars = ['Ex.Ante.Aggr.MAX.1', 'h_polcon3', 'polity2_ro', 'right1', 'MMP_difference',
                 'vdem_legcon', 'vdem_jucon', 'vdem_polyarchy', 'vdem_cspart',
                 'legcon_x_external', 'cspart_x_humcrisis', 'jucon_x_hegemony']

    print(f"\n{'Переменная':30s} {'Конф':5s} {'β_med':>8s} {'95% CI':>20s} {'Dir':>4s} "
          f"{'%pos':>5s} {'%p<.05':>6s} {'Вердикт':>10s}")
    print("-" * 95)

    for _, row in full[full['variable'].isin(inst_vars)].iterrows():
        v = 'ЗНАЧИМ' if row['sig_95ci'] == 'значим' else 'слабый' if row['pct_sig_p05'] > 15 else 'нет'
        print(f"{row['variable']:30s} {row['config']:5s} {row['median_beta']:+8.4f} "
              f"[{row['ci_025']:+.3f},{row['ci_975']:+.3f}] {row['direction']:>4s} "
              f"{row['pct_positive']:5.0f} {row['pct_sig_p05']:6.1f} {v:>10s}")

    # Cross-config consensus
    print(f"\n{'='*80}")
    print("КРОСС-КОНФИГУРАЦИОННЫЙ КОНСЕНСУС (по институц. переменным)")
    print(f"{'='*80}")

    for var in inst_vars:
        vd = full[full['variable'] == var]
        if len(vd) == 0:
            continue
        avg_b = vd['median_beta'].mean()
        avg_pos = vd['pct_positive'].mean()
        n_sig = (vd['sig_95ci'] == 'значим').sum()
        n_cfg = len(vd)

        if avg_pos > 70: cons_d = '+ (стимулирует)'
        elif avg_pos < 30: cons_d = '− (сдерживает)'
        else: cons_d = '? (неопределённо)'

        if n_sig == n_cfg: cons_s = '●●● робастно'
        elif n_sig > 0: cons_s = '●● частично'
        else: cons_s = '○ незначимо'

        print(f"  {var:30s} β≈{avg_b:+.4f}  {cons_d:20s}  {cons_s}  ({n_sig}/{n_cfg})")

    # Also add logit results for mega-comparison
    print(f"\n{'='*80}")
    print("МЕГА-СВОДКА: ВСЕ МЕТОДЫ × ИНСТИТУЦИОНАЛЬНЫЕ ПРЕДИКТОРЫ")
    print(f"{'='*80}")

    # Collect from logit
    mega = []
    for mname, fname in [('Logit_M1','vdem_logit_m1_base.csv'),
                          ('Logit_M2','vdem_logit_m2_full.csv'),
                          ('Logit_M3','vdem_logit_m3_extended.csv')]:
        fp = os.path.join(RESULTS, fname)
        if os.path.exists(fp):
            lr = pd.read_csv(fp)
            for _, r in lr.iterrows():
                vn = r.iloc[0]
                if vn == 'const': continue
                mega.append({'variable': vn, 'method': mname, 'beta': r.iloc[1],
                             'sig': '*' if r.iloc[4] < 0.05 else ('†' if r.iloc[4] < 0.1 else '')})

    for dname, fname in [('SimD5','vdem_matching_d5.csv'),('SimD6','vdem_matching_d6.csv')]:
        fp = os.path.join(RESULTS, fname)
        if os.path.exists(fp):
            sd = pd.read_csv(fp)
            for _, r in sd.iterrows():
                mega.append({'variable': r['variable'], 'method': dname, 'beta': r['mean_coef'],
                             'sig': '*' if r['significance'] == 'значим' else ''})

    # Add H10-H13
    for _, r in full.iterrows():
        mega.append({'variable': r['variable'], 'method': f"Hyb_{r['config']}",
                     'beta': r['median_beta'],
                     'sig': '*' if r['sig_95ci'] == 'значим' else ''})

    mega_df = pd.DataFrame(mega)
    mega_df.to_csv(os.path.join(RESULTS, 'mega_summary_all_methods.csv'), index=False)

    # Print pivot for institutional vars
    methods = sorted(mega_df['method'].unique())
    print(f"\n{'Переменная':30s}", end='')
    for m in methods:
        print(f" {m[:10]:>10s}", end='')
    print()
    print("-" * (30 + 11 * len(methods)))

    for var in inst_vars:
        vr = mega_df[mega_df['variable'] == var]
        if len(vr) == 0: continue
        print(f"{var:30s}", end='')
        for m in methods:
            mr = vr[vr['method'] == m]
            if len(mr) == 0:
                print(f" {'—':>10s}", end='')
            else:
                r = mr.iloc[0]
                d = '+' if r['beta'] > 0 else '−'
                print(f" {d}{r['sig']}({r['beta']:+.2f})".rjust(10), end='')
        print()

print("\n" + "=" * 80)
print("ПАЙПЛАЙН H10–H13 ЗАВЕРШЁН")
print("=" * 80)
