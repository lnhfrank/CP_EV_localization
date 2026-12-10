"""Analyses added to the final report, from the stored logits of robust_eval.py (no model is run).

All use the noise-trained GCNs with the error on all buses, the main alpha, and the same calibration/test cuts as
robust_analysis.py. Thresholds always come from the clean scores of the calibration half.

1. Inspection rules (Table 'tab_rules'). On the test half, the coverage (all attacked EVCSs of an attacked graph
   flagged) and the mean number of flagged EVCSs of
     thr05   flag EVCS k if its probability is at least 0.5 (logit >= 0)
     platt   per-EVCS Platt scaling fitted on the calibration half, then probability >= 0.5
     f1opt   one logit threshold that maximizes the macro F1 score on the calibration half
     topk    the k highest logits (k from the config)
     bonf    per-EVCS conformal thresholds at level alpha / K (Bonferroni correction over the K EVCSs)
     conf    the conformal set of the report (lowest logit among the attacked EVCSs as calibration score)
   on clean data, under random noise and under the worst-case error. The worst-case logits are those of the PGD attack
   that lowers the attacked logits ('dn') for attacked graphs and that raises all logits ('up') for benign graphs.
2. Attack types (Table 'tab_types'). Coverage of the conformal set for the attacked test graphs of each attack type,
   on clean data, under random noise and under the worst-case error, and the share of cyberattacks on each EVCS that
   the set contains.
3. Calibration size (metrics_calib.csv, metrics_calib_summary.csv). The threshold is computed from n attacked graphs
   drawn from the calibration half, and the coverage is measured on the attacked graphs of the test half. Given the
   calibration graphs, the coverage of split conformal prediction follows Beta(n + 1 - l, l) with
   l = floor(alpha (n + 1)) (Vovk, 2012); on n_t test graphs the measured coverage then follows a beta-binomial
   distribution, whose quantiles are written next to the measured ones.
4. Random noise: mean change of the logits against the clean logits, printed for the text.

Writes <report_dir>/tables/tab_rules.tex and tab_types.tex and results/robust/metrics_rules.csv, metrics_types.csv,
metrics_calib.csv and metrics_calib_summary.csv, and prints the numbers quoted in the report.
Usage: python scripts/conformal_extra.py
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import betabinom
from sklearn.linear_model import LogisticRegression

from robust_analysis import lower_quantile

HERE = Path(__file__).resolve().parent
REPO = HERE.parent                                # repository root; relative paths in the config start here
CFG = yaml.safe_load(open(REPO / 'config' / 'robust.yaml'))
OUT = REPO / CFG['out_dir']
TAB = REPO / CFG['report_dir'] / 'tables'
EX = CFG['extra']
ALPHA = CFG['conformal']['main_alpha']
ARM, BB = EX['arm'], 'GCN'
FEEDER = {'34bus': '34-bus', '123bus': '123-bus'}
RULES = ['thr05', 'platt', 'f1opt', 'topk', 'bonf', 'conf']
RULE_NAME = {'thr05': 'Threshold 0.5', 'platt': 'Platt scaling', 'f1opt': 'Tuned threshold',
             'topk': 'Top-$k$', 'bonf': 'Bonferroni rule', 'conf': 'Conformal set'}


def platt(z, y):
    """One-dimensional logistic regression y ~ sigmoid(a z + b) without penalty; returns a, b."""
    lr = LogisticRegression(penalty=None, max_iter=EX['rules']['platt_max_iter']).fit(z[:, None].astype(np.float64), y)
    return lr.coef_[0, 0], lr.intercept_[0]


def macro_f1(zc, yc, cand):
    """Macro F1 score of every candidate logit threshold at once."""
    pred = zc[None] >= cand[:, None, None]
    tp = (pred & yc[None]).sum(1)
    fp = (pred & ~yc[None]).sum(1)
    fn = (~pred & yc[None]).sum(1)
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.maximum(den, 1), 0).mean(1)


def rule_thresholds(zc, yc):
    """Per-EVCS logit thresholds of every rule except top-k, from the clean calibration half."""
    K = zc.shape[1]
    att = yc.any(1)
    th = {'thr05': np.zeros(K)}
    ab = np.array([platt(zc[:, k], yc[:, k]) for k in range(K)])
    if (ab[:, 0] <= 0).any():
        raise RuntimeError('Platt scaling gave a non-positive slope')
    th['platt'] = -ab[:, 1] / ab[:, 0]                   # a z + b >= 0  <=>  z >= -b / a for a > 0
    cand = np.unique(np.quantile(zc, np.linspace(0.01, 0.99, EX['rules']['f1_grid'])))
    th['f1opt'] = np.full(K, cand[int(np.argmax(macro_f1(zc, yc, cand)))])
    th['bonf'] = np.array([lower_quantile(zc[yc[:, k], k], ALPHA / K) for k in range(K)])
    th['conf'] = np.full(K, lower_quantile(np.where(yc[att], zc[att], np.inf).min(1), ALPHA))
    return th


def flagged(z, th, rule, k_top):
    """Boolean sets [graph, EVCS] of one rule."""
    if rule == 'topk':
        return z >= -np.sort(-z, 1)[:, k_top - 1:k_top]
    return z >= th[rule]


def files(bus):
    """Score files of robust_eval.py with the error on all buses, one per seed of the arm."""
    return [OUT / f'{bus}_{BB}_{ARM}_{s}.npz' for s in CFG['arms'][ARM]['seeds']]


def main():
    cc = CFG['conformal']
    rows_r, rows_t, rows_e, rows_c, shift = [], [], [], [], []
    for bus in FEEDER:
        d = pickle.load(open(REPO / CFG['source_root'] / CFG['feeders'][bus]['data'], 'rb'))
        atype_all = np.asarray(d['all_attack_type'])
        del d
        k_top = EX['rules']['topk'][bus]
        for p in files(bus):
            seed = int(p.stem.split('_')[-1])
            f = np.load(p)
            z0, y, ite = f['z0'], f['y'], f['test_idx']
            atype = atype_all[ite]
            snrs = [float(v) for v in f['snr_db']]
            ti = [str(v) for v in f['threats']].index('all')
            n, att, K = len(y), y.any(1), y.shape[1]
            # Views of the test logits: name -> (logits of attacked graphs, logits of benign graphs)
            views = {'clean': (z0, z0)}
            for lv in EX['rules']['rand_db']:
                views[f'rand{lv:g}'] = (f['rand'][ti, snrs.index(lv)],) * 2
            for lv in EX['rules']['pgd_db']:
                views[f'pgd{lv:g}'] = (f['dn'][ti, snrs.index(lv)], f['up'][ti, snrs.index(lv)])
            tv = {'clean': z0, 'rand': f['rand'][ti, snrs.index(EX['types']['rand_db'])],
                  'pgd': f['dn'][ti, snrs.index(EX['types']['pgd_db'])]}
            # Mean change of the logits under random noise, per level and graph kind
            for j, lv in enumerate(snrs):
                dz = f['rand'][ti, j] - z0
                shift.append(dict(bus=bus, seed=seed, snr_db=lv, att=dz[att].mean(), ben=dz[~att].mean(),
                                  up_frac=(dz > 0).mean()))
            rng = np.random.default_rng([cc['split_seed'], seed])               # the cuts of robust_analysis.py
            rng_sub = np.random.default_rng([cc['split_seed'], seed, EX['calib']['subsample_stream']])
            for cut in range(cc['n_splits']):
                perm = rng.permutation(n)
                c, t = perm[: n // 2], perm[n // 2:]
                ta, tb, ca = t[att[t]], t[~att[t]], c[att[c]]
                ya = y[ta]
                # 1. Inspection rules
                th = rule_thresholds(z0[c], y[c] > 0)
                for vname, (za, zb) in views.items():
                    for rule in RULES:
                        sa, sb = flagged(za[ta], th, rule, k_top), flagged(zb[tb], th, rule, k_top)
                        rows_r.append(dict(bus=bus, seed=seed, cut=cut, view=vname, rule=rule,
                                           cover=(sa | ~ya).all(1).mean(), size_att=sa.sum(1).mean(),
                                           size_ben=sb.sum(1).mean()))
                # 2. Attack types and EVCSs, conformal set
                tau = th['conf'][0]
                for vname, z in tv.items():
                    hit = (z[ta] >= tau) | ~ya
                    for typ in np.unique(atype[ta]):
                        m = atype[ta] == typ
                        rows_t.append(dict(bus=bus, seed=seed, cut=cut, view=vname, type=int(typ),
                                           cover=hit[m].all(1).mean(), size_att=(z[ta][m] >= tau).sum(1).mean(),
                                           n=int(m.sum())))
                    for k in range(K):
                        m = ya[:, k]
                        rows_e.append(dict(bus=bus, seed=seed, cut=cut, view=vname, evcs=k + 1,
                                           caught=(z[ta][m, k] >= tau).mean()))
                # 3. Calibration size
                score = np.where(y[ca], z0[ca], np.inf).min(1)
                for size in EX['calib']['sizes'] + [len(ca)]:
                    if size > len(ca):
                        continue
                    sub = score if size == len(ca) else score[rng_sub.choice(len(ca), size, replace=False)]
                    tau_n = lower_quantile(sub, ALPHA)
                    rows_c.append(dict(bus=bus, seed=seed, cut=cut, n_cal=size, full=size == len(ca),
                                       n_test=len(ta), cover=((z0[ta] >= tau_n) | ~ya).all(1).mean(),
                                       size_att=(z0[ta] >= tau_n).sum(1).mean(),
                                       size_ben=(z0[tb] >= tau_n).sum(1).mean()))
    r, t, e, c = (pd.DataFrame(x) for x in (rows_r, rows_t, rows_e, rows_c))
    for name, df in (('rules', r), ('types', t), ('evcs', e), ('calib', c)):
        df.to_csv(OUT / f'metrics_{name}.csv', index=False)
    report(r, t, e, c, pd.DataFrame(shift))


def report(r, t, e, c, shift):
    pd.set_option('display.width', 250)
    # ---- 1. Inspection rules: mean over cuts, then over seeds ----
    g = r.groupby(['bus', 'view', 'rule', 'seed'])[['cover', 'size_att', 'size_ben']].mean()
    mean = g.groupby(['bus', 'view', 'rule']).mean()
    spread = g.groupby(['bus', 'view', 'rule']).agg(['min', 'max'])
    print('== inspection rules, mean over seeds (coverage, flagged EVCSs of attacked and benign graphs)')
    print(mean.round(3).to_string())
    print('== range of the clean coverage over seeds')
    print(spread.xs('clean', level='view')['cover'].round(3).to_string())
    pv = EX['rules']['pgd_db']
    rows = []
    for rule in RULES:
        cells = [RULE_NAME[rule]]
        for bus in FEEDER:
            x = mean.loc[bus]
            cells += [f'{x.loc[("clean", rule), "cover"]:.3f}', f'{x.loc[("clean", rule), "size_att"]:.2f}',
                      f'{x.loc[("clean", rule), "size_ben"]:.2f}']
            cells += [f'{x.loc[(f"rand{lv:g}", rule), "cover"]:.3f}' for lv in EX['rules']['rand_db']]
            cells += [f'{x.loc[(f"pgd{lv:g}", rule), "cover"]:.3f}' for lv in pv]
        rows.append(' & '.join(cells) + r' \\')
        if rule == 'topk':
            rows.append(r'\midrule')
    write('tab_rules', rows)
    # ---- 2. Attack types ----
    w = t.assign(cn=t.cover * t.n, sn=t.size_att * t.n).groupby(['bus', 'view', 'type', 'seed'])[['cn', 'sn', 'n']].sum()
    w = w.assign(cover=w.cn / w.n, size_att=w.sn / w.n).groupby(['bus', 'view', 'type'])[['cover', 'size_att']].mean()
    alltype = t.assign(cn=t.cover * t.n).groupby(['bus', 'view', 'seed'])[['cn', 'n']].sum()
    alltype = (alltype.cn / alltype.n).groupby(['bus', 'view']).mean()
    print('== conformal set by attack type, coverage weighted by graphs, mean over seeds')
    print(w.round(3).unstack('view').to_string())
    print('all types:', alltype.round(3).to_dict())
    order = ['clean', 'rand', 'pgd']
    rows = []
    for typ in sorted(t.type.unique()):
        cells = [f'Type {typ}']
        for bus in FEEDER:
            cells += [f'{w.loc[(bus, v, typ), "cover"]:.3f}' for v in order]
        rows.append(' & '.join(cells) + r' \\')
    rows.append(r'\midrule')
    rows.append(' & '.join(['All'] + [f'{alltype.loc[(bus, v)]:.3f}' for bus in FEEDER for v in order]) + r' \\')
    write('tab_types', rows)
    print('== share of the cyberattacks on each EVCS that the conformal set contains, mean over seeds')
    print(e.groupby(['bus', 'view', 'evcs', 'seed']).caught.mean().groupby(['bus', 'view', 'evcs']).mean()
          .round(3).unstack('view').to_string())
    # ---- 3. Calibration size ----
    q0, q1 = EX['calib']['quantiles']
    rows = []
    for (bus, full), g in c.groupby(['bus', 'full']):
        sizes = [None] if full else sorted(g.n_cal.unique())
        for size in sizes:
            x = g if full else g[g.n_cal == size]
            n_cal = x.n_cal.mean() if full else size
            l_ = int(np.floor(ALPHA * (n_cal + 1)))       # for the full calibration half, at its mean size
            a, b = n_cal + 1 - l_, l_
            nt = int(round(x.n_test.mean()))
            dist = betabinom(nt, a, b)
            rows.append(dict(bus=bus, full=full, n_cal=n_cal, cover=x.cover.mean(), q_lo=x.cover.quantile(q0),
                             q_hi=x.cover.quantile(q1), below_target=(x.cover < 1 - ALPHA).mean(),
                             size_att=x.size_att.mean(), size_ben=x.size_ben.mean(),
                             theo_mean=1 - l_ / (n_cal + 1), theo_lo=dist.ppf(q0) / nt, theo_hi=dist.ppf(q1) / nt,
                             n_test=nt, n_runs=len(x)))
    s = pd.DataFrame(rows).sort_values(['bus', 'n_cal'])
    s.to_csv(OUT / 'metrics_calib_summary.csv', index=False)
    print(f'== coverage against the number of attacked calibration graphs, quantiles {q0} and {q1} over cuts and seeds')
    print(s.round(3).to_string(index=False))
    # ---- 4. Random noise: mean logit change ----
    print('== mean change of the logits under random noise (attacked graphs, benign graphs, share of logits that rise)')
    print(shift.groupby(['bus', 'snr_db'])[['att', 'ben', 'up_frac']].mean().round(3)
          .sort_index(ascending=[True, False]).to_string())


def write(name, rows):
    text = '\n'.join(rows) + '\n'
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / f'{name}.tex').write_text(text)
    print(f'== {name}.tex')
    print(text, end='')


if __name__ == '__main__':
    main()
