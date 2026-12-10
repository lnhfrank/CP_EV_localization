"""LaTeX table bodies and the numbers quoted in the report (GCN), from the metrics files.

Writes <report_dir>/tables/*.tex, which the report reads with \\input, writes the tables listed in paper_tables
to <paper_dir>/tables for the TPEC paper if that folder exists, and prints the numbers used in the text, so that every number in the
report and the paper traces back to results/robust/metrics_*.csv.

Usage: python scripts/make_tables.py
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parent                                # repository root; relative paths in the config start here
CFG = yaml.safe_load(open(REPO / 'config' / 'robust.yaml'))
RES = REPO / CFG['out_dir']
TAB = REPO / CFG['report_dir'] / 'tables'
TAB.mkdir(parents=True, exist_ok=True)
PAPER = REPO / CFG['paper_dir'] if CFG.get('paper_dir') else None   # optional, used only if the folder exists
BB, MAIN = 'GCN', CFG['conformal']['main_alpha']
FEEDER = {'34bus': '34-bus', '123bus': '123-bus'}
ARM = {'clean_trained': 'Clean', 'noise_trained': 'Noise'}

m = pd.read_csv(RES / 'metrics_main.csv')
m = m[m.backbone == BB]
s = pd.read_csv(RES / 'metrics_single.csv')
s = s[s.backbone == BB]


def write(name, rows, report=True):
    """Write a table body to the report (unless report=False) and, if listed in paper_tables, to the paper."""
    text = '\n'.join(rows) + '\n'
    to_paper = PAPER is not None and PAPER.is_dir() and name in CFG['paper_tables']
    for d in ([TAB] if report else []) + ([PAPER / 'tables'] if to_paper else []):
        d.mkdir(parents=True, exist_ok=True)
        (d / f'{name}.tex').write_text(text)
    print(f'== {name}.tex')
    print(text, end='')


def ms(x, nd=3):
    """mean +- std over seeds as LaTeX."""
    return f'${x.mean():.{nd}f}\\pm{x.std():.{nd}f}$'


# ---- Table: clean data ----
top = m.snr_db.max()
c = m[(m.snr_db == top) & (m.threat == 'all')]
rows = []
for bus in FEEDER:
    for arm in ARM:
        x = c[(c.bus == bus) & (c.arm == arm)]
        a = x[x.alpha == MAIN]
        cells = [FEEDER[bus] if arm == 'clean_trained' else '', ARM[arm], f'{a.auc.mean():.3f}', f'{a.base_cover0.mean():.3f}']
        for alpha in CFG['conformal']['alphas']:
            y = x[x.alpha == alpha]
            cells += [f'{y.cover0.mean():.3f}', f'{y.size_att0.mean():.2f}', f'{y.size_ben0.mean():.2f}']
        rows.append(' & '.join(cells) + r' \\')
    if bus == '34bus':
        rows.append(r'\midrule')
write('tab_clean', rows)
# Paper version: main alpha only
rows = []
for bus in FEEDER:
    for arm in ARM:
        a = c[(c.bus == bus) & (c.arm == arm) & (c.alpha == MAIN)]
        rows.append(' & '.join([FEEDER[bus] if arm == 'clean_trained' else '', ARM[arm], f'{a.auc.mean():.3f}',
                                f'{a.base_cover0.mean():.3f}', f'{a.cover0.mean():.3f}', f'{a.size_att0.mean():.2f}',
                                f'{a.size_ben0.mean():.2f}']) + r' \\')
    if bus == '34bus':
        rows.append(r'\midrule')
write('tab_clean_main', rows, report=False)
x = c[c.alpha == MAIN].groupby(['bus', 'arm'])[['auc', 'base_cover0', 'base_size_ben0', 'cover0', 'size_att0', 'size_ben0', 'far0', 'tpr0']]
print(x.mean().round(3).to_string()); print('std over seeds'); print(x.std().round(3).to_string())
# Extra EVCSs in the set of an attacked graph: set size minus the number of attacked EVCSs of the test graphs
for bus in FEEDER:
    ys = [np.load(q)['y'] for q in sorted(RES.glob(f'{bus}_{BB}_*.npz')) if 'crown' not in q.stem and 'single' not in q.stem]
    n_att = np.mean([y[y.any(1)].sum(1).mean() for y in ys])
    for arm in ARM:
        sz = c[(c.bus == bus) & (c.arm == arm) & (c.alpha == MAIN)].size_att0.mean()
        print(f'{bus} {arm}: attacked EVCSs per attacked test graph {n_att:.2f}, |S| att {sz:.2f}, extra {sz - n_att:.2f}')
for alpha in CFG['conformal']['alphas']:
    print('alpha', alpha, c[c.alpha == alpha].groupby(['bus', 'arm'])[['far0', 'tpr0']].mean().round(3).to_dict())

# ---- Coverage and false alarms by error level, noise-trained model, error on all buses (quoted in the text) ----
LEVELS = [120, 110, 100, 90, 80, 70, 60, 50, 40, 30, 20, 10, 5]
n = m[(m.arm == 'noise_trained') & (m.threat == 'all') & (m.alpha == MAIN)]
print('== by level, noise-trained, all buses')
print(n.groupby(['bus', 'snr_db'])[['cover_rand', 'cover_pgd', 'cert_cover_crown', 'cert_cover', 'far_rand', 'far_pgd']].mean().round(3)
      .sort_index(ascending=[True, False]).to_string())

# ---- Table: lowest SNR down to which the mean coverage stays at or above TOL ----
TOL = 0.85
METER_PU = 0.002


def tolerable(g, col):
    """Lowest SNR such that the mean coverage is >= TOL at this level and every higher one; None if never computed."""
    v = g.groupby('snr_db')[col].mean().dropna().sort_index(ascending=False)
    if v.empty:
        return None
    ok = (v >= TOL).cummin()
    return v.index[ok].min() if ok.any() else np.inf


rows = []
for bus in FEEDER:
    g = n[n.bus == bus]
    ref = float(np.load(next(q for q in sorted(RES.glob(f'{bus}_{BB}_noise_trained_*[0-9].npz')) if 'crown' not in q.stem))['ref'])
    meter = 20 * np.log10(ref / METER_PU)
    lev = {col: tolerable(g, col) for col in ('cover_rand', 'cover_pgd', 'cert_cover_crown', 'cert_cover')}
    fail = g.groupby('snr_db').cover_pgd.mean().sort_index(ascending=False)
    first_fail = fail.index[fail < TOL].max()
    cells = [FEEDER[bus]]          # largest tolerable error as a fraction of meter accuracy, three significant digits
    for col, v in lev.items():
        if v is None or not np.isfinite(v):
            cells.append('--')
        elif v <= meter:
            cells.append('$\\geq1$')
        else:
            cells.append(f'1/{float(f"{10 ** ((v - meter) / 20):.3g}"):,.0f}')
    rows.append(' & '.join(cells) + r' \\')
    print(f'{bus}: meter {meter:.2f} dB; tolerable {lev}; worst case first below {TOL} at {first_fail:g} dB')
    for name, v in [('worst-case tolerable', lev['cover_pgd']), ('worst-case first failure', first_fail),
                    ('CROWN certified', lev['cert_cover_crown']), ('IBP certified', lev['cert_cover'])]:
        if v is not None and np.isfinite(v):
            print(f'   {name} {v:g} dB = {v - meter:.1f} dB below meter = factor {10 ** ((v - meter) / 20):,.0f}')
write('tab_tolerable', rows)
print('seeds with CROWN:', sorted(n[n.cert_cover_crown.notna()].seed.unique()))

# ---- Random noise: thresholds from clean calibration scores against noisy calibration ----
cols = ['cover_rand', 'cover_rand_nc', 'far_rand', 'far_rand_nc', 'tpr_rand', 'tpr_rand_nc',
        'size_att_rand', 'size_att_rand_nc', 'size_ben_rand', 'size_ben_rand_nc']
print('== random noise, clean against noisy calibration (_nc), noise-trained, all buses')
print(n.groupby(['bus', 'snr_db'])[cols].mean().round(3).sort_index(ascending=[True, False]).to_string())

# ---- Robust sets ----
cols = ['size_att0', 'rsize_att0_crown', 'rsize_att0', 'size_ben0', 'rsize_ben0_crown', 'rsize_ben0', 'tpr0', 'cert_alarm_crown', 'cert_alarm',
        'rcover_pgd', 'rfar_pgd']
print('== robust sets, noise-trained, all buses')
print(n.groupby(['bus', 'snr_db'])[cols].mean().round(3).sort_index(ascending=[True, False]).to_string())

# ---- Arms: worst-case and random coverage of clean-trained models ----
print('== clean-trained models')
k = m[(m.arm == 'clean_trained') & (m.alpha == MAIN)]
print(k.groupby(['bus', 'threat', 'snr_db'])[['cover_rand', 'cover_pgd', 'far_rand', 'far_pgd', 'cert_cover', 'cert_cover_crown']].mean().round(3)
      .sort_index(ascending=[True, True, False]).to_string())

# ---- Single bus ----
print('== single bus, noise-trained')
z = s[(s.arm == 'noise_trained') & (s.alpha == MAIN)]
for bus in FEEDER:
    g = z[z.bus == bus].groupby(['threat', 'snr_db'])[[c_ for c_ in ('cover_pgd', 'far_pgd', 'cert_cover', 'cert_cover_crown', 'cover0') if c_ in z]].mean().unstack()
    for lev in sorted(z.snr_db.unique()):
        cv, fa, ib = g[('cover_pgd', lev)], g[('far_pgd', lev)], g[('cert_cover', lev)]
        line = (f'{bus} {lev:g} dB: worst-case coverage min {cv.min():.3f} ({cv.idxmin()}), median {cv.median():.3f}, max {cv.max():.3f}, '
                f'buses below target-0.02: {(cv < 1 - MAIN - 0.02).sum()}/{len(cv)}; FAR median {fa.median():.3f}, max {fa.max():.3f}; '
                f'IBP certified median {ib.median():.3f}, max {ib.max():.3f}')
        if ('cert_cover_crown', lev) in g:
            cr = g[('cert_cover_crown', lev)].dropna()
            if len(cr):
                line += f'; CROWN certified ({len(cr)} buses) min {cr.min():.3f}, median {cr.median():.3f}, max {cr.max():.3f}'
        print(line)
    cv = g[('cover_pgd', 5.0)].sort_values()
    print('   lowest at 5 dB:', ', '.join(f'{b} {v:.2f}' for b, v in cv.head(5).items()), '| clean coverage', round(g[('cover0', 5.0)].mean(), 3))

# ---- Table: properties of the two feeders (grid parameters and scenario counts only) ----
cells = {k: [] for k in ('Buses / lines', 'EVCS buses', 'Voltage regulators', 'Scenarios / benign')}
for bus in FEEDER:
    d = pickle.load(open(REPO / CFG['source_root'] / CFG['feeders'][bus]['data'], 'rb'))
    names = [str(b) for b in d['bus_names']]
    yall = np.asarray(d['all_y']) > 0
    att = yall.any(1)
    cells['Buses / lines'].append(f'{len(names)} / {d["edge_index"].shape[1] // 2}')
    cells['EVCS buses'].append(', '.join(names[i] for i in d['evcs_node_indices']))
    cells['Voltage regulators'].append(', '.join(n for n in names if n.endswith('r')))
    cells['Scenarios / benign'].append(f'{len(yall):,} / {(~att).sum():,}')
    print(f'{bus}: attacked EVCSs per attacked scenario {yall[att].sum(1).mean():.2f}')
rows = [f'{k} & ' + ' & '.join(v) + r' \\' for k, v in cells.items()]
write('tab_feeders', rows)

# ---- ROC-AUC under random noise and under the worst-case error, noise-trained, all buses ----
if 'auc_rand' in m:
    g = m[(m.arm == 'noise_trained') & (m.threat == 'all') & (m.alpha == MAIN)]
    print('== macro ROC-AUC, noise-trained, all buses (mean over seeds)')
    print(g.groupby(['bus', 'snr_db'])[['auc', 'auc_rand', 'auc_pgd']].mean().round(3).to_string())
if 'f1_rand' in m:
    g = m[(m.arm == 'noise_trained') & (m.threat == 'all') & (m.alpha == MAIN)]
    print('== macro F1 with the threshold of 0.5, noise-trained, all buses (mean over seeds)')
    print(g.groupby(['bus', 'snr_db'])[['f1', 'f1_rand', 'f1_pgd']].mean().round(3).to_string())
