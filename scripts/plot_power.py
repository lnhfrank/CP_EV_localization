"""Power-system figures of the report (noise-trained GCN).

fig_wave: random noise and the worst-case error of the same size (wave.snr_db, on all buses) at one attacked EVCS bus
of the 34-bus feeder over one day, and their effect on the score (logit) of that EVCS. Each reading is colored by the
sign of its first-order effect on the score, which is the gradient of the logit at the clean input times the error of
the reading; panel (c) sums these effects over all readings of all buses. The test graph is the first attacked graph
in the test half of the first calibration cut of robust_analysis.py (alpha = main_alpha, seed from the config) that
the standard set covers on clean data and under the random noise, and misses under the worst-case error. The bus is
that of the attacked EVCS with the lowest logit under the worst-case error. Both errors are recomputed (PGD of
robust_eval.py, stored noise draw of the seed) and checked against the stored logits.

fig_overview: overview of the study on the 34-bus feeder, in four panels: (a) the feeder with the EVCSs of
overview.attacked under cyberattack and an error on every meter reading, (b) the received voltages of the first test
scenario in which exactly these EVCSs are attacked, (c) the GCN, (d) a schematic of the scores, the threshold, the
worst-case error, the bounds of IBP or CROWN and the resulting sets, with made-up values and no numbers.

fig_spread: the coverage with the worst-case error at spread.snr_db on one bus only (metrics_single.csv, mean over
the seeds) against the day-to-day spread of that bus voltage, which is the std over all daily scenarios at each
5-minute step, median over the 288 steps.

Style as plot_robust.py (IEEE single column, 8 / 7 / 7 pt).
Usage: python scripts/plot_power.py
"""
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Polygon, Rectangle

HERE = Path(__file__).resolve().parent
REPO = HERE.parent                                # repository root; relative paths in the config start here
sys.path.insert(0, str(HERE))
import robust_eval as rev  # noqa: E402  (imports the TSG code read-only)
from robust_analysis import lower_quantile  # noqa: E402
sys.path.insert(0, str(rev.ROOT / 'notebooks'))     # fig_style.py of the TSG code
import fig_style as fs  # noqa: E402
from grid_layout import GRID_34  # noqa: E402

CFG = rev.CFG
PF = CFG['power_figures']
RES = REPO / CFG['out_dir']
FIG = REPO / CFG['report_dir'] / 'figures'
PAPER = REPO / CFG['paper_dir'] if CFG.get('paper_dir') else None   # optional, used only if the folder exists
FIG.mkdir(parents=True, exist_ok=True)

SINGLE, DOUBLE = 3.5, 7.16
LABEL, TICK, LEGEND = 8, 7, 7
NAVY, APRICOT, TEAL, PURPLE, CORAL, SKY, BERRY = ('#1F5F8B', '#F7AC53', '#2CA6A4', '#7B61B3', '#EC6E66',
                                                  '#53BCE7', '#A0526C')
GRID, TARGET = '#C6DBEF', '#000000'
plt.rcParams.update({
    'font.family': 'Times New Roman', 'mathtext.fontset': 'custom', 'mathtext.rm': 'Times New Roman',
    'mathtext.it': 'Times New Roman:italic', 'mathtext.bf': 'Times New Roman:bold',
    'font.size': TICK, 'axes.titlesize': LABEL, 'axes.labelsize': LABEL, 'xtick.labelsize': TICK,
    'ytick.labelsize': TICK, 'legend.fontsize': LEGEND, 'legend.frameon': False, 'axes.linewidth': 0.6,
    'lines.linewidth': 1.3, 'lines.markersize': 3.5, 'axes.grid': True, 'grid.color': GRID,
    'grid.linewidth': 0.4, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02, 'savefig.dpi': 300,
    'pdf.fonttype': 42, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
})
ALPHA = CFG['conformal']['main_alpha']
FEEDER = {'34bus': 'IEEE 34-bus', '123bus': 'IEEE 123-bus'}
METER = PF['meter_pu']


def save(fig, name):
    fig.savefig(FIG / f'{name}.pdf')
    fig.savefig(FIG / f'{name}.png', dpi=220)
    if PAPER is not None and PAPER.is_dir() and name in CFG['paper_figures']:   # the paper keeps only the PDFs it uses
        (PAPER / 'figures').mkdir(parents=True, exist_ok=True)
        fig.savefig(PAPER / 'figures' / f'{name}.pdf')
    plt.close(fig)


def load_data(bus):
    d = pickle.load(open(rev.ROOT / CFG['feeders'][bus]['data'], 'rb'))
    return d, [str(b) for b in d['bus_names']]


# ---- Random noise and worst-case error of the same size at an attacked EVCS bus, and their effect on its score ----
w = PF['wave']
bus, seed, snr = w['bus'], w['seed'], float(w['snr_db'])
d, names = load_data(bus)
dm, x, yt, unit, _z0, _gap, ite = rev.load_seed(bus, 'GCN', 'noise_trained', seed, d, torch.device('cpu'))
f = np.load(RES / f'{bus}_GCN_noise_trained_{seed}.npz')
assert np.array_equal(f['test_idx'], ite), 'test split differs from the stored one'
snrs, ti = [float(v) for v in f['snr_db']], [str(v) for v in f['threats']].index('all')
j = snrs.index(snr)
y, z0 = f['y'], f['z0']
n, att = len(y), y.any(1)
perm = np.random.default_rng([CFG['conformal']['split_seed'], seed]).permutation(n)   # first cut of robust_analysis
cal, test = perm[: n // 2], perm[n // 2:]
ca = cal[att[cal]]
tau = lower_quantile(np.where(y[ca], z0[ca], np.inf).min(1), ALPHA)


def covered(z, g):
    return bool(((z[g] >= tau) | ~y[g]).all())


cand = [g for g in test if att[g] and covered(z0, g) and covered(f['rand'][ti, j], g)
        and not covered(f['dn'][ti, j], g)]
g = int(cand[0])
eps = 10.0 ** (-snr / 20) * float(f['ref'])                                 # p.u.
xg = x[g:g + 1]
zn = np.random.default_rng([seed, CFG['error']['noise_stream']]).standard_normal(tuple(x.shape)).astype(np.float32)
err = {'rand': torch.from_numpy(zn[g:g + 1]) * eps * unit,
       'worst': rev.pgd(dm, xg, yt[g:g + 1], eps * unit, 'dn', CFG['pgd']['steps'], CFG['pgd']['step_frac'])}
with torch.no_grad():
    zc = dm(xg).numpy()[0]
    zr, zw = (dm(xg + err[nm]).numpy()[0] for nm in ('rand', 'worst'))
k_att = np.where(y[g])[0]
k = int(k_att[np.argmin(zw[k_att])])
b = int(d['evcs_node_indices'][k])
bname = names[b]
xi = xg.clone().requires_grad_(True)
grad, = torch.autograd.grad(dm(xi)[0, k], xi)                              # rate of change of the score per reading
margin = float(zc[k] - tau)
print(f'fig_wave: {len(cand)} candidate graphs; graph {g} (scenario {ite[g]}), attacked EVCSs {k_att.tolist()}, '
      f'bus {bname}; eps {eps:.2e} p.u. = {100 * eps:.4f}% of nominal, meter accuracy / eps {METER / eps:.1f}; '
      f'max logit diff to stored: random {np.abs(zr - f["rand"][ti, j, g]).max():.1e}, '
      f'worst case {np.abs(zw - f["dn"][ti, j, g]).max():.1e}')
print(f'   tau {tau:.3f}; score of EVCS {k}: clean {zc[k]:.3f} (margin {margin:.3f}), random {zr[k]:.3f}, '
      f'worst case {zw[k]:.3f}')
res = {}
for nm, e in err.items():
    c = (grad * e)[0].numpy()                                               # first-order effect of each reading
    res[nm] = dict(c=c, pct=100 * (e[0] / unit).numpy()[b], up=c[c > 0].sum(), down=c[c < 0].sum(), net=c.sum())
    dz = (zr if nm == 'rand' else zw)[k] - zc[k]
    print(f'   {nm}: sum of first-order effects {c.sum():+.3f} (up {res[nm]["up"]:+.3f}, down {res[nm]["down"]:+.3f}), '
          f'actual change {dz:+.3f}; readings that lower the score {(c < 0).mean():.3f} of {c.size}, '
          f'at bus {bname} {(c[b] < 0).mean():.3f}; max |error| at bus {bname} {np.abs(res[nm]["pct"]).max():.4f}%')

hours = np.arange(x.shape[2]) * 24 / x.shape[2]
fig = plt.figure(figsize=(SINGLE, 3.1))
outer = fig.add_gridspec(2, 1, height_ratios=[1.5, 0.8], hspace=0.6, left=0.15, right=0.97, top=0.93, bottom=0.12)
gs = outer[0].subgridspec(2, 1, hspace=0.45)
ax = fig.add_subplot(gs[0])
axes = [ax, fig.add_subplot(gs[1], sharex=ax), fig.add_subplot(outer[1])]
for ax, nm, title in [(axes[0], 'rand', f'Random noise, {snr:g} dB'),
                      (axes[1], 'worst', f'Worst-case error, {snr:g} dB')]:
    ax.bar(hours, res[nm]['pct'], width=24 / hours.size, color=np.where(res[nm]['c'][b] < 0, CORAL, TEAL), lw=0)
    ax.set_ylim(-0.0125, 0.0125)
    ax.set_yticks([-0.01, 0, 0.01])
    ax.set_ylabel('Error (%)')
    ax.set_title(title)
axes[0].tick_params(labelbottom=False)
axes[1].set_xlabel('Time (h)')
axes[1].set_xticks(np.arange(0, 25, 4))
axes[1].set_xlim(0, 24)
ax = axes[2]
for yy, nm, lab in [(1, 'rand', 'Random noise'), (0, 'worst', 'Worst-case error')]:
    ax.barh(yy, res[nm]['up'], height=0.55, color=TEAL)
    ax.barh(yy, res[nm]['down'], height=0.55, color=CORAL)
    ax.plot(res[nm]['net'], yy, marker='D', color='black', ms=4, ls='')
    ax.text(-2.2, yy + 0.43, f'{lab}, net ' + f'{res[nm]["net"]:+.2f}'.replace('-', '−'), ha='left',
            va='center', fontsize=TICK)
ax.axvline(-margin, color='black', ls='--', lw=0.9)
ax.text(-margin - 0.08, 1.45, 'Leaves the set', ha='right', va='center', fontsize=TICK)
ax.set_yticks([])
ax.set_ylim(-0.38, 1.62)
ax.set_xlim(-4, 2)
ax.set_xlabel(f'Change of the score of EVCS {bname}')
ax.set_title(f'Total effect of all {res["rand"]["c"].size:,} readings')
fs.label_panels(axes)
fs.legends_below(fig, [[Patch(color=CORAL, label='Lowers the score'), Patch(color=TEAL, label='Raises the score')]],
                 fontsize=LEGEND)
save(fig, 'fig_wave')

# ---- Overview: feeder, received voltages, GCN, and the conformal and robust sets (panel (d) is a schematic) ----
ov = PF['overview']
EDGE = '#9ECAE1'
G34 = nx.Graph()
G34.add_edges_from((names[u], names[v]) for u, v in d['edge_index'].numpy().T.tolist())
evcs = [names[i] for i in d['evcs_node_indices']]
attacked = [str(a) for a in ov['attacked']]
yall = np.asarray(d['all_y']) > 0
scen = int(next(i for i in ite if (yall[i] == np.isin(evcs, attacked)).all()))
pos = {k: np.array(v, float) for k, v in GRID_34.items()}
print(f'fig_overview: voltages of test scenario {scen}, attacked EVCSs {attacked} of {evcs}')


def bolt(ax, x, y, s, color):
    """Lightning bolt of height s centered at (x, y), in data units."""
    pts = np.array([(0.10, 0.50), (0.42, 0.50), (0.18, 0.06), (0.40, 0.06), (-0.12, -0.50), (0.02, -0.06),
                    (-0.20, -0.06)])
    ax.add_patch(Polygon(pts * s + (x, y), closed=True, fc=color, ec='black', lw=0.4, zorder=5))


fig = plt.figure(figsize=(DOUBLE, ov['height_in']))
# (a) feeder, with a key in its empty lower left corner as in the TSG framework figure
ax = fig.add_axes([0.0, 0.0, 0.27, 0.92])       # as wide as the feeder drawn at equal aspect
ax.set_anchor('W')
for u, v in G34.edges():
    (x1, y1), (x2, y2) = pos[u], pos[v]
    r = np.array([(x1, y1), (x2, y2)] if x1 == x2 or y1 == y2 else [(x1, y1), (x2, y1), (x2, y2)])
    ax.plot(r[:, 0], r[:, 1], color=EDGE, lw=1.4, zorder=1, solid_capstyle='round')
other = [n for n in names if n not in evcs and n != 'sourcebus']
ax.scatter([pos[n][0] for n in other], [pos[n][1] for n in other], s=14, color=SKY, ec='black', lw=0.3, zorder=3)
ax.scatter([pos[n][0] for n in evcs], [pos[n][1] for n in evcs], s=95, marker='*', color=NAVY, ec='black', lw=0.3,
           zorder=4)
ax.plot([-1, -1], [-0.9, 0.9], color=NAVY, lw=3.0, solid_capstyle='butt', zorder=4)       # substation
for n, (dx, dy, ha) in {'814': (0, -0.75, 'center'), '890': (0, -0.75, 'center'), '852': (0.5, 0, 'left')}.items():
    ax.text(pos[n][0] + dx, pos[n][1] + dy, n, ha=ha, va='center', fontsize=TICK, color=NAVY, fontweight='bold')
for n in attacked:
    bolt(ax, pos[n][0] - 0.7, pos[n][1] + 0.85, 1.1, CORAL)
kx, ky = -1.2, -7.6
ax.plot([kx, kx], [ky + 0.4, ky - 0.4], color=NAVY, lw=3.0, solid_capstyle='butt')
ax.text(kx + 0.7, ky, 'Substation', va='center', fontsize=TICK)
ax.scatter([kx], [ky - 1.2], s=14, color=SKY, ec='black', lw=0.3)
ax.text(kx + 0.7, ky - 1.2, 'Bus with a voltage meter', va='center', fontsize=TICK)
ax.scatter([kx], [ky - 2.4], s=95, marker='*', color=NAVY, ec='black', lw=0.3)
ax.text(kx + 0.7, ky - 2.4, 'EVCS bus', va='center', fontsize=TICK)
bolt(ax, kx, ky - 3.6, 1.1, CORAL)
ax.text(kx + 0.7, ky - 3.6, 'Cyberattack on the EVCS', va='center', fontsize=TICK)
ax.text(kx - 0.3, ky - 4.8, 'Every reading has an error $\\delta$, $|\\delta|\\leq\\varepsilon$', va='center',
        fontsize=TICK, color=PURPLE)
ax.set_xlim(-1.8, 10.8)
ax.set_ylim(-12.9, 1.6)
ax.set_aspect('equal')
ax.axis('off')
# All four columns share one grid of rows, the rows of the key of (a): the labels under (b) to (d) sit on its second
# row, the key under (b) and (c) and the sets under (d) on its last three, and all titles on one line at the top.
row = [(ky - 1.2 * i + 12.9) / 14.5 * 0.92 for i in range(5)]
LAB_Y, KEY_Y = row[1], row[2:]
BOT, TITLE_Y = LAB_Y + 0.05, 0.94
HGT = 0.86 - BOT
BOT_BC = KEY_Y[-1] + 0.05       # (b) and (c) need no key, so they reach down to the last row
# (b) received voltages, each bus standardized over the day
vv = np.asarray(d['all_x'])[scen]
vv = (vv - vv.mean(1, keepdims=True)) / (vv.std(1, keepdims=True) + 1e-9)
axb = fig.add_axes([0.33, BOT_BC, 0.16, 0.86 - BOT_BC])
axb.imshow(vv, aspect='auto', cmap='YlGnBu', interpolation='nearest')
axb.set_xticks([])
axb.set_yticks([])
axb.grid(False)
# (c) GCN
axc = fig.add_axes([0.53, BOT_BC, 0.14, 0.86 - BOT_BC])
axc.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle='round,pad=0,rounding_size=0.06',
                             fc=matplotlib.colors.to_rgba(APRICOT, 0.22), ec=APRICOT, lw=1.0, clip_on=False))
gp = np.array([(0.22, 0.70), (0.45, 0.82), (0.72, 0.68), (0.30, 0.38), (0.58, 0.45), (0.78, 0.28), (0.45, 0.18)])
for i, j in [(0, 1), (1, 2), (0, 3), (1, 4), (2, 4), (3, 4), (4, 5), (3, 6), (6, 5)]:
    axc.plot(gp[[i, j], 0], gp[[i, j], 1], color=EDGE, lw=1.0, zorder=1)
axc.scatter(gp[:, 0], gp[:, 1], s=22, color=SKY, ec='black', lw=0.3, zorder=2)
axc.set_xlim(0, 1)
axc.set_ylim(0, 1)
axc.axis('off')
# (d) schematic scores with made-up values: clean score, worst-case drop, bounds, threshold
axd = fig.add_axes([0.735, BOT, 0.245, HGT])
xk = np.arange(3)
clean, worst = np.array([2.6, 0.9, -1.6]), np.array([1.2, -0.9])
lo, hi = np.array([0.8, -1.3, -2.6]), np.array([3.6, 2.1, 0.4])
axd.bar(xk, clean, width=0.5, color=TEAL, alpha=0.85, zorder=2)
for k_ in range(2):
    axd.annotate('', xy=(xk[k_], worst[k_]), xytext=(xk[k_], clean[k_]),
                 arrowprops=dict(arrowstyle='-|>', color=CORAL, lw=1.4, mutation_scale=8), zorder=4)
axd.errorbar(xk + 0.36, (lo + hi) / 2, yerr=(hi - lo) / 2, fmt='none', ecolor=PURPLE, elinewidth=1.4, capsize=2.5,
             zorder=3)
axd.axhline(0, color='black', ls='--', lw=0.9, zorder=1)
axd.text(-1.2, -0.3, '$\\tau$ from clean\ncalibration graphs', ha='left', va='top', fontsize=TICK)
axd.set_xticks([])
axd.set_yticks([])
axd.grid(False)
axd.set_ylabel('Score', labelpad=2)
axd.set_xlim(-1.25, 2.7)
axd.set_ylim(-3.0, 7.4)       # headroom for the three sets at the top of the panel
for sp_ in ('top', 'right'):
    axd.spines[sp_].set_visible(False)
order = ['814', '890', '852']
# the resulting sets answer the title of (d), so they sit at the top of the panel
for i_, (txt, col) in enumerate([('Conformal set $\\{814, 890\\}$', TEAL),
                                 ('Worst-case error $\\{814\\}$, 890 missed', CORAL),
                                 ('Robust set $\\{814, 890, 852\\}$', PURPLE)]):
    axd.text(-1.2, 7.2 - 1.05 * i_, txt, ha='left', va='top', fontsize=TICK, color=col)
for x_, title in [(0.135, '(a) IEEE 34-bus feeder'), (0.41, '(b) Received voltages $\\tilde{x}$'),
                  (0.60, '(c) GCN localizer'), (0.8575, '(d) EVCSs to inspect')]:
    fig.text(x_, TITLE_Y, title, ha='center', va='center', fontsize=LABEL)
fig.text(0.41, KEY_Y[-1], '37 buses $\\times$ 288 steps', ha='center', va='center', fontsize=LABEL)
fig.text(0.60, KEY_Y[-1], '3 layers, 128 units', ha='center', va='center', fontsize=LABEL)
to_fig = fig.transFigure.inverted()
for k_, n in enumerate(order):
    xf = to_fig.transform(axd.transData.transform((k_, 0)))[0]
    fig.text(xf, LAB_Y, n, ha='center', va='center', fontsize=LABEL, color=CORAL if n in attacked else 'black')
# key of (d) under (d), drawn by hand so that its rows match the key of (a)
hx, tx, dh, wh = 0.75, 0.77, 0.022, 0.016
y0, y1, y2 = KEY_Y
fig.add_artist(Rectangle((hx - 0.01, y0 - 0.016), 0.02, 0.032, transform=fig.transFigure, color=TEAL, alpha=0.85))
fig.add_artist(FancyArrowPatch((hx, y1 + dh), (hx, y1 - dh), transform=fig.transFigure, arrowstyle='-|>',
                               mutation_scale=7, color=CORAL, lw=1.4))
for xs, ys in [([hx, hx], [y2 - wh, y2 + wh]), ([hx - 0.006, hx + 0.006], [y2 + wh, y2 + wh]),
               ([hx - 0.006, hx + 0.006], [y2 - wh, y2 - wh])]:
    fig.add_artist(Line2D(xs, ys, transform=fig.transFigure, color=PURPLE, lw=1.4))
for y_, txt in zip(KEY_Y, ['Clean score', 'Lowered by the worst-case error',
                           'IBP or CROWN bounds, $|\\delta|\\leq\\varepsilon$']):
    fig.text(tx, y_, txt, ha='left', va='center', fontsize=LEGEND)
# arrows between the panels, labeled with what they carry
ymid = BOT + HGT / 2
for x0, x1, lab in [(0.28, 0.325, '$x+\\delta$'), (0.495, 0.525, ''), (0.675, 0.705, '$z_k$')]:
    fig.add_artist(FancyArrowPatch((x0, ymid), (x1, ymid), transform=fig.transFigure, arrowstyle='-|>',
                                   mutation_scale=9, color='black', lw=0.9))
    if lab:
        fig.text((x0 + x1) / 2, ymid + 0.035, lab, ha='center', va='bottom', fontsize=LABEL)
save(fig, 'fig_overview')

# ---- Damage of a worst-case error on one bus against the day-to-day voltage spread of that bus ----
sp = PF['spread']
ds = pd.read_csv(RES / 'metrics_single.csv')
ds = ds[(ds.backbone == 'GCN') & (ds.arm == 'noise_trained') & (ds.alpha == ALPHA) & (ds.snr_db == sp['snr_db'])]
KINDS = {'other': ('o', SKY, 9, 'Other buses'), 'evcs': ('*', NAVY, 42, 'EVCS buses'),
         'reg': ('s', APRICOT, 15, 'Voltage regulators'), 'sub': ('D', CORAL, 15, 'Substation buses')}
fig, axes = plt.subplots(1, 2, figsize=(SINGLE, 1.95), sharey=True)
for ax, bus in zip(axes, ['34bus', '123bus']):
    d, names = load_data(bus)
    # float64, since in float32 rounding dominates the std of the nearly constant substation voltages
    spread = pd.Series(np.median(np.asarray(d['all_x']).std(axis=0, dtype=np.float64), axis=1), index=names)
    cov = ds[ds.bus == bus].groupby('threat').cover_pgd.mean()
    evcs = {names[i] for i in d['evcs_node_indices']}
    sub = set(CFG['feeders'][bus]['substation_buses'])

    def kind(nm):
        return 'sub' if nm in sub else ('reg' if nm.endswith('r') else ('evcs' if nm in evcs else 'other'))

    for kd, (mk, col, sz, _lab) in KINDS.items():
        idx = [nm for nm in names if kind(nm) == kd]
        ax.scatter(spread[idx], cov[idx], marker=mk, color=col, s=sz, edgecolors='black', linewidths=0.3,
                   zorder=2 if kd == 'other' else 3)
    worst = list(cov.sort_values().index[: sp['n_print']])
    for nm, (dx, dy) in sp['labels'][bus].items():
        ax.annotate('Source' if nm == 'sourcebus' else nm, (spread[nm], cov[nm]), xytext=(dx, dy),
                    textcoords='offset points', fontsize=TICK - 1, va='center', ha='right' if dx < 0 else 'left')
    ax.axhline(1 - ALPHA, color=TARGET, ls='--', lw=0.9)
    ax.set_xscale('log')
    ax.set_xlim(1e-7, 2e-2)
    ax.set_ylim(-0.04, 1.04)
    ax.set_title(FEEDER[bus])
    ax.set_xlabel('Voltage spread (p.u.)')
    print(f'fig_spread {bus}: lowest coverage ' + ', '.join(f'{nm} {cov[nm]:.2f} (spread {spread[nm]:.1e}, {kind(nm)})'
                                                           for nm in worst))
    rest = [nm for nm in names if nm not in sub]
    print(f'   median spread {spread.median():.1e}; buses other than the substation: spread {spread[rest].min():.1e} to '
          f'{spread[rest].max():.1e}, coverage {cov[rest].min():.2f} to {cov[rest].max():.2f}')
axes[0].set_ylabel('Coverage, worst-case\nerror on this bus only')
fs.label_panels(axes)
fig.tight_layout(w_pad=0.6)
h = [Line2D([], [], marker=mk, color=col, ls='', ms=(6 if mk == '*' else 3.5), mec='black', mew=0.3, label=lab)
     for mk, col, _s, lab in KINDS.values()]
h2 = [Line2D([], [], color=TARGET, ls='--', lw=0.9, label=r'Target, $1-\alpha$')]
fs.legends_below(fig, [h[:2] + h[2:3], h[3:] + h2], fontsize=LEGEND)
save(fig, 'fig_spread')
print('saved figures to', FIG)
