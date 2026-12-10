"""Figures of the report (GCN) from results/robust/metrics_main.csv and metrics_single.csv.

Style: Times New Roman, IEEE double column (3.5 in single column, 7.16 in
full width, 8 / 7 / 7 pt printed), drawn at the printed width. label_panels and legends_below come from the
TSG fig_style.py.

Usage: python scripts/plot_robust.py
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
import yaml
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
REPO = HERE.parent                                # repository root; relative paths in the config start here
CFG = yaml.safe_load(open(REPO / 'config' / 'robust.yaml'))
sys.path.insert(0, str((REPO / CFG['source_root'] / 'notebooks').resolve()))   # fig_style.py of the TSG code
import fig_style as fs  # noqa: E402
sys.path.insert(0, str(HERE))
from grid_layout import GRID_34, tidy_layout  # noqa: E402

RES = REPO / CFG['out_dir']
FIG = REPO / CFG['report_dir'] / 'figures'
PAPER = REPO / CFG['paper_dir'] if CFG.get('paper_dir') else None   # optional, used only if the folder exists
FIG.mkdir(parents=True, exist_ok=True)

DOUBLE, SINGLE = 7.16, 3.5
LABEL, TICK, LEGEND = 8, 7, 7
NAVY, APRICOT, TEAL, PURPLE, CORAL, SKY, BERRY = ('#1F5F8B', '#F7AC53', '#2CA6A4', '#7B61B3', '#EC6E66',
                                                  '#53BCE7', '#A0526C')
GRID, TARGET, METER = '#C6DBEF', '#000000', '#8C564B'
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
BB = 'GCN'
FEEDER = {'34bus': 'IEEE 34-bus', '123bus': 'IEEE 123-bus'}
BUSES = ['34bus', '123bus']
METER_PU = 0.002          # accuracy of revenue-grade meters, p.u.

df = pd.read_csv(RES / 'metrics_main.csv')
df = df[df.backbone == BB]
snrs = np.sort(df.snr_db.unique())[::-1]
xt = np.arange(len(snrs))


def stat(bus, arm, threat, col, alpha=ALPHA):
    """Mean and std over seeds of one metric against the error level (highest SNR first)."""
    d = df[(df.bus == bus) & (df.arm == arm) & (df.threat == threat) & (df.alpha == alpha)]
    g = d.groupby('snr_db')[col]
    return g.mean().reindex(snrs).values, g.std().reindex(snrs).values


def ref_pu(bus):
    """Reference voltage std of the SNR scale, p.u."""
    p = next(q for q in sorted(RES.glob(f'{bus}_{BB}_noise_trained_*[0-9].npz')) if 'crown' not in q.stem)
    return float(np.load(p)['ref'])


def meter_db(bus):
    return 20 * np.log10(ref_pu(bus) / METER_PU)


def error_axis(ax, bus):
    """Top axis with the error bound in percent of the nominal voltage."""
    ref = ref_pu(bus)

    def to_pct(i):
        return 100 * ref * 10.0 ** (-np.interp(i, xt, snrs) / 20)

    def to_idx(p):
        return np.interp(20 * np.log10(ref / (np.maximum(p, 1e-30) / 100)), snrs[::-1], xt[::-1])

    top = ax.secondary_xaxis('top', functions=(to_pct, to_idx))
    pct = 10.0 ** np.arange(-6, 0)
    top.set_xticks(pct, [f'$10^{{{e}}}$' for e in range(-6, 0)])
    top.set_xlabel('Error bound (% of nominal)', fontsize=TICK, labelpad=2)
    top.tick_params(labelsize=TICK - 0.5, pad=1)


def curve(ax, m, s, color, marker):
    ok = ~np.isnan(m)
    if ok.any():
        ax.fill_between(xt[ok], (m - np.nan_to_num(s))[ok], (m + np.nan_to_num(s))[ok], color=color, alpha=0.18, lw=0)
        ax.plot(xt[ok], m[ok], color=color, marker=marker)


def finish(ax, bus, ylabel=None, xlabel=True):
    ax.axvline(float(np.interp(meter_db(bus), snrs[::-1], xt[::-1])), color=METER, ls=':', lw=1.0)
    ax.set_xticks(xt[::2], [f'{v:g}' for v in snrs[::2]])
    if xlabel:
        ax.set_xlabel('Voltage error level, SNR (dB)')
    if ylabel:
        ax.set_ylabel(ylabel)


def save(fig, name):
    fig.savefig(FIG / f'{name}.pdf')
    fig.savefig(FIG / f'{name}.png', dpi=220)
    if PAPER is not None and PAPER.is_dir() and name in CFG['paper_figures']:   # the paper keeps only the PDFs it uses
        (PAPER / 'figures').mkdir(parents=True, exist_ok=True)
        fig.savefig(PAPER / 'figures' / f'{name}.pdf')
    plt.close(fig)


# ---- F1 score with the fixed threshold of 0.5 under random noise and under the worst-case error ----
fig, axes = plt.subplots(1, 2, figsize=(SINGLE, 2.05), sharex=True, sharey=True)
for j, bus in enumerate(BUSES):
    ax = axes[j]
    curve(ax, *stat(bus, 'noise_trained', 'all', 'f1_rand'), NAVY, 'o')
    curve(ax, *stat(bus, 'noise_trained', 'all', 'f1_pgd'), CORAL, 's')
    ax.set_title(FEEDER[bus])
    ax.set_ylim(-0.04, 1.04)
    ax.set_xlim(xt[0] - 0.5, xt[-1] + 0.5)
    finish(ax, bus, 'F1 score' if j == 0 else None)
    error_axis(ax, bus)
fs.label_panels(axes)
fig.tight_layout(w_pad=0.5)
h = [Line2D([], [], color=NAVY, marker='o', label='Random noise'), Line2D([], [], color=CORAL, marker='s', label='Worst-case error'),
     Line2D([], [], color=METER, ls=':', lw=1.0, label='Meter accuracy')]
fs.legends_below(fig, [h], fontsize=LEGEND)
save(fig, 'fig_f1')

# ---- Coverage and false alarms: random noise, worst-case error, and what CROWN and IBP certify ----
SERIES = [('cover_rand', 'far_rand', 'Random noise', NAVY, 'o'),
          ('cover_pgd', 'far_pgd', 'Worst-case error', CORAL, 's'),
          ('cert_cover_crown', None, 'Certified by CROWN', TEAL, '^'),
          ('cert_cover', None, 'Certified by IBP', PURPLE, 'D')]
NOISY = ('far_rand_nc', 'Random noise, noisy calibration', SKY, 'v')   # false-alarm panels only
fig, axes = plt.subplots(2, 2, figsize=(SINGLE, 3.35), sharex=True)
for j, bus in enumerate(BUSES):
    for cov, far, _lab, color, mk in SERIES:
        curve(axes[0, j], *stat(bus, 'noise_trained', 'all', cov), color, mk)
        if far:
            curve(axes[1, j], *stat(bus, 'noise_trained', 'all', far), color, mk)
    curve(axes[1, j], *stat(bus, 'noise_trained', 'all', NOISY[0]), NOISY[2], NOISY[3])
    axes[0, j].axhline(1 - ALPHA, color=TARGET, ls='--', lw=0.9)
    axes[1, j].axhline(ALPHA, color=TARGET, ls='--', lw=0.9)
    axes[0, j].set_title(FEEDER[bus])
    for i in range(2):
        axes[i, j].set_ylim(-0.04, 1.04)
        axes[i, j].set_xlim(xt[0] - 0.5, xt[-1] + 0.5)
        if j:
            axes[i, j].set_yticklabels([])
    finish(axes[0, j], bus, 'Coverage' if j == 0 else None, xlabel=False)
    finish(axes[1, j], bus, 'False-alarm rate' if j == 0 else None)
    error_axis(axes[0, j], bus)
fs.label_panels(axes[0])
fig.tight_layout(h_pad=0.5, w_pad=0.5)
h = [Line2D([], [], color=c, marker=mk, label=lab) for _c, _f, lab, c, mk in SERIES]
h2 = [Line2D([], [], color=TARGET, ls='--', lw=0.9, label=r'Target, $1-\alpha$ or $\alpha$'),
      Line2D([], [], color=METER, ls=':', lw=1.0, label='Meter accuracy')]
h_nc = Line2D([], [], color=NOISY[2], marker=NOISY[3], label=NOISY[1])
fs.legends_below(fig, [[h[0], h_nc], h[1:], h2], fontsize=LEGEND)
save(fig, 'fig_levels')

# ---- Size of the robust sets against the error level ----
fig, axes = plt.subplots(1, 2, figsize=(SINGLE, 1.75), sharex=True)
for j, bus in enumerate(BUSES):
    ax = axes[j]
    K = 3 if bus == '34bus' else 5
    ax.axhline(np.nanmean(stat(bus, 'noise_trained', 'all', 'size_att0')[0]), color=NAVY, lw=1.1)
    curve(ax, *stat(bus, 'noise_trained', 'all', 'rsize_att0_crown'), TEAL, '^')
    curve(ax, *stat(bus, 'noise_trained', 'all', 'rsize_att0'), PURPLE, 'D')
    ax.axhline(K, color=TARGET, ls='--', lw=0.9)
    ax.set_title(FEEDER[bus])
    ax.set_ylim(K - 0.9, K + 0.08)
    finish(ax, bus, 'EVCSs in the set' if j == 0 else None)
fs.label_panels(axes)
fig.tight_layout(w_pad=0.8)
h = [Line2D([], [], color=NAVY, lw=1.1, label='Standard set'), Line2D([], [], color=TEAL, marker='^', label='Robust set, CROWN'),
     Line2D([], [], color=PURPLE, marker='D', label='Robust set, IBP'), Line2D([], [], color=TARGET, ls='--', lw=0.9, label='All EVCSs')]
fs.legends_below(fig, [h[:2], h[2:]], fontsize=LEGEND)
save(fig, 'fig_sets')

# ---- Clean-trained and noise-trained models under random noise and worst-case error ----
ARMS = [('clean_trained', 'all', 'Clean-trained', CORAL, 'o'),
        ('clean_trained', 'nosub', 'Clean-trained, substation error-free', NAVY, 's'),
        ('noise_trained', 'all', 'Noise-trained', TEAL, '^')]
fig, axes = plt.subplots(2, 2, figsize=(SINGLE, 3.0), sharex=True)
for j, bus in enumerate(BUSES):
    for arm, th, _lab, color, mk in ARMS:
        curve(axes[0, j], *stat(bus, arm, th, 'cover_rand'), color, mk)
        curve(axes[1, j], *stat(bus, arm, th, 'cover_pgd'), color, mk)
    for i in range(2):
        axes[i, j].axhline(1 - ALPHA, color=TARGET, ls='--', lw=0.9)
        axes[i, j].set_ylim(-0.04, 1.04)
        if j:
            axes[i, j].set_yticklabels([])
    axes[0, j].set_title(FEEDER[bus])
    finish(axes[0, j], bus, 'Coverage,\nrandom noise' if j == 0 else None, xlabel=False)
    finish(axes[1, j], bus, 'Coverage,\nworst-case error' if j == 0 else None)
fs.label_panels(axes[0])
fig.tight_layout(h_pad=0.5, w_pad=0.5)
h = [Line2D([], [], color=c, marker=mk, label=lab) for _a, _t, lab, c, mk in ARMS]
h2 = [Line2D([], [], color=TARGET, ls='--', lw=0.9, label=r'Target $1-\alpha$'),
      Line2D([], [], color=METER, ls=':', lw=1.0, label='Meter accuracy')]
fs.legends_below(fig, [[h[0], h[2]], [h[1]], h2], fontsize=LEGEND)
save(fig, 'fig_arms')

# ---- Feeder maps: coverage when the worst-case error sits on one bus only ----
# Every line runs along one axis and connected buses are one grid step apart. The 34-bus feeder uses the
# hand-made grid of the TSG figures. The 123-bus feeder is laid out as a tidy tree from the substation
# (grid_layout.py), with the OpenDSS one-line diagram (read-only) deciding ties between the two sides.
LABEL_SIDE_34 = {b_: 'right' for b_ in ('828', '830', '854', '852', '852r', '832', '858', '834', '860', '836', '862', '838')}
LABEL_SIDE_34.update({b_: 'below' for b_ in ('sourcebus', '810', '818', '820', '822', '842', '844', '846', '848')})
LABEL_SIDE_34['864'] = 'left'
SIDE = {'above': (0, 1, 'center', 'bottom'), 'below': (0, -1, 'center', 'top'),
        'right': (1, 0, 'left', 'center'), 'left': (-1, 0, 'right', 'center')}
XY_123 = REPO / 'data' / 'ieee123_bus_xy.csv'      # BusCoords.dat of the OpenDSS IEEE 123-bus test case
ROOT_BUS = {'34bus': 'sourcebus', '123bus': '150'}
EDGE = '#9ECAE1'


def bus_layout(bus, G):
    """Bus positions and the corner points of every line."""
    if bus == '34bus':
        pos = {k: np.array(v, float) for k, v in GRID_34.items()}
        routes = {}
        for u, v in G.edges():
            (x1, y1), (x2, y2) = pos[u], pos[v]
            routes[(u, v)] = [(x1, y1), (x2, y2)] if x1 == x2 or y1 == y2 else [(x1, y1), (x2, y1), (x2, y2)]
        return pos, routes
    xy = pd.read_csv(XY_123, dtype={'bus': str}).set_index('bus')
    ref = {k: xy.loc[k, ['x', 'y']].to_numpy(float) for k in xy.index}
    for stub, (near, far) in {'94_open': ('54', '94'), '300_open': ('151', '300')}.items():
        ref[stub] = (ref[near] + ref[far]) / 2        # stubs of the two open switches
    return tidy_layout(G, ROOT_BUS[bus], ref)


ds = pd.read_csv(RES / 'metrics_single.csv')
ds = ds[(ds.backbone == BB) & (ds.arm == 'noise_trained') & (ds.alpha == ALPHA)]
MAP_SNR = 5.0
fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 3.45), gridspec_kw=dict(width_ratios=[1.0, 1.85]))
for ax, bus in zip(axes, BUSES):
    d = pickle.load(open(REPO / CFG['source_root'] / CFG['feeders'][bus]['data'], 'rb'))
    names = [str(b_) for b_ in d['bus_names']]
    G = nx.Graph()
    G.add_nodes_from(names)
    G.add_edges_from((names[u], names[v]) for u, v in d['edge_index'].numpy().T.tolist())
    pos, routes = bus_layout(bus, G)
    cov = ds[(ds.bus == bus) & (ds.snr_db == MAP_SNR)].groupby('threat').cover_pgd.mean()
    evcs = [names[i] for i in d['evcs_node_indices']]
    regs = [n for n in names if n.endswith('r')]
    plain = [n for n in names if n not in evcs and n not in regs]
    big = bus == '123bus'
    for r in routes.values():
        r = np.array(r, float)
        ax.plot(r[:, 0], r[:, 1], color=EDGE, lw=1.3, zorder=1, solid_capstyle='round', solid_joinstyle='round')
    for idx, mk, sz in ((plain, 'o', 20), (regs, 's', 21), (evcs, '*', 85)):
        pts = ax.scatter([pos[n][0] for n in idx], [pos[n][1] for n in idx], c=[cov[n] for n in idx], cmap='RdYlGn',
                         vmin=0, vmax=1 - ALPHA, s=sz, marker=mk, edgecolors='black', linewidths=0.4, zorder=3)
    for n in names:
        if n.endswith('_open'):
            continue
        dx, dy, ha, va = SIDE['above' if big else LABEL_SIDE_34.get(n, 'above')]
        gap = (0.36 if n in evcs else 0.27) if big else 0.34
        ax.text(pos[n][0] + dx * gap, pos[n][1] + dy * gap, 'Source' if n == 'sourcebus' else n, ha=ha, va=va,
                fontsize=(5.2 if n in evcs else 4.2) if big else 5.5, color=NAVY if n in evcs else 'black',
                fontweight='bold' if n in evcs else 'normal', zorder=2,
                bbox=dict(facecolor='white', edgecolor='none', pad=0.15) if big else None)
    ax.set_aspect('equal')
    ax.set_anchor('N')          # both panels start at the same height, so their titles line up
    ax.margins(0.05)
    ax.set_title(FEEDER[bus])
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
fs.label_panels(axes)
fig.tight_layout(w_pad=0.4)
cb = fig.colorbar(pts, ax=axes, fraction=0.02, pad=0.012, panchor=False)   # keep the top anchor of the panels
cb.set_label('Coverage with the worst-case error\non this bus only')
cb.outline.set_linewidth(0.5)
h = [Line2D([], [], color='black', marker='*', ls='', mfc='white', ms=7, mew=0.5, label='EVCS buses'),
     Line2D([], [], color='black', marker='s', ls='', mfc='white', ms=4, mew=0.5, label='Voltage regulators'),
     Line2D([], [], color='black', marker='o', ls='', mfc='white', ms=4, mew=0.5, label='Other buses')]
# The 34-bus panel is shorter at the same grid step, so the legend goes into the space below it
axes[0].legend(handles=h, loc='upper center', bbox_to_anchor=(0.5, -0.06), ncol=1, fontsize=LEGEND,
               handletextpad=0.4, labelspacing=0.5, borderpad=0, borderaxespad=0)
save(fig, 'fig_map')
print('saved figures to', FIG)
