"""Figures added to the final report, and the data facts about the attack types that the report states.

fig_attack_types: charging power of one EVCS of the 34-bus feeder on a normal day and on one attacked day of each
PowerBench attack type (extra.attack_figures, the days of Figs. 2 and 3 of the TSG paper).
fig_attack_voltage: charging power and voltage at the bus of that EVCS under one attack type, against all normal days.
fig_calib: coverage and set size of the conformal set against the number of attacked calibration graphs, from
metrics_calib_summary.csv of conformal_extra.py, with the 5% to 95% range over cuts and seeds and the same range of the
theoretical beta-binomial distribution.

The printed facts come from the data caches of both feeders (charging power and voltage as the models read them)
and from the raw PowerBench file of the 34-bus feeder.
Style as plot_robust.py (IEEE single column, 8 / 7 / 7 pt).
Usage: python scripts/plot_extra.py
"""
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent                                # repository root; relative paths in the config start here
CFG = yaml.safe_load(open(REPO / 'config' / 'robust.yaml'))
sys.path.insert(0, str((REPO / CFG['source_root'] / 'notebooks').resolve()))   # fig_style.py of the TSG code
import fig_style as fs  # noqa: E402
EX = CFG['extra']
AF = EX['attack_figures']
RES = REPO / CFG['out_dir']
FIG = REPO / CFG['report_dir'] / 'figures'
FIG.mkdir(parents=True, exist_ok=True)

SINGLE = 3.5
LABEL, TICK, LEGEND = 8, 7, 7
NAVY, TEAL, PURPLE, CORAL, SKY = '#1F5F8B', '#2CA6A4', '#7B61B3', '#EC6E66', '#53BCE7'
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
HOURS = np.arange(288) / 12                     # the 288 five-minute steps of one day


def save(fig, name):
    fig.savefig(FIG / f'{name}.pdf')
    fig.savefig(FIG / f'{name}.png', dpi=220)
    plt.close(fig)


# ---- Facts about the attack types, from the data caches that the models read ----
def type_facts():
    for bus in FEEDER:
        d = pickle.load(open(REPO / CFG['source_root'] / CFG['feeders'][bus]['data'], 'rb'))
        st = list(d['evcs_node_indices'])
        P = np.asarray(d['all_x_P'])[:, st, :]                      # charging power of the EVCSs, kW
        y = np.asarray(d['all_y']) > 0
        typ = np.asarray(d['all_attack_type'])
        names = [str(b) for b in d['bus_names']]
        V = np.asarray(d['all_x'])                                  # phase-averaged voltage, p.u.
        del d
        ben = ~y.any(1)
        normal = P[ben]
        print(f'{bus}: charging power on normal days differs by at most {np.ptp(normal, 0).max():.3f} kW between days')
        pn = normal[0]
        rel = np.abs(P - pn[None]).max(2) / pn.max(1)[None]         # largest change in units of the normal peak
        print(f'   EVCSs that are not attacked change by at most {rel[~y].max():.4f} of their normal peak')
        for t in range(1, 5):
            r = rel[(typ == t)[:, None] & y]
            print(f'   Type {t}: largest change of an attacked EVCS {r.min():.3f} to {r.max():.3f} of its normal peak '
                  f'(median {np.median(r):.3f}, {len(r)} attacked EVCS-days)')
        sd = V[ben].std(0, dtype=np.float64)                        # spread over the normal days, per bus and step
        med = np.median(sd, 1)
        for b in CFG['feeders'][bus]['substation_buses']:
            i = names.index(str(b))
            print(f'   substation bus {b}: voltage {V[:, i].min():.5f} to {V[:, i].max():.5f} p.u. on all days, '
                  f'spread over normal days {med[i]:.1e} p.u. against a median bus of {np.median(med):.1e}')


# ---- Attack figures from the raw PowerBench data of the 34-bus feeder ----
def power(sample):
    return np.asarray(sample['EVCS power series'][AF['station']], float).ravel()


def voltage(sample, bus=None):
    return np.asarray(sample['BusVoltage series'][bus or AF['bus']], float).mean(1)


def hour_axis(ax, label):
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 6))
    if label:
        ax.set_xlabel('Hour of day')


def attack_figures():
    data = pickle.load(open(REPO / AF['data'], 'rb'))
    by_index = {s['Index']: s for s in data}
    normal_days = [s for s in data if s['Attack Type'] == 'Nil']
    for typ, idx in AF['attack_index'].items():
        s = by_index[idx]
        assert s['Attack Type'] == typ and s['Targeted Stations'] == [f'EVCS {AF["station"]}'], (typ, idx)
    pn = power(by_index[AF['normal_index']])
    print(f'Bus {AF["bus"]}: normal peak {pn.max():.1f} kW at {HOURS[pn.argmax()]:.2f} h')
    # Four attack types
    fig, axes = plt.subplots(2, 2, figsize=(SINGLE, 2.3), sharex=True, sharey=True)
    for ax, (typ, idx) in zip(axes.flat, AF['attack_index'].items()):
        pa = power(by_index[idx])
        print(f'{typ} (day {idx}): largest change {np.abs(pa - pn).max():.1f} kW = '
              f'{np.abs(pa - pn).max() / pn.max():.3f} of the normal peak; attacked peak at {HOURS[pa.argmax()]:.2f} h')
        ax.fill_between(HOURS, pn, pa, color=CORAL, alpha=0.25, lw=0)
        ax.plot(HOURS, pn, color=NAVY, lw=1.0)
        ax.plot(HOURS, pa, color=CORAL, ls='--', lw=1.0)
        ax.set_title(typ, pad=2)
        hour_axis(ax, label=ax in axes[1])
    for ax in axes[:, 0]:
        ax.set_ylabel('Power (kW)')
    axes[0, 0].set_ylim(0, 280)
    axes[0, 0].set_yticks([0, 100, 200])
    fs.label_panels(axes)
    fig.tight_layout(h_pad=0.3, w_pad=0.4)
    h = [Line2D([], [], color=NAVY, lw=1.0, label='Normal day'), Line2D([], [], color=CORAL, ls='--', lw=1.0, label='Attacked day')]
    fs.legends_below(fig, [h], fontsize=LEGEND)
    save(fig, 'fig_attack_types')
    # Power and voltage under one attack type
    typ = AF['voltage_type']
    att = by_index[AF['attack_index'][typ]]
    pa = power(att)
    V = np.stack([voltage(s) for s in normal_days])
    lo, hi = V.min(0), V.max(0)
    va = voltage(att)
    h0, h1 = AF['peak_h']
    below = HOURS[va < lo]
    print(f'{typ} day: voltage minimum {va.min():.4f} p.u. at {HOURS[va.argmin()]:.2f} h; normal days have their '
          f'minimum between {HOURS[V.argmin(1)].min():.2f} and {HOURS[V.argmin(1)].max():.2f} h')
    print(f'   below every normal day from {below.min():.2f} to {below.max():.2f} h ({len(below)} steps)')
    for b in ('sourcebus', '800'):
        a = np.stack([voltage(s, b) for s in data])
        print(f'Bus {b}: {a.min():.5f} to {a.max():.5f} p.u. over all {len(data)} days')
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(SINGLE, 2.45), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.25]))
    for ax in (a1, a2):                              # the hour of the normal peak and the hour the attack moves it to
        ax.axvspan(h0 - 0.3, h0 + 0.5, color=SKY, alpha=0.2, lw=0)
        ax.axvspan(h1 - 0.3, h1 + 0.5, color=CORAL, alpha=0.18, lw=0)
    a1.fill_between(HOURS, pn, pa, color=CORAL, alpha=0.25, lw=0)
    a1.plot(HOURS, pn, color=NAVY, lw=1.0)
    a1.plot(HOURS, pa, color=CORAL, ls='--', lw=1.0)
    a1.set_title(f'Charging power at bus {AF["bus"]}', pad=2)
    a1.set_ylabel('Power (kW)')
    a1.set_ylim(0, 280)
    a1.set_yticks([0, 100, 200])
    hour_axis(a1, label=False)
    a2.fill_between(HOURS, lo, hi, color=SKY, alpha=0.5, lw=0)
    a2.plot(HOURS, va, color=CORAL, ls='--', lw=1.0)
    a2.set_title(f'Voltage at bus {AF["bus"]}', pad=2)
    a2.set_ylabel('Voltage (p.u.)')
    hour_axis(a2, label=True)
    fs.label_panels([a1, a2])
    fig.tight_layout(h_pad=0.3)
    h = [Line2D([], [], color=NAVY, lw=1.0, label='Normal day'),
         Patch(facecolor=SKY, alpha=0.5, label=f'All {len(normal_days)} normal days'),
         Line2D([], [], color=CORAL, ls='--', lw=1.0, label=f'{typ} attack')]
    fs.legends_below(fig, [h], fontsize=LEGEND)
    save(fig, 'fig_attack_voltage')


# ---- Coverage and set size against the number of attacked calibration graphs ----
def calib_figure():
    s = pd.read_csv(RES / 'metrics_calib_summary.csv')
    q0, q1 = EX['calib']['quantiles']
    fig, axes = plt.subplots(2, 2, figsize=(SINGLE, 2.75), sharex='col')
    for j, bus in enumerate(FEEDER):
        g = s[s.bus == bus].sort_values('n_cal')
        n = g.n_cal.values
        ax = axes[0, j]
        ax.fill_between(n, g.q_lo, g.q_hi, color=NAVY, alpha=0.18, lw=0)
        ax.plot(n, g.cover, color=NAVY, marker='o')
        ax.plot(n, g.theo_lo, color=CORAL, ls='--', lw=1.0)
        ax.plot(n, g.theo_hi, color=CORAL, ls='--', lw=1.0)
        ax.axhline(1 - ALPHA, color=TARGET, ls='--', lw=0.8)
        ax.set_title(FEEDER[bus])
        ax.set_ylim(0.68, 1.01)
        ax = axes[1, j]
        ax.plot(n, g.size_att, color=PURPLE, marker='s')
        ax.plot(n, g.size_ben, color=TEAL, marker='^')
        ax.set_ylim(0, 5.3 if bus == '123bus' else 3.2)
        ax.set_xscale('log')
        ax.set_xticks(n, [f'{v:.0f}' for v in n])
        ax.minorticks_off()
        ax.set_xlabel('Attacked calibration graphs')
        print(f'{bus}: n {np.round(n).astype(int).tolist()}, coverage {np.round(g.cover, 3).tolist()}, '
              f'measured {q0}-{q1} {np.round(g.q_lo, 3).tolist()} to {np.round(g.q_hi, 3).tolist()}, '
              f'theory {np.round(g.theo_lo, 3).tolist()} to {np.round(g.theo_hi, 3).tolist()}')
    axes[0, 0].set_ylabel('Coverage')
    axes[1, 0].set_ylabel('EVCSs in the set')
    fs.label_panels(axes)
    fig.tight_layout(h_pad=0.4, w_pad=0.6)
    pct = f'{100 * q0:.0f}% to {100 * q1:.0f}%'
    h1 = [Line2D([], [], color=NAVY, marker='o', label='Mean'), Patch(facecolor=NAVY, alpha=0.18, label=f'{pct} of cuts'),
          Line2D([], [], color=CORAL, ls='--', lw=1.0, label=f'Theory, {pct}'),
          Line2D([], [], color=TARGET, ls='--', lw=0.8, label=r'Target, $1-\alpha$')]
    h2 = [Line2D([], [], color=PURPLE, marker='s', label='Attacked graphs'), Line2D([], [], color=TEAL, marker='^', label='Benign graphs')]
    fs.legends_below(fig, [h1, h2], fontsize=LEGEND)
    save(fig, 'fig_calib')


if __name__ == '__main__':
    type_facts()
    attack_figures()
    calib_figure()
