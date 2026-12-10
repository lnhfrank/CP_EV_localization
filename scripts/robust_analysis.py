"""Conformal metrics from the score arrays of robust_eval.py.

For every npz file, the test graphs are cut n_splits times into a calibration half and a test half. The
thresholds come from the clean calibration scores; every metric is evaluated on the test half and
averaged over the cuts. All comparisons are on logits, which is the same as on sigmoid scores.

Standard sets  S(x)   = {k : z_k(x) >= tau}
Robust sets    S_e(x) = {k : hi_k(x) >= tau}, hi the IBP upper bound over the +-eps box around the received input
Robust alarm   max_k lo_k(x) > tau_d

For random noise, the metrics that end in _nc use thresholds from calibration scores that carry noise of the
same level as the test scores (noisy calibration).

auc_rand and auc_pgd are the macro ROC-AUC on all test graphs under random noise and under the worst-case
error that lowers the logits of the attacked EVCSs ('dn'); f1, f1_rand and f1_pgd are the macro F1 score with the
fixed threshold of 0.5 on the same scores. None of them depends on alpha or the cuts.

Writes results/robust/metrics_main.csv and metrics_single.csv, one row per file, error scope, level and alpha.
Usage: python scripts/robust_analysis.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import f1_score, roc_auc_score

HERE = Path(__file__).resolve().parent
REPO = HERE.parent                                # repository root; relative paths in the config start here
CFG = yaml.safe_load(open(REPO / 'config' / 'robust.yaml'))
OUT = REPO / CFG['out_dir']


def lower_quantile(s, alpha):
    """floor(alpha (n + 1))-th smallest score along the last axis."""
    n = s.shape[-1]
    k = int(np.floor(alpha * (n + 1)))
    return np.full(s.shape[:-1], -np.inf) if k < 1 else np.sort(s, axis=-1)[..., k - 1]


def upper_quantile(s, alpha):
    """ceil((n + 1)(1 - alpha))-th smallest score along the last axis."""
    n = s.shape[-1]
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.full(s.shape[:-1], np.inf) if k > n else np.sort(s, axis=-1)[..., k - 1]


def analyse(f, meta, crown=None):
    z0, y = f['z0'], f['y']
    n, att = len(y), f['y'].any(1)
    cc = CFG['conformal']
    rng = np.random.default_rng([cc['split_seed'], meta['seed']])
    keys = [k for k in ('rand', 'dn', 'up', 'lo0', 'hi0', 'lo_dn', 'hi_dn', 'lo_up', 'hi_up') if k in f]
    arr = {k: f[k] for k in keys}                       # [scope, level, graph, station]
    full = 'hi_dn' in arr
    if crown:   # CROWN bounds around the clean input; a level or scope that was not computed counts as no bound
        lo_c = np.full(arr['lo0'].shape, -np.inf, dtype=np.float32)
        hi_c = np.full(arr['hi0'].shape, np.inf, dtype=np.float32)
        crown_ok = np.zeros(arr['lo0'].shape[:2], dtype=bool)
        for i, th in enumerate(str(s) for s in f['threats']):
            if th in crown and int(crown[th]['n_graphs']) == n:
                for j, snr in enumerate(f['snr_db']):
                    hit = np.where(crown[th]['snr_db'] == snr)[0]
                    if len(hit):
                        lo_c[i, j], hi_c[i, j] = crown[th]['lo0_CROWN'][hit[0]], crown[th]['hi0_CROWN'][hit[0]]
                        crown_ok[i, j] = True
        arr['lo0_c'], arr['hi0_c'] = lo_c, hi_c
    acc = {}

    def add(alpha, name, val):
        acc.setdefault((alpha, name), []).append(val)

    for _ in range(cc['n_splits']):
        perm = rng.permutation(n)
        c, t = perm[: n // 2], perm[n // 2:]
        ta, tb, ca, cb = t[att[t]], t[~att[t]], c[att[c]], c[~att[c]]
        ya = y[ta]
        for alpha in cc['alphas']:
            tau = lower_quantile(np.where(y[ca], z0[ca], np.inf).min(1), alpha)
            tau_d = upper_quantile(z0[cb].max(1), alpha)

            def cover(z):        # all attacked EVCSs of an attacked graph are in the set
                return ((z[..., ta, :] >= tau) | ~ya).all(-1).mean(-1)

            def size(z, idx):
                return (z[..., idx, :] >= tau).sum(-1).mean(-1)

            def alarm(z, idx):
                return (z[..., idx, :].max(-1) > tau_d).mean(-1)

            # Clean data, standard sets, and the fixed threshold of 0.5 (logit 0)
            add(alpha, 'cover0', cover(z0)); add(alpha, 'size_att0', size(z0, ta)); add(alpha, 'size_ben0', size(z0, tb))
            add(alpha, 'far0', alarm(z0, tb)); add(alpha, 'tpr0', alarm(z0, ta))
            add(alpha, 'base_cover0', ((z0[ta] >= 0) | ~ya).all(-1).mean())
            add(alpha, 'base_size_ben0', (z0[tb] >= 0).sum(-1).mean())
            # Standard sets under random noise and under worst-case error
            add(alpha, 'cover_rand', cover(arr['rand'])); add(alpha, 'cover_pgd', cover(arr['dn']))
            add(alpha, 'size_ben_rand', size(arr['rand'], tb)); add(alpha, 'size_ben_pgd', size(arr['up'], tb))
            add(alpha, 'size_att_rand', size(arr['rand'], ta))
            add(alpha, 'far_rand', alarm(arr['rand'], tb)); add(alpha, 'far_pgd', alarm(arr['up'], tb))
            add(alpha, 'tpr_rand', alarm(arr['rand'], ta)); add(alpha, 'tpr_pgd', alarm(arr['dn'], ta))
            # Random noise with noisy calibration: one pair of thresholds per error scope and level
            zr = arr['rand']
            tau_n = lower_quantile(np.where(y[ca], zr[..., ca, :], np.inf).min(-1), alpha)[..., None, None]
            tau_dn = upper_quantile(zr[..., cb, :].max(-1), alpha)[..., None]
            add(alpha, 'cover_rand_nc', ((zr[..., ta, :] >= tau_n) | ~ya).all(-1).mean(-1))
            add(alpha, 'size_att_rand_nc', (zr[..., ta, :] >= tau_n).sum(-1).mean(-1))
            add(alpha, 'size_ben_rand_nc', (zr[..., tb, :] >= tau_n).sum(-1).mean(-1))
            add(alpha, 'far_rand_nc', (zr[..., tb, :].max(-1) > tau_dn).mean(-1))
            add(alpha, 'tpr_rand_nc', (zr[..., ta, :].max(-1) > tau_dn).mean(-1))
            # Certified by IBP around the clean input: no error in the box can change the outcome
            add(alpha, 'cert_cover', cover(arr['lo0']))
            add(alpha, 'cert_silent', (arr['hi0'][..., tb, :] < tau).all(-1).mean(-1))
            add(alpha, 'silent_pgd', (arr['up'][..., tb, :] < tau).all(-1).mean(-1))
            add(alpha, 'cert_alarm', alarm(arr['lo0'], ta))
            # Robust sets and robust alarm
            add(alpha, 'rsize_att0', size(arr['hi0'], ta)); add(alpha, 'rsize_ben0', size(arr['hi0'], tb))
            if 'lo0_c' in arr:
                add(alpha, 'cert_cover_crown', cover(arr['lo0_c']))
                add(alpha, 'cert_silent_crown', (arr['hi0_c'][..., tb, :] < tau).all(-1).mean(-1))
                add(alpha, 'cert_alarm_crown', alarm(arr['lo0_c'], ta))
                add(alpha, 'rsize_att0_crown', size(arr['hi0_c'], ta)); add(alpha, 'rsize_ben0_crown', size(arr['hi0_c'], tb))
            if full:
                add(alpha, 'rcover_pgd', cover(arr['hi_dn']))
                add(alpha, 'rsize_att_pgd', size(arr['hi_dn'], ta)); add(alpha, 'rsize_ben_pgd', size(arr['hi_up'], tb))
                add(alpha, 'rfar_pgd', alarm(arr['lo_up'], tb)); add(alpha, 'rtpr_pgd', alarm(arr['lo_dn'], ta))
    threats, snrs = [str(s) for s in f['threats']], f['snr_db']
    auc = roc_auc_score(y, z0, average='macro')
    # Macro ROC-AUC on all test graphs under random noise and under the worst-case error that targets coverage
    auc_lv = {k: np.array([[roc_auc_score(y, arr[k][i, j], average='macro') for j in range(len(snrs))]
                           for i in range(len(threats))]) for k in ('rand', 'dn')}
    # Macro F1 score with the fixed threshold of 0.5 (logit 0), on all test graphs
    f1 = f1_score(y, z0 >= 0, average='macro', zero_division=0)
    f1_lv = {k: np.array([[f1_score(y, arr[k][i, j] >= 0, average='macro', zero_division=0) for j in range(len(snrs))]
                          for i in range(len(threats))]) for k in ('rand', 'dn')}
    rows = []
    for alpha in cc['alphas']:
        m = {name: np.mean(v, axis=0) for (a, name), v in acc.items() if a == alpha}
        for i, th in enumerate(threats):
            for j, snr in enumerate(snrs):
                row = dict(meta, threat=th, snr_db=float(snr), alpha=alpha, auc=auc,
                           auc_rand=float(auc_lv['rand'][i, j]), auc_pgd=float(auc_lv['dn'][i, j]),
                           f1=f1, f1_rand=float(f1_lv['rand'][i, j]), f1_pgd=float(f1_lv['dn'][i, j]))
                for name, v in m.items():
                    row[name] = float(v) if np.ndim(v) == 0 else float(v[i, j])
                    if name.endswith('_crown') and not crown_ok[i, j]:
                        row[name] = np.nan              # CROWN was not run at this scope and level
                rows.append(row)
    return rows


if __name__ == '__main__':
    main, single = [], []
    for p in sorted(OUT.glob('*.npz')):
        parts = p.stem.split('_')                      # bus, backbone, arm (two words), seed[, single]
        if 'crown' in parts:
            continue
        is_single = parts[-1] == 'single'
        meta = dict(bus=parts[0], backbone=parts[1], arm='_'.join(parts[2:4]), seed=int(parts[4]))
        crown, f = {}, np.load(p)
        if not is_single:
            for scope, suffix in (('all', '_crown'), ('nosub', '_crown_nosub')):
                q = OUT / f'{p.stem}{suffix}.npz'
                if q.exists():
                    crown[scope] = np.load(q)
        else:   # CROWN with the error on one bus, stored in one or more files that each cover a range of buses
            names = [str(b) for b in f['threats']]
            for q in sorted(OUT.glob(p.stem.replace('_single', '') + '_crown_single*.npz')):
                c = np.load(q)
                for r, b in enumerate(c['bus_index']):
                    crown[names[b]] = dict(n_graphs=c['n_graphs'], snr_db=c['snr_db'],
                                           lo0_CROWN=c['lo0_CROWN'][r], hi0_CROWN=c['hi0_CROWN'][r])
        (single if is_single else main).extend(analyse(f, meta, crown))
    for name, rows in (('main', main), ('single', single)):
        if rows:
            df = pd.DataFrame(rows)
            df.to_csv(OUT / f'metrics_{name}.csv', index=False)
            print(f'metrics_{name}.csv: {len(df)} rows, {df.groupby(["bus", "backbone", "arm"]).seed.nunique().to_dict()}')
