"""Run time per graph of the dense forward pass, IBP and the PGD attack (torch-gpu env, one seed).

CROWN is timed inside crown_eval.py. Writes results/robust/timing.csv.
Usage: python scripts/timing.py [--gpu 0]
"""
import argparse
import pickle
import time

import pandas as pd
import torch

import robust_eval as re_

CFG, ROOT = re_.CFG, re_.ROOT
ap = argparse.ArgumentParser()
ap.add_argument('--gpu', type=int, default=0)
dev = torch.device(f'cuda:{ap.parse_args().gpu}')
rows = []
for bus in ('34bus', '123bus'):
    d = pickle.load(open(ROOT / CFG['feeders'][bus]['data'], 'rb'))
    dm, x, yt, unit, z0, gap, _ = re_.load_seed(bus, 'GCN', 'noise_trained', 42, d, dev)
    rad = 10.0 ** (-60 / 20.0) * re_.voltage_noise_reference(d['all_x']) * unit
    n = len(x)

    def clock(fn, reps):
        fn()
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
        return (time.time() - t0) / reps / n * 1e3

    with torch.no_grad():
        t_fwd = clock(lambda: dm(x), 20)
    t_ibp = clock(lambda: dm.ibp(x, rad), 20)
    t_pgd = clock(lambda: re_.pgd(dm, x, yt, rad, 'dn', CFG['pgd']['steps'], CFG['pgd']['step_frac']), 3)
    rows.append(dict(bus=bus, graphs=n, forward_ms=t_fwd, ibp_ms=t_ibp, pgd_ms=t_pgd))
df = pd.DataFrame(rows)
df.to_csv(re_.REPO / CFG['out_dir'] / 'timing.csv', index=False)
print(df.round(4).to_string())
