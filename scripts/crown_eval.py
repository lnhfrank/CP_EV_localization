"""CROWN and alpha-CROWN bounds on the station logits with auto_LiRPA (run in the `lirpa` conda env).

Reads a file written by export_dense.py, rebuilds the dense model from standard layers, checks it against
the exported clean logits, and bounds the logits over the +-eps box around every clean test input.
Max pooling over the buses is written as a tree of pairwise maxima, max(a, b) = b + relu(a - b), which
every bound method handles soundly.

Usage: python scripts/crown_eval.py results/robust/dense/34bus_GCN_noise_trained_42.pt --methods IBP CROWN \
           [--snr 90 80 70] [--batch 16] [--max-graphs 0] [--gpu 0]
Writes <tag>_crown.npz next to the score arrays of robust_eval.py.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from auto_LiRPA import BoundedModule, BoundedTensor, PerturbationLpNorm

METHODS = {'IBP': 'IBP', 'CROWN-IBP': 'CROWN-IBP', 'CROWN': 'backward', 'alpha-CROWN': 'CROWN-Optimized'}


class PlainGNN(nn.Module):
    """The dense voltage-only localizer built from Linear, ReLU and constant matrix products."""

    def __init__(self, p):
        super().__init__()
        self.register_buffer('A', p['A'])
        self.lins = nn.ModuleList()
        self.n_lin = []
        for blk in p['blocks']:
            self.n_lin.append(len(blk['lins']))
            for W, b in blk['lins']:
                lin = nn.Linear(W.shape[1], W.shape[0])
                lin.weight.data, lin.bias.data = W.clone(), b.clone()
                self.lins.append(lin)
        for i, blk in enumerate(p['blocks']):
            self.register_buffer(f'a{i}', blk['a'])
            self.register_buffer(f'c{i}', blk['c'])
        self.fc1 = nn.Linear(p['W1'].shape[1], p['W1'].shape[0])
        self.fc1.weight.data, self.fc1.bias.data = p['W1'].clone(), p['b1'].clone()
        self.fc2 = nn.Linear(p['W2'].shape[1], p['W2'].shape[0])
        self.fc2.weight.data, self.fc2.bias.data = p['W2'].clone(), p['b2'].clone()
        self.register_buffer('sb', p['sb'])
        N, K = p['A'].shape[0], len(p['st'])
        sel = torch.zeros(K, N)
        sel[torch.arange(K), p['st']] = 1.0
        self.register_buffer('sel', sel)                       # picks the EVCS buses
        self.register_buffer('rep', torch.ones(K, 1))          # repeats the pooled embedding per EVCS
        self.register_buffer('avg', torch.full((1, N), 1.0 / N))
        n, i = N, 0
        while n > 1:                                           # selection matrices of the max tree
            m = (n + 1) // 2
            pa, pb = torch.zeros(m, n), torch.zeros(m, n)
            for r in range(m):
                pa[r, 2 * r] = 1.0
                pb[r, min(2 * r + 1, n - 1)] = 1.0
            self.register_buffer(f'pa{i}', pa)
            self.register_buffer(f'pb{i}', pb)
            n, i = m, i + 1
        self.n_levels = i

    def tree_max(self, h):
        """Max over the bus axis of h [B, N, H] as pairwise maxima; returns [B, 1, H].

        Each level pairs the rows with two constant selection matrices, so the graph holds only constant
        matrix products and ReLUs. An unpaired row is paired with itself, which leaves it unchanged.
        """
        for i in range(self.n_levels):
            a, b = torch.matmul(getattr(self, f'pa{i}'), h), torch.matmul(getattr(self, f'pb{i}'), h)
            h = b + torch.relu(a - b)
        return h

    def forward(self, x):
        h, j = x, 0
        for i, n_lin in enumerate(self.n_lin):
            h = torch.matmul(self.A, h)
            for q in range(n_lin):
                h = self.lins[j](h)
                j += 1
                if q < n_lin - 1:
                    h = torch.relu(h)
            h = torch.relu(h * getattr(self, f'a{i}') + getattr(self, f'c{i}'))
        g = torch.cat([torch.matmul(self.avg, h), self.tree_max(h)], -1)        # [B, 1, 2H]
        z = torch.cat([torch.matmul(self.sel, h), torch.matmul(self.rep, g)], -1)   # [B, K, 3H]
        return self.fc2(torch.relu(self.fc1(z))).squeeze(-1) + self.sb


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('file')
    ap.add_argument('--methods', nargs='+', default=['IBP', 'CROWN'])
    ap.add_argument('--snr', type=float, nargs='*', default=None)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--max-graphs', type=int, default=0, help='first graphs only, 0 for all')
    ap.add_argument('--scope', default='all', choices=['all', 'nosub', 'single'],
                    help="'single' puts the error on one bus at a time, for the buses given by --buses")
    ap.add_argument('--buses', type=int, nargs=2, default=None, help='first and last+1 bus index for --scope single')
    ap.add_argument('--iters', type=int, default=20, help='alpha-CROWN iterations')
    ap.add_argument('--gpu', type=int, default=0, help='GPU index, or -1 for the CPU')
    ap.add_argument('--tag', default='', help='extra suffix of the output file, for runs that are merged later')
    a = ap.parse_args()
    dev = torch.device(f'cuda:{a.gpu}') if a.gpu >= 0 else torch.device('cpu')   # CPU when --gpu -1
    p = torch.load(a.file, map_location='cpu', weights_only=False)
    model = PlainGNN(p).to(dev).eval()
    x, unit = p['x'].to(dev), p['unit'].to(dev)
    if a.max_graphs:
        x = x[:a.max_graphs]
    with torch.no_grad():
        gap = (model(x) - p['z0'][:len(x)].to(dev)).abs().max().item()
    print(f'{Path(a.file).stem}: plain model vs exported logits, max diff {gap:.1e}; {len(x)} graphs')
    assert gap < 1e-3
    N = x.shape[1]
    if a.scope == 'single':
        b0, b1 = a.buses if a.buses else (0, N)
        masks = torch.eye(N, device=dev)[b0:b1]
    else:
        masks = torch.ones(1, N, device=dev)
        if a.scope == 'nosub':
            masks[0, p['sub']] = 0
    snrs = a.snr if a.snr else p['snr_db']
    bm = BoundedModule(model, x[:1], device=dev, bound_opts={
        'optimize_bound_args': {'iteration': a.iters, 'lr_alpha': 0.1, 'early_stop_patience': 10}})
    res, secs = {}, {}
    for m in a.methods:
        lo_all, hi_all, t0 = [], [], time.time()
        for mask in masks:
            for snr in snrs:
                rad = 10.0 ** (-snr / 20.0) * p['ref'] * unit * mask[:, None]
                lo_s, hi_s = [], []
                for i in range(0, len(x), a.batch):
                    xb = x[i:i + a.batch]
                    bx = BoundedTensor(xb, PerturbationLpNorm(norm=float('inf'), x_L=xb - rad, x_U=xb + rad))
                    lo, hi = bm.compute_bounds(x=(bx,), method=METHODS[m])
                    lo_s.append(lo.detach().cpu()); hi_s.append(hi.detach().cpu())
                lo_all.append(torch.cat(lo_s).numpy()); hi_all.append(torch.cat(hi_s).numpy())
        shape = (len(snrs),) if a.scope != 'single' else (len(masks), len(snrs))
        res[f'lo0_{m}'] = np.stack(lo_all).reshape(*shape, *lo_all[0].shape)
        res[f'hi0_{m}'] = np.stack(hi_all).reshape(*shape, *hi_all[0].shape)
        secs[m] = (time.time() - t0) / (len(masks) * len(snrs) * len(x))
        w = (np.stack(hi_all) - np.stack(lo_all)).reshape(len(masks), len(snrs), -1)
        print(f'  {m:12s} {secs[m] * 1e3:8.2f} ms per graph and level; median bound width by level: '
              + ' '.join(f'{v:.2g}' for v in np.median(w, axis=(0, 2))), flush=True)
    if a.scope == 'single':
        res['bus_index'] = np.arange(b0, b1)
    suffix = '' if a.scope == 'all' else '_' + a.scope
    if a.scope == 'single' and a.buses:
        suffix += f'_{a.buses[0]}_{a.buses[1]}'
    suffix += f'_{a.tag}' if a.tag else ''
    out = Path(a.file).parent.parent / f'{Path(a.file).stem}_crown{suffix}.npz'
    np.savez_compressed(out, snr_db=np.array(snrs), n_graphs=len(x), scope=a.scope,
                        ms_per_graph=np.array([secs[m] * 1e3 for m in a.methods]), methods=np.array(a.methods), **res)
    print('saved', out)
