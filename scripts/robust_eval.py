"""Station logits of the voltage-only GNNs under random noise, worst-case error and interval bounds.

For one feeder, backbone and model arm, and for every seed, the held-out test graphs are scored
  - clean,
  - with Gaussian noise of std eps on the voltages,
  - after a PGD attack with every voltage sample within +-eps, once to lower the logits of the attacked
    EVCSs ('dn') and once to raise all logits ('up'),
  - with IBP bounds over the +-eps box around the clean input and around the two attacked inputs.
The arrays go to one npz file per seed; robust_analysis.py turns them into conformal metrics, so the
thresholds can be recalibrated without rerunning the models.

Usage: python scripts/robust_eval.py --bus 34bus --backbone GCN --arm clean_trained --gpu 0 [--single] [--seeds 42]
  --single puts the error on one bus at a time, for every bus in turn (config block single_bus).
"""
import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parent                                # repository root; relative paths in the config start here
CFG = yaml.safe_load(open(REPO / 'config' / 'robust.yaml'))
ROOT = (REPO / CFG['source_root']).resolve()     # TSG code
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from torch_geometric.loader import DataLoader  # noqa: E402
from src.data import stratified_split_multilabel, fit_scaler, build_graphs  # noqa: E402
from src.experiment import build_model  # noqa: E402
from src.noise import add_voltage_noise, voltage_noise_reference  # noqa: E402
from dense import DenseGNN  # noqa: E402


def load_seed(bus, backbone, arm, seed, d, dev):
    """Dense model, standardized clean test voltages, labels and the standardized size of 1 p.u."""
    acfg, fcfg = CFG['arms'][arm], CFG['feeders'][bus]
    xV0, xP, y = d['all_x'], d['all_x_P'], d['all_y']
    itr, _, ite = stratified_split_multilabel(y, CFG['split']['test_size'], CFG['split']['val_ratio'], seed)
    # The scaler follows the training data of the model (noisy voltages for the noise-trained arm)
    xV_train = xV0 if acfg['train_snr_db'] is None else add_voltage_noise(xV0, acfg['train_snr_db'], seed)[0]
    sV, sP = fit_scaler(xV_train, itr), fit_scaler(xP, itr)
    mcfg = {k: CFG['model'][k] for k in ('hidden_dim', 'n_layers', 'dropout', 'readout', 'aux')}
    model = build_model(backbone, mcfg, d, dev)
    path = ROOT / acfg['cache'].format(bus=bus) / f"Retrain_{backbone}_{seed}_{fcfg['scenario']}.pt"
    model.load_state_dict(torch.load(path, map_location=dev, weights_only=False)['state_dict'])
    model.eval()
    N, F, st = d['n_nodes'], d['n_feat'], list(d['evcs_node_indices'])
    dm = DenseGNN(model.backbone, backbone, d['edge_index'], N, F, st)
    n = len(ite)
    x = torch.tensor(sV.transform(xV0[ite].reshape(n, -1)).reshape(n, N, F), dtype=torch.float, device=dev)
    unit = torch.tensor(1.0 / sV.scale_.reshape(N, F), dtype=torch.float, device=dev)
    # Equivalence with the original PyG model on the voltage-only graphs
    ds = build_graphs(xV0, xP, y, d['all_attack_type'], d['edge_index'], N, ite, sV, sP, forget_P_at_node=st)
    with torch.no_grad():
        ref = torch.cat([model(b.to(dev)) for b in DataLoader(ds, batch_size=128)])
        z0 = dm(x)
    gap = (torch.sigmoid(z0) - torch.sigmoid(ref)).abs().max().item()
    if gap > 1e-4:
        raise RuntimeError(f'dense rewrite differs from the original model: {gap:.2e}')
    return dm, x, torch.tensor(y[ite], device=dev) > 0, unit, z0, gap, ite


def pgd(dm, x, yt, rad, target, steps, frac):
    """Perturbation in the +-rad box that lowers the attacked logits ('dn') or raises all logits ('up')."""
    delta = torch.zeros_like(x)
    for _ in range(steps):
        delta.requires_grad_(True)
        z = dm(x + delta)
        if target == 'up':
            loss = torch.logsumexp(z, 1).sum()
        else:
            loss = torch.logsumexp(torch.where(yt, -z, torch.full_like(z, -1e4)), 1).sum()
        g, = torch.autograd.grad(loss, delta)
        delta = torch.minimum(torch.maximum(delta.detach() + frac * rad * g.sign(), -rad), rad)
    return delta


def score_level(dm, x, yt, rad, noise, steps, frac, centers=True):
    """All score arrays of one error level; rad is the standardized radius [N, F]."""
    out = {}
    with torch.no_grad():
        out['rand'] = dm(x + noise)
    d_dn = pgd(dm, x, yt, rad, 'dn', steps, frac)
    d_up = pgd(dm, x, yt, rad, 'up', steps, frac)
    with torch.no_grad():
        out['dn'], out['up'] = dm(x + d_dn), dm(x + d_up)
    out['lo0'], out['hi0'] = dm.ibp(x, rad)
    if centers:   # bounds around the attacked inputs, as a deployed robust set would compute them
        out['lo_dn'], out['hi_dn'] = dm.ibp(x + d_dn, rad)
        out['lo_up'], out['hi_up'] = dm.ibp(x + d_up, rad)
    return {k: v.cpu().numpy().astype(np.float32) for k, v in out.items()}


def run(bus, backbone, arm, dev, single, seeds):
    d = pickle.load(open(ROOT / CFG['feeders'][bus]['data'], 'rb'))
    N, F = d['n_nodes'], d['n_feat']
    ref = voltage_noise_reference(d['all_x'])
    sub = [d['bus_to_idx'][b] for b in CFG['feeders'][bus]['substation_buses']]
    ecfg, pcfg, scfg = CFG['error'], CFG['pgd'], CFG['single_bus']
    out_dir = REPO / CFG['out_dir']
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = seeds or (scfg['seeds'] if single else CFG['arms'][arm]['seeds'])
    seeds = [s for s in seeds if s in CFG['arms'][arm]['seeds']]
    for seed in seeds:
        t0 = time.time()
        dm, x, yt, unit, z0, gap, ite = load_seed(bus, backbone, arm, seed, d, dev)
        zn = torch.tensor(np.random.default_rng([seed, ecfg['noise_stream']]).standard_normal(
            x.shape).astype(np.float32), device=dev)
        if single:
            snrs, steps = scfg['snr_db'], scfg['pgd_steps']
            masks = torch.eye(N, device=dev)
            names = [str(b) for b in d['bus_names']]
        else:
            snrs, steps = ecfg['snr_db'], pcfg['steps']
            names = ecfg['threats'][arm]
            masks = torch.ones(len(names), N, device=dev)
            for i, nm in enumerate(names):
                if nm == 'nosub':
                    masks[i, sub] = 0
        res = {}
        for mask in masks:
            for snr in snrs:
                eps = 10.0 ** (-snr / 20.0) * ref
                rad = eps * unit * mask[:, None]
                lev = score_level(dm, x, yt, rad, zn * rad, steps, pcfg['step_frac'], centers=not single)
                for k, v in lev.items():
                    res.setdefault(k, []).append(v)
        shape = (len(masks), len(snrs))
        res = {k: np.stack(v).reshape(*shape, *v[0].shape) for k, v in res.items()}
        tag = f'{bus}_{backbone}_{arm}_{seed}' + ('_single' if single else '')
        np.savez_compressed(out_dir / f'{tag}.npz', z0=z0.cpu().numpy(), y=yt.cpu().numpy(), snr_db=np.array(snrs),
                            threats=np.array(names), ref=ref, test_idx=ite, **res)
        print(f'[{tag}] dense gap {gap:.1e}, {len(masks)} threat(s) x {len(snrs)} levels, '
              f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--bus', default='34bus')
    ap.add_argument('--backbone', default='GCN')
    ap.add_argument('--arm', default='clean_trained')
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--single', action='store_true', help='error on one bus at a time')
    ap.add_argument('--seeds', type=int, nargs='*', default=None)
    a = ap.parse_args()
    run(a.bus, a.backbone, a.arm, torch.device(f'cuda:{a.gpu}'), a.single, a.seeds)
