"""Export the dense form of a trained voltage-only model and its test inputs for crown_eval.py.

crown_eval.py runs in the separate `lirpa` conda environment (Python 3.11, auto_LiRPA), which has neither
PyTorch Geometric nor the TSG code, so everything it needs goes into one .pt file of plain tensors.

Usage (torch-gpu env): python scripts/export_dense.py --bus 34bus --backbone GCN --arm noise_trained --seeds 42
"""
import argparse
import pickle

import torch

import robust_eval as re_

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--bus', default='34bus')
    ap.add_argument('--backbone', default='GCN')
    ap.add_argument('--arm', default='noise_trained')
    ap.add_argument('--seeds', type=int, nargs='*', default=[42])
    a = ap.parse_args()
    CFG, ROOT = re_.CFG, re_.ROOT
    dev = torch.device('cuda:0')
    d = pickle.load(open(ROOT / CFG['feeders'][a.bus]['data'], 'rb'))
    out = re_.REPO / CFG['out_dir'] / 'dense'
    out.mkdir(parents=True, exist_ok=True)
    for seed in a.seeds:
        dm, x, yt, unit, z0, gap, _ = re_.load_seed(a.bus, a.backbone, a.arm, seed, d, dev)
        blocks = [dict(lins=[(W.cpu(), b.cpu()) for W, b in lins], a=sc.cpu(), c=sh.cpu())
                  for lins, sc, sh in dm.blocks]
        tag = f'{a.bus}_{a.backbone}_{a.arm}_{seed}'
        torch.save(dict(A=dm.A.cpu(), blocks=blocks, W1=dm.W1.cpu(), b1=dm.b1.cpu(), W2=dm.W2.cpu(),
                        b2=dm.b2.cpu(), sb=dm.sb.cpu(), st=dm.st.cpu(), x=x.cpu(), y=yt.cpu(), unit=unit.cpu(),
                        z0=z0.cpu(), ref=float(re_.voltage_noise_reference(d['all_x'])),
                        sub=[d['bus_to_idx'][b] for b in CFG['feeders'][a.bus]['substation_buses']],
                        snr_db=CFG['error']['snr_db']), out / f'{tag}.pt')
        print(f'exported {out / f"{tag}.pt"} (dense gap {gap:.1e})')
