"""Dense rewrite of the trained voltage-only GCN and GIN localizers, with interval bound propagation.

The feeder topology is fixed, so message passing is a product with a constant matrix. In evaluation mode
batch normalization is an affine map. The power half of the input is zero in every graph of the
voltage-only models, so the first layer keeps only the voltage columns of its weight. The dense model takes
standardized voltages [B, N, F] and returns the station logits [B, K].
"""
import torch
import torch.nn as nn
from torch_geometric.nn.conv.gcn_conv import gcn_norm


def _bn_affine(bn):
    """Scale and shift of an evaluation-mode batch normalization layer."""
    m = bn.module
    a = m.weight / torch.sqrt(m.running_var + m.eps)
    return a.detach(), (m.bias - m.running_mean * a).detach()


class DenseGNN(nn.Module):
    """Station logits of a trained GCN_Graph or GIN_Graph (station readout) as dense matrix operations."""

    def __init__(self, backbone, kind, edge_index, n_nodes, n_feat, station_nodes):
        super().__init__()
        self.kind = kind
        dev = next(backbone.parameters()).device
        ei = edge_index.to(dev)
        if kind == 'GCN':
            ei, ew = gcn_norm(ei, num_nodes=n_nodes, add_self_loops=True)
            A = torch.zeros(n_nodes, n_nodes, device=dev).index_put_((ei[1], ei[0]), ew, accumulate=True)
        elif kind == 'GIN':   # sum over neighbors plus the node itself (eps = 0)
            A = torch.zeros(n_nodes, n_nodes, device=dev).index_put_(
                (ei[1], ei[0]), torch.ones(ei.shape[1], device=dev), accumulate=True)
            A = A + torch.eye(n_nodes, device=dev)
        else:
            raise ValueError(f'no dense rewrite for {kind}')
        self.register_buffer('A', A)
        # Each block is a list of (W, b) linear maps applied after the aggregation, then the BN affine map
        self.blocks = []
        for i, (conv, bn) in enumerate(zip(backbone.convs, backbone.bns)):
            if kind == 'GCN':
                lins = [(conv.lin.weight.detach(), conv.bias.detach())]
            else:
                lins = [(conv.nn[0].weight.detach(), conv.nn[0].bias.detach()),
                        (conv.nn[2].weight.detach(), conv.nn[2].bias.detach())]
            if i == 0:   # voltage columns only
                lins[0] = (lins[0][0][:, :n_feat], lins[0][1])
            self.blocks.append((lins, *_bn_affine(bn)))
        self.W1, self.b1 = backbone.fc1.weight.detach(), backbone.fc1.bias.detach()
        self.W2, self.b2 = backbone.fc2.weight.detach(), backbone.fc2.bias.detach()
        self.sb = backbone.station_bias.detach()
        self.register_buffer('st', torch.as_tensor(list(station_nodes), device=dev))

    def forward(self, x):
        h = x
        for lins, a, c in self.blocks:
            h = self.A @ h
            for j, (W, b) in enumerate(lins):
                h = h @ W.T + b
                if j < len(lins) - 1:
                    h = torch.relu(h)
            h = torch.relu(h * a + c)
        g = torch.cat([h.mean(1), h.max(1).values], -1)
        z = torch.cat([h[:, self.st], g.unsqueeze(1).expand(-1, len(self.st), -1)], -1)
        return (torch.relu(z @ self.W1.T + self.b1) @ self.W2.T + self.b2).squeeze(-1) + self.sb

    @torch.no_grad()
    def ibp(self, x, rad):
        """Sound interval bounds (lo, hi) on the station logits for every input in [x - rad, x + rad]."""
        mu, r = x, rad.expand_as(x)
        for lins, a, c in self.blocks:
            mu, r = self.A @ mu, self.A @ r          # A has no negative entry
            for j, (W, b) in enumerate(lins):
                mu, r = mu @ W.T + b, r @ W.abs().T
                if j < len(lins) - 1:
                    lo, hi = torch.relu(mu - r), torch.relu(mu + r)
                    mu, r = (lo + hi) / 2, (hi - lo) / 2
            mu, r = mu * a + c, r * a.abs()
            lo, hi = torch.relu(mu - r), torch.relu(mu + r)
            mu, r = (lo + hi) / 2, (hi - lo) / 2
        lo, hi = mu - r, mu + r
        K = len(self.st)
        glo = torch.cat([lo.mean(1), lo.max(1).values], -1)
        ghi = torch.cat([hi.mean(1), hi.max(1).values], -1)
        zlo = torch.cat([lo[:, self.st], glo.unsqueeze(1).expand(-1, K, -1)], -1)
        zhi = torch.cat([hi[:, self.st], ghi.unsqueeze(1).expand(-1, K, -1)], -1)
        mu, r = (zlo + zhi) / 2, (zhi - zlo) / 2
        mu, r = mu @ self.W1.T + self.b1, r @ self.W1.abs().T
        lo, hi = torch.relu(mu - r), torch.relu(mu + r)
        mu, r = (lo + hi) / 2, (hi - lo) / 2
        mu, r = (mu @ self.W2.T + self.b2).squeeze(-1) + self.sb, (r @ self.W2.abs().T).squeeze(-1)
        return mu - r, mu + r
