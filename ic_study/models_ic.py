"""Networks on the SRIC input (paper, Section 'Network candidates'), in the reproduction's training framework.

Input layout of every model here: x = [curves (n_ch x 32: Q, dQ/dV [, their reference differences]) | extra (n_extra
statistics) | t] (t last, so the trainer's S_t / monotonicity / pair machinery is unchanged).  ``n_extra`` selects the
statistics branch.

* ICEncoder: convolutional stem over the 32-point voltage axis -> two residual convolution blocks -> attention pooling
  over the voltage axis -> z (32-d); with n_extra > 0 the statistics enter through a linear branch, fused with the
  pooled curve by a linear layer.
* SRICPINN (SRIC-PINN; registry names ICPINN-d, ICPINN-dh): the physics-informed head of PINN4SOH and PI-MTL on
  [z, t]: S = the PINN4SOH solution network (sin-MLP), S_t and S_z by autograd, H = MLP on (z, S, S_t, S_z),
  f = S_t - H; trained with the reproduction's loss (data + alpha * physics + beta * monotonicity), no second task.
* ICRegressor (SRIC-Net; registry names ICReg-*): the same encoder, [z, t] -> 2-layer GELU MLP, squared error only.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from mtlsoh.models import MLP, Predictor, _xavier_zero
from mtlsoh.mtl import MTLSOH

N_IC, L_IC = 64, 32
EVAL_CHUNK = 1024          # rows per encoder call without gradients (the trainer evaluates 8192 rows at a time)


class ConvBlock(nn.Module):
    def __init__(self, d, k=5):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.c1, self.c2 = nn.Conv1d(d, d, k, padding=k // 2), nn.Conv1d(d, d, k, padding=k // 2)

    def forward(self, x):                                       # (B, L, d)
        h = self.norm(x).transpose(1, 2)
        return x + self.c2(F.gelu(self.c1(h))).transpose(1, 2)


class ICEncoder(nn.Module):
    """Curve channels (B, n_ch * 32) [+ extra (B, n_extra)] -> z (B, d) and the attention weights over the 32 voltage
    points.  n_ch = 2 (Q, dQ/dV) or 4 (+ their differences to the battery's early-life reference)."""

    def __init__(self, d=32, n_blocks=2, n_extra=0, n_ch=2):
        super().__init__()
        self.n_ch = n_ch
        self.stem = nn.Sequential(nn.Conv1d(n_ch, d, 3, padding=1), nn.GELU(), nn.Conv1d(d, d, 3, padding=1))
        self.pos = nn.Parameter(torch.zeros(1, L_IC, d))
        self.blocks = nn.ModuleList([ConvBlock(d) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(d)
        self.score = nn.Linear(d, 1)
        self.n_extra = n_extra
        if n_extra:
            self.extra = nn.Sequential(nn.Linear(n_extra, d), nn.GELU())
            self.fuse = nn.Linear(2 * d, d)

    def forward(self, ic, extra=None):
        if not torch.is_grad_enabled() and ic.shape[0] > EVAL_CHUNK:     # evaluation: bound the memory of large sets
            outs = [self._forward(ic[s:s + EVAL_CHUNK], None if extra is None else extra[s:s + EVAL_CHUNK])
                    for s in range(0, ic.shape[0], EVAL_CHUNK)]
            return torch.cat([o[0] for o in outs]), torch.cat([o[1] for o in outs])
        return self._forward(ic, extra)

    def _forward(self, ic, extra=None):
        h = self.stem(ic.reshape(-1, self.n_ch, L_IC)).transpose(1, 2) + self.pos      # (B, 32, d)
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        a = torch.softmax(self.score(h).squeeze(-1), dim=1)                # attention pooling over voltage
        z = (a.unsqueeze(-1) * h).sum(1)
        if self.n_extra:
            z = self.fuse(torch.cat([z, self.extra(extra)], dim=1))
        return z, a


class SRICPINN(MTLSOH):
    """SRIC-PINN: ICEncoder -> z; S = sin-MLP solution network on [z, t]; H on (z, S, S_t, S_z).  Subclasses MTLSOH
    for the trainer's physics-informed loss path; it has no reconstruction task (``dagmm`` is None)."""
    kind = "ours"

    def __init__(self, input_dim=N_IC + 1, d=32, n_blocks=2, n_extra=0, H_layers=3, H_hidden=60, n_ch=2):
        nn.Module.__init__(self)
        # the trainer never passes input_dim (mtlsoh.train._ctor_keys): it follows from n_ch and n_extra
        self.n_curve = L_IC * n_ch
        self.input_dim, self.n_extra, self.d = self.n_curve + n_extra + 1, n_extra, d
        self.use_dagmm = False
        self.head = "point"                    # trainer flag (point prediction, no NLL head)
        self.encoder = ICEncoder(d, n_blocks, n_extra, n_ch)
        self.predictor = nn.Sequential(MLP(d + 1, 32, layers_num=3, hidden_dim=60, dropout=0.0),
                                       Predictor(32, 1, dropout=0.0))
        _xavier_zero(self.predictor)
        self.H = MLP(d + 1 + 1 + d, 1, layers_num=H_layers, hidden_dim=H_hidden, dropout=0.0)
        self.dagmm = None

    def _split(self, xt):
        ic = xt[:, :self.n_curve]
        extra = xt[:, self.n_curve:self.n_curve + self.n_extra] if self.n_extra else None
        return ic, extra, xt[:, -1:]

    def encode(self, xt):
        ic, extra, _ = self._split(xt)
        return self.encoder(ic, extra)

    def predict(self, xt):
        z, _ = self.encode(xt)
        return self.predictor(torch.cat([z, xt[:, -1:]], dim=1))

    def predict_dist(self, xt):
        return self.predict(xt), None

    def forward(self, xt, physics=True, dagmm=False):
        """``dagmm`` is part of the trainer's call signature; this model has no reconstruction task"""
        ic, extra, t = self._split(xt.detach())
        z, att = self.encoder(ic, extra)
        t = t.clone().requires_grad_(physics)
        S = self.predictor(torch.cat([z, t], dim=1))
        out = dict(S=S, z=z, att=att)
        if physics:
            g_t, g_z = torch.autograd.grad(S.sum(), (t, z), create_graph=True)
            Hout = self.H(torch.cat([z, S, g_t, g_z], dim=1))
            out.update(S_t=g_t, S_z=g_z, f=g_t - Hout)
        return out


class ICRegressor(nn.Module):
    """SRIC-Net: plain MSE regressor on the IC input: the same encoder, pooled z + t -> 2-layer GELU MLP."""
    kind = "mse"

    def __init__(self, input_dim=N_IC + 1, d=32, n_blocks=2, n_extra=0, n_ch=2):
        super().__init__()
        self.n_extra, self.n_curve = n_extra, L_IC * n_ch
        self.input_dim = self.n_curve + n_extra + 1
        self.encoder = ICEncoder(d, n_blocks, n_extra, n_ch)
        self.head = nn.Sequential(nn.Linear(d + 1, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x):
        extra = x[:, self.n_curve:self.n_curve + self.n_extra] if self.n_extra else None
        z, _ = self.encoder(x[:, :self.n_curve], extra)
        return self.head(torch.cat([z, x[:, -1:]], dim=1))
