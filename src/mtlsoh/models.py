"""Baselines: MLP, CNN, PINN (verbatim architectures from PINN4SOH, Wang et al. 2024b), plus LSTM and
Transformer regressors operating on the 17-dimensional feature vector.

The paper's Appendix E (baseline configurations) is not publicly available, so:
* MLP / CNN / PINN use the PINN4SOH architectures (Model/Model.py, Model/Compare_Models.py @ cc3cc50).
  PINN and CNN match the reference exactly (same seed -> identical parameters and BatchNorm buffers; identical
  outputs, losses and gradients).  The MLP is
  ``Compare_Models.MLP`` = Solution_u's encoder + predictor; by default (``init="solution_u"``) it is
  initialised like PINN4SOH's ``Solution_u`` (Xavier-normal weights, zero biases), i.e. exactly the PINN's
  u-network, so MLP vs PINN isolates the physics terms.  ``init="compare"`` reproduces Compare_Models.MLP,
  which never calls ``Solution_u._init_`` (Xavier weights in the encoder only, PyTorch-default biases and
  predictor) -- used for the supplementary "PINN4SOH comparison setup" runs.
* ``width`` / ``hidden_dim`` / ``dropout`` arguments exist for the hyper-parameter search (same base grid for every
  model, per-model budgets after the edge extensions: results/hp_selection.md); their defaults are the PINN4SOH
  architectures.  The MLP's ``dropout`` is the encoder's (hidden-layer) dropout; the PINN4SOH ``Predictor`` keeps its
  fixed Dropout(0.2), as in PINN4SOH's u-network (removing it as well was measured to be worse: mean dev MAPE 1.36%
  vs 1.08% over the six single-protocol dev settings, 3 seeds, lr 1e-2; at the dev-selected MLP configuration
  0.977% vs 0.944%).
* LSTM / Transformer treat the 17 features as a length-17 sequence of scalars (the same convention as
  the PINN4SOH CNN, which treats the feature vector as a 1-D signal).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch.autograd import grad


class Sin(nn.Module):
    def forward(self, x):
        return torch.sin(x)


class MLP(nn.Module):
    """PINN4SOH MLP: Linear+Sin blocks, Dropout in the middle layers, Xavier-normal init."""

    def __init__(self, input_dim=17, output_dim=1, layers_num=4, hidden_dim=50, dropout=0.2):
        super().__init__()
        assert layers_num >= 2
        layers = []
        for i in range(layers_num):
            if i == 0:
                layers += [nn.Linear(input_dim, hidden_dim), Sin()]
            elif i == layers_num - 1:
                layers += [nn.Linear(hidden_dim, output_dim)]
            else:
                layers += [nn.Linear(hidden_dim, hidden_dim), Sin(), nn.Dropout(p=dropout)]
        self.net = nn.Sequential(*layers)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)

    def forward(self, x):
        return self.net(x)


class Predictor(nn.Module):
    """PINN4SOH Predictor head (its Dropout(0.2) is the reference default)."""

    def __init__(self, input_dim=32, output_dim=1, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(input_dim, 32), Sin(), nn.Linear(32, output_dim))

    def forward(self, x):
        return self.net(x)


def _xavier_zero(module):
    for m in module.modules():
        if isinstance(m, (nn.Linear, nn.Conv1d)):
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)


class SolutionU(nn.Module):
    """PINN4SOH ``Solution_u``: MLP encoder (in->60->60->32) + Predictor (32->32->1)."""

    def __init__(self, input_dim=17, hidden_dim=60, dropout=0.2, init="solution_u", pred_dropout=0.2):
        super().__init__()
        self.encoder = MLP(input_dim=input_dim, output_dim=32, layers_num=3, hidden_dim=hidden_dim, dropout=dropout)
        self.predictor = Predictor(input_dim=32, dropout=pred_dropout)
        if init == "solution_u":
            _xavier_zero(self)
        elif init != "compare":
            raise ValueError(f"unknown init '{init}'")

    def forward(self, x):
        return self.predictor(self.encoder(x))


# --------------------------------------------------------------------------------------------- MLP
class MLPRegressor(SolutionU):
    """PINN4SOH comparison MLP (Compare_Models.MLP = Solution_u architecture), trained with plain MSE."""
    kind = "mse"


# --------------------------------------------------------------------------------------------- CNN
class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(cin, cout, kernel_size=3, stride=stride, padding=1), nn.BatchNorm1d(cout), nn.ReLU(),
            nn.Conv1d(cout, cout, kernel_size=3, stride=1, padding=1), nn.BatchNorm1d(cout))
        self.skip = nn.Sequential()
        if cout != cin:
            self.skip = nn.Sequential(nn.Conv1d(cin, cout, kernel_size=1, stride=stride), nn.BatchNorm1d(cout))
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.skip(x) + self.conv(x))


class CNNRegressor(nn.Module):
    """PINN4SOH comparison CNN (1-D ResNet over the 17 features); ``width`` scales the channel counts
    (1.0 = the reference 8-16-24-16-8)."""
    kind = "mse"

    def __init__(self, input_dim=17, width=1.0):
        super().__init__()
        c = [max(1, int(round(k * width))) for k in (8, 16, 24, 16, 8)]
        self.layers = nn.Sequential(ResBlock(1, c[0], 1), ResBlock(c[0], c[1], 2), ResBlock(c[1], c[2], 2),
                                    ResBlock(c[2], c[3], 1), ResBlock(c[3], c[4], 1))
        with torch.no_grad():
            L = self.layers(torch.zeros(2, 1, input_dim)).shape[-1]
        for m in self.layers.modules():  # the shape probe ran in train mode: undo its BatchNorm statistics update
            if isinstance(m, nn.BatchNorm1d):
                m.reset_running_stats()
        self.fc = nn.Linear(c[4] * L, 1)

    def forward(self, x):
        n = x.shape[0]
        out = self.layers(x.view(n, 1, -1))
        return self.fc(out.view(n, -1)).view(n, 1)


# -------------------------------------------------------------------------------------------- LSTM
class LSTMRegressor(nn.Module):
    """2-layer LSTM over the feature sequence (17 steps x 1 channel); last hidden state -> MLP head."""
    kind = "mse"

    def __init__(self, input_dim=17, hidden=32, layers=2, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden, num_layers=layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        h, _ = self.lstm(x.unsqueeze(-1))
        return self.head(h[:, -1])


# ------------------------------------------------------------------------------------- Transformer
class FeatureTokenizer(nn.Module):
    """FT-Transformer style tokenizer: token_i = x_i * W_i + B_i (one d-dim token per input feature)."""

    def __init__(self, n_features, d):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_features, d))
        self.bias = nn.Parameter(torch.empty(n_features, d))
        bound = 1 / math.sqrt(d)
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):  # (B, n) -> (B, n, d)
        return x.unsqueeze(-1) * self.weight + self.bias


class TransformerRegressor(nn.Module):
    """Pre-LN Transformer encoder over feature tokens, mean-pooled, linear head."""
    kind = "mse"

    def __init__(self, input_dim=17, d_model=32, nhead=4, layers=2, dim_ff=None, dropout=0.1):
        super().__init__()
        dim_ff = 2 * d_model if dim_ff is None else dim_ff
        self.tok = FeatureTokenizer(input_dim, d_model)
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_ff, dropout, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def forward(self, x):
        return self.head(self.encoder(self.tok(x)).mean(1))


# -------------------------------------------------------------------------------------------- PINN
class PINN4SOH(nn.Module):
    """PINN of Wang et al. (2024b), Nat. Commun. 15:4332 -- the paper's SOTA baseline.

    u = Solution_u([x, t]);  f = u_t - F([x, t, u, u_x, u_t]);
    loss = MSE(u, y) + alpha * MSE(f, 0) + beta * sum(ReLU((u2 - u1) * (y1 - y2)))
    """
    kind = "pinn"

    def __init__(self, input_dim=17, F_layers_num=3, F_hidden_dim=60, dropout=0.2):
        super().__init__()
        # dropout=0.2 everywhere is PINN4SOH (default); 0 is the '_dropoff' variant of the dev-split grid, which the
        # selection may choose for the main tables (plans.DROPOUT_VARIANTS); the PINN4SOH setup runs keep 0.2
        self.solution_u = SolutionU(input_dim, dropout=dropout, pred_dropout=dropout)
        self.dynamical_F = MLP(input_dim=2 * input_dim + 1, output_dim=1, layers_num=F_layers_num,
                               hidden_dim=F_hidden_dim, dropout=dropout)

    def predict(self, xt):
        return self.solution_u(xt)

    def forward(self, xt):
        xt = xt.detach().requires_grad_(True)
        x, t = xt[:, :-1], xt[:, -1:]
        u = self.solution_u(torch.cat((x, t), dim=1))
        u_t = grad(u.sum(), t, create_graph=True, only_inputs=True, allow_unused=True)[0]
        u_x = grad(u.sum(), x, create_graph=True, only_inputs=True, allow_unused=True)[0]
        F = self.dynamical_F(torch.cat([xt, u, u_x, u_t], dim=1))
        return u, u_t - F

    def param_groups(self):
        return dict(main=list(self.solution_u.parameters()), physics=list(self.dynamical_F.parameters()))


BASELINES = {"MLP": MLPRegressor, "CNN": CNNRegressor, "LSTM": LSTMRegressor,
             "Transformer": TransformerRegressor, "PINN": PINN4SOH}


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
