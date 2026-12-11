"""The paper's method ("Ours"): attention-based shared encoder + Task 1 soft-constraint PINN for SOH +
Task 2 DAGMM energy score as an uncertainty proxy, trained jointly (L_MTL = L_soh + lambda * L_conf).

Paper text -> implementation (details not specified in the main text are marked [assumption]):

Shared encoder ("MLP -> multi-head attention", Fig. 1)
    The 17 inputs (16 CC/CV statistics + cycle index t) are embedded as 17 feature tokens of width d
    (FT-Transformer tokeniser) [assumption], refined by a token-wise MLP and by multi-head
    self-attention across the feature tokens ("capture interdependencies among the input features");
    the paper reports 17 heads.  A per-token linear read-out gives the *attention-weighted battery
    features* z_1..z_n (n = 17) that feed both tasks.  d = 51 (17 heads x 3) [assumption] makes the full
    model ~2.8x the PINN baseline's parameter count, matching "nearly three times more parameters".

Task 1 -- soft-constraint PINN (Fig. 2, Eq. 1)
    S = Predictor([z_1..z_n, t]);  S_t = dS/dt (autograd w.r.t. the cycle-index input, through all
    paths) and S_z = dS/dz (autograd w.r.t. the latent features);  H = 3-layer MLP on (z, S, S_t, S_z);
    L_physics = (S_t - H(z, S, S_t, S_z))^2,  L_reduced = sum_i max(0, S_{i+1} - S_i)  over the
    consecutive-cycle pairs,  L_soh = L_mse + alpha * L_physics + beta * L_reduced.

Task 2 -- DAGMM (Fig. 3, Eq. 2; Zong et al. 2018)
    z_c = h(z; theta_e) with an encoder that "progressively compress[es]" the features: 17 -> 12 -> 6 -> 2
    (tanh), decoder mirrored 2 -> 6 -> 12 -> 17 [assumption: widths]; x' = g(z_c; theta_d) reconstructs the
    *input features*; z_r = ||x - x'||_2 (Euclidean distance, Fig. 3), z_e = cos(x, x'); joint vector
    [z_c, z_r, z_e] -> estimation MLP -> soft memberships gamma -> GMM (phi, mu, Sigma) ->
    energy E(z) = -log sum_k phi_k N(z | mu_k, Sigma_k).
    L_conf = L_rec + lambda1 * mean(E) + lambda2 * L_cov  with DAGMM's lambda1 = 0.1, lambda2 = 0.005 [assumption].
    L_rec = element-wise MSE between input and reconstructed features (the paper's wording; the same reduction
      as the reference PyTorch DAGMM implementation that uses these lambdas), L_cov = sum_k sum_j 1 / Sigma_k[j, j]
      (DAGMM's P(Sigma); the paper only says it "maintains numerical stability of the GMM components").
      Known behaviour of this objective (also in DAGMM): the energy term drives each covariance towards
      singularity along a direction the diagonal penalty cannot see (an eigenvalue at the 1e-6 jitter), and the
      mixture degenerates.  Measured over the HP search (2,940 no-dropout runs): the K = 4 components are copies
      of one Gaussian in 93% of the runs (82-99% per lambda; n_distinct < 1.1: the estimation network gives every
      sample nearly the same memberships, while the weights phi may stay spread), and the autoencoder reconstructs
      the inputs no better than their means (median training R^2 about 0, against 0.69-0.87 for a 2-component PCA;
      the same with dropout and for every lambda).  E is then in effect the negative log-density of a single
      Gaussian on [z_c, z_r, z_e].  The paper's very negative clean-data energy (-14.45) implies a GMM at least as
      near-singular.  A trace-of-inverse penalty and a feature-summed L_rec (tried
      as alternatives) removed the singularity but did not use more components, did not improve MAPE,
      and weakened the energy's noise response and its correlation with the error, so the DAGMM forms are kept.
      Consequence: absolute energies depend on the jitter (and on the convention below), so Fig. 4 is compared
      through offset-free quantities (E(noise) - E(0), AUROC, rank correlations) as well as absolute values.
    [assumption] Mixture weights phi_k = sum_i gamma_ik / N (DAGMM).  The paper prints omega_k = sum_i gamma_ik
      (no 1/N) while citing DAGMM and calling them "mixture weights".  The two conventions differ by the
      constant log N: training gradients and every rank- or difference-based metric are identical, only absolute
      energies shift.  [assumption] Which N: the paper defines N as "the sample batch size" and does not say how
      the test-time GMM is obtained.  We estimate it once on the full training set (DAGMM's test protocol), so the
      printed omega_k gives E - log N_fit (``energy(convention="paper")``); with one training mini-batch's
      statistics the offset would be log B (B = 2 x batch_size = 512 rows of [x_k; x_{k+1}]; a GMM estimated on
      one such batch gives mean test energies 0.01-0.08 nats above the training-set GMM's, single batches up to
      ~0.2 nats), which is 0.55-3.26 nats less than log N_fit (3.26 for the all-protocol setting of Fig. 4);
      if omega_k is a typo for N_k/N the offset is 0.  Absolute comparisons with Fig. 4 (-14.45 -> -2.59) and
      its "(e.g., -8.0)" threshold therefore hold only up to this unknown constant; results report all three
      (dagmm, paper = N_fit, paper_batch = B), and the primary comparison uses offset-free quantities.
    GMM statistics and energies are computed in float64 with a 1e-6 jitter on the covariances (a larger,
    scale-aware jitter is added only to a component whose Cholesky factorisation fails).
    At test time the GMM parameters are estimated on the training set (as in DAGMM).

Dropout [assumption, decided on the dev split]: the paper mentions none.  The first version copied PINN4SOH's
Solution_u dropout (encoder FFN 0.1, predictor 0.2 + 0.2, H 0.2).  L_reduced is evaluated on train-mode outputs, like
PINN4SOH's loss3, so x_k and x_{k+1} get independent dropout masks: ~95-98% of the term was mask noise, and Ours
collapsed to a constant predictor for beta >= ~2e-3 (every beta = 1e-2 dev:all run of the first search).  The
default is therefore no dropout in the encoder, the predictor and H (DAGMM's estimation-network dropout 0.5 is
kept), and dropout on/off is a grid axis of both Ours and the PINN, whose loss3 has the same structure
(plans.DROPOUT_VARIANTS), selected by the same rule (results/hp_selection.md).

Ablations (Table 4): heads=1 ("1-atten"), attention=False ("w/o atten"), use_dagmm=False
("w/o Task2"), head='nll' ("w/o MTL": one probabilistic head trained with a Gaussian NLL).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import MLP, FeatureTokenizer, Predictor, Sin, _xavier_zero


class MultiHeadSelfAttention(nn.Module):
    """Explicit multi-head self-attention (double-backward safe, returns per-head weights)."""

    def __init__(self, d, heads, dropout=0.0):
        super().__init__()
        assert d % heads == 0, f"d={d} must be divisible by heads={heads}"
        self.h, self.dh = heads, d // heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):  # x: (B, n, d)
        B, n, d = x.shape
        q, k, v = self.qkv(x).view(B, n, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)  # (B, h, n, dh)
        att = torch.softmax((q @ k.transpose(-2, -1)) / math.sqrt(self.dh), dim=-1)  # (B, h, n, n)
        y = (self.drop(att) @ v).transpose(1, 2).reshape(B, n, d)
        return self.out(y), att


class SharedEncoder(nn.Module):
    def __init__(self, n_tokens=17, d=51, heads=17, attention=True, ffn_mult=2, dropout=0.1):
        super().__init__()
        self.tok = FeatureTokenizer(n_tokens, d)
        self.norm0 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, ffn_mult * d), Sin(), nn.Dropout(dropout), nn.Linear(ffn_mult * d, d))
        self.attn = MultiHeadSelfAttention(d, heads) if attention else None
        self.norm1 = nn.LayerNorm(d) if attention else None
        self.norm2 = nn.LayerNorm(d)
        self.read_w = nn.Parameter(torch.randn(n_tokens, d) / math.sqrt(d))
        self.read_b = nn.Parameter(torch.zeros(n_tokens))

    def forward(self, x):
        h = self.tok(x)                                   # (B, n, d) one token per input feature
        h = h + self.ffn(self.norm0(h))                   # token-wise MLP
        att = None
        if self.attn is not None:
            a, att = self.attn(self.norm1(h))             # self-attention across the feature tokens
            h = h + a
        h = self.norm2(h)
        z = (h * self.read_w).sum(-1) + self.read_b       # (B, n): attention-weighted features z_1..z_n
        return z, att


# ------------------------------------------------------------------------------------------- GMM
def gmm_params(zg, gamma, eps=1e-6):
    """Mixture weights, means and covariances from soft memberships (DAGMM), in float64.
    phi_k = N_k / N (normalised weights, see the module docstring for the paper's omega_k = N_k)."""
    zg, gamma = zg.double(), gamma.double()
    nk = gamma.sum(0) + 1e-10                                         # (K,)
    phi = nk / zg.shape[0]
    mu = gamma.t() @ zg / nk[:, None]                                 # (K, D)
    diff = zg.unsqueeze(1) - mu.unsqueeze(0)                          # (N, K, D)
    cov = torch.einsum("nk,nkd,nke->kde", gamma, diff, diff) / nk[:, None, None]
    cov = cov + eps * torch.eye(zg.shape[1], device=zg.device, dtype=zg.dtype)
    return phi, mu, cov


def gmm_cholesky(cov, jitter=1e-3):
    """Cholesky factors of the K covariances; only components whose factorisation fails get an extra
    jitter (relative to their mean variance).  Never raises: a component that still fails (only possible for a
    non-finite covariance, i.e. a diverged run) gets a NaN factor, so the loss turns NaN and ``fit`` records the
    divergence like for every other model (CUDA already behaved this way; on CPU the retry used to raise)."""
    L, info = torch.linalg.cholesky_ex(cov)
    if bool((info > 0).any()):
        bad = (info > 0).to(cov.dtype)[:, None, None]
        scale = torch.diagonal(cov, dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12)[:, None, None]
        eye = torch.eye(cov.shape[-1], device=cov.device, dtype=cov.dtype)
        L, info = torch.linalg.cholesky_ex(cov + bad * jitter * scale * eye)
        L = L.masked_fill((info > 0)[:, None, None], float("nan"))
    return L


def gmm_energy(zg, phi, mu, cov, L=None):
    """E(z) = -log sum_k phi_k exp(-0.5 (z-mu_k)^T Sigma_k^-1 (z-mu_k)) / sqrt(|2 pi Sigma_k|)  (Eq. 2),
    float64, Mahalanobis distances via triangular solves."""
    zg, phi, mu, cov = zg.double(), phi.double(), mu.double(), cov.double()
    D = zg.shape[1]
    if L is None:
        L = gmm_cholesky(cov)
    diff = (zg.unsqueeze(1) - mu.unsqueeze(0)).permute(1, 2, 0)        # (K, D, N)
    sol = torch.linalg.solve_triangular(L, diff, upper=False)          # L^-1 (z - mu_k)
    maha = (sol ** 2).sum(1).t()                                       # (N, K)
    logdet = 2 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)   # (K,)
    log_comp = torch.log(phi + 1e-10)[None] - 0.5 * maha - 0.5 * (D * math.log(2 * math.pi) + logdet)[None]
    return -torch.logsumexp(log_comp, dim=1)                          # (N,) float64


class DAGMM(nn.Module):
    def __init__(self, in_dim=17, rec_dim=17, zc_dim=2, n_gmm=4, est_hidden=10, est_dropout=0.5, ae_hidden=(12, 6)):
        super().__init__()
        h1, h2 = ae_hidden
        self.enc = nn.Sequential(nn.Linear(in_dim, h1), nn.Tanh(), nn.Linear(h1, h2), nn.Tanh(), nn.Linear(h2, zc_dim))
        self.dec = nn.Sequential(nn.Linear(zc_dim, h2), nn.Tanh(), nn.Linear(h2, h1), nn.Tanh(), nn.Linear(h1, rec_dim))
        self.est = nn.Sequential(nn.Linear(zc_dim + 2, est_hidden), nn.Tanh(), nn.Dropout(est_dropout),
                                 nn.Linear(est_hidden, n_gmm))
        # GMM parameters estimated on the training set after training (used for test-time energies);
        # n_fit = number of samples they were estimated from (0 = not fitted), saved with the state_dict
        self.register_buffer("phi", torch.zeros(n_gmm, dtype=torch.float64))
        self.register_buffer("mu", torch.zeros(n_gmm, zc_dim + 2, dtype=torch.float64))
        self.register_buffer("cov", torch.eye(zc_dim + 2, dtype=torch.float64).repeat(n_gmm, 1, 1))
        self.register_buffer("n_fit", torch.zeros((), dtype=torch.float64))

    @property
    def fitted(self) -> bool:
        return bool(self.n_fit > 0)

    def forward(self, z_shared, x_target):
        zc = self.enc(z_shared)
        x_hat = self.dec(zc)
        z_r = (x_target - x_hat).norm(dim=1, keepdim=True)                       # Euclidean distance
        z_e = F.cosine_similarity(x_target, x_hat, dim=1, eps=1e-8).unsqueeze(1)  # cosine similarity
        zg = torch.cat([zc, z_r, z_e], dim=1)
        gamma = torch.softmax(self.est(zg), dim=1)
        return dict(zc=zc, x_hat=x_hat, zg=zg, gamma=gamma)


def dagmm_loss(zg, gamma, x_hat, x_target, lambda_energy=0.1, lambda_cov=0.005, eps=1e-6):
    rec = F.mse_loss(x_hat, x_target)                             # "mean square error between input and reconstruction"
    phi, mu, cov = gmm_params(zg, gamma, eps)
    energy = gmm_energy(zg, phi, mu, cov)
    cov_pen = (1.0 / torch.diagonal(cov, dim1=-2, dim2=-1)).sum()  # DAGMM P(Sigma) = sum_k sum_j 1 / Sigma_k[j, j]
    loss = rec + (lambda_energy * energy.mean() + lambda_cov * cov_pen).float()
    with torch.no_grad():
        lmin = torch.linalg.eigvalsh(cov).min() if bool(torch.isfinite(cov).all()) else cov.new_tensor(float("nan"))
    return loss, dict(rec=rec.item(), energy=energy.mean().item(), cov=cov_pen.item(), lmin=lmin.item(),
                      phimax=phi.max().item())


# ------------------------------------------------------------------------------------- MTL model
class MTLSOH(nn.Module):
    kind = "ours"

    def __init__(self, input_dim=17, d=51, heads=17, attention=True, enc_dropout=0.0, use_dagmm=True,
                 head="point", zc_dim=2, n_gmm=4, H_layers=3, H_hidden=60, est_dropout=0.5, ae_hidden=(12, 6),
                 pred_dropout=0.0, H_dropout=0.0):
        super().__init__()
        self.input_dim = input_dim
        self.use_dagmm = use_dagmm
        self.head = head
        self.encoder = SharedEncoder(input_dim, d, heads, attention, dropout=enc_dropout)
        out_dim = 2 if head == "nll" else 1
        # predictor network: [z_1..z_n, t] -> S  (PINN4SOH Solution_u layout; its dropout is off by default)
        self.predictor = nn.Sequential(MLP(input_dim + 1, 32, layers_num=3, hidden_dim=60, dropout=pred_dropout),
                                       Predictor(32, out_dim, dropout=pred_dropout))
        _xavier_zero(self.predictor)
        # physics network H(z, S, S_t, S_z): 3-layer MLP
        self.H = MLP(input_dim + 1 + 1 + input_dim, 1, layers_num=H_layers, hidden_dim=H_hidden, dropout=H_dropout)
        self.dagmm = DAGMM(input_dim, input_dim, zc_dim, n_gmm, est_dropout=est_dropout,
                           ae_hidden=tuple(ae_hidden)) if use_dagmm else None

    # parameter groups used by the trainer (shared vs task-specific; physics net gets its own lr)
    def param_groups(self):
        g = dict(shared=list(self.encoder.parameters()), soh=list(self.predictor.parameters()),
                 physics=list(self.H.parameters()))
        if self.dagmm is not None:
            g["conf"] = list(self.dagmm.parameters())
        return g

    def predict(self, xt):
        z, _ = self.encoder(xt)
        out = self.predictor(torch.cat([z, xt[:, -1:]], dim=1))
        return out[:, :1]

    def predict_dist(self, xt):
        z, _ = self.encoder(xt)
        out = self.predictor(torch.cat([z, xt[:, -1:]], dim=1))
        mean = out[:, :1]
        var = F.softplus(out[:, 1:2]) + 1e-6 if self.head == "nll" else None
        return mean, var

    def forward(self, xt, physics=True, dagmm=True):
        x_in = xt.detach().requires_grad_(physics)
        z, att = self.encoder(x_in)
        t = x_in[:, -1:]
        raw = self.predictor(torch.cat([z, t], dim=1))
        S = raw[:, :1]
        out = dict(S=S, z=z, att=att)
        if self.head == "nll":
            out["var"] = F.softplus(raw[:, 1:2]) + 1e-6
        if physics:
            g_x, g_z = torch.autograd.grad(S.sum(), (x_in, z), create_graph=True)
            S_t = g_x[:, -1:]                      # dS/dt (total derivative w.r.t. the cycle input)
            Hout = self.H(torch.cat([z, S, S_t, g_z], dim=1))
            out.update(S_t=S_t, S_z=g_z, f=S_t - Hout)
        if dagmm and self.dagmm is not None:
            out.update(self.dagmm(z, xt.detach()))
        return out

    def _dagmm_pass(self, x_all, batch=4096):
        zs, gs, xh = [], [], []
        for s in range(0, x_all.shape[0], batch):
            xb = x_all[s:s + batch]
            z, _ = self.encoder(xb)
            o = self.dagmm(z, xb)
            zs.append(o["zg"]); gs.append(o["gamma"]); xh.append(o["x_hat"])
        return torch.cat(zs), torch.cat(gs), torch.cat(xh)

    @torch.no_grad()
    def fit_gmm(self, x_all, batch=4096, eps=1e-6):
        """Estimate (phi, mu, Sigma) on the training data (call in eval mode) for test-time energy scores."""
        assert self.dagmm is not None
        zg, gamma, _ = self._dagmm_pass(x_all, batch)
        phi, mu, cov = gmm_params(zg, gamma, eps)
        self.dagmm.phi.copy_(phi); self.dagmm.mu.copy_(mu); self.dagmm.cov.copy_(cov)
        self.dagmm.n_fit.fill_(float(x_all.shape[0]))

    @torch.no_grad()
    def energy(self, xt, batch=4096, convention="dagmm"):
        """Energy score of each sample under the training-set GMM (higher = less familiar), float64.
        convention='dagmm': phi_k = N_k / N (a proper negative log-likelihood; default);
        convention='paper': the paper's printed omega_k = N_k, i.e. E - log(N_fit)."""
        assert self.dagmm is not None and self.dagmm.fitted, "call fit_gmm() first"
        L = gmm_cholesky(self.dagmm.cov)
        out = []
        for s in range(0, xt.shape[0], batch):
            xb = xt[s:s + batch]
            z, _ = self.encoder(xb)
            o = self.dagmm(z, xb)
            out.append(gmm_energy(o["zg"], self.dagmm.phi, self.dagmm.mu, self.dagmm.cov, L))
        e = torch.cat(out)
        if convention == "paper":
            e = e - math.log(float(self.dagmm.n_fit))
        elif convention != "dagmm":
            raise ValueError(convention)
        return e

    @torch.no_grad()
    def dagmm_diagnostics(self, x, batch=4096):
        """Reconstruction quality (R^2 vs. predicting the feature means; PCA reference) and GMM health.

        ``n_eff`` = exp(H(phi)) is the perplexity of the mixture weights only: it detects weight collapse but
        reads ~K when the estimation network gives every sample the same memberships (then all components share
        one mean and covariance, i.e. the mixture is a single Gaussian).  ``n_distinct`` = exp(H(mean gamma) -
        mean H(gamma_i)) uses the memberships: 1 for identical components, exp(H(phi)) for hard, separated
        clusters.  ``hard_frac`` = fraction of samples whose argmax membership is k; ``min_bhattacharyya`` =
        smallest pairwise Bhattacharyya distance between components (0 for identical components)."""
        assert self.dagmm is not None
        _, gamma, x_hat = self._dagmm_pass(x, batch)
        x, x_hat = x.double(), x_hat.double()
        xc = x - x.mean(0)
        sst = (xc ** 2).sum()
        ev = torch.linalg.svdvals(xc) ** 2
        out = dict(rec_r2=float(1 - ((x - x_hat) ** 2).sum() / sst),
                   rec_mse_per_feature=float(((x - x_hat) ** 2).mean()),
                   pca_r2={k: float(ev[:k].sum() / ev.sum()) for k in (1, 2, 3)})
        if self.dagmm.fitted:
            p = self.dagmm.phi / self.dagmm.phi.sum()
            lam = torch.linalg.eigvalsh(self.dagmm.cov)
            g = gamma.double().clamp_min(1e-12)
            ent = lambda q: -(q * q.log()).sum(-1)  # noqa: E731
            mu, S = self.dagmm.mu, self.dagmm.cov
            K = mu.shape[0]

            def bhatt(i, j):
                Sm = 0.5 * (S[i] + S[j]); d = mu[i] - mu[j]
                return float(0.125 * d @ torch.linalg.solve(Sm, d)
                             + 0.5 * (torch.logdet(Sm) - 0.5 * (torch.logdet(S[i]) + torch.logdet(S[j]))))
            out.update(phi=[float(v) for v in self.dagmm.phi], n_eff=float(torch.exp(-(p * torch.log(p + 1e-12)).sum())),
                       n_distinct=float(torch.exp(ent(g.mean(0)) - ent(g).mean())),
                       hard_frac=(torch.bincount(gamma.argmax(1), minlength=K).double() / g.shape[0]).tolist(),
                       min_bhattacharyya=min(bhatt(i, j) for i in range(K) for j in range(i + 1, K)) if K > 1 else None,
                       cov_eig_min=[float(v) for v in lam.min(-1).values], cov_eig_max=[float(v) for v in lam.max(-1).values])
        return out


VARIANTS = {
    "Ours": dict(),
    "Ours-1atten": dict(heads=1),
    "Ours-noatten": dict(attention=False),
    "Ours-noTask2": dict(use_dagmm=False),
    "Ours-noMTL": dict(use_dagmm=False, head="nll"),
}
