"""Training / evaluation loop shared by all models (PINN4SOH protocol, with the deviations listed below).

* Adam, PINN4SOH warm-up + cosine learning-rate schedule (stepped per epoch), physics networks
  (PINN's F, our H) in their own parameter group with a constant learning rate ``lr_F``;
* model selection: the epoch with the lowest validation MSE; early stopping after more than ``early_stop``
  epochs without improvement (PINN4SOH semantics), but with ``patience_after_warmup=True`` (default, all
  models) epochs inside the LR warm-up do not count towards the patience: PINN4SOH counts them, which
  stopped several runs before the learning rate had even peaked.  ``patience_after_warmup=False``
  restores the reference behaviour (supplementary "PINN4SOH setup" runs);
* data term: PINN and Ours fit both members (x1, x2) of every consecutive-cycle training pair (PINN4SOH);
  the plain-MSE baselines do the same by default (``pair_loss=True``: 0.5 mse(x1) + 0.5 mse(x2)) so that
  every model sees the same training samples.  PINN4SOH's main_comparision.py fits x1 only
  (``pair_loss=False``, supplementary runs).  Because x2 of pair k is x1 of pair k+1, about 80% of the
  validation x1 rows are training targets of the paired loss (validation is not fully held out; this is
  inherited from PINN4SOH and is the same for all models);
* test metrics are computed once, on the best-validation checkpoint, over x1 of all test pairs.
"""
from __future__ import annotations

import copy
import inspect
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from .data import DeviceData, build_split, parse_setting
from .models import BASELINES, count_parameters
from .mtl import VARIANTS, MTLSOH, dagmm_loss

# ------------------------------------------------------------------------------------ configuration
COMMON = dict(epochs=200, early_stop=20, patience_after_warmup=True, batch_size=256, warmup_epochs=30,
              warmup_lr=2e-3, lr=1e-2, final_lr=2e-4, lr_F=1e-3, weight_decay=0.0, pair_loss=True, clip=0.0,
              clip_conf=0.0, normalization="min-max", threads=4)

MODEL_DEFAULTS = {
    # constructor defaults are listed explicitly so that every run's JSON records the architecture
    "MLP": dict(hidden_dim=60, dropout=0.2, init="solution_u", pred_dropout=0.2),
    "CNN": dict(width=1.0),
    "LSTM": dict(hidden=32, layers=2, dropout=0.1),
    "Transformer": dict(d_model=32, nhead=4, layers=2, dim_ff=64, dropout=0.1),
    "PINN": dict(alpha=0.7, beta=0.2, F_layers_num=3, F_hidden_dim=60, dropout=0.2),   # dropout 0: grid variant
    # ours (Appendix E unavailable -> values below are our choices, see the mtl.py docstring / report)
    "Ours": dict(alpha=0.7, beta=1e-3, reduced="sum", lam=0.1, lambda_energy=0.1, lambda_cov=0.005,
                 gradnorm=True, gmm_eps=1e-6, d=51, heads=17, attention=True, enc_dropout=0.0, zc_dim=2,
                 n_gmm=4, ae_hidden=[12, 6], H_layers=3, H_hidden=60, est_dropout=0.5, pred_dropout=0.0,
                 H_dropout=0.0),   # no dropout on the S path / in H by default; on/off is a grid axis (mtl.py docstring)
}
for _v in VARIANTS:
    if _v != "Ours":
        MODEL_DEFAULTS[_v] = dict(MODEL_DEFAULTS["Ours"], **VARIANTS[_v])

MODELS = list(MODEL_DEFAULTS)


def _model_class(model_name: str):
    return BASELINES.get(model_name, MTLSOH)


def _ctor_keys(model_name: str) -> set:
    return {k for k in inspect.signature(_model_class(model_name).__init__).parameters if k not in ("self", "input_dim")}


def make_config(model_name: str, overrides: dict | None = None) -> dict:
    if model_name not in MODEL_DEFAULTS:
        raise ValueError(f"unknown model '{model_name}' (choose from {MODELS})")
    cfg = dict(COMMON)
    cfg.update(MODEL_DEFAULTS[model_name])
    unknown = set(overrides or {}) - (set(cfg) | _ctor_keys(model_name))
    if unknown:
        raise ValueError(f"unknown config key(s) for {model_name}: {sorted(unknown)}")
    cfg.update(overrides or {})
    if model_name == "Transformer" and "d_model" in (overrides or {}) and "dim_ff" not in overrides:
        cfg["dim_ff"] = 2 * cfg["d_model"]      # keep TransformerRegressor's dim_ff = 2 * d_model convention
    cfg["model"] = model_name
    return cfg


def build_model(cfg: dict):
    """Instantiate the model, passing every config entry that is a constructor argument."""
    keys = _ctor_keys(cfg["model"])
    return _model_class(cfg["model"])(**{k: cfg[k] for k in keys if k in cfg})


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def lr_for_epoch(cfg, epoch: int) -> float:
    """PINN4SOH LR_Scheduler(iter_per_epoch=1): epoch 1 runs at warmup_lr, then the warm-up/cosine
    schedule entry (epoch-2) (the scheduler is stepped after every epoch)."""
    if epoch == 1:
        return cfg["warmup_lr"]
    w = cfg["warmup_epochs"]
    warm = np.linspace(cfg["warmup_lr"], cfg["lr"], w)
    n_decay = cfg["epochs"] - w
    cos = cfg["final_lr"] + 0.5 * (cfg["lr"] - cfg["final_lr"]) * (1 + np.cos(np.pi * np.arange(n_decay) / n_decay))
    sched = np.concatenate([warm, cos])
    return float(sched[min(epoch - 2, len(sched) - 1)])


# ----------------------------------------------------------------------------------------- metrics
def metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    err = y_pred - y_true
    mse = float(np.mean(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return dict(MAE=float(np.mean(np.abs(err))),
                MAPE=float(np.mean(np.abs(err) / np.maximum(np.abs(y_true), 1e-12))),
                MSE=mse, RMSE=math.sqrt(mse), R2=float(1 - np.sum(err ** 2) / ss_tot) if ss_tot > 0 else float("nan"))


@torch.no_grad()
def predict(model, x, batch=8192):
    model.eval()
    fn = model.predict if hasattr(model, "predict") else model
    return torch.cat([fn(x[s:s + batch]) for s in range(0, x.shape[0], batch)]).view(-1)


# ---------------------------------------------------------------------------------------- training
def _grad_norm(gs):
    return torch.sqrt(sum((g.detach() ** 2).sum() for g in gs if g is not None) + 1e-30)


def _assign(params, grads, scale=1.0):
    for p, g in zip(params, grads):
        if g is None:
            continue
        p.grad = g.detach() * scale if p.grad is None else p.grad + g.detach() * scale


def train_step(model, cfg, batch, opt):
    x1, x2, y1, y2 = batch
    n = x1.shape[0]
    kind = model.kind
    logs = {}
    opt.zero_grad(set_to_none=True)
    if kind == "mse":
        if cfg.get("pair_loss", True):   # both members of every pair (same samples as PINN / Ours)
            out = model(torch.cat([x1, x2]))
            loss = 0.5 * F.mse_loss(out[:n], y1) + 0.5 * F.mse_loss(out[n:], y2)
        else:                            # PINN4SOH main_comparision.py: x1 only
            loss = F.mse_loss(model(x1), y1)
        loss.backward()
        logs["loss"] = loss.item()
    elif kind == "pinn":                 # verbatim PINN4SOH (two forward passes)
        u1, f1 = model(x1)
        u2, f2 = model(x2)
        loss1 = 0.5 * F.mse_loss(u1, y1) + 0.5 * F.mse_loss(u2, y2)
        loss2 = 0.5 * F.mse_loss(f1, torch.zeros_like(f1)) + 0.5 * F.mse_loss(f2, torch.zeros_like(f2))
        loss3 = F.relu(torch.mul(u2 - u1, y1 - y2)).sum()
        loss = loss1 + cfg["alpha"] * loss2 + cfg["beta"] * loss3
        loss.backward()
        logs.update(loss=loss.item(), mse=loss1.item(), pde=loss2.item(), mono=loss3.item())
    else:  # ours / variants: one forward pass over [x1; x2] (no batch-coupled layers -> same as two passes)
        use_dagmm = model.dagmm is not None and cfg.get("lam", 0) > 0
        xx, yy = torch.cat([x1, x2]), torch.cat([y1, y2])
        o = model(xx, physics=True, dagmm=use_dagmm)
        S1, S2 = o["S"][:n], o["S"][n:]
        l_mse = F.mse_loss(o["S"], yy)                       # = 0.5 mse(x1) + 0.5 mse(x2)
        l_data = F.gaussian_nll_loss(o["S"], yy, o["var"]) if model.head == "nll" else l_mse
        l_phys = (o["f"] ** 2).mean()
        inc = F.relu(S2 - S1)                                # max(0, S_{i+1} - S_i)
        l_red = inc.sum() if cfg.get("reduced", "sum") == "sum" else inc.mean()
        l_soh = l_data + cfg["alpha"] * l_phys + cfg["beta"] * l_red
        logs.update(mse=l_mse.item(), phys=l_phys.item(), red=l_red.item(), soh=l_soh.item())
        if use_dagmm:
            # reconstruction target: the model's own (ic_study IC models reconstruct the IC part of the input), else
            # the full input (Ours)
            l_conf, parts = dagmm_loss(o["zg"], o["gamma"], o["x_hat"], o.get("x_target", xx), cfg["lambda_energy"],
                                       cfg["lambda_cov"],
                                       cfg.get("gmm_eps", 1e-6))
            logs.update(conf=l_conf.item(), **{f"conf_{k}": v for k, v in parts.items()})
            groups = model.param_groups()
            if cfg.get("gradnorm", True):
                # gradient normalisation on the shared encoder: rescale the Task-2 gradient so that its
                # norm is lam * ||grad of L_soh||  -> neither stream can dominate the shared parameters
                sh, soh_sp, conf_sp = groups["shared"], groups["soh"] + groups["physics"], groups["conf"]
                g1 = torch.autograd.grad(l_soh, sh + soh_sp, retain_graph=True, allow_unused=True)
                g2 = torch.autograd.grad(l_conf, sh + conf_sp, allow_unused=True)
                n1, n2 = _grad_norm(g1[:len(sh)]), _grad_norm(g2[:len(sh)])
                _assign(sh, g1[:len(sh)])
                _assign(sh, g2[:len(sh)], scale=float(cfg["lam"] * n1 / n2))
                _assign(soh_sp, g1[len(sh):])
                _assign(conf_sp, g2[len(sh):], scale=cfg["lam"])
                logs.update(gn_soh=n1.item(), gn_conf=n2.item(), gn_conf_head=_grad_norm(g2[len(sh):]).item())
            else:
                (l_soh + cfg["lam"] * l_conf).backward()
            if cfg.get("clip_conf", 0):
                torch.nn.utils.clip_grad_norm_(groups["conf"], cfg["clip_conf"])
            loss = l_soh + cfg["lam"] * l_conf
        else:
            l_soh.backward()
            loss = l_soh
        logs["loss"] = loss.item()
    if cfg.get("clip", 0):
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
    opt.step()
    return logs


def fit(model_name: str, setting: str, seed: int, device="cuda", overrides: dict | None = None,
        run_dir: str | None = None, verbose: bool = False, split: dict | None = None,
        return_model: bool = False):
    cfg = make_config(model_name, overrides)
    torch.set_num_threads(int(cfg.get("threads", 4)))
    set_seed(seed)
    if split is None:
        split = build_split(parse_setting(setting), normalization=cfg["normalization"])
    tr, va, te = (DeviceData(split[k], device) for k in ("train", "valid", "test"))
    model = build_model(cfg).to(device)
    groups = model.param_groups() if hasattr(model, "param_groups") else dict(main=list(model.parameters()))
    physics = groups.get("physics", [])
    main = [p for k, ps in groups.items() if k != "physics" for p in ps]
    pg = [dict(params=main, lr=cfg["warmup_lr"], weight_decay=cfg["weight_decay"])]
    if physics:
        pg.append(dict(params=physics, lr=cfg["lr_F"], weight_decay=cfg["weight_decay"]))
    opt = torch.optim.Adam(pg)
    gen = torch.Generator().manual_seed(seed)

    best = dict(val=float("inf"), epoch=0, state=None)
    hist = dict(val_mse=[], lr=[], train={})
    bad, t0 = 0, time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        opt.param_groups[0]["lr"] = lr_for_epoch(cfg, epoch)
        model.train()
        agg, nb = {}, 0
        try:
            for batch in tr.batches(cfg["batch_size"], shuffle=True, generator=gen):
                logs = train_step(model, cfg, batch, opt)
                for k, v in logs.items():
                    agg[k] = agg.get(k, 0.0) + v
                nb += 1
        except torch.linalg.LinAlgError as e:  # safety net: a linear-algebra failure can only come from NaN/inf
            hist["diverged_at"] = epoch
            hist["error"] = repr(e)[:300]
            break
        agg = {k: v / nb for k, v in agg.items()}
        val_mse = float(F.mse_loss(predict(model, va.x1), va.y1.view(-1)).item())
        if not math.isfinite(val_mse) or not math.isfinite(agg.get("loss", 0.0)):
            hist["diverged_at"] = epoch
            break
        hist["val_mse"].append(val_mse); hist["lr"].append(opt.param_groups[0]["lr"])
        for k, v in agg.items():
            hist["train"].setdefault(k, []).append(float(f"{v:.6g}"))
        if verbose and (epoch % 10 == 0 or epoch == 1):
            print(f"[{model_name}|{setting}|s{seed}] ep {epoch:3d} lr {opt.param_groups[0]['lr']:.5f} "
                  + " ".join(f"{k}={v:.3g}" for k, v in agg.items()) + f" | val_mse={val_mse:.3e}", flush=True)
        if val_mse < best["val"]:
            best.update(val=val_mse, epoch=epoch, state=copy.deepcopy(model.state_dict()))
            bad = 0
        elif not cfg.get("patience_after_warmup", True) or epoch > cfg["warmup_epochs"]:
            bad += 1
            if bad > cfg["early_stop"]:
                break
    train_time = time.time() - t0
    failed = best["state"] is None          # diverged before the first finite validation score
    if not failed:
        model.load_state_dict(best["state"])
    model.eval()

    y_true = te.y1.view(-1).cpu().numpy()
    y_pred = np.full_like(y_true, np.nan) if failed else predict(model, te.x1).cpu().numpy()
    res = dict(model=model_name, setting=setting, seed=seed, config=cfg, n_params=count_parameters(model),
               best_epoch=best["epoch"], epochs_run=len(hist["val_mse"]), best_val_mse=best["val"],
               train_time_s=train_time, n_train=tr.n, n_valid=va.n, n_test=te.n, failed=failed,
               train_batteries=split["train_batteries"], test_batteries=split["test_batteries"],
               test=metrics(y_true, y_pred), history=hist)
    # per-test-battery metrics
    names = split["test"].names
    per = {}
    for i, nm in enumerate(names):
        m = split["test"].battery == i
        if m.any():
            per[nm] = metrics(y_true[m], y_pred[m])
    res["per_battery"] = per
    extra = {}
    abs_err = np.abs(y_pred - y_true)
    if isinstance(model, MTLSOH) and model.dagmm is not None and not failed:
        model.fit_gmm(tr.x1, eps=cfg.get("gmm_eps", 1e-6))
        e_test = model.energy(te.x1).cpu().numpy()
        e_train = model.energy(tr.x1).cpu().numpy()
        e_valid = model.energy(va.x1).cpu().numpy()
        logn = math.log(tr.n)
        logb = math.log(2 * cfg["batch_size"])          # rows of [x1; x2] per training batch (paper: N = batch size)
        q95, q99 = (float(v) for v in np.quantile(e_train, [0.95, 0.99]))
        res["energy"] = dict(
            convention="dagmm: phi_k = N_k/N; the paper's omega_k = N_k gives E - log(N): N = n_fit (GMM estimated "
                       "on the training set, 'paper') or N = batch rows ('paper_batch'), see mtl.py",
            n_fit=tr.n, log_n_fit=logn, n_batch=2 * cfg["batch_size"], log_n_batch=logb,
            test_mean=float(np.mean(e_test)), test_median=float(np.median(e_test)),
            train_mean=float(np.mean(e_train)), valid_mean=float(np.mean(e_valid)),
            test_mean_paper=float(np.mean(e_test) - logn), train_mean_paper=float(np.mean(e_train) - logn),
            test_mean_paper_batch=float(np.mean(e_test) - logb), train_mean_paper_batch=float(np.mean(e_train) - logb),
            train_q95=q95, train_q99=q99,
            frac_test_above_train_q95=float(np.mean(e_test > q95)), frac_test_above_train_q99=float(np.mean(e_test > q99)),
            frac_test_above_minus8=dict(dagmm=float(np.mean(e_test > -8.0)), paper=float(np.mean(e_test - logn > -8.0)),
                                        paper_batch=float(np.mean(e_test - logb > -8.0))),
            spearman_abs_err=float(spearmanr(e_test, abs_err).correlation))
        res["dagmm"] = dict(train=model.dagmm_diagnostics(tr.x1), test=model.dagmm_diagnostics(te.x1))
        extra.update(energy_test=e_test, energy_train=e_train)
    if isinstance(model, MTLSOH) and model.head == "nll" and not failed:
        with torch.no_grad():
            _, var = model.predict_dist(te.x1)
        std = var.view(-1).sqrt().cpu().numpy()
        res["pred_std"] = dict(test_mean=float(np.mean(std)), spearman_abs_err=float(spearmanr(std, abs_err).correlation))
        extra.update(pred_std=std)
    if run_dir is not None:
        os.makedirs(run_dir, exist_ok=True)
        np.savez_compressed(os.path.join(run_dir, "pred.npz"), y_true=y_true, y_pred=y_pred,
                            battery=split["test"].battery, cycle=split["test"].cycle,
                            names=np.array(names), **extra)
        torch.save(model.state_dict(), os.path.join(run_dir, "model.pt"))
    if return_model:
        return res, model, split
    return res


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(tmp, path)
