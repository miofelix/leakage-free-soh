"""Registers the networks of the IC study in the reproduction's trainer (mtlsoh.train), and builds their input splits.

Model names (all trained with mtlsoh.train.fit, i.e. the reproduction's schedule, early stopping and metrics; "Ours" is
the reproduced PI-MTL, named as in its paper):
  ICReg-d          SRIC-Net: plain MSE regressor (no physics) on the IC curve (3.80-4.20 V) and its reference
                   difference (4 channels: conv stem, two residual conv blocks and attention pooling over the voltage
                   axis), the 16 statistics and their reference differences (second input branch) and t -> MLP
  ICPINN-d         SRIC-PINN: the ICReg-d inputs and conv encoder with Ours' physics loss (soft constraint on S_t - H,
                   alpha 0.7, monotonicity beta 1e-4; not PINN4SOH's loss) and the sin-MLP head of PINN4SOH
  ICReg-dh         SRIC-Net (reduced): ICReg-d with the 8 CV-phase statistics in the branch instead of the 16
                   statistics and their differences
  ICPINN-dh        SRIC-PINN (reduced): ICPINN-d on the ICReg-dh inputs
  Ours-d           Ours on [16 statistics, their reference differences, t] (33 inputs)
  PINN-d           PINN4SOH on the same 33 inputs
Reference difference ('d' inputs): x_k minus the running mean of the battery's first N_REF = 10 rows (its early-life
reference), divided by the standard deviation of the differences over the training rows
(per statistic; per channel for the curves, keeping the curve shape).  Training batteries (history: their whole record
is known) take as reference rows the first 10 rows that survive the 3-sigma filter of mtlsoh.data.  Test batteries
take them causally when CAUSAL_TEST is set (the default): at each row, from the rows recorded up to it, by the rule
causal_ref.REF_RULE ('online': the first 10 rows kept by the 3-sigma rule applied to the rows recorded so far;
causal_test_blocks), with curves filled forward only; the first row of Sim_satellite_battery-7/-8, recorded before
any curve, takes the mean training curve (and a zero curve difference).  CAUSAL_TEST = False reproduces the archived
inputs, in which the whole-life filter chose the reference rows of test batteries too and leading rows without a
curve took the next curve.  Hyper-parameters not searched by the dev screening are those selected for the base model (Ours: alpha 0.7,
beta 1e-4, lambda 0.01; PINN: alpha 0.35, beta 0.8, dropout 0).

Inputs ('inputs' config key, parts in this order, t always last):
  ic    the IC curve of config['window'] (2 channels x 32 points: Q, dQ/dV)    dic   its reference difference
  cv8   the 8 CV-phase statistics       dcv8  their reference differences
  f16   the 16 statistics               df16  their reference differences
Models without the key use the reproduction's 17 inputs.
"""
from __future__ import annotations

import inspect
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)

from mtlsoh import train  # noqa: E402
from mtlsoh.data import (PairSet, build_split, list_batteries, load_batteries_train_stats, load_battery,  # noqa: E402
                         make_pairs)
from mtlsoh.models import BASELINES, PINN4SOH  # noqa: E402
from mtlsoh.mtl import MTLSOH  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
import causal_ref  # noqa: E402
import icdata  # noqa: E402
from models_ic import L_IC, ICRegressor, SRICPINN  # noqa: E402

N_REF = 10
# test batteries' reference from their recorded rows (module docstring); environment overrides for the comparisons of
# paper/ref_rule_dev.py and paper/gbr_baselines.py --tag (worker processes read them at import; ic_study/causal_ref.py)
CAUSAL_TEST = causal_ref.CAUSAL_TEST
CAUSAL_TRAIN = causal_ref.CAUSAL_TRAIN      # sensitivity: training cells' reference by the same causal rule
REF_RULE = causal_ref.REF_RULE          # causal reference rule (causal_test_blocks); selected on dev cells (paper/ref_rule_dev.py)
CURVES, EXTRAS = ("ic", "dic"), ("cv8", "dcv8", "f16", "df16")
WIDTH = {"ic": 2 * L_IC, "dic": 2 * L_IC, "cv8": 8, "dcv8": 8, "f16": 16, "df16": 16}


def layout(inputs: str):
    """parts, number of curve channels, width of the statistics branch"""
    parts = inputs.split("+")
    assert parts == [p for p in CURVES + EXTRAS if p in parts], f"bad inputs '{inputs}' (order {CURVES + EXTRAS})"
    return parts, 2 * sum(p in CURVES for p in parts), sum(WIDTH[p] for p in parts if p in EXTRAS)


def input_width(inputs: str) -> int:
    _, n_ch, n_extra = layout(inputs)
    return L_IC * n_ch + n_extra + 1


PINN_LOSS = dict(alpha=0.7, beta=1e-4, reduced="sum", lam=0.01, lambda_energy=0.1, lambda_cov=0.005, gradnorm=True,
                 gmm_eps=1e-6, lr=5e-3, warmup_lr=1e-3, final_lr=1e-4)
PINN_BASE = dict(PINN_LOSS, window="w38", d=32, n_blocks=2, H_layers=3, H_hidden=60)
REG_BASE = dict(window="w38", d=32, n_blocks=2, lr=1e-2, warmup_lr=2e-3, final_lr=2e-4)


def ic_cfg(base, inputs="ic", **kw):
    _, n_ch, n_extra = layout(inputs)
    return dict(base, inputs=inputs, n_ch=n_ch, n_extra=n_extra, **kw)


def fixed_input_dim(base, dim: int, name: str):
    """Subclass of a reproduction model with another input width (the trainer never passes input_dim); keeps the
    base constructor's signature so that the trainer passes the same configuration keys."""
    sig = inspect.signature(base.__init__)

    def __init__(self, **kw):
        base.__init__(self, input_dim=dim, **kw)

    __init__.__signature__ = sig.replace(parameters=[p for k, p in sig.parameters.items() if k != "input_dim"])
    return type(name, (base,), {"__init__": __init__, "__doc__": f"{base.__name__} with {dim} inputs"})


OursD = fixed_input_dim(MTLSOH, input_width("f16+df16"), "OursD")
PINND = fixed_input_dim(PINN4SOH, input_width("f16+df16"), "PINND")
OURS_SEL = dict(train.MODEL_DEFAULTS["Ours"], lam=0.01, beta=1e-4, lr=5e-3, warmup_lr=1e-3, final_lr=1e-4)

MODELS = {
    "ICReg-d": (ICRegressor, ic_cfg(REG_BASE, "ic+dic+f16+df16")),
    "ICPINN-d": (SRICPINN, ic_cfg(PINN_BASE, "ic+dic+f16+df16")),
    "ICReg-dh": (ICRegressor, ic_cfg(REG_BASE, "ic+dic+cv8")),
    "ICPINN-dh": (SRICPINN, ic_cfg(PINN_BASE, "ic+dic+cv8")),
    "Ours-d": (OursD, dict(OURS_SEL, inputs="f16+df16")),
    "PINN-d": (PINND, dict(train.MODEL_DEFAULTS["PINN"], alpha=0.35, beta=0.8, dropout=0.0, lr=5e-2, warmup_lr=1e-2,
                           final_lr=1e-3, inputs="f16+df16")),
}


def register():
    for name, (cls, defaults) in MODELS.items():
        BASELINES[name] = cls                     # train._model_class looks models up here (MTLSOH otherwise)
        train.MODEL_DEFAULTS[name] = defaults
    train.MODELS[:] = list(train.MODEL_DEFAULTS)


def custom_inputs(model: str) -> str | None:
    return MODELS[model][1].get("inputs") if model in MODELS else None


# ------------------------------------------------------------------------------------------ input splits
def _causal_ref_delta(seq):
    """rows of one battery in cycle order minus the running mean of its first N_REF rows (causal within the given
    rows; the rows themselves are those kept by the whole-life 3-sigma filter)"""
    c = np.cumsum(seq[:N_REF], 0) / np.arange(1, min(N_REF, len(seq)) + 1)[:, None]
    return seq - c[np.minimum(np.arange(len(seq)), len(c) - 1)]


def pair_delta(x1, x2, ps: PairSet):
    """reference differences of the x1 and x2 rows of an ordered PairSet (x2 of a pair = x1 of the next pair of the
    same battery; the battery's row sequence is its x1 rows plus its last x2 row)"""
    d1, d2 = np.empty(x1.shape), np.empty(x2.shape)
    for b in np.unique(ps.battery):
        idx = np.where(ps.battery == b)[0]
        assert np.all(np.diff(idx) == 1) and np.all(np.diff(ps.cycle[idx]) > 0), "pairs must be ordered"
        d = _causal_ref_delta(np.concatenate([x1[idx], x2[idx[-1:]]], 0).astype(np.float64))
        d1[idx], d2[idx] = d[:-1], d[1:]
    return d1, d2


_REC: dict = {}


def _record(name: str, window: str, upto: int | None = None):
    """(finite CSV rows in record order, their 16 raw statistics, the raw curves of every CSV row filled forward only
    (NaN before the first measured curve), the first row with a measured curve) of one battery -- what a battery
    management system has seen by each row; with `upto`, only the CSV rows <= upto are known (a replay at the end of
    that charge, causal_ref.forward_curves; not cached)"""
    key = (name, window)
    if key not in _REC or upto is not None:
        import pandas as pd
        from mtlsoh.data import FEATURES
        path = {b["name"]: b["path"] for b in list_batteries()}[name]
        f = pd.read_csv(path)[FEATURES[:16]].replace([np.inf, -np.inf], np.nan)
        fin = f.notna().all(1).to_numpy(copy=True)
        if upto is not None:
            fin[upto + 1:] = False
        rows = np.where(fin)[0]
        cur, first = causal_ref.forward_curves(icdata._npz()[f"{name}|{window}"].astype(np.float64), upto)
        rec = (rows, f.values[rows].astype(np.float64), cur, first)
        if upto is not None:
            return rec
        _REC[key] = rec
    return _REC[key]


def _f16_affine(name: str, normalization: str, train_names) -> tuple:
    """(lo, hi) with which the protocol scales the 16 statistics of battery `name` (mtlsoh.data)"""
    import pandas as pd
    from mtlsoh.data import FEATURES, _read_filtered
    paths = {b["name"]: b["path"] for b in list_batteries()}
    if normalization == "train-stats":
        key = ("f16", tuple(train_names))
        if key not in _REC:
            f = pd.concat([_read_filtered(paths[n], label_filter=False)[FEATURES[:16]] for n in train_names])
            _REC[key] = (f.min().values.astype(np.float64), f.max().values.astype(np.float64))
        return _REC[key]
    f = _read_filtered(paths[name], label_filter=True)[FEATURES[:16]].astype(np.float64)
    return f.min().values, f.max().values


def _ic_affine(name: str, normalization: str, window: str, train_names) -> tuple:
    """(lo, hi) with which icdata.attach scales the curve of battery `name`"""
    if normalization == "train-stats":
        key = ("ic", window, tuple(train_names))
        if key not in _REC:
            tr = np.concatenate([icdata.raw_curves(n, window)[icdata.filtered_rows(n, normalization)]
                                 for n in train_names])
            _REC[key] = (tr.min(0), tr.max(0))
        return _REC[key]
    own = icdata.raw_curves(name, window)[icdata.filtered_rows(name, normalization)]
    return own.min(0), own.max(0)


def causal_test_blocks(b: dict, ps: PairSet, normalization: str, window: str, train_names, ic_mean=None,
                       kept_ref: bool = False, rule: str | None = None, upto: int | None = None) -> dict:
    """reference differences 'df16', 'dcv8', 'dic' (unscaled by the training SD) of the x1 and x2 rows of a test
    PairSet, each battery's reference built from what has been recorded by the row, by REF_RULE (or `rule`):
      'first10'  mean of the first N_REF recorded rows (finite statistics) up to the row
      'online'   mean of the first N_REF rows kept by the 3-sigma rule applied to the rows recorded up to the row
      'median'   element-wise median of the first N_REF recorded rows up to the row
    The curve reference uses the same rows from the first measured curve on (curves filled forward); a row recorded
    before any curve gets the mean training curve `ic_mean` in 'ic' and a zero curve difference.  kept_ref=True takes
    instead the first N_REF rows kept by the whole-life filter and the back-filled curve: the archived construction
    (used to check this function against pair_delta).  upto: replay with only the CSV rows <= upto of every test cell
    recorded (the end of that charge; _record); every returned block of a later row is NaN (tests/test_causality.py)."""
    rule = rule or REF_RULE
    assert upto is None or not kept_ref
    agg = (lambda a: causal_ref.aggregate("first10" if kept_ref else rule, a))  # noqa: E731
    out = {k: (np.empty(v[0].shape), np.empty(v[1].shape)) for k, v in b.items()}
    for k in b:
        out[k][0][:], out[k][1][:] = b[k]
    for bi, name in enumerate(ps.names):
        idx = np.where(ps.battery == bi)[0]
        if not len(idx):
            continue
        assert np.all(np.diff(idx) == 1) and np.all(np.diff(ps.cycle[idx]) > 0), "pairs must be ordered"
        kept = icdata.filtered_rows(name, normalization)
        nxt = dict(zip(kept[:-1], kept[1:]))
        c1 = ps.cycle[idx].astype(int)
        seq = np.concatenate([c1, [nxt[c1[-1]]]])            # the battery's rows: its x1 rows and its last x2 row
        rows, f16raw, cur, first_curve = _record(name, window, upto)
        known = np.ones(len(seq), bool) if upto is None else seq <= upto
        if kept_ref:
            first = kept[:N_REF]
            refs = {int(c): first[first <= c] for c in seq}
            cur, first_curve = icdata.raw_curves(name, window), 0
        else:
            refs = causal_ref.reference_rows(rule, name if upto is None else (name, upto), rows, f16raw, seq[known])
        if "df16" in b or "dcv8" in b:
            lo, hi = _f16_affine(name, normalization, train_names)
            fs = 2 * (f16raw - lo) / (hi - lo) - 1
            pos = {int(c): i for i, c in enumerate(rows)}
            d = np.full((len(seq), 16), np.nan)
            if known.any():
                ref = np.stack([agg(fs[[pos[int(r)] for r in refs[int(c)]]]) for c in seq[known]])
                d[known] = np.stack([fs[pos[int(c)]] for c in seq[known]]) - ref
            for key, sl in (("df16", slice(0, 16)), ("dcv8", slice(8, 16))):
                if key in b:
                    out[key][0][idx], out[key][1][idx] = d[:-1, sl], d[1:, sl]
        if "dic" in b or "ic" in b:
            lo, hi = _ic_affine(name, normalization, window, train_names)
            sc = _scale_curve(cur, lo, hi)
            before = seq < first_curve
            if "ic" in b and (before.any() or not known.all()):
                assert ic_mean is not None
                x = np.where(before[:, None], ic_mean[None, :], sc[seq])
                x[~known] = np.nan
                out["ic"][0][idx], out["ic"][1][idx] = x[:-1], x[1:]
            if "dic" in b:
                d = np.zeros((len(seq), sc.shape[1]))
                d[~known] = np.nan
                for j, c in enumerate(seq):
                    if not known[j]:
                        continue
                    r = refs[int(c)]
                    r = r[r >= first_curve]
                    if len(r) and not before[j]:
                        d[j] = sc[c] - agg(sc[r])
                out["dic"][0][idx], out["dic"][1][idx] = d[:-1], d[1:]
        if upto is not None:                  # rows not yet recorded: no input of any block
            for k in out:
                out[k][0][idx[~known[:-1]]] = np.nan
                out[k][1][idx[~known[1:]]] = np.nan
    return out


def _scale_curve(a, lo, hi):
    rng = hi - lo
    return np.where(rng > 0, 2 * (a - lo) / np.where(rng > 0, rng, 1) - 1, 0.0)


def _delta_scale(part, d):
    """std of the differences over the training rows: per channel (curves) or per statistic"""
    if part == "dic":
        s = np.repeat(d.reshape(len(d), -1, L_IC).std(axis=(0, 2)), L_IC)
    else:
        s = d.std(0)
    return np.where(s > 1e-8, s, 1.0)


def _rows_in(sub: PairSet, full: PairSet):
    key = lambda p: p.battery.astype(np.int64) * 1_000_000 + p.cycle.astype(np.int64)  # noqa: E731
    k_full, k_sub = key(full), key(sub)
    assert np.all(np.diff(k_full) > 0)
    pos = np.searchsorted(k_full, k_sub)
    assert np.all(k_full[pos] == k_sub)
    return pos


def build_input_split(setting: str, normalization: str, inputs: str, window: str = "w38", split: dict | None = None):
    """The reproduction's split of `setting` (or a given split, e.g. build_cv_split's) with the model inputs
    replaced by `inputs`; same pairs, labels and train/valid partition."""
    parts, n_ch, _ = layout(inputs)
    sp = split if split is not None else build_split(setting, normalization=normalization)
    ordered = ("train_all", "test")
    ics = icdata.attach({k: sp[k] for k in ordered + ("train_batteries",)}, window, normalization) if n_ch else {}
    blocks = {}
    for part in ordered:
        ps = sp[part]
        b = dict(cv8=(ps.x1[:, 8:16], ps.x2[:, 8:16]), f16=(ps.x1[:, :16], ps.x2[:, :16]))
        if n_ch:
            b["ic"] = ics[part]
        causal = (part == "test" and CAUSAL_TEST) or (part == "train_all" and CAUSAL_TRAIN)
        if causal and (n_ch or any(p in parts for p in ("dic", "dcv8", "df16"))):
            want = {k: b[k] for k in ("ic", "f16", "cv8") if k in b}
            want = dict(want, **{"d" + k: b[k] for k in ("ic", "f16", "cv8") if "d" + k in parts})
            ic_src = b if part == "train_all" else blocks["train_all"]
            ic_mean = ic_src["ic"][0].mean(0) if n_ch else None
            c = causal_test_blocks(want, ps, normalization, window, sp["train_batteries"], ic_mean)
            for k in c:
                b[k] = c[k]
            blocks[part] = b
            continue
        if "dic" in parts:
            b["dic"] = pair_delta(*b["ic"], ps)
        if "dcv8" in parts:
            b["dcv8"] = pair_delta(*b["cv8"], ps)
        if "df16" in parts:
            b["df16"] = pair_delta(*b["f16"], ps)
        blocks[part] = b
    for p in ("dic", "dcv8", "df16"):
        if p in parts:
            s = _delta_scale(p, blocks["train_all"][p][0])
            for part in ordered:
                blocks[part][p] = tuple(d / s for d in blocks[part][p])
    out = dict(sp)
    for part in ordered:
        ps = sp[part]
        x1, x2 = (np.concatenate([blocks[part][p][j] for p in parts] + [x[:, -1:]], 1).astype(np.float32)
                  for j, x in ((0, ps.x1), (1, ps.x2)))
        out[part] = PairSet(x1, x2, ps.y1, ps.y2, ps.battery, ps.cycle, ps.names)
    for part in ("train", "valid"):
        out[part] = out["train_all"].subset(_rows_in(sp[part], sp["train_all"]))
        assert np.array_equal(out[part].y1, sp[part].y1) and np.array_equal(out[part].x1[:, -1], sp[part].x1[:, -1])
    assert out["train"].x1.shape[1] == input_width(inputs)
    return out


# ------------------------------------------------------------------------- battery-level cross-validation
def cv_folds(K: int = 4, R: int = 3):
    """{(rep, fold): (train names, test names)}: per protocol, its batteries are randomly spread over K folds
    (all-dataset folds)"""
    from mtlsoh.data import BATCHES
    bats = list_batteries()
    out = {}
    for rep in range(R):
        rng = np.random.default_rng(rep)
        assign = {}
        for b in BATCHES:
            names = sorted(x["name"] for x in bats if x["batch"] == b)
            for pos, i in enumerate(rng.permutation(len(names))):
                assign[names[i]] = pos % K
        for f in range(K):
            out[(rep, f)] = ([n for n, k in assign.items() if k != f], [n for n, k in assign.items() if k == f])
    return out


def build_cv_split(setting: str, normalization: str, val_ratio: float = 0.2, split_seed: int = 420) -> dict:
    """setting 'cv:<rep>:<fold>': train on the other folds' batteries (random 20% of their cycle pairs for
    validation, as build_split), test on the fold's batteries"""
    _, rep, fold = setting.split(":")
    tr, te = cv_folds()[(int(rep), int(fold))]
    paths = {b["name"]: b["path"] for b in list_batteries()}
    if normalization == "train-stats":
        bats = load_batteries_train_stats([paths[n] for n in tr], [paths[n] for n in tr + te])
        ptr, pte = make_pairs([bats[paths[n]] for n in tr]), make_pairs([bats[paths[n]] for n in te])
    else:
        ptr = make_pairs([load_battery(paths[n], normalization) for n in tr])
        pte = make_pairs([load_battery(paths[n], normalization) for n in te])
    tr_idx, va_idx = train_test_split(np.arange(len(ptr)), test_size=val_ratio, random_state=split_seed)
    return dict(setting=setting, train=ptr.subset(tr_idx), valid=ptr.subset(va_idx), test=pte, train_all=ptr,
                train_batteries=tr, test_batteries=te)


def build_model_split(model: str, setting: str, normalization: str, window: str = "w38"):
    """split for one run, or None when the trainer's own build_split applies"""
    inputs = custom_inputs(model)
    base = build_cv_split(setting, normalization) if setting.startswith("cv:") else None
    if inputs is None:
        return base
    return build_input_split(setting, normalization, inputs, window, split=base)
