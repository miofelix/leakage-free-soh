"""Experiment plans (lists of jobs) of the reproduced models: the fixed split (all-dataset and single-protocol
training) and the cross-protocol pairs, and the hyper-parameter search.  ``python experiments/launch.py --plan <name>
...`` runs a plan."""
from __future__ import annotations

import functools
import itertools
import json
import math
import os
import sys

BATCHES = ["2C", "3C", "R2.5", "R3", "RW", "satellite"]
BASELINE_MODELS = ["LSTM", "MLP", "CNN", "Transformer", "PINN"]
MAIN_MODELS = ["Ours"] + BASELINE_MODELS
SEEDS = list(range(10))  # the paper reports mean +- std over 10 runs

# Table 2 rows: the 15 unordered pairs of protocols in table order (row 1 = 2C/3C, row 9 = 3C/Satellite;
# identified from the paper text).
PAIRS = list(itertools.combinations(BATCHES, 2))

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
SELECTED = {"main": os.path.join(RESULTS, "selected_configs.json"),        # PINN4SOH (per-battery) scaling
            "lf": os.path.join(RESULTS, "selected_configs_lf.json")}       # leakage-free scaling
LF = dict(normalization="train-stats")


def selected_entry(model, which="main"):
    """The dev-split selection for ``model`` (ablation variants of Ours inherit Ours'), checked to be usable: a valid
    configuration, no unresolved grid edge, made on the current grid (fingerprint of every planned configuration)."""
    path = SELECTED[which]
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} missing: run the hyper-parameter search and select_hp.py first")
    sel = json.load(open(path))
    base = "Ours" if model.startswith("Ours") else model
    entry = sel[base]
    if "no valid configuration" in entry.get("edge_warnings", []):
        raise RuntimeError(f"{path}: no valid configuration was found for {base}; fix the search before using it")
    if entry.get("open_edges"):
        raise RuntimeError(f"{path}: {base} was selected at an extendable grid edge {entry['open_edges']}: extend the "
                           "grid (plans.EXTRA) or accept the edge (plans.ACCEPTED_EDGES) and re-run select_hp.py")
    exp = "hp" if which == "main" else "hp_lf"
    if entry.get("grid_sha") != grid_sha(exp, base):
        raise RuntimeError(f"{path}: {base} was selected on a different {exp} grid, edge rule or model defaults; "
                           "finish the search and re-run select_hp.py")
    if entry.get("complete_grid") is not True:
        if os.environ.get("SOH_ALLOW_PARTIAL_SELECTION") != "1":
            raise RuntimeError(f"{path}: {base} was selected from a partial grid ({entry.get('n_missing_runs')} runs "
                               "missing); finish the search, or set SOH_ALLOW_PARTIAL_SELECTION=1 to use it anyway")
        print(f"WARNING: {path}: {base} was selected from a partial grid ({entry.get('n_missing_runs')} runs missing)")
    return entry


def selected_overrides(model, which="main"):
    """Config overrides chosen on the dev split for ``model`` (see selected_entry)."""
    return dict(selected_entry(model, which)["overrides"])


def _jobs(exp, models, settings, seeds=SEEDS, overrides=None, which="main", extra=None):
    """overrides=None -> each model uses its dev-selected configuration; ``extra`` is added on top."""
    jobs = []
    for m in models:
        ov = dict(selected_overrides(m, which) if overrides is None else overrides)
        ov.update(extra or {})
        jobs += [dict(exp=exp, model=m, setting=s, seed=k, overrides=ov) for s in settings for k in seeds]
    return jobs


SINGLE = [f"single:{b}" for b in BATCHES]


def table1():  # single-dataset training
    return _jobs("table1", MAIN_MODELS, SINGLE)


def table2():  # cross-dataset: train on protocols A+B (training batteries) -> test on the four unseen protocols
    # (paper text: "trained on 3C ... and Satellite", "When RW dataset is included in training"); the test
    # set = test batteries #4/#8(/#14) of the four unseen protocols [assumption, Appendix E unavailable]
    return _jobs("table2", MAIN_MODELS, [f"pair:{a}+{b}" for a, b in PAIRS])


def table3():  # all-dataset training
    return _jobs("table3", MAIN_MODELS, ["all"])


def table1_lf():  # leakage-free normalisation (train-battery statistics), single-dataset
    return _jobs("table1_lf", MAIN_MODELS, SINGLE, which="lf", extra=LF)


def table3_lf():  # leakage-free normalisation, all-dataset
    return _jobs("table3_lf", MAIN_MODELS, ["all"], which="lf", extra=LF)


PLANS = dict(table1=table1, table2=table2, table3=table3, table1_lf=table1_lf, table3_lf=table3_lf)


# ---------------------------------------------------------------- hyper-parameter selection (dev split)
# The paper's Appendix E (hyper-parameters) is unavailable.  Every model is selected on the same battery-level
# dev split (training batteries #3/#7/#13 held out; the test batteries #4/#8/#14 are never used), with the same
# seeds, the same criterion (mean dev MAPE over the 7 dev settings) and the same base grid: the shared learning-
# rate grid x a 3x3 grid over two model-specific knobs (63 configurations), x 2 dropout variants for the two
# physics-informed models (DROPOUT_VARIANTS).  The physics-informed models tune their loss weights (Ours: lambda
# and beta, PINN: alpha and beta); the plain-MSE baselines tune capacity and regularisation.  A grid is extended
# (one step beyond the edge, full product with the other axes) for a model whose optimum lies on an extendable
# edge, until the optimum is interior or at a declared limit (EXTRA, WEIGHT_LIMITS; select_hp.py refuses to write
# a selection at an extendable edge).  The per-model budgets therefore differ; hp_selection.md lists them.
DEV_SETTINGS = [f"dev:{s}" for s in SINGLE] + ["dev:all"]
HP_SEEDS = [0, 1, 2]
LRS = [1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 1e-1]
EXTRA: dict = {           # model -> {knob: [extra values]}; knob "lr" extends the learning-rate axis
    # round 1 (stage-2 results): CNN optimum at lr = 0.1 (top) and width = 0.5 (bottom), MLP at hidden_dim = 30
    # (bottom), PINN at alpha = 0.35 (bottom)
    # round 2 (round-1 results): CNN at lr = 0.2 (top); MLP at lr = 0.1 (top) and hidden_dim = 15 (bottom); Ours
    # (re-run without dropout) at lam = 0.1 and beta = 1e-4 (both bottom).  PINN's optimum stayed at alpha = 0.35.
    # round 3 (round-2 results): CNN at lr = 0.5 (top); Ours at lam = 0.03 (bottom).  MLP's optimum is now interior
    # (lr 0.1, hidden_dim 15), Ours' beta too (1e-4).
    # round 4: dropout became a grid axis of PINN and Ours (DROPOUT_VARIANTS); the PINN without dropout had its
    # optimum at beta = 0.8 (top) in preliminary CPU runs -> beta = 3.2 for both PINN variants.
    "CNN": {"lr": [0.2, 0.5, 1.0], "width": [0.25]},
    "MLP": {"lr": [0.2], "hidden_dim": [8, 15]},
    "PINN": {"alpha": [0.175], "beta": [3.2]},
    "Ours": {"lam": [0.01, 0.03], "beta": [1e-5]},
}
EXTRA_LF_LRS: dict = {}   # model -> extra learning rates of the leakage-free re-selection (hp_lf) only
SECONDARY = {
    "Ours": [("lam", [0.1, 0.3, 1.0]), ("beta", [1e-4, 1e-3, 1e-2])],
    "PINN": [("alpha", [0.35, 0.7, 1.4]), ("beta", [0.05, 0.2, 0.8])],
    "MLP": [("hidden_dim", [30, 60, 120]), ("dropout", [0.0, 0.2, 0.4])],   # encoder dropout; predictor keeps 0.2
    "CNN": [("width", [0.5, 1.0, 2.0]), ("weight_decay", [0.0, 1e-5, 1e-4])],
    "LSTM": [("hidden", [16, 32, 64]), ("dropout", [0.0, 0.1, 0.3])],
    "Transformer": [("d_model", [16, 32, 64]), ("dropout", [0.0, 0.1, 0.3])],
}
# Dropout of the two physics-informed models is a third, binary axis of their grids (decided on the dev split by the
# same rule; the other baselines tune dropout as one of their two knobs, the CNN has none).  Suffix '' = the model
# default: Ours without dropout, PINN with PINN4SOH's dropout 0.2.  '_dropon' = Ours with its first version's dropout
# (copied from PINN4SOH's Solution_u: encoder FFN 0.1, predictor 0.2 + 0.2, H 0.2); '_dropoff' = PINN without
# dropout (Solution_u and F).
DROPOUT_VARIANTS = {
    "Ours": {"": {}, "_dropon": dict(enc_dropout=0.1, pred_dropout=0.2, H_dropout=0.2)},
    "PINN": {"": {}, "_dropoff": dict(dropout=0.0)},
}
NATURAL_BOUNDS = {("dropout", 0.0), ("weight_decay", 0.0)}   # lower grid edges that cannot be extended
# Feasible range and granularity of the capacity / regularisation knobs: an extension is clipped into the range and
# rounded to the granularity; an optimum whose extension cannot move is at a natural bound (e.g. dropout 0.8, CNN
# width 0.125: narrower CNNs do not build).  d_model stays divisible by the Transformer's nhead = 4.
KNOB_RANGE = {"dropout": (0.0, 0.8), "weight_decay": (0.0, None), "width": (0.125, None), "hidden_dim": (2, None),
              "hidden": (4, None), "d_model": (4, None)}
INTEGER_STEP = {"hidden_dim": 1, "hidden": 1, "d_model": 4}
# Loss weights are extended at most one decade beyond their base grid, in both directions (the upper limits only make
# the rule terminate; none binds); the last step is clipped to the limit and run, an optimum at the limit is final.
# Declared during round 3 (lambda = 0.01 running), before the round-3 optimum was known; Ours' lower limits equal
# its lowest planned values.
# Smaller weights switch the term off in effect (lambda -> 0 is the w/o-Task2 ablation; alpha, beta -> 0 drop a term
# of the loss).
WEIGHT_LIMITS = {("Ours", "lam"): (0.01, 10.0), ("Ours", "beta"): (1e-5, 0.1),
                 ("PINN", "alpha"): (0.035, 14.0), ("PINN", "beta"): (0.005, 8.0)}
ACCEPTED_EDGES: dict = {}   # (model, knob) -> value: an open edge accepted after inspection (reported, not extended)
EDGE_RULE = "v2"            # bump when edge_status changes (part of the grid fingerprint)


def lr_sched(base):
    """PINN4SOH warm-up/cosine schedule rescaled to a base lr (defaults: 2e-3 -> 1e-2 -> 2e-4)."""
    return dict(lr=base, warmup_lr=base / 5, final_lr=base / 50)


def _fmt(v):
    return f"{v:g}"


def model_lrs(model):
    return sorted(LRS + EXTRA.get(model, {}).get("lr", []))


def knob_values(model):
    """{knob: sorted values} of the two model-specific knobs (base grid + EXTRA)."""
    ext = EXTRA.get(model, {})
    return {k: sorted(vs + ext.get(k, [])) for k, vs in SECONDARY[model]}


def edge_status(model, knob, value, values):
    """(status, next value) of a selected knob value: '' (interior); 'natural bound', 'declared limit' or 'accepted'
    (final edges); or 'edge' = extend the grid by the next value (one geometric step of the grid, clipped to the
    declared limit of a loss weight and to the knob's feasible range, rounded for integer knobs)."""
    vals = sorted(values)
    if len(vals) < 2 or value not in (vals[0], vals[-1]):
        return "", None
    if (model, knob) in ACCEPTED_EDGES and math.isclose(ACCEPTED_EDGES[(model, knob)], value):
        return "accepted", None
    low = value == vals[0]
    if low and (knob, value) in NATURAL_BOUNDS:
        return "natural bound", None
    nxt = value * value / (vals[1] if low else vals[-2])
    lim = WEIGHT_LIMITS.get((model, knob))
    if lim is not None:
        lo, hi = lim
        if (low and value <= lo * (1 + 1e-9)) or (not low and value >= hi * (1 - 1e-9)):
            return "declared limit", None
        nxt = max(nxt, lo) if low else min(nxt, hi)
    lo, hi = KNOB_RANGE.get(knob, (None, None))
    step = INTEGER_STEP.get(knob)
    if step:
        nxt = (math.floor(nxt / step) if low else math.ceil(nxt / step)) * step
    if lo is not None:
        nxt = max(nxt, lo)
    if hi is not None:
        nxt = min(nxt, hi)
    if (low and nxt >= value * (1 - 1e-9)) or (not low and nxt <= value * (1 + 1e-9)):
        return "natural bound", None
    return "edge", (int(nxt) if step else float(f"{nxt:.3g}"))


def hp_grid(model, lrs=None):
    """[(tag, overrides)] for one model: learning rate x the two model-specific knobs (x dropout variant)."""
    (k1, v1s), (k2, v2s) = knob_values(model).items()
    grid = []
    for suffix, var in DROPOUT_VARIANTS.get(model, {"": {}}).items():
        for lr in (lrs if lrs is not None else model_lrs(model)):
            for v1 in v1s:
                for v2 in v2s:
                    ov = dict(lr_sched(lr), **{k1: v1, k2: v2}, **var)
                    if model == "Transformer":
                        ov["dim_ff"] = 2 * v1
                    grid.append((f"lr{_fmt(lr)}_{k1}{_fmt(v1)}_{k2}{_fmt(v2)}{suffix}", ov))
    return grid


def base_grid_tags(model):
    """tags of a model's base grid (LRS x the 3 x 3 SECONDARY values, default dropout variant): the part of the
    search every model has (63 configurations), used for select_hp.py's equal-budget check."""
    (k1, v1s), (k2, v2s) = SECONDARY[model]
    return {f"lr{_fmt(lr)}_{k1}{_fmt(v1)}_{k2}{_fmt(v2)}" for lr in LRS for v1 in v1s for v2 in v2s}


def _hp(exp, models, grid_fn, extra=None):
    jobs = []
    for m in models:
        for tag, ov in grid_fn(m):
            ov = dict(ov, **(extra or {}))
            jobs += [dict(j, tag=tag, save_preds=False) for j in _jobs(exp, [m], DEV_SETTINGS, HP_SEEDS, ov)]
    return jobs


def hp_baselines():
    return _hp("hp", BASELINE_MODELS, hp_grid)


def hp_ours():
    return _hp("hp", ["Ours"], hp_grid)


def hp_lf():
    """Leakage-free scaling: re-select the learning rate only (every other override fixed at the main selection)."""
    def grid(m):
        e = selected_entry(m, "main")
        fixed = {k: v for k, v in e["overrides"].items() if k not in ("lr", "warmup_lr", "final_lr")}
        rest = e["tag"].split("_", 1)[1]                      # main tag without its "lr<value>" prefix
        return [(f"lr{_fmt(lr)}_{rest}", dict(lr_sched(lr), **fixed))
                for lr in sorted(model_lrs(m) + EXTRA_LF_LRS.get(m, []))]
    return _hp("hp_lf", MAIN_MODELS, grid, extra=LF)


PLANS.update(hp_baselines=hp_baselines, hp_ours=hp_ours, hp_lf=hp_lf)


def hp_tag_overrides(exp, model):
    """tag -> overrides of the search plan that produced ``exp`` results (used by select_hp.py)."""
    jobs = {"hp": lambda: _hp("hp", [model], hp_grid), "hp_lf": lambda: hp_lf_model(model)}[exp]()
    return {j["tag"]: j["overrides"] for j in jobs if j["model"] == model}


def hp_lf_model(model):
    return [j for j in hp_lf() if j["model"] == model] if model in MAIN_MODELS else []


@functools.lru_cache(maxsize=None)
def grid_sha(exp, model):
    """Fingerprint of a model's planned search: every planned configuration (full config incl. model defaults,
    without 'threads'), the dev settings, the seeds and the edge rule's parameters.  A selection is only usable on
    the grid (and under the rule) it was made on.  Cached per process: callers must not edit EXTRA & co. after use."""
    import hashlib
    from mtlsoh.train import make_config
    cfgs = {t: {k: v for k, v in make_config(model, ov).items() if k != "threads"}
            for t, ov in hp_tag_overrides(exp, model).items()}
    rule = dict(version=EDGE_RULE, natural=sorted(NATURAL_BOUNDS), ranges=KNOB_RANGE, steps=INTEGER_STEP,
                limits={k: v for (m, k), v in WEIGHT_LIMITS.items() if m == model},
                accepted={k: v for (m, k), v in ACCEPTED_EDGES.items() if m == model})
    blob = json.dumps([cfgs, DEV_SETTINGS, HP_SEEDS, rule], sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()
