"""XJTU battery data pipeline.

The reproduced paper states that it follows the XJTU protocol of Wang et al. (2024b, PINN4SOH):
16 statistical features of the CC-voltage / CV-current charging segments + the cycle index.
This module replicates the PINN4SOH pre-processing *exactly* (dataloader/dataloader.py @ cc3cc50):

* append a ``cycle index`` column (0..n-1) as the 17th input feature;
* drop inf/NaN rows and every row that violates the 3-sigma rule in *any* column (per battery);
* SOH = capacity / 2.0 Ah (nominal capacity);
* per-battery min-max scaling of the 17 input columns to [-1, 1];
* samples are consecutive-cycle pairs (x_k, x_{k+1}) of the same battery (needed by the
  monotonicity / PDE terms);
* test batteries are the files whose name contains '4' or '8' (#4, #8 and, for 3C, #14);
* the training pairs are split 80/20 into train/validation with ``train_test_split(random_state=420)``.

Leakage inherited from this protocol (disclosed, kept for comparability with the paper, which follows it):
the min-max statistics and the 3-sigma filter of *every* battery -- test batteries included -- are computed over
its entire life.  The scaled cycle index is therefore t = 2k/(N_b - 1) - 1 with N_b the battery's final cycle
count, which is unknown at prediction time: t encodes the fraction of life consumed, and since all XJTU cells
were cycled from SOH ~0.96 to ~0.83 it nearly determines SOH (a training-free kNN on t alone matches or beats the
paper's best numbers, see experiments/reference_t_only.py).  The other 16 features are likewise scaled to each
battery's own end-of-life range, and the 3-sigma filter also looks at the capacity label (13 test rows are removed
on the label alone).  ``normalization="train-stats"`` is a leakage-free alternative (supplementary experiments).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

# canonical batch keys (PINN4SOH naming) and display names (paper naming)
BATCHES = ["2C", "3C", "R2.5", "R3", "RW", "satellite"]
DISPLAY = {"2C": "2C", "3C": "3C", "R2.5": "R2.5", "R3": "R3", "RW": "RW", "satellite": "Satellite"}
NOMINAL_CAPACITY = 2.0  # Ah
FEATURES = [
    "voltage mean", "voltage std", "voltage kurtosis", "voltage skewness", "CC Q", "CC charge time",
    "voltage slope", "voltage entropy", "current mean", "current std", "current kurtosis",
    "current skewness", "CV Q", "CV charge time", "current slope", "current entropy", "cycle index",
]
N_INPUT = len(FEATURES)  # 17 (16 features + normalised cycle index t, always the last column)

_FNAME = re.compile(r"^(?:Sim_)?(2C|3C|R2\.5|R3|RW|satellite)_battery-(\d+)\.csv$")

DEFAULT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "XJTU")


def canon_batch(name: str) -> str:
    """Accept '2C', 'satellite', 'Satellite', 'sat' ... and return the canonical batch key."""
    low = name.strip().lower()
    for b in BATCHES:
        if low == b.lower():
            return b
    if low in ("sat", "sim_satellite"):
        return "satellite"
    raise ValueError(f"unknown XJTU batch '{name}' (choose from {BATCHES})")


def list_batteries(root: str = DEFAULT_ROOT) -> list[dict]:
    out = []
    for f in sorted(os.listdir(root)):
        m = _FNAME.match(f)
        if m is None:
            continue
        out.append(dict(path=os.path.join(root, f), file=f, name=f[:-4], batch=m.group(1),
                        idx=int(m.group(2)), is_test=is_test_battery(f)))
    if not out:
        raise FileNotFoundError(f"no XJTU csv files found in {root}; run scripts/get_data.sh")
    return out


def is_test_battery(fname: str) -> bool:
    """PINN4SOH rule (main_XJTU.py): ``if '4' in file or '8' in file`` -> test battery."""
    base = os.path.basename(fname)
    return ("4" in base) or ("8" in base)


def _three_sigma_drop(df: pd.DataFrame, exclude=()) -> pd.DataFrame:
    df = df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    out_index = set()
    for col in df.columns:
        if col in exclude:
            continue
        s = df[col]
        rule = (s.mean() - 3 * s.std() > s) | (s.mean() + 3 * s.std() < s)
        out_index.update(np.arange(s.shape[0])[rule.values].tolist())
    return df.drop(sorted(out_index), axis=0).reset_index(drop=True)


def _read_filtered(path: str, label_filter: bool = True) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.insert(df.shape[1] - 1, "cycle index", np.arange(df.shape[0]))
    return _three_sigma_drop(df, exclude=() if label_filter else ("capacity",))


@dataclass
class Battery:
    name: str
    batch: str
    x: np.ndarray          # (n, 17) min-max scaled inputs, last column = scaled cycle index
    soh: np.ndarray        # (n,)
    cycle: np.ndarray      # (n,) raw cycle index (after outlier removal)


_CACHE: dict = {}


def load_battery(path: str, normalization: str = "min-max") -> Battery:
    key = (os.path.abspath(path), normalization)
    if key in _CACHE:
        return _CACHE[key]
    df = _read_filtered(path, label_filter=True)
    soh = (df["capacity"].values / NOMINAL_CAPACITY).astype(np.float64)
    f = df.iloc[:, :-1].astype(np.float64)
    assert list(f.columns) == FEATURES, list(f.columns)
    raw_cycle = f["cycle index"].values.copy()
    if normalization == "min-max":
        f = 2 * (f - f.min()) / (f.max() - f.min()) - 1
    elif normalization == "z-score":
        f = (f - f.mean()) / f.std()
    else:
        raise ValueError(normalization)
    x = f.values
    if not np.isfinite(x).all():
        raise ValueError(f"non-finite features after scaling in {path}")
    m = _FNAME.match(os.path.basename(path))
    bat = Battery(name=os.path.basename(path)[:-4], batch=m.group(1) if m else "?", x=x, soh=soh,
                  cycle=raw_cycle)
    _CACHE[key] = bat
    return bat


def load_batteries_train_stats(train_paths: list, all_paths: list) -> dict:
    """Leakage-free alternative to the PINN4SOH per-battery scaling (supplementary experiments).

    PINN4SOH min-max scales every battery -- including the test batteries -- with statistics of its own
    *entire* life, so the scaled cycle index equals the fraction of life consumed (2k/(N-1)-1) and the other
    features are scaled to the battery's own end-of-life range; the 3-sigma filter also uses capacity labels.
    Here: per-feature min/max from the training batteries only, the cycle index divided by the longest
    training life (t = 2k/K_max - 1), and the per-battery 3-sigma filter applied to the features only."""
    raw = {p: _read_filtered(p, label_filter=False) for p in set(all_paths) | set(train_paths)}
    f_tr = pd.concat([raw[p].iloc[:, :-1] for p in train_paths]).astype(np.float64)
    fmin, fmax = f_tr.min(), f_tr.max()
    fmin["cycle index"] = 0.0
    fmax["cycle index"] = float(f_tr["cycle index"].max())
    out = {}
    for p in all_paths:
        df = raw[p]
        f = df.iloc[:, :-1].astype(np.float64)
        x = (2 * (f - fmin) / (fmax - fmin) - 1).values
        m = _FNAME.match(os.path.basename(p))
        out[p] = Battery(name=os.path.basename(p)[:-4], batch=m.group(1) if m else "?", x=x,
                         soh=(df["capacity"].values / NOMINAL_CAPACITY).astype(np.float64),
                         cycle=f["cycle index"].values.copy())
    return out


@dataclass
class PairSet:
    """Consecutive-cycle pairs. ``x1/y1`` = cycle k, ``x2/y2`` = cycle k+1 of the same battery."""
    x1: np.ndarray
    x2: np.ndarray
    y1: np.ndarray
    y2: np.ndarray
    battery: np.ndarray      # (n,) index into ``names``
    cycle: np.ndarray        # (n,) raw cycle index of x1
    names: list = field(default_factory=list)

    def __len__(self):
        return len(self.y1)

    def subset(self, idx):
        idx = np.asarray(idx)
        return PairSet(self.x1[idx], self.x2[idx], self.y1[idx], self.y2[idx], self.battery[idx],
                       self.cycle[idx], self.names)


def make_pairs(batteries: list[Battery]) -> PairSet:
    X1, X2, Y1, Y2, B, C = [], [], [], [], [], []
    names = []
    for i, b in enumerate(batteries):
        names.append(b.name)
        X1.append(b.x[:-1]); X2.append(b.x[1:])
        Y1.append(b.soh[:-1]); Y2.append(b.soh[1:])
        B.append(np.full(len(b.soh) - 1, i)); C.append(b.cycle[:-1])
    cat = lambda a: np.concatenate(a, 0)
    return PairSet(cat(X1).astype(np.float32), cat(X2).astype(np.float32),
                   cat(Y1).astype(np.float32), cat(Y2).astype(np.float32), cat(B), cat(C), names)


@dataclass
class Setting:
    """Which batteries are used for training (train+valid) and testing."""
    name: str
    train_batches: list
    test_batches: list
    train_split: str = "train"   # 'train' = non-test batteries of the train batches, 'all' = all
    test_split: str = "test"     # 'test' = test batteries (#4/#8/#14) of the test batches, 'all' = all
    dev: bool = False            # hyper-parameter selection: never touches the test batteries


def is_dev_battery(idx: int) -> bool:
    """Battery-level development split used only for hyper-parameter selection: among the *training*
    batteries, #3, #7 (and #13 for 3C) are held out as dev-test batteries (mirrors the '4'/'8' test rule)."""
    return idx % 10 in (3, 7)


def parse_setting(spec: str) -> Setting:
    """Setting strings:

    ``single:R3``          train on R3 training batteries, test on R3 test batteries (Table 1)
    ``all``                train on all training batteries, test on all test batteries (Tables 3/4)
    ``pair:2C+3C``         train on 2C+3C training batteries, test on the test batteries of the other
                           four protocols (Table 2; paper text: "trained on 3C ... and Satellite", "When RW
                           dataset is included in training"; the test set is an assumption)
    ``cross:2C>3C``        train on 2C training batteries, test on 3C test batteries (supplementary
                           one-way transfer)
    ``dev:<setting>``      hyper-parameter selection variant of any setting: train on the training
                           batteries minus #3/#7/#13, evaluate on those dev batteries (test batteries unused)
    """
    spec = spec.strip()
    if spec.startswith("dev:"):
        s = parse_setting(spec[4:])
        s.name, s.dev = spec, True
        return s
    if spec == "all":
        return Setting("all", list(BATCHES), list(BATCHES))
    kind, _, arg = spec.partition(":")
    if kind == "single":
        b = canon_batch(arg)
        return Setting(spec, [b], [b])
    if kind == "cross":
        a, b = arg.split(">")
        return Setting(spec, [canon_batch(a)], [canon_batch(b)])
    if kind == "pair":
        a, b = (canon_batch(s) for s in arg.split("+"))
        rest = [x for x in BATCHES if x not in (a, b)]
        return Setting(spec, [a, b], rest)
    raise ValueError(f"bad setting '{spec}'")


def build_split(setting: Setting | str, root: str = DEFAULT_ROOT, val_ratio: float = 0.2,
                split_seed: int = 420, normalization: str = "min-max") -> dict:
    if isinstance(setting, str):
        setting = parse_setting(setting)
    allb = list_batteries(root)

    def pick(batches, which):
        sel = [b for b in allb if b["batch"] in batches]
        if setting.dev:  # dev mode: test batteries are never used; dev batteries play the test role
            sel = [b for b in sel if not b["is_test"]]
            return [b for b in sel if is_dev_battery(b["idx"]) == (which == "test")]
        if which == "train":
            sel = [b for b in sel if not b["is_test"]]
        elif which == "test":
            sel = [b for b in sel if b["is_test"]]
        return sel

    tr_info, te_info = pick(setting.train_batches, setting.train_split), pick(setting.test_batches,
                                                                             setting.test_split)
    if normalization == "train-stats":
        bats = load_batteries_train_stats([b["path"] for b in tr_info], [b["path"] for b in tr_info + te_info])
        train_pairs = make_pairs([bats[b["path"]] for b in tr_info])
        test_pairs = make_pairs([bats[b["path"]] for b in te_info])
    else:
        train_pairs = make_pairs([load_battery(b["path"], normalization) for b in tr_info])
        test_pairs = make_pairs([load_battery(b["path"], normalization) for b in te_info])
    idx = np.arange(len(train_pairs))
    tr_idx, va_idx = train_test_split(idx, test_size=val_ratio, random_state=split_seed)
    return dict(setting=setting, train=train_pairs.subset(tr_idx), valid=train_pairs.subset(va_idx),
                test=test_pairs, train_all=train_pairs,
                train_batteries=[b["name"] for b in tr_info], test_batteries=[b["name"] for b in te_info])


class DeviceData:
    """A PairSet as tensors on one device, with a cheap shuffled mini-batch iterator."""

    def __init__(self, pairs: PairSet, device):
        t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
        self.x1, self.x2 = t(pairs.x1), t(pairs.x2)
        self.y1, self.y2 = t(pairs.y1).view(-1, 1), t(pairs.y2).view(-1, 1)
        self.n = len(pairs)
        self.device = device

    def batches(self, batch_size: int, shuffle: bool, generator: torch.Generator | None = None):
        if shuffle:
            perm = torch.randperm(self.n, generator=generator, device="cpu").to(self.device)
        else:
            perm = torch.arange(self.n, device=self.device)
        for s in range(0, self.n, batch_size):
            i = perm[s:s + batch_size]
            yield self.x1[i], self.x2[i], self.y1[i], self.y2[i]
