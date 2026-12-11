"""The external dataset (TJU) for the validation of SRIC-GBR: batteries, the two protocols, inputs and splits.

Everything mirrors the XJTU pipeline (mtlsoh.data, ic_study/icdata.py, ic_study/registry.py) with the dataset's own
nominal capacity; ext_study/PROTOCOL.md declares the choices.

Batteries: PINN4SOH's feature CSVs (external/PINN4SOH/data/TJU data/), 16 charge statistics + capacity per kept
cycle: 130 cells in three batches (NCA 66, NCM 55, NCM+NCA 9; nominal 3.5 / 3.5 / 2.5 Ah); the condition of a cell
(temperature, charge and discharge rate) is the file prefix before '-#'.
Fixed split (PINN4SOH, main_TJU.py): per batch, the cells at 1-based positions i of the sorted file list whose last
digit is 5 or 9 (NCA, NCM+NCA) or 4 or 8 (NCM) are test cells.  Dev cells (selection of the networks' learning rate):
training cells whose position ends in 3 or 7.
Protocols: 'pp' = PINN4SOH's per-battery whole-life min-max scaling of the 17 inputs (3-sigma filter on all columns),
'lf' = the leakage-free scaling with the training batteries' minimum and maximum, t = 2k/K_max - 1 (3-sigma filter on
the features only).  A column that is constant over the rows used for scaling maps to 0 (the XJTU data have none).
Inputs: 'F17' = the 17 scaled inputs; SRIC parts as in ic_study/registry.py ('ic' = IC curve on 3.80-4.20 V, 2 x 32,
scaled element-wise like the statistics; 'f16' = the 16 statistics; 'd' = reference difference to the running mean of
the battery's first 10 kept rows, divided by the training standard deviation of the differences), t always last.
Test cells' reference: as on XJTU (ic_study/registry.py), training cells keep the reference of their first 10 kept
rows (history) and test cells take it causally from their recorded rows with the rule selected on the XJTU dev cells
(ic_study/causal_ref.py, 'online'), curves filled forward only; SRIC_CAUSAL_TEST=0 gives the earlier, non-causal
reference (the rows kept by the whole-record filter).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "ic_study"))
from mtlsoh.data import FEATURES, Battery, PairSet, _three_sigma_drop, make_pairs  # noqa: E402
import causal_ref  # noqa: E402

PINN_DATA = os.path.join(ROOT, "external", "PINN4SOH", "data")
IC_NPZ = os.path.join(ROOT, "data", "raw", "derived", "ext_ic_curves.npz")
TJU_DIRS = {"NCA": "Dataset_1_NCA_battery", "NCM": "Dataset_2_NCM_battery", "NCMNCA": "Dataset_3_NCM_NCA_battery"}
TJU_NOMINAL = {"NCA": 3.5, "NCM": 3.5, "NCMNCA": 2.5}
TJU_TEST_DIGITS = {"NCA": (5, 9), "NCM": (4, 8), "NCMNCA": (5, 9)}
DEV_DIGITS = (3, 7)
GROUPS = ["TJU-NCA", "TJU-NCM", "TJU-NCMNCA"]       # evaluation groups (fixed split, CV, transfer)
N_REF, L_IC, K_FOLDS = 10, 32, 4
INPUTS = {"F17": None, "SRIC": "ic+dic+f16+df16", "SRICnoref": "ic+f16", "SRICstat": "f16+df16"}
WIDTH = {"ic": 2 * L_IC, "dic": 2 * L_IC, "f16": 16, "df16": 16}


# --------------------------------------------------------------------------------------------- batteries
def list_batteries() -> list[dict]:
    out = []
    for short, d in TJU_DIRS.items():
        files = sorted(f for f in os.listdir(os.path.join(PINN_DATA, "TJU data", d)) if f.endswith(".csv"))
        for i, f in enumerate(files):
            pos = i + 1
            test = pos % 10 in TJU_TEST_DIGITS[short]
            out.append(dict(name=f"TJU-{short}/{f[:-4]}", group=f"TJU-{short}", cond=f[:-4].split("-#")[0],
                            path=os.path.join(PINN_DATA, "TJU data", d, f), nominal=TJU_NOMINAL[short],
                            ic_key=f"TJU|{d}|{f[:-4]}", is_test=test, is_dev=(not test) and pos % 10 in DEV_DIGITS))
    return out


BATS = {b["name"]: b for b in list_batteries()}
_FILT: dict = {}


def read_filtered(name: str, label_filter: bool) -> pd.DataFrame:
    key = (name, label_filter)
    if key not in _FILT:
        df = pd.read_csv(BATS[name]["path"])
        assert list(df.columns) == FEATURES[:-1] + ["capacity"], (name, list(df.columns))
        df.insert(df.shape[1] - 1, "cycle index", np.arange(df.shape[0]))
        _FILT[key] = _three_sigma_drop(df, exclude=() if label_filter else ("capacity",))
    return _FILT[key]


def _minmax(a, lo, hi):
    rng = hi - lo
    return np.where(rng > 0, 2 * (a - lo) / np.where(rng > 0, rng, 1.0) - 1, 0.0)


def load(names: list, train_names: list, prot: str) -> dict:
    """{name: Battery} with the 17 inputs scaled per protocol (pp: own whole-life range; lf: training batteries)"""
    lab = prot == "pp"
    raw = {n: read_filtered(n, label_filter=lab) for n in set(names) | set(train_names)}
    if prot == "lf":
        ftr = np.concatenate([raw[n].iloc[:, :-1].values.astype(np.float64) for n in train_names])
        lo, hi = ftr.min(0), ftr.max(0)
        lo[-1], hi[-1] = 0.0, ftr[:, -1].max()
    out = {}
    for n in names:
        df = raw[n]
        f = df.iloc[:, :-1].values.astype(np.float64)
        x = _minmax(f, f.min(0), f.max(0)) if prot == "pp" else _minmax(f, lo, hi)
        out[n] = Battery(name=n, batch=BATS[n]["group"], x=x, soh=df["capacity"].values / BATS[n]["nominal"],
                         cycle=f[:, -1].copy())
    return out


# --------------------------------------------------------------------------------------------- settings
def _cells(group, *, test=None, dev=None):
    sel = [b for b in BATS.values() if b["group"] == group]
    if test is not None:
        sel = [b for b in sel if b["is_test"] == test]
    if dev is not None:
        sel = [b for b in sel if b["is_dev"] == dev]
    return sorted(b["name"] for b in sel)


def cv_folds(group: str) -> dict:
    """{fold: test names}: within each condition (in sorted order) the cells (sorted) are permuted (one generator per
    group, seed 0) and dealt to the K folds in turn, the count running on across conditions (stratified and
    balanced even when a condition has fewer than K cells)"""
    rng = np.random.default_rng(0)
    conds = sorted({b["cond"] for b in BATS.values() if b["group"] == group})
    fold, pos = {}, 0
    for c in conds:
        names = sorted(b["name"] for b in BATS.values() if b["group"] == group and b["cond"] == c)
        for i in rng.permutation(len(names)):
            fold[names[i]] = pos % K_FOLDS
            pos += 1
    return {k: sorted(n for n, f in fold.items() if f == k) for k in range(K_FOLDS)}


def conditions(group: str) -> list:
    return sorted({b["cond"] for b in BATS.values() if b["group"] == group})


def settings(kind: str) -> list:
    if kind == "fixed":
        return [f"fixed:{g}" for g in GROUPS]
    if kind == "dev":
        return [f"dev:{g}" for g in GROUPS]
    if kind == "cv":
        return [f"cv:{g}:{k}" for g in GROUPS for k in range(K_FOLDS)]
    if kind == "transfer":
        return [f"loco:{g}:{c}" for g in GROUPS for c in conditions(g)]
    raise ValueError(kind)


def split_names(setting: str):
    kind, group, *rest = setting.split(":")
    if kind == "fixed":
        return _cells(group, test=False), _cells(group, test=True)
    if kind == "dev":
        return _cells(group, test=False, dev=False), _cells(group, test=False, dev=True)
    allc = _cells(group)
    if kind == "cv":
        te = cv_folds(group)[int(rest[0])]
    elif kind == "loco":
        te = sorted(n for n in allc if BATS[n]["cond"] == rest[0])
    else:
        raise ValueError(setting)
    return [n for n in allc if n not in te], te


def build_split(setting: str, prot: str, val_ratio: float = 0.2, split_seed: int = 420) -> dict:
    tr, te = split_names(setting)
    bats = load(tr + te, tr, prot)
    ptr, pte = make_pairs([bats[n] for n in tr]), make_pairs([bats[n] for n in te])
    tr_idx, va_idx = train_test_split(np.arange(len(ptr)), test_size=val_ratio, random_state=split_seed)
    return dict(setting=setting, prot=prot, train=ptr.subset(tr_idx), valid=ptr.subset(va_idx), test=pte,
                train_all=ptr, train_batteries=tr, test_batteries=te)


# --------------------------------------------------------------------------------------------- SRIC inputs
_IC = None


def raw_curves(name: str) -> np.ndarray:
    """(n_csv_rows, 64) IC curve of every CSV row, rows without a curve filled with the last (else next) one"""
    global _IC
    if _IC is None:
        _IC = dict(np.load(IC_NPZ))
    a = _IC[BATS[name]["ic_key"]].astype(np.float64)
    ok = np.isfinite(a).all(1)
    idx = np.maximum.accumulate(np.where(ok, np.arange(len(a)), -1))
    idx[idx < 0] = np.argmax(ok)
    return a[idx]


def _causal_ref_delta(seq):
    c = np.cumsum(seq[:N_REF], 0) / np.arange(1, min(N_REF, len(seq)) + 1)[:, None]
    return seq - c[np.minimum(np.arange(len(seq)), len(c) - 1)]


def pair_delta(x1, x2, ps: PairSet):
    """ic_study/registry.pair_delta: reference differences of the x1/x2 rows of an ordered PairSet"""
    d1, d2 = np.empty(x1.shape), np.empty(x2.shape)
    for b in np.unique(ps.battery):
        idx = np.where(ps.battery == b)[0]
        assert np.all(np.diff(idx) == 1) and np.all(np.diff(ps.cycle[idx]) > 0), "pairs must be ordered"
        d = _causal_ref_delta(np.concatenate([x1[idx], x2[idx[-1:]]], 0).astype(np.float64))
        d1[idx], d2[idx] = d[:-1], d[1:]
    return d1, d2


def _delta_scale(part, d):
    if part == "dic":
        s = np.repeat(d.reshape(len(d), -1, L_IC).std(axis=(0, 2)), L_IC)
    else:
        s = d.std(0)
    return np.where(s > 1e-8, s, 1.0)


def _ic_blocks(split, prot):
    """scaled IC curves aligned with the pairs of train_all and test (ic_study/icdata.attach)"""
    lab = prot == "pp"
    rows = {n: read_filtered(n, lab)["cycle index"].values.astype(int)
            for n in split["train_batteries"] + split["test_batteries"]}
    if prot == "lf":
        tr = np.concatenate([raw_curves(n)[rows[n]] for n in split["train_batteries"]])
        lo, hi = tr.min(0), tr.max(0)
    out = {}
    for part in ("train_all", "test"):
        ps = split[part]
        x1, x2 = np.empty((len(ps), 2 * L_IC)), np.empty((len(ps), 2 * L_IC))
        for bi, name in enumerate(ps.names):
            sel = np.where(ps.battery == bi)[0]
            if len(sel) == 0:
                continue
            r, cur = rows[name], raw_curves(name)
            sc = _minmax(cur, cur[r].min(0), cur[r].max(0)) if prot == "pp" else _minmax(cur, lo, hi)
            nxt = dict(zip(r[:-1], r[1:]))
            c1 = ps.cycle[sel].astype(int)
            x1[sel], x2[sel] = sc[c1], sc[np.array([nxt[c] for c in c1])]
        out[part] = (x1, x2)
    return out


_REC: dict = {}


def _record(name: str):
    """(recorded rows with finite statistics, their 16 raw statistics, curves of every CSV row filled forward only,
    first row with a measured curve, or the record length without one: causal_ref.forward_curves)"""
    if name not in _REC:
        global _IC
        if _IC is None:
            _IC = dict(np.load(IC_NPZ))
        f = pd.read_csv(BATS[name]["path"])[FEATURES[:16]].replace([np.inf, -np.inf], np.nan)
        rows = np.where(f.notna().all(1).values)[0]
        cur, first = causal_ref.forward_curves(_IC[BATS[name]["ic_key"]].astype(np.float64))
        _REC[name] = (rows, f.values[rows].astype(np.float64), cur, first)
    return _REC[name]


def _causal_test(split: dict, b: dict, parts) -> dict:
    """the test blocks with each test cell's reference built causally (ic_study/registry.causal_test_blocks):
    'df16' and 'dic' unscaled by the training SD; a row before the first measured curve gets the mean training curve
    and a zero curve difference"""
    prot, tr = split["prot"], split["train_batteries"]
    ps = split["test"]
    out = {k: tuple(np.array(v, dtype=np.float64) for v in b[k]) for k in b if k != "_ic_mean"}
    if prot == "lf":
        ftr = np.concatenate([read_filtered(n, False).iloc[:, :16].values.astype(np.float64) for n in tr])
        flo, fhi = ftr.min(0), ftr.max(0)
        if "ic" in parts:
            rows_tr = {n: read_filtered(n, False)["cycle index"].values.astype(int) for n in tr}
            ctr = np.concatenate([raw_curves(n)[rows_tr[n]] for n in tr])
            clo, chi = ctr.min(0), ctr.max(0)
    for bi, name in enumerate(ps.names):
        idx = np.where(ps.battery == bi)[0]
        if not len(idx):
            continue
        assert np.all(np.diff(idx) == 1) and np.all(np.diff(ps.cycle[idx]) > 0), "pairs must be ordered"
        kept_df = read_filtered(name, prot == "pp")
        kept = kept_df["cycle index"].values.astype(int)
        nxt = dict(zip(kept[:-1], kept[1:]))
        c1 = ps.cycle[idx].astype(int)
        seq = np.concatenate([c1, [nxt[c1[-1]]]])
        rows, f16raw, cur, first_curve = _record(name)
        refs = causal_ref.reference_rows(causal_ref.REF_RULE, name, rows, f16raw, seq)
        agg = lambda a: causal_ref.aggregate(causal_ref.REF_RULE, a)  # noqa: E731
        if "df16" in parts:
            if prot == "pp":
                own = kept_df.iloc[:, :16].values.astype(np.float64)
                flo, fhi = own.min(0), own.max(0)
            fs = _minmax(f16raw, flo, fhi)
            pos = {int(c): i for i, c in enumerate(rows)}
            d = np.stack([fs[pos[int(c)]] - agg(fs[[pos[int(r)] for r in refs[int(c)]]]) for c in seq])
            out["df16"][0][idx], out["df16"][1][idx] = d[:-1], d[1:]
        if "ic" in parts:
            if prot == "pp":
                own = raw_curves(name)[kept]
                clo, chi = own.min(0), own.max(0)
            sc = _minmax(cur, clo, chi)
            before = seq < first_curve
            if before.any():
                x1, x2 = out["ic"]
                x = np.where(before[:, None], b["_ic_mean"][None, :], sc[seq])
                x1[idx], x2[idx] = x[:-1], x[1:]
            if "dic" in parts:
                d = np.zeros((len(seq), sc.shape[1]))
                for j, c in enumerate(seq):
                    r = refs[int(c)]
                    r = r[r >= first_curve]
                    if len(r) and not before[j]:
                        d[j] = sc[c] - agg(sc[r])
                out["dic"][0][idx], out["dic"][1][idx] = d[:-1], d[1:]
    return out


def inputs(split: dict, spec: str) -> dict:
    """{'train_all'|'test': (x1, x2)} of the input set `spec` (INPUTS) for a split of build_split"""
    parts = INPUTS[spec]
    if parts is None:
        return {p: (split[p].x1.astype(np.float64), split[p].x2.astype(np.float64)) for p in ("train_all", "test")}
    parts = parts.split("+")
    ic = _ic_blocks(split, split["prot"]) if "ic" in parts else None
    blocks = {}
    for p in ("train_all", "test"):
        ps = split[p]
        b = dict(f16=(ps.x1[:, :16].astype(np.float64), ps.x2[:, :16].astype(np.float64)))
        if ic is not None:
            b["ic"] = ic[p]
        if p == "test" and causal_ref.CAUSAL_TEST:
            if "dic" in parts:
                b["dic"] = b["ic"]
            if "df16" in parts:
                b["df16"] = b["f16"]
            if ic is not None:
                b["_ic_mean"] = blocks["train_all"]["ic"][0].mean(0)
            blocks[p] = _causal_test(split, b, parts)
            continue
        if "dic" in parts:
            b["dic"] = pair_delta(*b["ic"], ps)
        if "df16" in parts:
            b["df16"] = pair_delta(*b["f16"], ps)
        blocks[p] = b
    for d in ("dic", "df16"):
        if d in parts:
            s = _delta_scale(d, blocks["train_all"][d][0])
            for p in blocks:
                blocks[p][d] = tuple(v / s for v in blocks[p][d])
    out = {}
    for p in ("train_all", "test"):
        ps = split[p]
        out[p] = tuple(np.concatenate([blocks[p][q][j] for q in parts] + [x[:, -1:].astype(np.float64)], 1)
                       for j, x in ((0, ps.x1), (1, ps.x2)))
        assert out[p][0].shape[1] == sum(WIDTH[q] for q in parts) + 1
    return out
