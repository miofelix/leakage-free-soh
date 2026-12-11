#!/usr/bin/env python
"""Propagation of voltage and current measurement errors to the SOH estimate (MST revision, 2026-12-25).

A post-hoc sensitivity analysis: nothing is selected or refitted.  The trees are fitted exactly as in paper/allrows.py
on the unperturbed training cells; an error is then added to the raw voltage and current records of the TEST cells,
the IC curve, the 16 charge statistics and the causal reference are recomputed from the perturbed records, and all
finite records are scored against the unchanged labels.

Errors (V' = V + dv + noise, I' = I (1 + g) (1 + noise)):
  V<mV>, I<pct>     constant voltage offset (mV) or current gain error (%) over the whole record of a cell
  dV<mV>, dI<pct>   the same error from the cell's eleventh feature record on (drift after the early reference)
  nV<mV>s<seed>     white noise of this SD (mV) on every voltage sample; nI0.1s<seed>: 0.1% SD on every current sample
The tester held the true voltage at 4.2 V, so an offset also shifts the recorded constant-voltage plateau; the
end-of-CC threshold (4.199 V) and the window-coverage check therefore move with the offset, whereas the windows of the
features (3.80-4.20 V, 4.0-4.195 V, 0.5-0.1 A) stay at their nominal readings.

Statistics are perturbed as CSV value + (recomputed perturbed - recomputed unperturbed): the recomputation reproduces
the released values of mean, SD, kurtosis, skewness, duration and entropy, and charge and slope up to rounding or the
choice of end samples (reported as `check`), so a zero error returns the released inputs exactly.

  python paper/sensor_error.py [--workers 162] -> paper/results/sensor_error.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
for _p in ("src", "ic_study", "paper"):
    sys.path.insert(0, os.path.join(ROOT, _p))
from allrows import COLUMNS, MODELS, NORM, SETTINGS as ALL  # noqa: E402

SETTINGS = [s for s in ALL if s != "all"]
SCEN = {"none": {}}
SCEN.update({f"V{v:+d}": dict(dv=v / 1000) for v in (-5, -2, -1, 1, 2, 5)})
SCEN.update({f"I{g:+.1f}": dict(g=g / 100) for g in (-1.0, -0.5, -0.1, 0.1, 0.5, 1.0)})
SCEN.update({f"dV{v:+d}": dict(dv=v / 1000, drift=True) for v in (-5, -2, 2, 5)})
SCEN.update({f"dI{g:+.1f}": dict(g=g / 100, drift=True) for g in (-1.0, -0.5, 0.5, 1.0)})
NOISE = (0.1, 0.2, 0.5, 1.0)
SCEN.update({f"nV{v}s{s}": dict(seed=s, sv=v / 1000) for v in NOISE for s in range(3)})
SCEN.update({f"nI0.1s{s}": dict(seed=s, si=1e-3) for s in range(3)})
N_REF = 10


def stats16(V, I, t, dv):
    """the 16 statistics of PINN4SOH from one charge stage (order of mtlsoh.data.FEATURES)"""
    from scipy.stats import kurtosis, skew
    q = np.concatenate([[0.0], np.cumsum(0.5 * (I[1:] + I[:-1]) * np.diff(t))]) / 3600.0
    top = np.where(V >= 4.199 + dv)[0]
    top = top[0] if len(top) else len(V)
    cc = np.zeros(len(V), bool)
    cc[:top] = (V[:top] >= 4.0) & (V[:top] <= 4.195)
    cv = (I >= 0.1) & (I <= 0.5)
    out = []
    for y, m, near in ((V, cc, 4.095), (I, cv, 0.4)):
        s, tt, qq = y[m], t[m], q[m]
        u = (s - s.min()) / (s.max() - s.min())
        p = u[u > 0] / u.sum()
        j = int(np.argmin(np.abs(s - near)))           # slope: 4.095-4.195 V and 0.5-0.4 A
        a, b = (j, len(s) - 1) if y is V else (0, j)
        out += [s.mean(), s.std(), kurtosis(s), skew(s), qq[-1] - qq[0], tt[-1] - tt[0],
                (s[b] - s[a]) / (tt[b] - tt[a]), -(p * np.log(p)).sum()]
    return np.array(out)


def curve(V, I, t, dv):
    """xjtu_raw.ic_curve on 3.80-4.20 V with the end-of-CC threshold and the coverage check moved by the offset"""
    imax = I.max()
    cc = (I >= 0.9 * imax) & (V <= 4.199 + dv)
    if cc.sum() < 10:
        return np.full(64, np.nan)
    idx = np.where(cc)[0]
    after = np.where(V[idx[-1] + 1:] >= 4.199 + dv)[0]
    if len(after):
        idx = np.append(idx, idx[-1] + 1 + after[0])
    q = np.concatenate([[0.0], np.cumsum(0.5 * (I[1:] + I[:-1]) * np.diff(t))]) / 3600.0
    v = np.maximum.accumulate(V[idx])
    if v[0] > 3.80 + 1e-3 or v[-1] < 4.20 - 2e-3 + min(dv, 0.0):
        return np.full(64, np.nan)
    vu, first = np.unique(v, return_index=True)
    edges = np.linspace(3.80, 4.20, 33)
    qe = np.interp(edges, vu, q[idx][first])
    return np.concatenate([qe[1:] - qe[0], np.diff(qe) / np.diff(edges)])


def extract(args):
    """perturbed statistics and curves of one cell under every scenario -> an npz in `tmp`"""
    path, tmp = args
    import pandas as pd
    import scipy.io as sio
    from mtlsoh.data import FEATURES
    from xjtu_raw import charge_stage
    name = os.path.basename(path)[:-4]
    f0 = pd.read_csv(os.path.join(ROOT, "data", "XJTU", name + ".csv"))[FEATURES[:16]].values.astype(np.float64)
    with np.load(os.path.join(ROOT, "data", "raw", "derived", "ic_curves.npz")) as z:
        rows, c0 = z[f"{name}|raw_cycle"], z[f"{name}|w38"].astype(np.float64)
    data = sio.loadmat(path)["data"][0]
    F = {s: f0.copy() for s in SCEN}
    C = {s: c0.copy() for s in SCEN}
    re0 = np.empty_like(f0)
    cmax = 0.0
    for r, j in enumerate(rows):
        V, I, t, _ = charge_stage(data[j])
        re0[r] = stats16(V, I, t, 0.0)
        b = curve(V, I, t, 0.0)
        assert np.isfinite(b).all() == np.isfinite(c0[r]).all(), (name, r)
        if np.isfinite(b).all():
            cmax = max(cmax, float(np.abs(b - c0[r]).max()))
        for s, k in SCEN.items():
            if s == "none" or (k.get("drift") and r < N_REF):
                continue
            dv = k.get("dv", 0.0)
            Vp, Ip = V + dv, I * (1 + k.get("g", 0.0))
            if "seed" in k:
                rng = np.random.default_rng([k["seed"], int(j)] + [ord(ch) for ch in name])
                Vp = Vp + rng.normal(0, 1, len(V)) * k.get("sv", 0.0)
                Ip = Ip * (1 + rng.normal(0, 1, len(I)) * k.get("si", 0.0))
            F[s][r] = f0[r] + stats16(Vp, Ip, t, dv) - re0[r]
            C[s][r] = curve(Vp, Ip, t, dv)
    np.savez(os.path.join(tmp, name + ".npz"), **{f"F|{s}": v for s, v in F.items()},
             **{f"C|{s}": v for s, v in C.items()})
    ok = np.isfinite(f0).all(1)
    lost = {s: int((~np.isfinite(C[s]).all(1) & np.isfinite(c0).all(1)).sum()) for s in SCEN}
    return name, np.abs(re0 - f0)[ok], f0[ok].max(0) - f0[ok].min(0), cmax, lost


def job(args):
    setting, scen, tmp = args
    import pandas as pd
    import causal_ref
    import icdata
    import mtlsoh.data as D
    import registry
    from feature_groups import fit_predict
    paths = {b["name"]: b["path"] for b in D.list_batteries()}
    if setting.startswith("pair:"):
        st = D.parse_setting(setting)
        test = [b["name"] for b in D.list_batteries() if b["is_test"] and b["batch"] in st.test_batches]
    else:
        _, rep, fold = setting.split(":")
        test = registry.cv_folds()[(int(rep), int(fold))][1]
    by_path = {os.path.abspath(paths[n]): n for n in test}
    orig, now = D._read_filtered, {}

    def reader(path, label_filter=True):
        n = by_path.get(os.path.abspath(path))
        if n is None:
            return orig(path, label_filter)
        df = pd.read_csv(path)
        df[D.FEATURES[:16]] = now[n][0]
        df.insert(df.shape[1] - 1, "cycle index", np.arange(df.shape[0]))
        return df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

    D._read_filtered = icdata._read_filtered = reader
    icdata._npz()
    icdata._Z = dict(icdata._Z)
    Z = {n: np.load(os.path.join(tmp, n + ".npz")) for n in test}
    n_rows, fits, out = None, {}, {}
    from sklearn.ensemble import HistGradientBoostingRegressor
    for s in scen:
        icdata._FILT.clear()
        causal_ref._ONLINE.clear()
        for n in test:
            f, c = Z[n][f"F|{s}"], Z[n][f"C|{s}"]
            now[n] = (f, c)
            icdata._Z[f"{n}|w38"] = c.astype(np.float32)
            rows = np.where(np.isfinite(f).all(1))[0]
            registry._REC[(n, "w38")] = (rows, f[rows], *causal_ref.forward_curves(
                icdata._Z[f"{n}|w38"].astype(np.float64)))
        base = (registry.build_cv_split(setting, NORM) if setting.startswith("cv:")
                else D.build_split(setting, normalization=NORM))
        out[s] = {}
        for m, inputs in MODELS.items():
            sp = base if inputs is None else registry.build_input_split(setting, NORM, inputs, "w38", split=base)
            tr, te = sp["train_all"], sp["test"]
            last = np.r_[np.where(np.diff(te.battery) != 0)[0], len(te.battery) - 1]
            x = np.concatenate([te.x1, te.x2[last]]).astype(np.float64)
            y = np.concatenate([te.y1, te.y2[last]]).astype(np.float64)
            b = np.concatenate([te.battery, te.battery[last]])
            n_rows = n_rows or len(y)
            assert len(y) == n_rows, (setting, s, len(y), n_rows)
            cols = COLUMNS.get(m, slice(None))
            if m not in fits:      # feature_groups.fit_predict("GBR"), the fitted trees kept
                g = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, early_stopping=False,
                                                  random_state=0)
                xt = tr.x1.astype(np.float64)[:, cols]
                fits[m] = (g.fit(xt, tr.y1.astype(np.float64)), xt)
            assert np.array_equal(fits[m][1], tr.x1.astype(np.float64)[:, cols]), "training inputs changed"
            p = fits[m][0].predict(x[:, cols])
            out[s][m] = {te.names[i]: (p[b == i], y[b == i]) for i in range(len(te.names))}
    # per cell: MAPE, mean signed and mean absolute change of the estimate against the unperturbed one (% of SOH)
    res = {}
    for s in scen:
        res[s] = {m: {n: [float(100 * np.mean(np.abs(p - y) / y)), float(100 * np.mean((p - out["none"][m][n][0]) / y)),
                          float(100 * np.mean(np.abs(p - out["none"][m][n][0]) / y)), len(y),
                          float(np.mean((100 * (p - out["none"][m][n][0]) / y) ** 2))]
                      for n, (p, y) in d.items()} for m, d in out[s].items()}
    # signed errors of the unperturbed SRIC-GBR estimates (% of SOH), for their distribution
    e = np.concatenate([100 * (p - y) / y for p, y in out["none"]["SRIC"].values()])
    return setting, res, e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=162)
    a = ap.parse_args()
    mats = sorted(glob.glob(os.path.join(ROOT, "data", "raw", "xjtu_gdrive", "Batch-*", "*.mat")))
    assert len(mats) == 55
    names = [s for s in SCEN if s != "none"]
    chunks = [["none"] + names[i::6] for i in range(6)]
    with tempfile.TemporaryDirectory() as tmp:
        with ProcessPoolExecutor(min(a.workers, 55)) as ex:
            E = list(ex.map(extract, [(m, tmp) for m in mats]))
        print("extracted", flush=True)
        res = {s: {} for s in SETTINGS}
        with ProcessPoolExecutor(a.workers) as ex:
            errs = {}
            for s, r, e in ex.map(job, [(s, c, tmp) for s in SETTINGS for c in chunks]):
                if "none" in res[s]:
                    assert res[s]["none"] == r["none"], s
                res[s].update(r)
                errs[s] = e
    err, rng = np.concatenate([e[1] for e in E]), np.max([e[2] for e in E], 0)
    from make_tables import paired_cv
    from mtlsoh.data import FEATURES
    ref = json.load(open(os.path.join(HERE, "results", "allrows.json")))["summary"]
    out = dict(check=dict(stat_abs_err_median=dict(zip(FEATURES[:16], np.median(err, 0).tolist())),
                          stat_abs_err_p99_over_range=dict(zip(FEATURES[:16], (np.percentile(err, 99, 0) / rng).tolist())),
                          curve_max_abs_diff=max(e[3] for e in E),
                          curves_lost={s: sum(e[4][s] for e in E) for s in SCEN}), scenarios={})
    out["error_distribution"] = {}
    for k in ("cv:", "pair:"):
        e = np.concatenate([errs[t] for t in SETTINGS if t.startswith(k)])
        out["error_distribution"][k[:-1]] = dict(n=len(e), mean=float(e.mean()), sd=float(e.std(ddof=1)),
                                                 p95_abs=float(np.percentile(np.abs(e), 95)),
                                                 within_1=float((np.abs(e) <= 1).mean()),
                                                 within_2=float((np.abs(e) <= 2).mean()))
    cv, pairs = ([s for s in SETTINGS if s.startswith(k)] for k in ("cv:", "pair:"))
    for s in SCEN:
        o = out["scenarios"][s] = {}
        cells = {}
        for m in MODELS:
            c = {}
            for t in cv:
                for n, v in res[t][s][m].items():
                    c.setdefault(n, []).append(v[:3])
            cells[m] = {n: np.mean(v, 0) for n, v in c.items()}
            mean = np.mean(list(cells[m].values()), 0)
            P = [[np.average([v[j] for v in res[t][s][m].values()], weights=[v[3] for v in res[t][s][m].values()])
                  for j in range(3)] for t in pairs]
            o[m] = dict(cv=dict(zip(("mape", "bias", "abs_change"), map(float, mean))),
                        transfer=dict(zip(("mape", "bias", "abs_change"), map(float, np.mean(P, 0)))))
        o["SRIC"]["cv"]["cells"] = {n: float(v[0]) for n, v in cells["SRIC"].items()}
        # root-mean-square change of the estimate over all records: the contribution of the error to its uncertainty
        for m in MODELS:
            for k, ts in (("cv", cv), ("transfer", pairs)):
                v = np.array([[x[4], x[3]] for t in ts for x in res[t][s][m].values()])
                o[m][k]["rms_change"] = float(np.sqrt(np.average(v[:, 0], weights=v[:, 1])))
        for m in ("SRICnoref", "SRICq", "F17"):
            o[m]["cv"]["minus_SRIC"] = paired_cv({n: float(v[0]) for n, v in cells[m].items()},
                                                 {n: float(v[0]) for n, v in cells["SRIC"].items()})
    for v in [f"nV{v}" for v in NOISE] + ["nI0.1"]:      # noise: mean over the three seeds
        q = [out["scenarios"][f"{v}s{k}"] for k in range(3)]
        out["scenarios"][v] = {m: {t: {j: float(np.mean([x[m][t][j] for x in q])) for j in ("mape", "bias", "abs_change", "rms_change")}
                                   for t in ("cv", "transfer")} for m in MODELS}
    for m in MODELS:           # no error: the article's all-record values
        for k, r in (("cv", ref[m]["cv"]["cell_all"]), ("transfer", ref[m]["pairs"]["all"])):
            v = out["scenarios"]["none"][m][k]["mape"]
            assert abs(v - r) < 1e-6, (m, k, v, r)
    json.dump(out, open(os.path.join(HERE, "results", "sensor_error.json"), "w"), indent=1)
    print(json.dumps(out["check"]["curves_lost"]), json.dumps(out["error_distribution"], indent=1))
    for s, o in out["scenarios"].items():
        print(f"{s:8s}", " | ".join(f"{m} {o[m]['cv']['mape']:.3f} ({o[m]['cv']['bias']:+.2f}) {o[m]['transfer']['mape']:.3f}"
                                    for m in MODELS))


if __name__ == "__main__":
    main()
