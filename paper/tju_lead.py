#!/usr/bin/env python
"""Lead time of the TJU charges to the window (Section 2.5 of the article): seconds from the first constant-current
sample (I >= 0.9 I_max, V <= 4.199 V, as in the IC-curve extraction) to the first sample at >= 3.80 V (running
maximum of the voltage), for every PINN4SOH feature row with an IC curve (ext_study/ext_raw.py, same alignment and
charge stage; lead time as ic_study/transient.lead_times on XJTU).

  python -I paper/tju_lead.py   -> paper/results/tju_lead.json
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "ext_study"))
sys.path.insert(0, os.path.join(ROOT, "ic_study"))
OUT = os.path.join(HERE, "results", "tju_lead.json")


def process(args):
    import ext_raw
    batch, fname = args
    raw = pd.read_csv(os.path.join(ext_raw.RAW, batch, fname))
    feat = pd.read_csv(os.path.join(ext_raw.CSV, batch, fname))
    cyc_ids, starts = np.unique(raw["cycle number"].values, return_index=True)
    order = np.argsort(starts)
    starts = starts[order]
    ends = np.append(starts[1:], len(raw))
    qd = raw["Q discharge/mA.h"].values
    cap = np.array([qd[a:b].max() / 1000.0 for a, b in zip(starts, ends)])
    rows, j0 = [], 0
    for c in feat["capacity"].values:            # ext_raw.process: ordered match on the discharge capacity
        ok = np.where(np.abs(cap - c) < 1e-9)[0]
        ok = ok[ok >= j0]
        rows.append(int(ok[0]))
        j0 = int(ok[0]) + 1
    V_all = raw["Ecell/V"].values.astype(np.float64)
    I_all = raw["<I>/mA"].values.astype(np.float64) / 1000.0
    t_all = raw["time/s"].values.astype(np.float64)
    lead = np.full(len(rows), np.nan)
    has_curve = np.zeros(len(rows), bool)
    for k, j in enumerate(rows):
        a, b = starts[j], ends[j]
        I = I_all[a:b]
        dis = np.where(I < 0)[0]
        stop = dis[0] if len(dis) else len(I)
        V, I, t = V_all[a:a + stop], I[:stop], t_all[a:a + stop]
        has_curve[k] = ext_raw.ic_curve(V, I, t) is not None
        if has_curve[k]:
            cc = (I >= 0.9 * I.max()) & (V <= 4.199)
            idx = np.where(cc)[0]
            v = np.maximum.accumulate(V[idx])
            lead[k] = t[idx][np.argmax(v >= 3.80)] - t[idx][0]
    return batch, fname, lead, has_curve


def main():
    import ext_raw
    jobs = [(b, f) for b in ext_raw.BATCHES for f in sorted(os.listdir(os.path.join(ext_raw.CSV, b)))]
    per_cond, leads, n_rows, n_curve = {}, [], 0, 0
    with ProcessPoolExecutor(int(os.environ.get("NW", 16))) as ex:
        for batch, fname, lead, has in ex.map(process, jobs):
            cond = fname.split("-#")[0]
            per_cond.setdefault(f"{batch}|{cond}", []).extend(lead[has].tolist())
            leads.extend(lead[has].tolist())
            n_rows += len(lead)
            n_curve += int(has.sum())
    leads = np.array(leads)
    out = dict(description=__doc__.split("\n\n")[0], rows=n_rows, rows_with_curve=n_curve,
               min_lead_s=float(leads.min()), n_below_240s=int((leads < 240).sum()),
               n_below_120s=int((leads < 120).sum()),
               median_lead_s_per_condition={k: float(np.median(v)) for k, v in sorted(per_cond.items())},
               min_lead_s_per_condition={k: float(np.min(v)) for k, v in sorted(per_cond.items())})
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: out[k] for k in ("rows", "rows_with_curve", "min_lead_s", "n_below_240s", "n_below_120s")}))


if __name__ == "__main__":
    main()
