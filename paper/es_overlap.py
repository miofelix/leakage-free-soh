#!/usr/bin/env python
"""Overlap of the early-stopping validation pairs with the training pairs.

The networks stop early on a random 80/20 split of the training pairs (mtlsoh.data.build_split: consecutive-cycle
pairs of the training cells, random_state 420).  A validation pair (k, k+1) shares its cycles with the neighbouring
pairs (k-1, k) and (k+1, k+2), which are training pairs unless they were also drawn for validation.  Counted here for
the all-dataset fixed split of both protocols: the validation pairs whose first cycle (the cycle whose SOH is scored)
also occurs as a cycle of a training pair.

  python paper/es_overlap.py -> paper/results/es_overlap.json
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from mtlsoh.data import build_split  # noqa: E402

out = {}
for norm in ("train-stats", "min-max"):
    sp = build_split("all", normalization=norm)
    tr, va = sp["train"], sp["valid"]
    # the cycles of the training pairs: (battery, cycle) of x1 and of x2 (the next kept row of the battery)
    seen = set(zip(tr.battery.tolist(), tr.cycle.tolist()))
    full = sp["train_all"]
    nxt = {}
    for i in range(len(full.cycle) - 1):
        if full.battery[i] == full.battery[i + 1]:
            nxt[(int(full.battery[i]), int(full.cycle[i]))] = int(full.cycle[i + 1])
    for bb, cc in zip(tr.battery.tolist(), tr.cycle.tolist()):
        if (bb, cc) in nxt:     # (a battery's last pair ends on its last kept row, which starts no pair)
            seen.add((bb, nxt[(bb, cc)]))
    n = len(va.cycle)
    hit = sum((bb, cc) in seen for bb, cc in zip(va.battery.tolist(), va.cycle.tolist()))
    out[norm] = dict(n_valid=n, n_train=len(tr.cycle), first_cycle_in_training_pairs=int(hit), frac=hit / n)
    print(norm, out[norm])
json.dump(out, open(os.path.join(HERE, "results", "es_overlap.json"), "w"), indent=1)
