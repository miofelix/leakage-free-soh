"""Seed counts in the IC summaries: a fixed-split, CV or protocol-pair result counts as complete only with every planned
seed, so a partial reproduction is never reported as a result, and the run counts keep the withheld groups, including
a group whose runs all failed.

  python -m pytest -q tests/test_summary_seeds.py
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in ("src", "ic_study"):
    sys.path.insert(0, os.path.join(ROOT, p))

import summarize_ic as S  # noqa: E402


def _runs(tmp_path, settings, seeds, drop=(), failed=()):
    """run records of model 'M': every (setting, seed) ran, except those in `drop` (missing) and `failed`"""
    f = tmp_path / "pred.npz"
    f.write_bytes(b"")
    return {("M", st, s): {"r": {"model": "M", "failed": (st, s) in failed}, "pred": str(f)}
            for st in settings for s in seeds if (st, s) not in drop}


def _fake_group(short=(), none=()):
    """group() stand-in: the settings in `short` lack one seed, those in `none` have no usable run"""
    def group(runs, model, setting, seeds, transform=None):
        if setting in none:
            return None
        n = len(seeds) - (setting in short)
        g = dict(n=n, n_failed=0, n_missing=len(seeds) - n, n_params=1, tag=None)
        for r in S.ROWS:
            g[r] = dict(single_MAPE=1.0, single_RMSE=1.0, ens_MAPE=1.0, ens_RMSE=1.0, per_battery={})
        return g
    return group


def test_partial_fixed_split_is_not_a_result(monkeypatch, tmp_path):
    settings, seeds = ["all"] + S.SINGLE, list(range(10))
    planned = len(settings) * len(seeds)
    runs = _runs(tmp_path, settings, seeds, drop={("all", 9), (S.SINGLE[0], 9)})
    monkeypatch.setattr(S, "load_runs", lambda exp: runs)
    monkeypatch.setattr(S, "group", _fake_group(short={"all", S.SINGLE[0]}))
    row = S.fixed_split("ictest_lf", only=["M"])["M"]
    assert row["table3"] is None and not row["table1_complete"] and "table1" not in row
    assert row["counts"] == dict(ok=planned - 2, failed=0, missing=2)
    assert row["table1_per_setting"][S.SINGLE[0]] is None
    assert all(row["table1_per_setting"][s] is not None for s in S.SINGLE[1:])
    full = _runs(tmp_path, settings, seeds)
    monkeypatch.setattr(S, "load_runs", lambda exp: full)
    monkeypatch.setattr(S, "group", _fake_group())
    row = S.fixed_split("ictest_lf", only=["M"])["M"]
    assert row["table3"] is not None and row["table1_complete"]
    assert row["counts"] == dict(ok=planned, failed=0, missing=0)


def test_failed_group_keeps_its_counts(monkeypatch, tmp_path):
    settings, seeds = ["all"] + S.SINGLE, list(range(10))
    planned = len(settings) * len(seeds)
    runs = _runs(tmp_path, settings, seeds, failed={(S.SINGLE[1], s) for s in seeds})
    monkeypatch.setattr(S, "load_runs", lambda exp: runs)
    monkeypatch.setattr(S, "group", _fake_group(none={S.SINGLE[1]}))
    row = S.fixed_split("ictest_lf", only=["M"])["M"]
    assert row["counts"] == dict(ok=planned - 10, failed=10, missing=0)
    assert row["table1_per_setting"][S.SINGLE[1]] is None and not row["table1_complete"]


def test_partial_pairs_are_not_complete(monkeypatch, tmp_path):
    seeds = list(range(3))
    runs = _runs(tmp_path, S.PAIR_SETTINGS, seeds, drop={(S.PAIR_SETTINGS[3], 2)})
    monkeypatch.setattr(S, "load_runs", lambda exp: runs)
    monkeypatch.setattr(S, "list_batteries", lambda: [])
    monkeypatch.setattr(S, "group", _fake_group(short={S.PAIR_SETTINGS[3]}))
    row = S.pairs("icpair_lf", only=["M"])["M"]
    assert not row["complete"] and row["n_pairs"] == len(S.PAIR_SETTINGS)
    assert row["counts"] == dict(ok=3 * len(S.PAIR_SETTINGS) - 1, failed=0, missing=1)
    monkeypatch.setattr(S, "group", _fake_group())
    assert S.pairs("icpair_lf", only=["M"])["M"]["complete"]


def test_all_record_scorers_need_every_seed(monkeypatch, tmp_path):
    """paper/allrows.py and ext_study/ext_allrows.py write no summary from an incomplete set of network seeds"""
    import pytest
    for p in ("paper", "ext_study"):
        sys.path.insert(0, os.path.join(ROOT, p))
    import allrows as A
    import ext_allrows as E
    import ext_nets
    d = tmp_path / "results" / "raw" / "table3_lf" / "Ours" / "all"
    d.mkdir(parents=True)
    for k in range(9):
        (d / f"seed{k}.json").write_text('{"config": {}}')
    monkeypatch.setattr(A, "ROOT", str(tmp_path))
    with pytest.raises(RuntimeError):
        A.net_runs("Ours", "all")
    (d / "seed9.json").write_text('{"config": {}}')
    assert len(A.net_runs("Ours", "all")) == 10
    # CV and pairs: only the dev-selected configuration counts, so seeds from two tags are not a complete set
    (tmp_path / "results" / "selected_configs_lf.json").write_text('{"Ours": {"tag": "lr0.01"}}')
    for tag, seeds in (("lr0.01", (0, 1)), ("lr0.05", (2,))):
        c = tmp_path / "ic_study" / "raw" / "iccv_lf" / f"Ours@{tag}" / "cv_0_0"
        c.mkdir(parents=True)
        for k in seeds:
            (c / f"seed{k}.json").write_text('{"config": {}}')
    with pytest.raises(RuntimeError):
        A.net_runs("Ours", "cv:0:0")
    (tmp_path / "ic_study" / "raw" / "iccv_lf" / "Ours@lr0.01" / "cv_0_0" / "seed2.json").write_text('{"config": {}}')
    assert len(A.net_runs("Ours", "cv:0:0")) == 3
    monkeypatch.setattr(ext_nets, "RUNS", str(tmp_path / "runs"))
    base = tmp_path / "runs" / "Ours" / "lf" / ext_nets.slug("cv:TJU-NCA:0") / "f0.2"
    for k in (0, 1):
        (base / f"seed{k}").mkdir(parents=True)
    with pytest.raises(RuntimeError):
        E.seed_dirs("Ours", "cv:TJU-NCA:0", 0.2)
    (base / "seed2").mkdir()
    assert len(E.seed_dirs("Ours", "cv:TJU-NCA:0", 0.2)) == 3


def test_prediction_readers_need_every_seed(monkeypatch, tmp_path):
    """paper/transfer_diag.py (Table 2) and paper/make_result_figures.py (Fig. 4) give nothing from a partial set of
    seeds, Table 2 reads only the selected configuration and stops at a missing pair; runs without data"""
    import json

    import numpy as np
    import pytest
    sys.path.insert(0, os.path.join(ROOT, "paper"))
    import make_result_figures as F
    import transfer_diag as TD

    def save(d):
        d.mkdir(parents=True)
        np.savez(d / "pred.npz", y_pred=np.ones(2), y_true=np.ones(2), names=np.array(["a"]),
                 battery=np.zeros(2, int), cycle=np.arange(2))

    monkeypatch.setattr(TD, "ROOT", str(tmp_path))
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "selected_configs_lf.json").write_text(json.dumps({"MLP": {"tag": "lr0.02"}}))
    runs = tmp_path / "ic_study" / "runs" / "icpair_lf"
    first, second = TD.PAIR_SETTINGS[:2]
    pair = runs / "MLP@lr0.02" / TD.slug(first)
    save(pair / "seed0")
    with pytest.raises(RuntimeError):
        TD.preds("lf", "MLP", first, {})
    for k in (1, 2):
        save(pair / f"seed{k}")
    assert TD.preds("lf", "MLP", first, {})[0].shape == (3, 2)
    for k in range(3):                       # complete, but not the selected configuration
        save(runs / "MLP@lr0.05" / TD.slug(second) / f"seed{k}")
    assert TD.preds("lf", "MLP", second, {}) is None
    with pytest.raises(RuntimeError, match="nothing written"):
        TD.all_pairs("lf", "MLP", {})

    monkeypatch.setattr(F, "ROOT", str(tmp_path))
    fixed = tmp_path / "runs" / "table3_lf" / "MLP" / "all"
    save(fixed / "seed0")
    with pytest.raises(RuntimeError):
        F.preds("lf", "MLP")
    for k in range(1, 10):
        save(fixed / f"seed{k}")
    assert F.preds("lf", "MLP")[0].shape == (10, 2)


def test_tju_summary_needs_the_declared_seeds(monkeypatch, tmp_path):
    """ext_study/ext_summary.py (Table 3) reads exactly the declared seeds of a setting: seeds 0, 1 and 3, or a fourth
    seed beside 0-2, give no summary, nor does a failed run among the declared seeds (its files exist, its predictions
    are not finite)"""
    import shutil

    import pytest
    sys.path.insert(0, os.path.join(ROOT, "ext_study"))
    try:
        import ext_data  # noqa: F401  (lists the TJU feature files on import)
    except FileNotFoundError:            # checkout without data: the seed lookup needs none of them
        import types
        monkeypatch.setitem(sys.modules, "ext_data", types.ModuleType("ext_data"))
        monkeypatch.delitem(sys.modules, "ext_summary", raising=False)
    import ext_summary as X
    monkeypatch.setattr(X, "RUNS", str(tmp_path))
    monkeypatch.setitem(X._SEL, "Ours|lf|TJU-NCA", {"factor": 0.2})
    monkeypatch.setitem(X._SEL, "ext", {})
    base = tmp_path / "Ours" / "lf" / X.slug("cv:TJU-NCA:0") / "f0.2"

    def run(k):
        (base / f"seed{k}").mkdir(parents=True)
        (base / f"seed{k}" / "result.json").write_text("{}")
    for k in (0, 1, 3):
        run(k)
    with pytest.raises(RuntimeError):
        X.net_files("Ours", "lf", "cv:TJU-NCA:0")
    run(2)
    with pytest.raises(RuntimeError):
        X.net_files("Ours", "lf", "cv:TJU-NCA:0")
    shutil.rmtree(base / "seed3")
    files = X.net_files("Ours", "lf", "cv:TJU-NCA:0")
    assert [os.path.basename(os.path.dirname(f)) for f in files] == ["seed0", "seed1", "seed2"]
    import numpy as np
    for k in range(3):
        failed = k == 2
        (base / f"seed{k}" / "result.json").write_text(
            '{"seed": %d, "failed": %s, "test": {"MAPE": %s}}' % (k, "true" if failed else "false",
                                                                   "NaN" if failed else "0.01"))
        np.savez(base / f"seed{k}" / "pred.npz", y_pred=np.full(2, np.nan if failed else 0.9), y_true=np.ones(2),
                 battery=np.zeros(2, int), names=np.array(["a"]))
    with pytest.raises(RuntimeError, match="failed runs"):
        X.net_runs("Ours", "lf", "cv:TJU-NCA:0")
    with pytest.raises(RuntimeError, match="non-finite"):
        X.ensemble("Ours", "lf", "cv:TJU-NCA:0")
    (base / "seed2" / "result.json").write_text('{"seed": 2, "failed": false, "test": {"MAPE": 0.01}}')
    np.savez(base / "seed2" / "pred.npz", y_pred=np.full(2, 0.9), y_true=np.ones(2), battery=np.zeros(2, int),
             names=np.array(["a"]))
    assert len(X.net_runs("Ours", "lf", "cv:TJU-NCA:0")) == 3
    assert X.ensemble("Ours", "lf", "cv:TJU-NCA:0")[1].tolist() == [0.9, 0.9]
