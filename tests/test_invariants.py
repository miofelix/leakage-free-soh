"""Fast invariants of the reproduction (CPU, ~1 min):  python -m pytest -q tests/"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))

from mtlsoh.data import build_split, list_batteries  # noqa: E402
from mtlsoh.mtl import MTLSOH, dagmm_loss, gmm_cholesky, gmm_energy, gmm_params  # noqa: E402
from mtlsoh.train import build_model, make_config, train_step  # noqa: E402

HAVE_DATA = os.path.isdir(os.path.join(ROOT, "data", "XJTU"))
PINN4SOH = os.path.join(ROOT, "external", "PINN4SOH")
torch.set_num_threads(4)


# ------------------------------------------------------------------------------------------------- data
@pytest.mark.skipif(not HAVE_DATA, reason="run scripts/get_data.sh")
def test_split_counts_and_disjointness():
    bats = list_batteries()
    assert len(bats) == 55 and sum(b["is_test"] for b in bats) == 13
    for spec, n in [("single:2C", (1736, 435, 732)), ("all", (13384, 3346, 5355))]:
        sp = build_split(spec)
        assert (len(sp["train"]), len(sp["valid"]), len(sp["test"])) == n
        assert not set(sp["train_batteries"]) & set(sp["test_batteries"])
    sp = build_split("pair:2C+3C")
    assert {b.split("_battery")[0] for b in sp["train_batteries"]} == {"2C", "3C"}
    assert not {b.split("_battery")[0].replace("Sim_", "") for b in sp["test_batteries"]} & {"2C", "3C"}
    test_names = {b["name"] for b in bats if b["is_test"]}
    for spec in ["dev:all", "dev:single:3C", "dev:pair:R3+RW"]:
        sp = build_split(spec)
        assert not (set(sp["train_batteries"]) | set(sp["test_batteries"])) & test_names


@pytest.mark.skipif(not HAVE_DATA, reason="run scripts/get_data.sh")
def test_train_stats_uses_training_batteries_only():
    sp = build_split("single:R3", normalization="train-stats")
    x = np.concatenate([sp["train_all"].x1, sp["train_all"].x2])
    assert x.min() >= -1 - 1e-6 and x.max() <= 1 + 1e-6          # training data lies in [-1, 1]
    assert sp["test"].x1[:, -1].max() < 1.5                        # cycle index scaled by the training K_max


@pytest.mark.skipif(not HAVE_DATA, reason="run scripts/get_data.sh")
def test_train_stats_scaling_is_explicit_and_causal(tmp_path):
    """the leakage-free scaling of a test cell equals the min-max transform with the training batteries' extremes
    (cycle index: 2k/K_max - 1, K_max the longest training life), and truncating the test cell's record (its future)
    leaves the scaled inputs of its remaining rows unchanged"""
    import pandas as pd
    from mtlsoh.data import FEATURES, _read_filtered, load_batteries_train_stats
    bats = [b for b in list_batteries() if b["batch"] == "R3"]
    train = [b["path"] for b in bats if not b["is_test"]]
    test = [b["path"] for b in bats if b["is_test"]][0]
    f_tr = pd.concat([_read_filtered(p, label_filter=False).iloc[:, :-1] for p in train]).astype(np.float64)
    lo, hi = f_tr.min().values, f_tr.max().values
    lo[-1] = 0.0
    df = _read_filtered(test, label_filter=False)
    expect = 2 * (df.iloc[:, :-1].values.astype(np.float64) - lo) / (hi - lo) - 1
    got = load_batteries_train_stats(train, train + [test])[test]
    assert list(df.columns[:-1]) == FEATURES
    assert np.allclose(got.x, expect, rtol=0, atol=1e-12)
    raw = pd.read_csv(test)
    short = tmp_path / os.path.basename(test)
    raw.iloc[: len(raw) // 2].to_csv(short, index=False)               # the first half of the test cell's record
    cut = load_batteries_train_stats(train, train + [str(short)])[str(short)]
    common = np.intersect1d(cut.cycle, got.cycle)
    assert len(common) > 100
    a = cut.x[np.searchsorted(cut.cycle, common)]
    b = got.x[np.searchsorted(got.cycle, common)]
    assert np.array_equal(a, b)


# ---------------------------------------------------------------------------------------------- GMM math
def test_gmm_energy_matches_scipy():
    from scipy.stats import multivariate_normal
    g = torch.Generator().manual_seed(0)
    z = torch.randn(300, 4, generator=g, dtype=torch.float64)
    gamma = torch.softmax(torch.randn(300, 3, generator=g, dtype=torch.float64), 1)
    phi, mu, cov = gmm_params(z, gamma)
    e = gmm_energy(z, phi, mu, cov).numpy()
    ref = -np.log(sum(phi[k].item() * multivariate_normal(mu[k].numpy(), cov[k].numpy()).pdf(z.numpy()) for k in range(3)))
    assert np.allclose(e, ref, rtol=1e-9, atol=1e-9)
    assert abs(phi.sum().item() - 1) < 1e-6


def test_dagmm_loss_terms_and_gradients_flow():
    g = torch.Generator().manual_seed(1)
    zg = torch.randn(64, 4, generator=g, requires_grad=True)
    gamma = torch.softmax(torch.randn(64, 4, generator=g), 1).requires_grad_(True)
    x = torch.randn(64, 17, generator=g)
    x_hat = (x + 0.1 * torch.randn(64, 17, generator=g)).requires_grad_(True)
    loss, parts = dagmm_loss(zg, gamma, x_hat, x, 0.1, 0.005)
    _, _, cov = gmm_params(zg, gamma)
    assert math.isclose(parts["cov"], float((1 / torch.diagonal(cov, dim1=-2, dim2=-1)).sum()), rel_tol=1e-8)
    assert math.isclose(parts["rec"], float(((x_hat - x) ** 2).mean()), rel_tol=1e-6)
    loss.backward()
    for t in (zg, gamma, x_hat):
        assert t.grad is not None and torch.isfinite(t.grad).all() and t.grad.abs().sum() > 0


def test_cholesky_jitter_only_on_failing_components():
    cov = torch.eye(3, dtype=torch.float64).repeat(2, 1, 1)
    cov[1] = torch.zeros(3, 3, dtype=torch.float64)               # singular component
    L = gmm_cholesky(cov)
    assert torch.allclose(L[0], torch.eye(3, dtype=torch.float64))
    assert torch.isfinite(L).all()


def test_dagmm_loss_is_nan_safe():
    """A diverged batch (NaN latent) must give a NaN loss -- recorded as divergence by fit() -- not an exception."""
    cov = torch.eye(3, dtype=torch.float64).repeat(2, 1, 1)
    cov[1] = float("nan")
    L = gmm_cholesky(cov)
    assert torch.equal(L[0], torch.eye(3, dtype=torch.float64)) and torch.isnan(L[1]).all()
    torch.manual_seed(0)
    zg = torch.randn(64, 4)
    zg[5] = float("nan")
    zg.requires_grad_(True)
    gamma = torch.softmax(torch.randn(64, 3), -1)
    x = torch.rand(64, 17)
    loss, parts = dagmm_loss(zg, gamma, x * 0.9, x)
    assert not math.isfinite(loss.item()) and not math.isfinite(parts["lmin"])
    loss.backward()


def test_energy_conventions_and_fitted_state_roundtrip(tmp_path):
    torch.manual_seed(0)
    m = MTLSOH().eval()
    x = torch.rand(500, 17) * 2 - 1
    assert not m.dagmm.fitted
    m.fit_gmm(x)
    e, ep = m.energy(x[:50]), m.energy(x[:50], convention="paper")
    assert torch.allclose(ep, e - math.log(500))
    torch.save(m.state_dict(), tmp_path / "m.pt")
    m2 = MTLSOH().eval()
    m2.load_state_dict(torch.load(tmp_path / "m.pt"))
    assert m2.dagmm.fitted and m2.dagmm.cov.dtype == torch.float64
    assert torch.allclose(m2.energy(x[:50]), e)


# ------------------------------------------------------------------------------------- model / training
def test_merged_forward_equals_two_passes():
    torch.manual_seed(0)
    m = MTLSOH(enc_dropout=0.0)
    for mod in m.modules():                                        # disable every dropout
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
    x1, x2 = torch.rand(32, 17) * 2 - 1, torch.rand(32, 17) * 2 - 1
    o = m(torch.cat([x1, x2]), physics=True, dagmm=False)
    o1, o2 = m(x1, physics=True, dagmm=False), m(x2, physics=True, dagmm=False)
    assert torch.allclose(o["S"], torch.cat([o1["S"], o2["S"]]), atol=1e-6)
    assert torch.allclose(o["f"], torch.cat([o1["f"], o2["f"]]), atol=1e-6)


def test_config_validation_and_overrides():
    with pytest.raises(ValueError):
        make_config("MLP", dict(hidden=64))
    with pytest.raises(ValueError):
        make_config("PINN", dict(lr_f=1e-3))
    m = build_model(make_config("LSTM", dict(hidden=64, layers=1, dropout=0.0)))
    assert m.lstm.hidden_size == 64 and m.lstm.num_layers == 1
    m = build_model(make_config("Transformer", dict(d_model=16, dim_ff=32)))
    assert m.tok.weight.shape[1] == 16
    import plans
    for j in plans.hp_baselines() + plans.hp_ours():
        make_config(j["model"], j["overrides"])
    saved, plans.EXTRA = plans.EXTRA, {}
    try:                                                          # equal base grid before edge extensions
        for m in plans.SECONDARY:
            assert len(plans.hp_grid(m)) == 63 * len(plans.DROPOUT_VARIANTS.get(m, {"": {}}))
        assert len(plans.hp_ours()) == 2 * 63 * 7 * 3
    finally:
        plans.EXTRA = saved
    for m in plans.SECONDARY:                                     # extended grids: unique tags, full products
        tags = [t for t, _ in plans.hp_grid(m)]
        ext = plans.EXTRA.get(m, {})
        (k1, v1), (k2, v2) = plans.SECONDARY[m]
        assert len(tags) == len(set(tags)) == len(plans.model_lrs(m)) * (len(v1) + len(ext.get(k1, []))) * (
            len(v2) + len(ext.get(k2, []))) * len(plans.DROPOUT_VARIANTS.get(m, {"": {}}))
        base = plans.base_grid_tags(m)                            # the equal-budget part of every search
        assert len(base) == 63 and base <= set(tags)
    for m, variants in plans.DROPOUT_VARIANTS.items():           # variant overrides are real config keys
        for ov in variants.values():
            make_config(m, ov)


def test_edge_rule():
    import plans
    es = plans.edge_status
    assert es("CNN", "lr", 0.05, [0.02, 0.05, 0.1]) == ("", None)
    assert es("CNN", "lr", 1.0, [0.5, 1.0]) == ("edge", 2.0)
    assert es("LSTM", "dropout", 0.0, [0.0, 0.1, 0.3]) == ("natural bound", None)
    assert es("LSTM", "dropout", 0.3, [0.0, 0.1, 0.3]) == ("edge", 0.8)          # clipped to the feasible range
    assert es("MLP", "dropout", 0.8, [0.2, 0.4, 0.8]) == ("natural bound", None)
    assert es("MLP", "hidden_dim", 8, [8, 15, 30]) == ("edge", 4)               # integer knob
    assert es("Transformer", "d_model", 16, [16, 32]) == ("edge", 8)          # multiple of nhead
    assert es("CNN", "width", 0.125, [0.125, 0.25]) == ("natural bound", None)  # narrower CNNs do not build
    assert es("Ours", "lam", 0.03, [0.03, 0.1, 0.3]) == ("edge", 0.01)        # last step clipped to the limit
    assert es("Ours", "lam", 0.01, [0.01, 0.03, 0.1]) == ("declared limit", None)
    assert es("PINN", "beta", 3.2, [0.2, 0.8, 3.2]) == ("edge", 8.0)
    assert es("PINN", "beta", 8.0, [0.8, 3.2, 8.0]) == ("declared limit", None)
    saved = dict(plans.ACCEPTED_EDGES)
    try:
        plans.ACCEPTED_EDGES[("CNN", "lr")] = 1.0
        assert es("CNN", "lr", 1.0, [0.5, 1.0]) == ("accepted", None)
    finally:
        plans.ACCEPTED_EDGES.clear(); plans.ACCEPTED_EDGES.update(saved)


def test_every_edge_suggestion_builds():
    """the extension select_hp suggests at either edge of every knob of the current grids is a buildable model"""
    import plans
    x = torch.rand(4, 17)
    for m in plans.SECONDARY:
        for k, vals in plans.knob_values(m).items():
            for v in (vals[0], vals[-1]):
                st, nxt = plans.edge_status(m, k, v, vals)
                if st != "edge":
                    continue
                ov = {k: nxt, **({"dim_ff": 2 * nxt} if k == "d_model" else {})}
                model = build_model(make_config(m, ov)).eval()
                with torch.no_grad():
                    out = model.predict(x) if hasattr(model, "predict") else model(x)
                assert out.shape[0] == 4, (m, k, nxt)


def test_selection_is_refused_unless_usable(tmp_path, monkeypatch):
    import json as _json
    import plans
    sha = plans.grid_sha("hp", "LSTM")
    entry = dict(tag="t", overrides=dict(lr=0.01), edge_warnings=[], open_edges=[], grid_sha=sha, complete_grid=True)
    path = tmp_path / "sel.json"
    monkeypatch.setitem(plans.SELECTED, "main", str(path))
    monkeypatch.delenv("SOH_ALLOW_PARTIAL_SELECTION", raising=False)

    def use(**kw):
        path.write_text(_json.dumps({"LSTM": dict(entry, **kw)}))
        return plans.selected_overrides("LSTM")
    assert use() == dict(lr=0.01)
    for bad in (dict(open_edges=["EDGE: lr=0.1 ..."]), dict(grid_sha="other"), dict(complete_grid=False),
                dict(edge_warnings=["no valid configuration"])):
        with pytest.raises(RuntimeError):
            use(**bad)
    monkeypatch.setenv("SOH_ALLOW_PARTIAL_SELECTION", "1")
    assert use(complete_grid=False) == dict(lr=0.01)
    plans.grid_sha.cache_clear()                                   # the fingerprint covers the edge rule
    before = plans.grid_sha("hp", "Ours")
    monkeypatch.setitem(plans.WEIGHT_LIMITS, ("Ours", "lam"), (0.001, 10.0))
    plans.grid_sha.cache_clear()
    assert plans.grid_sha("hp", "LSTM") == sha and plans.grid_sha("hp", "Ours") != before
    plans.grid_sha.cache_clear()                                   # monkeypatch restores the limits afterwards


def test_stale_config_detection():
    sys.path.insert(0, os.path.join(ROOT, "experiments"))
    from run import config_diff
    ov = dict(lr=0.02, warmup_lr=0.004, final_lr=4e-4, alpha=0.35, beta=0.2)
    cfg = make_config("PINN", ov)
    assert config_diff(cfg, "PINN", ov) == {}
    assert config_diff(dict(cfg, threads=2), "PINN", ov) == {}                    # performance-only key ignored
    old = {k: v for k, v in cfg.items() if k != "dropout"}                         # pre-370d6ae run: hard-coded 0.2
    assert config_diff(old, "PINN", ov) == {}
    assert set(config_diff(old, "PINN", dict(ov, dropout=0.0))) == {"dropout"}
    assert set(config_diff(cfg, "PINN", dict(ov, lr=0.05))) == {"lr"}
    ours = make_config("Ours", dict(lam=0.1))
    assert set(config_diff(ours, "Ours", dict(lam=0.1, enc_dropout=0.1, pred_dropout=0.2, H_dropout=0.2))) == {
        "enc_dropout", "pred_dropout", "H_dropout"}                              # a changed default is detected
    assert config_diff(dict(ours, extra_key=1), "Ours", dict(lam=0.1)) == {"extra_key": (1, "<absent>")}


def test_train_step_runs_for_every_model():
    torch.manual_seed(0)
    batch = (torch.rand(16, 17) * 2 - 1, torch.rand(16, 17) * 2 - 1, torch.rand(16, 1), torch.rand(16, 1))
    for name in ["MLP", "CNN", "LSTM", "Transformer", "PINN", "Ours", "Ours-noTask2", "Ours-noMTL", "Ours-noatten"]:
        cfg = make_config(name)
        model = build_model(cfg)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        logs = train_step(model, cfg, batch, opt)
        assert math.isfinite(logs["loss"]), name


# ------------------------------------------------------------------------- PINN4SOH reference equivalence
@pytest.mark.skipif(not os.path.isdir(PINN4SOH), reason="reference code not downloaded")
def test_models_match_pinn4soh_reference():
    sys.path.insert(0, PINN4SOH)
    from Model.Compare_Models import CNN as RefCNN  # noqa: E402
    from Model.Compare_Models import MLP as RefMLP  # noqa: E402
    from Model.Model import Solution_u  # noqa: E402
    for ours, ref in [(dict(init="compare"), RefMLP), (dict(init="solution_u"), Solution_u)]:
        torch.manual_seed(0); a = build_model(make_config("MLP", ours))
        torch.manual_seed(0); b = ref()
        for p, q in zip(a.parameters(), b.parameters()):
            assert torch.equal(p, q)
    torch.manual_seed(0); a = build_model(make_config("CNN"))
    torch.manual_seed(0); b = RefCNN()
    sa, sb = a.state_dict(), b.state_dict()                     # parameters *and* BatchNorm buffers at construction
    assert len(sa) == len(sb) and all(torch.equal(u, v) for u, v in zip(sa.values(), sb.values()))
    a.eval(); b.eval()
    x = torch.rand(8, 17)
    assert torch.allclose(a(x), b(x), atol=1e-6)
