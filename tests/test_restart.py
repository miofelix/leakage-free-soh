"""Restart of the IC launcher: a run whose result json exists but whose causal test predictions are missing (an
interruption or a failed causal_infer call after the json was written) is not complete, so a restart writes them.

  python -m pytest -q tests/test_restart.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in ("src", "ic_study"):
    sys.path.insert(0, os.path.join(ROOT, p))

import causal_infer  # noqa: E402
import run_ic  # noqa: E402


def _touch(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").close()


def test_missing_causal_predictions_mark_the_run_incomplete(tmp_path, monkeypatch):
    monkeypatch.setattr(run_ic, "HERE", str(tmp_path))
    job = dict(exp="iccv_lf", model="ICPINN-dh", setting="cv:0:0", seed=0, overrides={}, tag="lr0.005")
    res, run_dir = run_ic.paths(job)
    assert not run_ic.done(job)
    _touch(res)
    _touch(os.path.join(run_dir, "model.pt"))
    assert run_ic.causal_missing(job) and not run_ic.done(job)
    _touch(os.path.join(run_dir, "pred_causal.npz"))          # interrupted between the two files
    assert not run_ic.done(job)
    _touch(os.path.join(run_dir, "pred_causal_clip.npz"))
    assert run_ic.done(job)
    for other in (dict(job, exp="icdev_lf"), dict(job, model="PINN")):   # dev runs and models without references
        _touch(run_ic.paths(other)[0])
        assert not run_ic.causal_missing(other) and run_ic.done(other)


def test_interrupted_archive_write_leaves_the_run_incomplete(tmp_path, monkeypatch):
    """causal_infer writes each archive to a .part file and renames it only after a complete write"""
    monkeypatch.setattr(run_ic, "HERE", str(tmp_path))
    job = dict(exp="iccv_lf", model="ICPINN-dh", setting="cv:0:0", seed=0, overrides={}, tag="lr0.005")
    res, run_dir = run_ic.paths(job)
    _touch(res)
    _touch(os.path.join(run_dir, "model.pt"))
    causal_infer.savez_atomic(os.path.join(run_dir, "pred_causal.npz"), y_pred=np.arange(3.0))
    assert np.array_equal(np.load(os.path.join(run_dir, "pred_causal.npz"))["y_pred"], np.arange(3.0))

    def interrupted(f, **arrays):                      # a write that stops half-way
        f.write(b"PK\x03\x04 truncated")
        raise OSError("interrupted")
    monkeypatch.setattr(causal_infer.np, "savez_compressed", interrupted)
    dst = os.path.join(run_dir, "pred_causal_clip.npz")
    with pytest.raises(OSError):
        causal_infer.savez_atomic(dst, y_pred=np.arange(3.0))
    assert not os.path.exists(dst) and not run_ic.done(job)


def test_parallel_workers_write_only_their_own_run(tmp_path, monkeypatch):
    """two workers that restart two seeds of one setting at the same time each write the causal predictions of
    their own seed only, so they never write the same archive"""
    import threading
    import registry
    monkeypatch.setattr(registry, "CAUSAL_TEST", registry.CAUSAL_TEST)     # restored after the workers set it
    monkeypatch.setattr(run_ic, "HERE", str(tmp_path))
    calls = []
    monkeypatch.setattr(causal_infer, "one_setting", lambda args: calls.append(args) or [])
    jobs = [dict(exp="iccv_lf", model="ICPINN-dh", setting="cv:0:0", seed=s, overrides={}, tag="lr0.005")
            for s in (0, 1)]
    for job in jobs:                                   # saved runs without causal predictions
        res, run_dir = run_ic.paths(job)
        _touch(res)
        _touch(os.path.join(run_dir, "model.pt"))
    log = str(tmp_path / "log.txt")
    th = [threading.Thread(target=run_ic.worker, args=(None, [job], log, "test")) for job in jobs]
    for t in th:
        t.start()
    for t in th:
        t.join()
    assert sorted(c[4] for c in calls) == [("seed0",), ("seed1",)]
    assert not os.path.exists(log)


def test_causal_inference_skips_other_seeds(tmp_path, monkeypatch):
    """causal_infer.one_setting with a seed list leaves the other saved runs of the setting untouched"""
    monkeypatch.setattr(causal_infer, "HERE", str(tmp_path))
    for s in (0, 1):
        _touch(str(tmp_path / "raw" / "iccv_lf" / "ICPINN-dh@lr0.005" / "cv-0-0" / f"seed{s}.json"))
    _touch(str(tmp_path / "runs" / "iccv_lf" / "ICPINN-dh@lr0.005" / "cv-0-0" / "seed1" / "model.pt"))
    # seed0 has no checkpoint and seed1 (an empty, unreadable json) is not requested: nothing is read or written
    assert causal_infer.one_setting(("iccv_lf", "ICPINN-dh@lr0.005", "cv-0-0", False, ("seed0",))) == []
    with pytest.raises(ValueError):                    # without the seed list seed1 would be processed
        causal_infer.one_setting(("iccv_lf", "ICPINN-dh@lr0.005", "cv-0-0", False))


def test_failed_causal_inference_restores_the_reference_mode(tmp_path, monkeypatch):
    """an exception while the causal split is built leaves registry.CAUSAL_TEST as it was on entry, so the worker,
    which logs the error and continues, makes its next runs with the archived construction"""
    import json
    import registry
    monkeypatch.setattr(registry, "CAUSAL_TEST", False)
    monkeypatch.setattr(causal_infer, "HERE", str(tmp_path))
    raw = tmp_path / "raw" / "iccv_lf" / "ICPINN-dh@lr0.005" / "cv-0-0" / "seed0.json"
    _touch(str(raw))
    raw.write_text(json.dumps(dict(setting="cv:0:0", config=dict(normalization="train-stats"))))
    _touch(str(tmp_path / "runs" / "iccv_lf" / "ICPINN-dh@lr0.005" / "cv-0-0" / "seed0" / "model.pt"))

    def build(*args):
        if registry.CAUSAL_TEST:
            raise RuntimeError("causal split failed")
        return None
    monkeypatch.setattr(registry, "build_model_split", build)
    with pytest.raises(RuntimeError):
        causal_infer.one_setting(("iccv_lf", "ICPINN-dh@lr0.005", "cv-0-0", False, ("seed0",)))
    assert registry.CAUSAL_TEST is False


def test_launch_fails_and_lists_incomplete_jobs(tmp_path, monkeypatch, capsys):
    """after the workers have joined, a launch with a job lacking its outputs (a failed fit or causal inference that
    the worker only logged) or with a worker that died exits with status 1 and lists the incomplete jobs"""
    monkeypatch.setattr(run_ic, "HERE", str(tmp_path))
    jobs = [dict(exp="iccv_lf", model="ICPINN-dh", setting="cv:0:0", seed=s, overrides={}, tag="lr0.005") for s in (0, 1)]
    for j in jobs:
        res, run_dir = run_ic.paths(j)
        _touch(res)
        for f in ("pred_causal.npz", "pred_causal_clip.npz"):
            _touch(os.path.join(run_dir, f))
    log = str(tmp_path / "log.txt")
    assert run_ic.finish(jobs, [0, 0], log) == 0
    assert run_ic.finish([], [0], log) == 0
    assert run_ic.finish(jobs, [0, 1], log) == 1                       # a worker died, outputs complete
    os.remove(os.path.join(run_ic.paths(jobs[1])[1], "pred_causal_clip.npz"))
    capsys.readouterr()
    assert run_ic.finish(jobs, [0, 0], log) == 1
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("INCOMPLETE: 1 of 2 jobs") and out[1:] == ["  iccv_lf|ICPINN-dh@lr0.005|cv:0:0|s1"]
    assert open(log).read().count("INCOMPLETE") == 2
