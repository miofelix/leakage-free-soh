# Each cell as its own reference

**Battery state of health from a routine charge, read against the cell's own first charges.**

An incremental capacity peak at 3.83 V can belong to a new cell charged at 6 A or to an aged cell charged at 4 A. The
operating condition moves the peak as much as ageing does, so a charge curve needs a reference. This repository provides
one: the *self-referenced incremental capacity* (SRIC) representation pairs each charge with its change from the cell's
first charges. It uses only records available at the time of estimation and no capacity measurement of the cell.

![Workflow: the charge curve and statistics enter directly and as changes from the cell's first charges](docs/method.svg)

## Results

Mean absolute percentage error (%) on all finite feature records of 185 cells under 17 operating conditions:

| Estimator | XJTU, new cells | XJTU, new conditions | TJU, new cells | TJU, new conditions |
|---|---|---|---|---|
| PINN4SOH (our reproduction) | 1.27 | 6.43 | 0.78 | 4.27 |
| PI-MTL (our reproduction) | 1.28 | 3.65 | 0.69 | 2.98 |
| Same trees, no self-reference | 0.86 | 2.50 | **0.46** | 1.87 |
| Same trees, window total instead of the curve | 0.86 | 2.15 | 0.61 | **1.55** |
| **SRIC-GBR** | **0.80** | **2.14** | 0.52 | 1.63 |

* **Lower error than both reproduced physics-informed networks in all four evaluations**: 38% and 25% below PI-MTL for new
  cells, 41% and 45% for operating conditions absent from training.
* **The self-reference improves transfer**: with the learner fixed, it lowers the mean transfer error on both datasets.
* **The instrument requirement is explicit**: voltage offsets up to 2 mV and current gain errors up to 1% add at most 0.03
  percentage points to the XJTU error of 0.80%; the voltage-resolved curve pays off for added voltage noise below about 0.5 mV.
* **No GPU needed**: fitting on 16 789 charges and estimating 5368 takes 2.4 s on four CPU threads.

![Error of the estimate under voltage offsets and voltage noise](docs/sensor.svg)

The XJTU cells informed the design and the model selection. TJU was evaluated under a protocol recorded beforehand, with two
changes made after its first results; the pooling, the scoring of all records and the error propagation are post-hoc
analyses. [ext_study/PROTOCOL.md](ext_study/PROTOCOL.md) gives the details.

## Why "leakage-free"

The data loader released with PINN4SOH scales every battery, test batteries included, by its own entire record. The scaled
cycle index then reveals the progress through the test: a 25-nearest-neighbour regressor on that index alone reaches 0.93%
error without reading a single charge, and 2.45% once the scale comes from the training cells. Everything reported above uses
training-cell scaling and a causal reference.

## What is here

* SRIC features and SRIC-GBR, with the ablations, cross-validation, transfer tests, uncertainty scores and error propagation;
* a re-implementation of PI-MTL (Zhu et al., AAAI 2026) and the five baselines of its paper, trained in one framework and
  tuned by one rule;
* the external validation on TJU, and tests of the causality of every test-cell input.

Quick check without any data:

```bash
git clone https://github.com/miofelix/leakage-free-soh && cd leakage-free-soh
python3.10 -m venv .venv
.venv/bin/pip install -r requirements.lock.txt --extra-index-url https://download.pytorch.org/whl/cu124
.venv/bin/python -m pytest -q tests/
```

This is the code of the article

> Yuntao Yue, Yu Fan, Peilin Ji, Yuanqi Shen. *Each cell as its own reference: self-referenced charge curves for battery state-of-health estimation across operating conditions.* Manuscript, 2026.

## Layout

| Path | Content |
|---|---|
| `src/mtlsoh/` | PINN4SOH's XJTU pipeline, the leakage-free scaling, PI-MTL and the baselines, the trainer |
| `experiments/`, `results/` | reproduction of PI-MTL and the baselines: experiment plans, launcher, development-split selection, the references on the cycle index alone; selected configurations and per-run summaries |
| `ic_study/` | IC curves from the raw XJTU records (`xjtu_raw.py`), SRIC inputs and the networks on them (`registry.py`, `models_ic.py`: SRIC-Net = `ICReg-*`, SRIC-PINN = `ICPINN-*`), the causal reference of the test cells (`causal_ref.py`) and the inference of saved runs with it (`causal_infer.py`, check: `check_fresh_run.py`), development selection, test, cross-validation and transfer runs, summaries in `results/` |
| `paper/` | the trees (SRIC-GBR and its references), the reference rule, the model selection, the uncertainty scores, the sensitivity analyses, the analyses of the supplementary material (`peak_shift.py`, `subwindow_importance.py`, `measured_capacity.py`, `uq_cells.py`, `transfer_diag.py`, `pair_seeds.py`, `rw1_case.py`, `allrows.py`, `es_overlap.py`, `es_cells.py`, `xjtu_temperature.py`), the propagation of voltage and current errors (`sensor_error.py`), the TJU charge lead time (`tju_lead.py`), the scatter of the measured labels (`label_noise.py`), the run time of SRIC-GBR (`time_gbr.py`), and the scripts that write the tables (`tables/`), figures (`figures/`) and numbers (`results/paper_numbers.json`) of the article (the manuscript itself is not included) |
| `ext_study/` | external validation on TJU: protocol (`PROTOCOL.md`), IC curves and their alignment with the feature rows (`ext_raw.py`, check: `--check`), trees, networks, the scoring of every recorded row (`ext_allrows.py`), summaries in `results/` |
| `tests/` | invariants of the reproduction, causality of the test inputs (with a replay of a test cell's first charges), restart of the IC launcher and the TJU alignment (see [Tests](#tests)) |

Model names in the code: `Ours` is the reproduced PI-MTL (named as in its paper), `PINN` is PINN4SOH, `GBR:SRIC` is
SRIC-GBR; `_lf` marks the leakage-free scaling and no suffix the per-battery scaling of PINN4SOH.

## Setup

Python 3.10; PyTorch 2.6 (a CUDA GPU for the networks; the trees run on the CPU).

```bash
python3.10 -m venv .venv
.venv/bin/pip install -r requirements.lock.txt --extra-index-url https://download.pytorch.org/whl/cu124
bash scripts/get_data.sh   # PINN4SOH at a pinned commit (feature CSVs of XJTU and TJU); XJTU CSVs sha256-checked
```

The raw cycling records, from which the IC curves are extracted, are not redistributed:

* XJTU (Wang et al., *Nat. Commun.* 15:4332, 2024): the per-battery `.mat` files from the Google Drive folder linked
  on the dataset authors' page (<https://wang-fujin.github.io/>), which also links Zenodo record 10963339 (on the one
  file checked, 2C battery 1, the Zenodo archive has the same size and identical content over the 5.3 MB that could be
  downloaded), under `data/raw/xjtu_gdrive/Batch-*/`, then `python ic_study/xjtu_raw.py` -> `data/raw/derived/ic_curves.npz` and
  `python ic_study/transient.py` -> `data/raw/derived/ic_leadtime.npz` (lead times to the window, read by the
  summaries of step 2);
* TJU (Zhu et al., *Nat. Commun.* 13:2261, 2022; doi:10.5281/zenodo.6405084): `Dataset_{1,2,3}*.zip` extracted to
  `data/raw/tju_hf/extracted/`, then `python -I ext_study/ext_raw.py` -> `data/raw/derived/ext_ic_curves.npz` and
  `python -I ext_study/ext_raw.py --check` -> `ext_study/results/tju_alignment.json` (every feature row's discharge
  capacity matches exactly one raw cycle of its cell) and `ext_study/results/tju_row_cycle.json` (the raw cycle
  number of every feature row, so that the charges can be taken from the raw records without the capacity column).

SHA-256 checksums of the raw files used (the 55 XJTU `.mat` files and the three TJU archives) are in `data/raw.sha256`;
check them with `(cd data/raw && sha256sum -c ../raw.sha256)`.

## Reproducing the results

Every script states its inputs, outputs and options in its docstring. In order:

1. **PI-MTL and the baselines** (development-split selection with both scalings, table runs, references on the cycle
   index alone): `bash scripts/run_all.sh` (`experiments/plans.py`, `launch.py`, `select_hp.py`).
2. **Networks on the SRIC input**, each step for both scalings (`icdev` and `icdev_lf`, and so on):
   ```bash
   python ic_study/run_ic.py --exp icdev        # development screening; then
   python ic_study/select_ic.py --exp icdev     # -> ic_study/results/selected_icdev.json
   python ic_study/run_ic.py --exp ictest       # likewise iccv, icpair, icpdev, icdpair (and the _lf variants)
   python ic_study/summarize_ic.py              # -> ic_study/results/summary_*.json, summary_ic.md
   ```
   `run_ic.py` writes, next to each run's `pred.npz`, the predictions with the causal reference of the test cells
   (`pred_causal.npz`, `pred_causal_clip.npz`), which the summaries score; for runs made before, use
   `python ic_study/causal_infer.py --exps ... --models ...`. A restarted launch reruns a job only if its result json
   is missing and writes missing causal predictions of a saved run from its checkpoint (each archive is written to a
   `.part` file and renamed when complete); each worker writes only the predictions of its own run, so parallel
   workers never write the same archive. After the workers finish, the launcher lists every job still without its
   outputs (a failed fit or causal inference is logged in `ic_study/logs/`) and exits with status 1.
   `python ic_study/check_fresh_run.py` retrains one run and checks the three files against the saved ones.
3. **Trees**: `OMP_NUM_THREADS=1 python paper/gbr_baselines.py` (with the 25-NN on the cycle index, also fitted per
   protocol or charge current, `kNN_t_run`; and `--dev`, `--dev-pairs`; the earlier,
   non-causal reference with `SRIC_CAUSAL_TEST=0 ... --tag archived`; the running reference also for the training
   cells with `SRIC_CAUSAL_TRAIN=1 ... --tag causaltrain`); `python paper/gbr_sensitivity.py`; the
   reference rule `python paper/ref_rule_dev.py` (dev) and `SRIC_REF_RULE=first10|median python paper/gbr_baselines.py
   --tag first10|median` (test).
   Once the trees' predictions exist: the network with inputs clipped to the training range
   (`python ic_study/clip_infer.py --exps ... --models ICPINN-dh`) and the summaries of the blends and clipped inputs
   (`python ic_study/summarize_ic.py --hybrid ICPINN-dh:SRICcv`, `--clip ICPINN-dh`, and both together).
4. **Model selection**: first round `python paper/hybrid_dev.py --model ICPINN-dh --gbr-input SRICcv`, second round
   `python paper/transfer_dev.py` (with the causal reference of the article); both rounds as they were run, with the
   earlier, non-causal reference of the evaluated cells (trees of step 3 with `SRIC_CAUSAL_TEST=0 ... --dev --tag
   archived` and `--dev-pairs --tag archived`; clipped inputs of all four networks with `python ic_study/clip_infer.py
   --exps icpdev icdpair icpdev_lf icdpair_lf --models ICReg-d ICPINN-d ICReg-dh ICPINN-dh`):
   `SRIC_CAUSAL_TEST=0 python paper/hybrid_dev.py --model ICPINN-dh --gbr-input SRICcv --tag archived` and
   `SRIC_CAUSAL_TEST=0 python paper/transfer_dev.py --tag archived` -> `paper/results/*_archived.json` (supplementary
   material, tables of the selection as run). With the default four networks, `transfer_dev.py` writes the leakage-free
   winner only if all 18 candidates are scored.
5. **Uncertainty**: `python paper/uq_trees.py --part dev`, then `--part test`.
6. **External validation** (`ext_study/PROTOCOL.md`): `OMP_NUM_THREADS=1 python ext_study/ext_gbr.py`;
   `python ext_study/ext_nets.py --phase dev`, `--select`, `--phase test`, `--phase frozen` (and the same with
   `--models Transformer`); the post-hoc extension of the learning-rate grid, `--phase ext-dev --models Ours PINN`,
   `--select-ext`, `--phase ext-test --models Ours PINN`; `python ext_study/ext_summary.py` (single runs and seed
   ensembles); `OMP_NUM_THREADS=1 python ext_study/ext_allrows.py`. The original protocol (earlier reference of the
   test cells): `SRIC_CAUSAL_TEST=0 OMP_NUM_THREADS=1 python ext_study/ext_gbr.py --tag archived` ->
   `ext_study/results/gbr_ext_archived.json`, then `python ext_study/ext_summary.py --tag archived`.
7. **Analyses of the supplementary material**: `python paper/peak_shift.py`, `python paper/xjtu_temperature.py`,
   `OMP_NUM_THREADS=2 python paper/subwindow_importance.py`, `python paper/measured_capacity.py`,
   `python paper/label_noise.py`, `python paper/uq_cells.py`, `python paper/transfer_diag.py --models MLP CNN LSTM
   Transformer PINN Ours GBR:F17 ICPINN-dh ICPINN-dh-clip HYB:ICPINN-dh+SRICcv HYB:ICPINN-dh-clip+SRICcv GBR:SRICcv
   GBR:SRIC --prot lf pp` and, for the seed ensembles and the cycle-index controls, `python paper/transfer_diag.py
   --models MLP+ens CNN+ens LSTM+ens Transformer+ens PINN+ens Ours+ens ICPINN-dh+ens ICPINN-dh-clip+ens ICReg-dh+ens
   ICPINN-d+ens ICReg-d+ens GBR:kNN_t GBR:kNN_t_run` and, for the trees without the cycle index, `python
   paper/transfer_diag.py --models GBR:SRICnot --prot lf`; `python paper/pair_seeds.py` (every seed of the reproduced networks
   in the 15 pairs); `OMP_NUM_THREADS=1 python paper/allrows.py`; `python paper/sensor_error.py` (errors added to the raw XJTU records of the
   test cells; reads `paper/results/allrows.json` as a check); then, since
   `paper/rw1_case.py` reads its output and the archived CV summary (from the archived trees of step 3), `python
   ic_study/summarize_ic.py --exps iccv_lf --archived` and `python paper/rw1_case.py`; `python paper/es_overlap.py`;
   early stopping of PI-MTL on whole validation cells (12 network fits on GPUs): `python paper/es_cells.py --run
   --gpus 0 1 2`, then `python paper/es_cells.py --summary`; `python -I paper/tju_lead.py` (TJU raw records); run time of SRIC-GBR (Section 3.2): `OMP_NUM_THREADS=4 python
   paper/time_gbr.py`.
8. **Tables and figures**:
   ```bash
   python paper/make_tables.py --proposed GBR:SRIC      # -> paper/tables/*.tex, paper/results/paper_numbers.json
   python ext_study/ext_tables.py                       # -> paper/tables/tju_*.tex
   python paper/make_figures.py
   python paper/make_result_figures.py --proposed GBR:SRIC --extra ICPINN-dh
   python ext_study/ext_figures.py
   ```

The table and figure scripts also read the per-run predictions (`paper/results/raw/`, `ic_study/runs/`,
`ext_study/runs/`), which are not tracked because of their size; the summaries, the generated tables and figures
and the numbers quoted in the article are.

## Tests

```bash
.venv/bin/python -m pytest -q tests/
```

In a fresh clone (no data), the tests of the models, the losses, the configuration and selection rules, the causal
reference on synthetic records (also before a cell's first measured curve), the restart rule of the IC launcher (also
with two workers on one setting) and the recorded TJU alignment summary run; the others are skipped with the reason
shown by `pytest -rs`. After `bash scripts/get_data.sh` the split counts, the training-statistic scaling (against
extrema computed explicitly on the training cells, and unchanged earlier rows when a test record is truncated) and the
comparison with PINN4SOH's reference models also run; with `data/raw/derived/ic_curves.npz` (step "XJTU" above), the
causality of the test cells' inputs and a replay of XJTU Satellite battery 8, whose first charge has no valid curve:
its inputs computed from its record up to the end of charge c equal those computed from the whole record, before and
after the first curve arrives; with the raw TJU records, the recomputation of the alignment on two cells and, from the
row-to-cycle map `ext_study/results/tju_row_cycle.json` without the discharge capacity
(`ext_study/ext_raw.py: curves_from_map`), the curves of one cell per batch.

## License and credits

The code is released under the MIT License ([LICENSE](LICENSE)). The datasets are not redistributed; they are
available from their authors under their own terms. The XJTU pre-processing and the MLP, CNN and PINN baselines
follow PINN4SOH (Wang et al., 2024; <https://github.com/wang-fujin/PINN4SOH>); PI-MTL is re-implemented from its
paper (Zhu et al., 2026), as no official code was available.

## Citation

Please cite the article (see [CITATION.cff](CITATION.cff)); the reference will be completed on publication.
