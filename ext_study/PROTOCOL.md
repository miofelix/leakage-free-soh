# External validation of SRIC-GBR on TJU — protocol

The protocol of the external validation was committed to the development repository before any evaluation on the TJU
cells. Dated record (development repository; the history is available from the corresponding author on request): the
protocol was committed on 9 December 2026 at 08:29 (UTC+8); before that commit the TJU data were only prepared and
checked (curve extraction, split sizes, finite inputs), and no model was fitted on them. The first runs, the networks' dev phase and the trees
in all settings, started after the commit; their results were committed at 08:31 (trees), 09:39 (the networks'
learning rates, selected on the dev cells) and 10:26 (all network test runs). The changes after the first results
date from 15:27 the same day. This corrects an earlier version of this file, which said that the dev settings ran
before the commit; the timing is taken from the authors' development log and commit history. The sections "Data" to "Metrics and reporting" state what it fixed for
TJU (the original protocol). Two changes were made after its results were known, neither selected on TJU ("Changes after the first
results"), and further comparisons were added afterwards ("Added after the first evaluation"). The article reports
the protocol with the two changes; the supplementary material (Section "Original protocol of the TJU validation") reports
SRIC-GBR under the original protocol.

## Data
- **TJU** (Zhu et al., Nat. Commun. 13, 2261, 2022; Zenodo 10.5281/zenodo.6405084): 130 cells in three batches,
  NCA (66 cells, 3.5 Ah), NCM (55, 3.5 Ah), NCM+NCA (9, 2.5 Ah). Conditions (file prefix): NCA at 25 °C with 0.25C,
  0.5C or 1C charge and at 35/45 °C with 0.5C; NCM at 25/35/45 °C with 0.5C; NCM+NCA at 25 °C, 0.5C charge, 1C/2C/4C
  discharge. CC-CV charge to 4.2 V.
- Rows, statistics and labels: PINN4SOH's feature CSVs (16 charge statistics + discharge capacity per kept cycle),
  pre-processed as XJTU (mtlsoh.data): cycle-index column, per-battery 3-sigma filter on the features, SOH =
  capacity / nominal capacity.
- Scaling: leakage-free, with the minimum and maximum over the training batteries; t = 2k/K_max − 1, with K_max the
  longest training life. A column that is constant over the training rows maps to 0. The original protocol also
  ran every setting with the per-battery whole-record scaling of PINN4SOH; the article reports the leakage-free
  evaluation only (the per-battery scaling is analysed on XJTU).

## Inputs
- **SRIC**, as on XJTU: IC curve of the CC charge on 3.80–4.20 V (Q and dQ/dV on 32 bins; the XJTU window: same
  4.2 V cut-off and NCM/NCA chemistries), its reference difference, the 16 statistics, their reference differences
  and t (161 numbers). Reference: the mean of the cell's first 10 rows kept by the 3-sigma filter over its whole
  record (the reference of the article at the time; for test cells changed afterwards, see below). Implementation
  note (added on 11 December 2026; the protocol is unchanged): `ext_data.pair_delta` gives each row the mean of the
  kept rows up to it until ten have accumulated, and of the first ten thereafter; the look-ahead lies in the filter,
  which decides from the whole record which rows are kept. Differences scaled
  by their training standard deviation. Curves from the raw data aligned to PINN4SOH's rows by the discharge capacity
  (ext_study/ext_raw.py: every row of all 130 cells matched; 2 of 57,465 rows without a curve take the previous one).
  Every TJU charge with a curve reaches 3.80 V at least 249 s after the start of its CC phase (paper/tju_lead.py ->
  paper/results/tju_lead.json).
- **SRIC-stat** = the 16 statistics, their reference differences and t (33 numbers).
- **F17** = the 16 statistics + t (the inputs of PINN4SOH and PI-MTL).

## Estimators
- **SRIC-GBR**: HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, early_stopping=False,
  random_state=0) — the XJTU settings, untuned; one fit per setting (ext_study/ext_gbr.py). The same learner on F17
  ("GBR (16 statistics + t)"), on SRIC-stat and, as an ablation, on SRIC without the reference differences.
- **PI-MTL** and **PINN4SOH** (reproduced models, ext_study/ext_nets.py): the XJTU dev-selected configuration of the
  leakage-free evaluation, with the learning rate (and its warm-up and final values) re-selected per batch on its dev
  setting from {0.2, 1, 5} × the XJTU value, by the mean dev MAPE of 3 seeds (ties to 1). The networks are thus tuned
  on each batch; SRIC-GBR is not.

## Settings (per batch: TJU-NCA, TJU-NCM, TJU-NCMNCA)
- **Fixed split** (PINN4SOH): cells at 1-based positions of the sorted file list ending in 5/9 (NCA, NCM+NCA) or 4/8
  (NCM) are test cells (13, 11 and 2 cells). Networks: 5 seeds.
- **Dev** (networks' learning rate only): training cells of the fixed split ending in 3/7 held out.
- **Battery-level CV**: 4 folds, cells permuted within each condition (seed 0) and dealt to the folds in turn across
  conditions; one repetition (every cell tested once). Networks: 3 seeds.
- **Transfer**: leave one condition out (5 + 3 + 3 settings), training on all cells of the other conditions of the
  batch. Networks: 3 seeds.

## Metrics and reporting
- MAPE (and RMSE) of SOH on the first cycle of every test pair, as on XJTU. Fixed split: per batch (networks: mean
  over seeds).
- CV: per-cell MAPE; paired per-cell difference to PI-MTL (mean ± bootstrap SE) and cells won.
- Transfer: per setting; mean over the settings, paired per-setting differences (± SD / √n) and settings won.

## Changes after the first results
Both were made after the TJU test results of the original protocol were known; neither was selected on TJU.
- **Causal reference of the test cells.** The reference of a test cell is built from the cycles recorded so far: the
  mean of the first 10 cycles kept by the 3-sigma filter applied to those cycles, the rule selected on the XJTU dev
  cells for the article (paper/ref_rule_dev.py, ic_study/causal_ref.py), applied to TJU unchanged. Training cells keep
  the reference from their whole record.
- **Networks at their XJTU learning rate.** The dev cells of a batch include cells of every condition but one (the 2C
  discharge of the NCM+NCA batch), so in the transfer settings the networks are also run at their XJTU learning rate
  (factor 1; `ext_nets.py --phase frozen`), which uses no TJU label.

SRIC-GBR under both references (trees of the original protocol: results/gbr_ext_archived.json;
`ext_summary.py --tag archived` -> results/ext_summary_archived.{json,md}; table: ext_tables.py -> tju_protocol_lf),
with the pooling of the article: fixed split 0.46 / 0.30 / 1.16 % (NCA / NCM / NCM+NCA) under the original protocol and
0.47 / 0.30 / 1.10 % as reported; CV (mean over the 130 cells) 0.47 % and 0.51 % (PI-MTL 0.68 %; on the nine NCM+NCA cells 0.69 % and
0.83 %, PI-MTL 0.76 %); transfer 1.56 % and
1.63 % (PI-MTL 3.58 % with its re-selected and 2.91 % with its XJTU learning rate).

## Added after the first evaluation
Additional comparisons, reported in the article; none of them changes a choice of the protocol above.
- **Transformer**, the most accurate reproduced network in the XJTU CV, treated like PI-MTL and PINN4SOH.
- **Seed ensembles** of the networks (the mean of the seeds' predictions), beside their single-run means
  (ext_summary.py).
- **Pooling and strata**: bootstrap strata (batch, condition); the pooled CV as the mean over the 130 cells and over
  the 26 fixed-split test cells, which take no part in the networks' learning-rate selection (the mean over the 12
  folds is also in the summaries).
- **Further input variants of the trees**: the window charge Q(4.20 V) − Q(3.80 V) and its reference difference in
  place of the curve (SRICq), and SRIC without t (SRICnot).
- **Cycle-index controls**: the 25-nearest-neighbour regressor on t alone (kNN_t), and the same fitted, for each test
  cell, on the training cells of its condition, or in the transfer settings on those with its charge rate, and on all
  training cells if there are none (kNN_t_run; ext_gbr.py).
- **Learning-rate grid extension** (sensitivity): PI-MTL and PINN4SOH selected the lowest factor, 0.2, on NCA and NCM;
  the factor 0.04 is added on their dev setting (`ext_nets.py --phase ext-dev`, `--select-ext` ->
  results/nets_lr_extension.json), and where it would be chosen the test settings are run at it (`--phase ext-test`).
  The selection of the protocol is unchanged.
- **Every recorded row** of the test cells (ext_allrows.py -> results/allrows_ext.json).
- **Alignment check**: `python -I ext_raw.py --check` -> results/tju_alignment.json (every row's discharge capacity
  matches exactly one raw cycle of its cell).

Summaries: ext_summary.py -> results/ext_summary.{json,md}; tables of the article: ext_tables.py.
