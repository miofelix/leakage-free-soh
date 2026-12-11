# External validation (TJU) — summary

MAPE in %. CV MAPE: mean over the folds (4 per batch; pooled: the 12 folds, batches weighted equally) and mean over the cells of the per-cell MAPE (the article's CV values); CV Δ: paired per-cell difference to PI-MTL, mean over the cells (± stratified bootstrap SE), so it is the difference of the cell means; won = cells more accurate than PI-MTL. Transfer: mean over the leave-one-condition-out settings; Δ per setting (± SD/√n) against PI-MTL at its re-selected learning rate, won = settings; the article's Table 3 pairs the transfer against PI-MTL at its XJTU learning rate (factor 1, listed below each table).

## lf — TJU-NCA

| Model | fixed MAPE | fixed RMSE | CV MAPE (fold mean) | CV MAPE (cell mean) | CV Δ (cell mean) | won | transfer MAPE | Δ | won |
|---|---|---|---|---|---|---|---|---|---|
| SRIC-GBR | 0.47 | 0.58 | 0.48 | 0.59 | -0.20 ± 0.07 | 40/66 | 2.63 | -3.50 ± 1.63 | 5/5 |
| SRIC-stat-GBR | 0.69 | 0.77 | 0.79 | 0.86 | +0.07 ± 0.07 | 27/66 | 3.01 | -3.12 ± 1.48 | 5/5 |
| GBR (curve + 16 statistics) | 0.35 | 0.50 | 0.42 | 0.50 | -0.29 ± 0.06 | 52/66 | 3.18 | -2.95 ± 1.60 | 4/5 |
| GBR (17 statistics) | 0.61 | 0.70 | 0.75 | 0.81 | +0.01 ± 0.05 | 26/66 | 3.81 | -2.32 ± 0.97 | 5/5 |
| GBR (window charge + 16 statistics) | 0.51 | 0.62 | 0.60 | 0.72 | -0.08 ± 0.07 | 34/66 | 2.06 | -4.07 ± 1.60 | 5/5 |
| GBR (SRIC without cycle index) | 0.49 | 0.61 | 0.52 | 0.65 | -0.14 ± 0.07 | 40/66 | 2.84 | -3.28 ± 1.72 | 5/5 |
| 25-NN (cycle index) | 2.28 | 2.50 | 2.60 | 3.35 | +2.56 ± 0.16 | 3/66 | 4.46 | -1.67 ± 0.56 | 5/5 |
| 25-NN (cycle index, per condition) | 2.10 | 2.14 | 2.22 | 2.07 | +1.28 ± 0.13 | 5/66 | 4.38 | -1.75 ± 0.54 | 5/5 |
| PI-MTL | 0.60 | 0.66 | 0.72 | 0.79 | – | – | 6.13 | – | – |
| PINN4SOH | 0.64 | 0.69 | 0.86 | 0.94 | +0.15 ± 0.04 | 17/66 | 10.18 | +4.06 ± 4.20 | 3/5 |
| Transformer | 0.57 | 0.67 | 0.67 | 0.72 | -0.07 ± 0.04 | 41/66 | 3.91 | -2.22 ± 1.25 | 4/5 |
| PI-MTL (seed ensemble) | 0.58 | 0.64 | 0.71 | 0.76 | -0.04 ± 0.01 | 63/66 | 4.74 | -1.38 ± 0.99 | 4/5 |
| PINN4SOH (seed ensemble) | 0.61 | 0.64 | 0.84 | 0.90 | +0.11 ± 0.05 | 21/66 | 8.10 | +1.98 ± 3.25 | 4/5 |
| Transformer (seed ensemble) | 0.53 | 0.62 | 0.64 | 0.69 | -0.10 ± 0.04 | 44/66 | 3.44 | -2.69 ± 1.53 | 5/5 |
| PI-MTL, extended grid | 0.64 | 0.69 | 0.75 | 0.82 | +0.03 ± 0.02 | 28/66 | 8.24 | +2.11 ± 1.88 | 1/5 |
| PI-MTL, extended grid (seed ensemble) | 0.62 | 0.67 | 0.73 | 0.79 | -0.01 ± 0.02 | 33/66 | 7.98 | +1.86 ± 1.84 | 2/5 |

- SRIC-stat-GBR vs SRIC-GBR: CV +0.27 ± 0.05 (13/66 cells better); transfer +0.38 ± 0.27 (2/5 settings better)
- GBR (curve + 16 statistics) vs SRIC-GBR: CV -0.09 ± 0.03 (45/66 cells better); transfer +0.55 ± 0.37 (1/5 settings better)
- GBR (17 statistics) vs SRIC-GBR: CV +0.21 ± 0.04 (19/66 cells better); transfer +1.18 ± 0.72 (2/5 settings better)
- GBR (window charge + 16 statistics) vs SRIC-GBR: CV +0.13 ± 0.03 (12/66 cells better); transfer -0.57 ± 0.27 (4/5 settings better)
- GBR (SRIC without cycle index) vs SRIC-GBR: CV +0.06 ± 0.01 (20/66 cells better); transfer +0.22 ± 0.16 (2/5 settings better)
- 25-NN (cycle index) vs SRIC-GBR: CV +2.76 ± 0.15 (1/66 cells better); transfer +1.83 ± 1.34 (0/5 settings better)
- 25-NN (cycle index, per condition) vs SRIC-GBR: CV +1.48 ± 0.14 (4/66 cells better); transfer +1.75 ± 1.36 (1/5 settings better)
- PI-MTL vs SRIC-GBR: CV +0.20 ± 0.07 (26/66 cells better); transfer +3.50 ± 1.63 (0/5 settings better)
- PINN4SOH vs SRIC-GBR: CV +0.35 ± 0.09 (15/66 cells better); transfer +7.56 ± 4.75 (0/5 settings better)
- Transformer vs SRIC-GBR: CV +0.13 ± 0.05 (27/66 cells better); transfer +1.28 ± 0.53 (1/5 settings better)
- PI-MTL (seed ensemble) vs SRIC-GBR: CV +0.17 ± 0.07 (31/66 cells better); transfer +2.12 ± 0.69 (0/5 settings better)
- PINN4SOH (seed ensemble) vs SRIC-GBR: CV +0.31 ± 0.10 (20/66 cells better); transfer +5.48 ± 3.75 (1/5 settings better)
- Transformer (seed ensemble) vs SRIC-GBR: CV +0.10 ± 0.05 (30/66 cells better); transfer +0.81 ± 0.45 (1/5 settings better)
- PI-MTL, extended grid vs SRIC-GBR: CV +0.23 ± 0.07 (21/66 cells better); transfer +5.61 ± 3.45 (0/5 settings better)
- PI-MTL, extended grid (seed ensemble) vs SRIC-GBR: CV +0.20 ± 0.07 (26/66 cells better); transfer +5.36 ± 3.39 (0/5 settings better)
- PI-MTL, factor 1: transfer 4.68 (-1.45 ± 1.00 vs PI-MTL as selected)
- PINN4SOH, factor 1: transfer 7.47 (+1.34 ± 1.08 vs PI-MTL as selected)
- PI-MTL, factor 1 (seed ensemble): transfer 3.91 (-2.22 ± 1.35 vs PI-MTL as selected)
- PINN4SOH, factor 1 (seed ensemble): transfer 5.90 (-0.23 ± 0.29 vs PI-MTL as selected)
- SRIC-GBR vs PI-MTL, factor 1 (transfer): -2.05 ± 0.65 (5/5 settings better)
- SRIC-stat-GBR vs PI-MTL, factor 1 (transfer): -1.67 ± 0.55 (5/5 settings better)
- GBR (curve + 16 statistics) vs PI-MTL, factor 1 (transfer): -1.50 ± 0.62 (5/5 settings better)
- GBR (17 statistics) vs PI-MTL, factor 1 (transfer): -0.87 ± 0.30 (4/5 settings better)
- GBR (window charge + 16 statistics) vs PI-MTL, factor 1 (transfer): -2.62 ± 0.66 (5/5 settings better)
- GBR (SRIC without cycle index) vs PI-MTL, factor 1 (transfer): -1.84 ± 0.75 (4/5 settings better)
- 25-NN (cycle index) vs PI-MTL, factor 1 (transfer): -0.22 ± 0.81 (4/5 settings better)
- 25-NN (cycle index, per condition) vs PI-MTL, factor 1 (transfer): -0.30 ± 0.82 (4/5 settings better)
- PI-MTL vs PI-MTL, factor 1 (transfer): +1.45 ± 1.00 (1/5 settings better)
- PINN4SOH vs PI-MTL, factor 1 (transfer): +5.51 ± 4.41 (2/5 settings better)
- Transformer vs PI-MTL, factor 1 (transfer): -0.77 ± 0.36 (4/5 settings better)
- PI-MTL (seed ensemble) vs PI-MTL, factor 1 (transfer): +0.07 ± 0.18 (2/5 settings better)
- PINN4SOH (seed ensemble) vs PI-MTL, factor 1 (transfer): +3.42 ± 3.42 (2/5 settings better)
- Transformer (seed ensemble) vs PI-MTL, factor 1 (transfer): -1.24 ± 0.60 (4/5 settings better)
- PI-MTL, extended grid vs PI-MTL, factor 1 (transfer): +3.56 ± 2.84 (2/5 settings better)
- PI-MTL, extended grid (seed ensemble) vs PI-MTL, factor 1 (transfer): +3.31 ± 2.79 (2/5 settings better)

## lf — TJU-NCM

| Model | fixed MAPE | fixed RMSE | CV MAPE (fold mean) | CV MAPE (cell mean) | CV Δ (cell mean) | won | transfer MAPE | Δ | won |
|---|---|---|---|---|---|---|---|---|---|
| SRIC-GBR | 0.30 | 0.33 | 0.38 | 0.37 | -0.16 ± 0.05 | 36/55 | 0.84 | -1.31 ± 0.34 | 3/3 |
| SRIC-stat-GBR | 0.45 | 0.56 | 0.52 | 0.46 | -0.07 ± 0.03 | 39/55 | 1.87 | -0.28 ± 0.51 | 2/3 |
| GBR (curve + 16 statistics) | 0.29 | 0.33 | 0.35 | 0.36 | -0.17 ± 0.04 | 40/55 | 0.90 | -1.25 ± 0.39 | 3/3 |
| GBR (17 statistics) | 0.39 | 0.44 | 0.52 | 0.51 | -0.01 ± 0.03 | 34/55 | 1.84 | -0.32 ± 0.66 | 2/3 |
| GBR (window charge + 16 statistics) | 0.39 | 0.49 | 0.50 | 0.44 | -0.09 ± 0.03 | 38/55 | 1.36 | -0.79 ± 0.61 | 2/3 |
| GBR (SRIC without cycle index) | 0.31 | 0.35 | 0.39 | 0.39 | -0.14 ± 0.05 | 37/55 | 0.74 | -1.41 ± 0.26 | 3/3 |
| 25-NN (cycle index) | 0.97 | 1.14 | 1.10 | 1.04 | +0.51 ± 0.10 | 13/55 | 2.06 | -0.09 ± 0.21 | 2/3 |
| 25-NN (cycle index, per condition) | 0.64 | 0.80 | 0.71 | 0.74 | +0.21 ± 0.05 | 16/55 | 2.06 | -0.09 ± 0.21 | 2/3 |
| PI-MTL | 0.50 | 0.57 | 0.56 | 0.53 | – | – | 2.15 | – | – |
| PINN4SOH | 0.42 | 0.51 | 0.57 | 0.55 | +0.02 ± 0.02 | 18/55 | 2.58 | +0.43 ± 0.53 | 1/3 |
| Transformer | 0.36 | 0.40 | 0.49 | 0.47 | -0.06 ± 0.02 | 37/55 | 2.34 | +0.19 ± 0.62 | 1/3 |
| PI-MTL (seed ensemble) | 0.48 | 0.55 | 0.54 | 0.51 | -0.01 ± 0.00 | 52/55 | 2.05 | -0.11 ± 0.05 | 3/3 |
| PINN4SOH (seed ensemble) | 0.39 | 0.49 | 0.54 | 0.53 | +0.00 ± 0.02 | 22/55 | 2.48 | +0.32 ± 0.62 | 1/3 |
| Transformer (seed ensemble) | 0.33 | 0.37 | 0.47 | 0.44 | -0.09 ± 0.02 | 41/55 | 2.00 | -0.16 ± 0.50 | 1/3 |
| PI-MTL, extended grid | 0.50 | 0.57 | 0.56 | 0.53 | +0.00 ± 0.00 | 0/55 | 2.15 | +0.00 ± 0.00 | 0/3 |
| PI-MTL, extended grid (seed ensemble) | 0.48 | 0.55 | 0.54 | 0.51 | -0.01 ± 0.00 | 52/55 | 2.05 | -0.11 ± 0.05 | 3/3 |

- SRIC-stat-GBR vs SRIC-GBR: CV +0.09 ± 0.04 (20/55 cells better); transfer +1.04 ± 0.45 (0/3 settings better)
- GBR (curve + 16 statistics) vs SRIC-GBR: CV -0.01 ± 0.02 (29/55 cells better); transfer +0.06 ± 0.06 (1/3 settings better)
- GBR (17 statistics) vs SRIC-GBR: CV +0.15 ± 0.04 (18/55 cells better); transfer +1.00 ± 0.36 (0/3 settings better)
- GBR (window charge + 16 statistics) vs SRIC-GBR: CV +0.07 ± 0.03 (21/55 cells better); transfer +0.52 ± 0.31 (0/3 settings better)
- GBR (SRIC without cycle index) vs SRIC-GBR: CV +0.02 ± 0.01 (13/55 cells better); transfer -0.10 ± 0.08 (2/3 settings better)
- 25-NN (cycle index) vs SRIC-GBR: CV +0.67 ± 0.09 (5/55 cells better); transfer +1.23 ± 0.28 (0/3 settings better)
- 25-NN (cycle index, per condition) vs SRIC-GBR: CV +0.37 ± 0.06 (11/55 cells better); transfer +1.23 ± 0.28 (0/3 settings better)
- PI-MTL vs SRIC-GBR: CV +0.16 ± 0.05 (19/55 cells better); transfer +1.31 ± 0.34 (0/3 settings better)
- PINN4SOH vs SRIC-GBR: CV +0.18 ± 0.05 (15/55 cells better); transfer +1.74 ± 0.34 (0/3 settings better)
- Transformer vs SRIC-GBR: CV +0.10 ± 0.04 (20/55 cells better); transfer +1.50 ± 0.56 (0/3 settings better)
- PI-MTL (seed ensemble) vs SRIC-GBR: CV +0.15 ± 0.05 (22/55 cells better); transfer +1.21 ± 0.36 (0/3 settings better)
- PINN4SOH (seed ensemble) vs SRIC-GBR: CV +0.16 ± 0.05 (18/55 cells better); transfer +1.64 ± 0.42 (0/3 settings better)
- Transformer (seed ensemble) vs SRIC-GBR: CV +0.07 ± 0.04 (25/55 cells better); transfer +1.16 ± 0.59 (0/3 settings better)
- PI-MTL, extended grid vs SRIC-GBR: CV +0.16 ± 0.05 (19/55 cells better); transfer +1.31 ± 0.34 (0/3 settings better)
- PI-MTL, extended grid (seed ensemble) vs SRIC-GBR: CV +0.15 ± 0.05 (22/55 cells better); transfer +1.21 ± 0.36 (0/3 settings better)
- PI-MTL, factor 1: transfer 2.10 (-0.05 ± 0.45 vs PI-MTL as selected)
- PINN4SOH, factor 1: transfer 2.37 (+0.22 ± 0.59 vs PI-MTL as selected)
- PI-MTL, factor 1 (seed ensemble): transfer 1.96 (-0.19 ± 0.55 vs PI-MTL as selected)
- PINN4SOH, factor 1 (seed ensemble): transfer 2.33 (+0.18 ± 0.60 vs PI-MTL as selected)
- SRIC-GBR vs PI-MTL, factor 1 (transfer): -1.26 ± 0.40 (3/3 settings better)
- SRIC-stat-GBR vs PI-MTL, factor 1 (transfer): -0.23 ± 0.83 (1/3 settings better)
- GBR (curve + 16 statistics) vs PI-MTL, factor 1 (transfer): -1.20 ± 0.41 (3/3 settings better)
- GBR (17 statistics) vs PI-MTL, factor 1 (transfer): -0.26 ± 0.72 (2/3 settings better)
- GBR (window charge + 16 statistics) vs PI-MTL, factor 1 (transfer): -0.74 ± 0.69 (2/3 settings better)
- GBR (SRIC without cycle index) vs PI-MTL, factor 1 (transfer): -1.36 ± 0.38 (3/3 settings better)
- 25-NN (cycle index) vs PI-MTL, factor 1 (transfer): -0.04 ± 0.24 (2/3 settings better)
- 25-NN (cycle index, per condition) vs PI-MTL, factor 1 (transfer): -0.04 ± 0.24 (2/3 settings better)
- PI-MTL vs PI-MTL, factor 1 (transfer): +0.05 ± 0.45 (2/3 settings better)
- PINN4SOH vs PI-MTL, factor 1 (transfer): +0.48 ± 0.19 (0/3 settings better)
- Transformer vs PI-MTL, factor 1 (transfer): +0.24 ± 0.95 (1/3 settings better)
- PI-MTL (seed ensemble) vs PI-MTL, factor 1 (transfer): -0.05 ± 0.42 (2/3 settings better)
- PINN4SOH (seed ensemble) vs PI-MTL, factor 1 (transfer): +0.38 ± 0.26 (1/3 settings better)
- Transformer (seed ensemble) vs PI-MTL, factor 1 (transfer): -0.10 ± 0.91 (1/3 settings better)
- PI-MTL, extended grid vs PI-MTL, factor 1 (transfer): +0.05 ± 0.45 (2/3 settings better)
- PI-MTL, extended grid (seed ensemble) vs PI-MTL, factor 1 (transfer): -0.05 ± 0.42 (2/3 settings better)

## lf — TJU-NCMNCA

| Model | fixed MAPE | fixed RMSE | CV MAPE (fold mean) | CV MAPE (cell mean) | CV Δ (cell mean) | won | transfer MAPE | Δ | won |
|---|---|---|---|---|---|---|---|---|---|
| SRIC-GBR | 1.10 | 0.96 | 0.83 | 0.83 | +0.07 ± 0.03 | 3/9 | 0.75 | -0.01 ± 0.12 | 1/3 |
| SRIC-stat-GBR | 1.28 | 1.09 | 0.91 | 0.91 | +0.15 ± 0.05 | 4/9 | 1.09 | +0.32 ± 0.23 | 1/3 |
| GBR (curve + 16 statistics) | 1.21 | 1.07 | 0.69 | 0.69 | -0.07 ± 0.05 | 6/9 | 0.65 | -0.12 ± 0.10 | 2/3 |
| GBR (17 statistics) | 1.34 | 1.16 | 0.81 | 0.80 | +0.05 ± 0.04 | 3/9 | 0.87 | +0.10 ± 0.04 | 0/3 |
| GBR (window charge + 16 statistics) | 1.25 | 1.09 | 0.86 | 0.86 | +0.10 ± 0.03 | 3/9 | 0.90 | +0.13 ± 0.23 | 1/3 |
| GBR (SRIC without cycle index) | 0.51 | 0.49 | 0.83 | 0.81 | +0.05 ± 0.10 | 3/9 | 1.03 | +0.26 ± 0.33 | 1/3 |
| 25-NN (cycle index) | 1.23 | 1.06 | 0.66 | 0.66 | -0.10 ± 0.04 | 8/9 | 0.71 | -0.06 ± 0.09 | 1/3 |
| 25-NN (cycle index, per condition) | 1.13 | 0.98 | 0.76 | 0.74 | -0.01 ± 0.07 | 3/9 | 0.71 | -0.06 ± 0.09 | 1/3 |
| PI-MTL | 1.32 | 1.13 | 0.76 | 0.76 | – | – | 0.77 | – | – |
| PINN4SOH | 1.31 | 1.12 | 0.73 | 0.72 | -0.03 ± 0.04 | 6/9 | 0.75 | -0.02 ± 0.04 | 1/3 |
| Transformer | 1.24 | 1.08 | 0.79 | 0.78 | +0.02 ± 0.02 | 5/9 | 0.91 | +0.14 ± 0.13 | 1/3 |
| PI-MTL (seed ensemble) | 1.32 | 1.12 | 0.74 | 0.74 | -0.02 ± 0.00 | 9/9 | 0.76 | -0.01 ± 0.00 | 3/3 |
| PINN4SOH (seed ensemble) | 1.31 | 1.12 | 0.72 | 0.71 | -0.05 ± 0.04 | 6/9 | 0.74 | -0.03 ± 0.03 | 1/3 |
| Transformer (seed ensemble) | 1.24 | 1.07 | 0.77 | 0.76 | +0.01 ± 0.03 | 6/9 | 0.90 | +0.13 ± 0.13 | 1/3 |
| PI-MTL, extended grid | 1.32 | 1.13 | 0.76 | 0.76 | +0.00 ± 0.00 | 0/9 | 0.77 | +0.00 ± 0.00 | 0/3 |
| PI-MTL, extended grid (seed ensemble) | 1.32 | 1.12 | 0.74 | 0.74 | -0.02 ± 0.00 | 9/9 | 0.76 | -0.01 ± 0.00 | 3/3 |

- SRIC-stat-GBR vs SRIC-GBR: CV +0.08 ± 0.04 (1/9 cells better); transfer +0.33 ± 0.11 (0/3 settings better)
- GBR (curve + 16 statistics) vs SRIC-GBR: CV -0.14 ± 0.06 (6/9 cells better); transfer -0.11 ± 0.10 (2/3 settings better)
- GBR (17 statistics) vs SRIC-GBR: CV -0.02 ± 0.05 (4/9 cells better); transfer +0.11 ± 0.13 (1/3 settings better)
- GBR (window charge + 16 statistics) vs SRIC-GBR: CV +0.03 ± 0.02 (3/9 cells better); transfer +0.15 ± 0.12 (0/3 settings better)
- GBR (SRIC without cycle index) vs SRIC-GBR: CV -0.02 ± 0.08 (4/9 cells better); transfer +0.27 ± 0.21 (1/3 settings better)
- 25-NN (cycle index) vs SRIC-GBR: CV -0.17 ± 0.04 (6/9 cells better); transfer -0.04 ± 0.16 (2/3 settings better)
- 25-NN (cycle index, per condition) vs SRIC-GBR: CV -0.08 ± 0.08 (5/9 cells better); transfer -0.04 ± 0.16 (2/3 settings better)
- PI-MTL vs SRIC-GBR: CV -0.07 ± 0.03 (6/9 cells better); transfer +0.01 ± 0.12 (2/3 settings better)
- PINN4SOH vs SRIC-GBR: CV -0.10 ± 0.06 (4/9 cells better); transfer -0.01 ± 0.13 (2/3 settings better)
- Transformer vs SRIC-GBR: CV -0.05 ± 0.04 (4/9 cells better); transfer +0.15 ± 0.09 (1/3 settings better)
- PI-MTL (seed ensemble) vs SRIC-GBR: CV -0.09 ± 0.03 (6/9 cells better); transfer +0.00 ± 0.13 (2/3 settings better)
- PINN4SOH (seed ensemble) vs SRIC-GBR: CV -0.12 ± 0.06 (5/9 cells better); transfer -0.02 ± 0.14 (2/3 settings better)
- Transformer (seed ensemble) vs SRIC-GBR: CV -0.07 ± 0.05 (4/9 cells better); transfer +0.14 ± 0.08 (1/3 settings better)
- PI-MTL, extended grid vs SRIC-GBR: CV -0.07 ± 0.03 (6/9 cells better); transfer +0.01 ± 0.12 (2/3 settings better)
- PI-MTL, extended grid (seed ensemble) vs SRIC-GBR: CV -0.09 ± 0.03 (6/9 cells better); transfer +0.00 ± 0.13 (2/3 settings better)
- PI-MTL, factor 1: transfer 0.77 (+0.00 ± 0.00 vs PI-MTL as selected)
- PINN4SOH, factor 1: transfer 0.75 (-0.02 ± 0.04 vs PI-MTL as selected)
- PI-MTL, factor 1 (seed ensemble): transfer 0.76 (-0.01 ± 0.00 vs PI-MTL as selected)
- PINN4SOH, factor 1 (seed ensemble): transfer 0.74 (-0.03 ± 0.03 vs PI-MTL as selected)
- SRIC-GBR vs PI-MTL, factor 1 (transfer): -0.01 ± 0.12 (1/3 settings better)
- SRIC-stat-GBR vs PI-MTL, factor 1 (transfer): +0.32 ± 0.23 (1/3 settings better)
- GBR (curve + 16 statistics) vs PI-MTL, factor 1 (transfer): -0.12 ± 0.10 (2/3 settings better)
- GBR (17 statistics) vs PI-MTL, factor 1 (transfer): +0.10 ± 0.04 (0/3 settings better)
- GBR (window charge + 16 statistics) vs PI-MTL, factor 1 (transfer): +0.13 ± 0.23 (1/3 settings better)
- GBR (SRIC without cycle index) vs PI-MTL, factor 1 (transfer): +0.26 ± 0.33 (1/3 settings better)
- 25-NN (cycle index) vs PI-MTL, factor 1 (transfer): -0.06 ± 0.09 (1/3 settings better)
- 25-NN (cycle index, per condition) vs PI-MTL, factor 1 (transfer): -0.06 ± 0.09 (1/3 settings better)
- PI-MTL vs PI-MTL, factor 1 (transfer): +0.00 ± 0.00 (0/3 settings better)
- PINN4SOH vs PI-MTL, factor 1 (transfer): -0.02 ± 0.04 (1/3 settings better)
- Transformer vs PI-MTL, factor 1 (transfer): +0.14 ± 0.13 (1/3 settings better)
- PI-MTL (seed ensemble) vs PI-MTL, factor 1 (transfer): -0.01 ± 0.00 (3/3 settings better)
- PINN4SOH (seed ensemble) vs PI-MTL, factor 1 (transfer): -0.03 ± 0.03 (1/3 settings better)
- Transformer (seed ensemble) vs PI-MTL, factor 1 (transfer): +0.13 ± 0.13 (1/3 settings better)
- PI-MTL, extended grid vs PI-MTL, factor 1 (transfer): +0.00 ± 0.00 (0/3 settings better)
- PI-MTL, extended grid (seed ensemble) vs PI-MTL, factor 1 (transfer): -0.01 ± 0.00 (3/3 settings better)

## lf — TJU (pooled)

| Model | fixed MAPE | fixed RMSE | CV MAPE (fold mean) | CV MAPE (cell mean) | CV Δ (cell mean) | won | transfer MAPE | Δ | won |
|---|---|---|---|---|---|---|---|---|---|
| SRIC-GBR | – | – | 0.56 | 0.51 | -0.17 ± 0.04 | 79/130 | 1.63 | -1.95 ± 0.84 | 9/11 |
| SRIC-stat-GBR | – | – | 0.74 | 0.70 | +0.02 ± 0.04 | 70/130 | 2.17 | -1.41 ± 0.82 | 8/11 |
| GBR (curve + 16 statistics) | – | – | 0.49 | 0.45 | -0.23 ± 0.03 | 98/130 | 1.87 | -1.71 ± 0.79 | 9/11 |
| GBR (17 statistics) | – | – | 0.69 | 0.68 | +0.00 ± 0.03 | 63/130 | 2.47 | -1.11 ± 0.56 | 7/11 |
| GBR (window charge + 16 statistics) | – | – | 0.66 | 0.61 | -0.07 ± 0.04 | 75/130 | 1.55 | -2.03 ± 0.92 | 8/11 |
| GBR (SRIC without cycle index) | – | – | 0.58 | 0.55 | -0.13 ± 0.04 | 80/130 | 1.78 | -1.81 ± 0.87 | 9/11 |
| 25-NN (cycle index) | – | – | 1.45 | 2.19 | +1.51 ± 0.09 | 24/130 | 2.78 | -0.80 ± 0.35 | 8/11 |
| 25-NN (cycle index, per condition) | – | – | 1.23 | 1.42 | +0.74 ± 0.07 | 24/130 | 2.75 | -0.83 ± 0.35 | 8/11 |
| PI-MTL | – | – | 0.68 | 0.68 | – | – | 3.58 | – | – |
| PINN4SOH | – | – | 0.72 | 0.76 | +0.08 ± 0.02 | 41/130 | 5.54 | +1.96 ± 1.89 | 5/11 |
| Transformer | – | – | 0.65 | 0.62 | -0.06 ± 0.02 | 83/130 | 2.66 | -0.92 ± 0.67 | 6/11 |
| PI-MTL (seed ensemble) | – | – | 0.66 | 0.65 | -0.03 ± 0.00 | 124/130 | 2.92 | -0.66 ± 0.47 | 10/11 |
| PINN4SOH (seed ensemble) | – | – | 0.70 | 0.73 | +0.05 ± 0.03 | 49/130 | 4.56 | +0.98 ± 1.42 | 6/11 |
| Transformer (seed ensemble) | – | – | 0.63 | 0.59 | -0.09 ± 0.02 | 91/130 | 2.35 | -1.23 ± 0.79 | 7/11 |
| PI-MTL, extended grid | – | – | 0.69 | 0.69 | +0.01 ± 0.01 | 28/130 | 4.54 | +0.96 ± 0.87 | 1/11 |
| PI-MTL, extended grid (seed ensemble) | – | – | 0.67 | 0.67 | -0.01 ± 0.01 | 94/130 | 4.39 | +0.81 ± 0.84 | 8/11 |

- SRIC-stat-GBR vs SRIC-GBR: CV +0.18 ± 0.03 (34/130 cells better); transfer +0.55 ± 0.18 (2/11 settings better)
- GBR (curve + 16 statistics) vs SRIC-GBR: CV -0.06 ± 0.02 (80/130 cells better); transfer +0.24 ± 0.18 (4/11 settings better)
- GBR (17 statistics) vs SRIC-GBR: CV +0.17 ± 0.03 (41/130 cells better); transfer +0.84 ± 0.35 (3/11 settings better)
- GBR (window charge + 16 statistics) vs SRIC-GBR: CV +0.10 ± 0.02 (36/130 cells better); transfer -0.08 ± 0.20 (4/11 settings better)
- GBR (SRIC without cycle index) vs SRIC-GBR: CV +0.04 ± 0.01 (37/130 cells better); transfer +0.15 ± 0.10 (5/11 settings better)
- 25-NN (cycle index) vs SRIC-GBR: CV +1.67 ± 0.08 (12/130 cells better); transfer +1.16 ± 0.63 (2/11 settings better)
- 25-NN (cycle index, per condition) vs SRIC-GBR: CV +0.90 ± 0.07 (20/130 cells better); transfer +1.12 ± 0.63 (3/11 settings better)
- PI-MTL vs SRIC-GBR: CV +0.17 ± 0.04 (51/130 cells better); transfer +1.95 ± 0.84 (2/11 settings better)
- PINN4SOH vs SRIC-GBR: CV +0.25 ± 0.05 (34/130 cells better); transfer +3.91 ± 2.29 (2/11 settings better)
- Transformer vs SRIC-GBR: CV +0.11 ± 0.03 (51/130 cells better); transfer +1.03 ± 0.31 (2/11 settings better)
- PI-MTL (seed ensemble) vs SRIC-GBR: CV +0.14 ± 0.04 (59/130 cells better); transfer +1.29 ± 0.41 (2/11 settings better)
- PINN4SOH (seed ensemble) vs SRIC-GBR: CV +0.22 ± 0.05 (43/130 cells better); transfer +2.93 ± 1.77 (3/11 settings better)
- Transformer (seed ensemble) vs SRIC-GBR: CV +0.08 ± 0.03 (59/130 cells better); transfer +0.72 ± 0.27 (2/11 settings better)
- PI-MTL, extended grid vs SRIC-GBR: CV +0.18 ± 0.04 (46/130 cells better); transfer +2.91 ± 1.67 (2/11 settings better)
- PI-MTL, extended grid (seed ensemble) vs SRIC-GBR: CV +0.16 ± 0.04 (54/130 cells better); transfer +2.77 ± 1.63 (2/11 settings better)
- PI-MTL, factor 1: transfer 2.91 (-0.67 ± 0.49 vs PI-MTL as selected)
- PINN4SOH, factor 1: transfer 4.25 (+0.66 ± 0.52 vs PI-MTL as selected)
- PI-MTL, factor 1 (seed ensemble): transfer 2.52 (-1.06 ± 0.68 vs PI-MTL as selected)
- PINN4SOH, factor 1 (seed ensemble): transfer 3.52 (-0.07 ± 0.19 vs PI-MTL as selected)
- SRIC-GBR vs PI-MTL, factor 1 (transfer): -1.28 ± 0.40 (9/11 settings better)
- SRIC-stat-GBR vs PI-MTL, factor 1 (transfer): -0.73 ± 0.41 (7/11 settings better)
- GBR (curve + 16 statistics) vs PI-MTL, factor 1 (transfer): -1.04 ± 0.34 (10/11 settings better)
- GBR (17 statistics) vs PI-MTL, factor 1 (transfer): -0.44 ± 0.25 (6/11 settings better)
- GBR (window charge + 16 statistics) vs PI-MTL, factor 1 (transfer): -1.36 ± 0.50 (8/11 settings better)
- GBR (SRIC without cycle index) vs PI-MTL, factor 1 (transfer): -1.13 ± 0.44 (8/11 settings better)
- 25-NN (cycle index) vs PI-MTL, factor 1 (transfer): -0.12 ± 0.35 (7/11 settings better)
- 25-NN (cycle index, per condition) vs PI-MTL, factor 1 (transfer): -0.16 ± 0.36 (7/11 settings better)
- PI-MTL vs PI-MTL, factor 1 (transfer): +0.67 ± 0.49 (3/11 settings better)
- PINN4SOH vs PI-MTL, factor 1 (transfer): +2.63 ± 2.06 (3/11 settings better)
- Transformer vs PI-MTL, factor 1 (transfer): -0.25 ± 0.31 (6/11 settings better)
- PI-MTL (seed ensemble) vs PI-MTL, factor 1 (transfer): +0.01 ± 0.13 (7/11 settings better)
- PINN4SOH (seed ensemble) vs PI-MTL, factor 1 (transfer): +1.65 ± 1.55 (4/11 settings better)
- Transformer (seed ensemble) vs PI-MTL, factor 1 (transfer): -0.56 ± 0.39 (6/11 settings better)
- PI-MTL, extended grid vs PI-MTL, factor 1 (transfer): +1.63 ± 1.34 (4/11 settings better)
- PI-MTL, extended grid (seed ensemble) vs PI-MTL, factor 1 (transfer): +1.48 ± 1.30 (7/11 settings better)

