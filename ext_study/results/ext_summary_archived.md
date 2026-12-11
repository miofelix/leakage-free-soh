# External validation (TJU) — summary

MAPE in %. CV MAPE: mean over the folds (4 per batch; pooled: the 12 folds, batches weighted equally) and mean over the cells of the per-cell MAPE (the article's CV values); CV Δ: paired per-cell difference to PI-MTL, mean over the cells (± stratified bootstrap SE), so it is the difference of the cell means; won = cells more accurate than PI-MTL. Transfer: mean over the leave-one-condition-out settings; Δ per setting (± SD/√n) against PI-MTL at its re-selected learning rate, won = settings; the article's Table 3 pairs the transfer against PI-MTL at its XJTU learning rate (factor 1, listed below each table).

## lf — TJU-NCA

| Model | fixed MAPE | fixed RMSE | CV MAPE (fold mean) | CV MAPE (cell mean) | CV Δ (cell mean) | won | transfer MAPE | Δ | won |
|---|---|---|---|---|---|---|---|---|---|
| SRIC-GBR | 0.46 | 0.58 | 0.45 | 0.54 | -0.25 ± 0.07 | 45/66 | 2.49 | -3.64 ± 1.59 | 5/5 |
| SRIC-stat-GBR | 0.67 | 0.75 | 0.75 | 0.79 | -0.01 ± 0.07 | 28/66 | 2.87 | -3.25 ± 1.45 | 5/5 |
| GBR (curve + 16 statistics) | 0.35 | 0.50 | 0.42 | 0.50 | -0.29 ± 0.06 | 52/66 | 3.18 | -2.95 ± 1.60 | 4/5 |
| GBR (17 statistics) | 0.61 | 0.70 | 0.75 | 0.81 | +0.01 ± 0.05 | 26/66 | 3.81 | -2.32 ± 0.97 | 5/5 |
| GBR (window charge + 16 statistics) | – | – | – | – | – | – | – | – | – |
| GBR (SRIC without cycle index) | – | – | – | – | – | – | – | – | – |
| 25-NN (cycle index) | – | – | – | – | – | – | – | – | – |
| 25-NN (cycle index, per condition) | – | – | – | – | – | – | – | – | – |
| PI-MTL | 0.60 | 0.66 | 0.72 | 0.79 | – | – | 6.13 | – | – |
| PINN4SOH | 0.64 | 0.69 | 0.86 | 0.94 | +0.15 ± 0.04 | 17/66 | 10.18 | +4.06 ± 4.20 | 3/5 |
| Transformer | 0.57 | 0.67 | 0.67 | 0.72 | -0.07 ± 0.04 | 41/66 | 3.91 | -2.22 ± 1.25 | 4/5 |
| PI-MTL (seed ensemble) | 0.58 | 0.64 | 0.71 | 0.76 | -0.04 ± 0.01 | 63/66 | 4.74 | -1.38 ± 0.99 | 4/5 |
| PINN4SOH (seed ensemble) | 0.61 | 0.64 | 0.84 | 0.90 | +0.11 ± 0.05 | 21/66 | 8.10 | +1.98 ± 3.25 | 4/5 |
| Transformer (seed ensemble) | 0.53 | 0.62 | 0.64 | 0.69 | -0.10 ± 0.04 | 44/66 | 3.44 | -2.69 ± 1.53 | 5/5 |
| PI-MTL, extended grid | 0.64 | 0.69 | 0.75 | 0.82 | +0.03 ± 0.02 | 28/66 | 8.24 | +2.11 ± 1.88 | 1/5 |
| PI-MTL, extended grid (seed ensemble) | 0.62 | 0.67 | 0.73 | 0.79 | -0.01 ± 0.02 | 33/66 | 7.98 | +1.86 ± 1.84 | 2/5 |

- SRIC-stat-GBR vs SRIC-GBR: CV +0.24 ± 0.05 (15/66 cells better); transfer +0.39 ± 0.30 (2/5 settings better)
- GBR (curve + 16 statistics) vs SRIC-GBR: CV -0.04 ± 0.02 (43/66 cells better); transfer +0.69 ± 0.42 (1/5 settings better)
- GBR (17 statistics) vs SRIC-GBR: CV +0.26 ± 0.04 (11/66 cells better); transfer +1.32 ± 0.67 (1/5 settings better)
- PI-MTL vs SRIC-GBR: CV +0.25 ± 0.07 (21/66 cells better); transfer +3.64 ± 1.59 (0/5 settings better)
- PINN4SOH vs SRIC-GBR: CV +0.40 ± 0.09 (11/66 cells better); transfer +7.70 ± 4.70 (0/5 settings better)
- Transformer vs SRIC-GBR: CV +0.18 ± 0.05 (21/66 cells better); transfer +1.42 ± 0.58 (1/5 settings better)
- PI-MTL (seed ensemble) vs SRIC-GBR: CV +0.22 ± 0.07 (26/66 cells better); transfer +2.26 ± 0.66 (0/5 settings better)
- PINN4SOH (seed ensemble) vs SRIC-GBR: CV +0.36 ± 0.09 (15/66 cells better); transfer +5.61 ± 3.70 (1/5 settings better)
- Transformer (seed ensemble) vs SRIC-GBR: CV +0.15 ± 0.05 (27/66 cells better); transfer +0.95 ± 0.53 (1/5 settings better)
- PI-MTL, extended grid vs SRIC-GBR: CV +0.28 ± 0.07 (16/66 cells better); transfer +5.75 ± 3.41 (0/5 settings better)
- PI-MTL, extended grid (seed ensemble) vs SRIC-GBR: CV +0.25 ± 0.07 (19/66 cells better); transfer +5.49 ± 3.35 (0/5 settings better)
- PI-MTL, factor 1: transfer 4.68 (-1.45 ± 1.00 vs PI-MTL as selected)
- PINN4SOH, factor 1: transfer 7.47 (+1.34 ± 1.08 vs PI-MTL as selected)
- PI-MTL, factor 1 (seed ensemble): transfer 3.91 (-2.22 ± 1.35 vs PI-MTL as selected)
- PINN4SOH, factor 1 (seed ensemble): transfer 5.90 (-0.23 ± 0.29 vs PI-MTL as selected)
- SRIC-GBR vs PI-MTL, factor 1 (transfer): -2.19 ± 0.62 (5/5 settings better)
- SRIC-stat-GBR vs PI-MTL, factor 1 (transfer): -1.80 ± 0.56 (5/5 settings better)
- GBR (curve + 16 statistics) vs PI-MTL, factor 1 (transfer): -1.50 ± 0.62 (5/5 settings better)
- GBR (17 statistics) vs PI-MTL, factor 1 (transfer): -0.87 ± 0.30 (4/5 settings better)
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
| SRIC-GBR | 0.30 | 0.33 | 0.37 | 0.35 | -0.18 ± 0.05 | 38/55 | 0.81 | -1.34 ± 0.32 | 3/3 |
| SRIC-stat-GBR | 0.46 | 0.54 | 0.51 | 0.46 | -0.07 ± 0.03 | 38/55 | 1.89 | -0.26 ± 0.52 | 2/3 |
| GBR (curve + 16 statistics) | 0.29 | 0.33 | 0.35 | 0.36 | -0.17 ± 0.04 | 40/55 | 0.90 | -1.25 ± 0.39 | 3/3 |
| GBR (17 statistics) | 0.39 | 0.44 | 0.52 | 0.51 | -0.01 ± 0.03 | 34/55 | 1.84 | -0.32 ± 0.66 | 2/3 |
| GBR (window charge + 16 statistics) | – | – | – | – | – | – | – | – | – |
| GBR (SRIC without cycle index) | – | – | – | – | – | – | – | – | – |
| 25-NN (cycle index) | – | – | – | – | – | – | – | – | – |
| 25-NN (cycle index, per condition) | – | – | – | – | – | – | – | – | – |
| PI-MTL | 0.50 | 0.57 | 0.56 | 0.53 | – | – | 2.15 | – | – |
| PINN4SOH | 0.42 | 0.51 | 0.57 | 0.55 | +0.02 ± 0.02 | 18/55 | 2.58 | +0.43 ± 0.53 | 1/3 |
| Transformer | 0.36 | 0.40 | 0.49 | 0.47 | -0.06 ± 0.02 | 37/55 | 2.34 | +0.19 ± 0.62 | 1/3 |
| PI-MTL (seed ensemble) | 0.48 | 0.55 | 0.54 | 0.51 | -0.01 ± 0.00 | 52/55 | 2.05 | -0.11 ± 0.05 | 3/3 |
| PINN4SOH (seed ensemble) | 0.39 | 0.49 | 0.54 | 0.53 | +0.00 ± 0.02 | 22/55 | 2.48 | +0.32 ± 0.62 | 1/3 |
| Transformer (seed ensemble) | 0.33 | 0.37 | 0.47 | 0.44 | -0.09 ± 0.02 | 41/55 | 2.00 | -0.16 ± 0.50 | 1/3 |
| PI-MTL, extended grid | 0.50 | 0.57 | 0.56 | 0.53 | +0.00 ± 0.00 | 0/55 | 2.15 | +0.00 ± 0.00 | 0/3 |
| PI-MTL, extended grid (seed ensemble) | 0.48 | 0.55 | 0.54 | 0.51 | -0.01 ± 0.00 | 52/55 | 2.05 | -0.11 ± 0.05 | 3/3 |

- SRIC-stat-GBR vs SRIC-GBR: CV +0.11 ± 0.04 (19/55 cells better); transfer +1.08 ± 0.46 (0/3 settings better)
- GBR (curve + 16 statistics) vs SRIC-GBR: CV +0.01 ± 0.02 (26/55 cells better); transfer +0.09 ± 0.07 (1/3 settings better)
- GBR (17 statistics) vs SRIC-GBR: CV +0.16 ± 0.04 (16/55 cells better); transfer +1.03 ± 0.37 (0/3 settings better)
- PI-MTL vs SRIC-GBR: CV +0.18 ± 0.05 (17/55 cells better); transfer +1.34 ± 0.32 (0/3 settings better)
- PINN4SOH vs SRIC-GBR: CV +0.20 ± 0.05 (13/55 cells better); transfer +1.77 ± 0.34 (0/3 settings better)
- Transformer vs SRIC-GBR: CV +0.12 ± 0.04 (17/55 cells better); transfer +1.53 ± 0.56 (0/3 settings better)
- PI-MTL (seed ensemble) vs SRIC-GBR: CV +0.16 ± 0.05 (21/55 cells better); transfer +1.23 ± 0.34 (0/3 settings better)
- PINN4SOH (seed ensemble) vs SRIC-GBR: CV +0.18 ± 0.05 (16/55 cells better); transfer +1.66 ± 0.42 (0/3 settings better)
- Transformer (seed ensemble) vs SRIC-GBR: CV +0.09 ± 0.04 (23/55 cells better); transfer +1.19 ± 0.59 (0/3 settings better)
- PI-MTL, extended grid vs SRIC-GBR: CV +0.18 ± 0.05 (17/55 cells better); transfer +1.34 ± 0.32 (0/3 settings better)
- PI-MTL, extended grid (seed ensemble) vs SRIC-GBR: CV +0.16 ± 0.05 (21/55 cells better); transfer +1.23 ± 0.34 (0/3 settings better)
- PI-MTL, factor 1: transfer 2.10 (-0.05 ± 0.45 vs PI-MTL as selected)
- PINN4SOH, factor 1: transfer 2.37 (+0.22 ± 0.59 vs PI-MTL as selected)
- PI-MTL, factor 1 (seed ensemble): transfer 1.96 (-0.19 ± 0.55 vs PI-MTL as selected)
- PINN4SOH, factor 1 (seed ensemble): transfer 2.33 (+0.18 ± 0.60 vs PI-MTL as selected)
- SRIC-GBR vs PI-MTL, factor 1 (transfer): -1.29 ± 0.39 (3/3 settings better)
- SRIC-stat-GBR vs PI-MTL, factor 1 (transfer): -0.21 ± 0.84 (1/3 settings better)
- GBR (curve + 16 statistics) vs PI-MTL, factor 1 (transfer): -1.20 ± 0.41 (3/3 settings better)
- GBR (17 statistics) vs PI-MTL, factor 1 (transfer): -0.26 ± 0.72 (2/3 settings better)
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
| SRIC-GBR | 1.16 | 0.99 | 0.70 | 0.69 | -0.06 ± 0.06 | 7/9 | 0.75 | -0.02 ± 0.08 | 2/3 |
| SRIC-stat-GBR | 1.23 | 1.06 | 0.83 | 0.82 | +0.06 ± 0.05 | 3/9 | 1.02 | +0.25 ± 0.07 | 0/3 |
| GBR (curve + 16 statistics) | 1.21 | 1.07 | 0.69 | 0.69 | -0.07 ± 0.05 | 6/9 | 0.65 | -0.12 ± 0.10 | 2/3 |
| GBR (17 statistics) | 1.34 | 1.16 | 0.81 | 0.80 | +0.05 ± 0.04 | 3/9 | 0.87 | +0.10 ± 0.04 | 0/3 |
| GBR (window charge + 16 statistics) | – | – | – | – | – | – | – | – | – |
| GBR (SRIC without cycle index) | – | – | – | – | – | – | – | – | – |
| 25-NN (cycle index) | – | – | – | – | – | – | – | – | – |
| 25-NN (cycle index, per condition) | – | – | – | – | – | – | – | – | – |
| PI-MTL | 1.32 | 1.13 | 0.76 | 0.76 | – | – | 0.77 | – | – |
| PINN4SOH | 1.31 | 1.12 | 0.73 | 0.72 | -0.03 ± 0.04 | 6/9 | 0.75 | -0.02 ± 0.04 | 1/3 |
| Transformer | 1.24 | 1.08 | 0.79 | 0.78 | +0.02 ± 0.02 | 5/9 | 0.91 | +0.14 ± 0.13 | 1/3 |
| PI-MTL (seed ensemble) | 1.32 | 1.12 | 0.74 | 0.74 | -0.02 ± 0.00 | 9/9 | 0.76 | -0.01 ± 0.00 | 3/3 |
| PINN4SOH (seed ensemble) | 1.31 | 1.12 | 0.72 | 0.71 | -0.05 ± 0.04 | 6/9 | 0.74 | -0.03 ± 0.03 | 1/3 |
| Transformer (seed ensemble) | 1.24 | 1.07 | 0.77 | 0.76 | +0.01 ± 0.03 | 6/9 | 0.90 | +0.13 ± 0.13 | 1/3 |
| PI-MTL, extended grid | 1.32 | 1.13 | 0.76 | 0.76 | +0.00 ± 0.00 | 0/9 | 0.77 | +0.00 ± 0.00 | 0/3 |
| PI-MTL, extended grid (seed ensemble) | 1.32 | 1.12 | 0.74 | 0.74 | -0.02 ± 0.00 | 9/9 | 0.76 | -0.01 ± 0.00 | 3/3 |

- SRIC-stat-GBR vs SRIC-GBR: CV +0.13 ± 0.03 (3/9 cells better); transfer +0.27 ± 0.01 (0/3 settings better)
- GBR (curve + 16 statistics) vs SRIC-GBR: CV -0.00 ± 0.02 (5/9 cells better); transfer -0.10 ± 0.02 (3/3 settings better)
- GBR (17 statistics) vs SRIC-GBR: CV +0.11 ± 0.03 (1/9 cells better); transfer +0.12 ± 0.04 (0/3 settings better)
- PI-MTL vs SRIC-GBR: CV +0.06 ± 0.06 (2/9 cells better); transfer +0.02 ± 0.08 (1/3 settings better)
- PINN4SOH vs SRIC-GBR: CV +0.03 ± 0.05 (2/9 cells better); transfer +0.00 ± 0.06 (1/3 settings better)
- Transformer vs SRIC-GBR: CV +0.09 ± 0.06 (3/9 cells better); transfer +0.16 ± 0.06 (0/3 settings better)
- PI-MTL (seed ensemble) vs SRIC-GBR: CV +0.04 ± 0.06 (3/9 cells better); transfer +0.01 ± 0.08 (1/3 settings better)
- PINN4SOH (seed ensemble) vs SRIC-GBR: CV +0.02 ± 0.05 (2/9 cells better); transfer -0.01 ± 0.06 (1/3 settings better)
- Transformer (seed ensemble) vs SRIC-GBR: CV +0.07 ± 0.07 (3/9 cells better); transfer +0.15 ± 0.06 (0/3 settings better)
- PI-MTL, extended grid vs SRIC-GBR: CV +0.06 ± 0.06 (2/9 cells better); transfer +0.02 ± 0.08 (1/3 settings better)
- PI-MTL, extended grid (seed ensemble) vs SRIC-GBR: CV +0.04 ± 0.06 (3/9 cells better); transfer +0.01 ± 0.08 (1/3 settings better)
- PI-MTL, factor 1: transfer 0.77 (+0.00 ± 0.00 vs PI-MTL as selected)
- PINN4SOH, factor 1: transfer 0.75 (-0.02 ± 0.04 vs PI-MTL as selected)
- PI-MTL, factor 1 (seed ensemble): transfer 0.76 (-0.01 ± 0.00 vs PI-MTL as selected)
- PINN4SOH, factor 1 (seed ensemble): transfer 0.74 (-0.03 ± 0.03 vs PI-MTL as selected)
- SRIC-GBR vs PI-MTL, factor 1 (transfer): -0.02 ± 0.08 (2/3 settings better)
- SRIC-stat-GBR vs PI-MTL, factor 1 (transfer): +0.25 ± 0.07 (0/3 settings better)
- GBR (curve + 16 statistics) vs PI-MTL, factor 1 (transfer): -0.12 ± 0.10 (2/3 settings better)
- GBR (17 statistics) vs PI-MTL, factor 1 (transfer): +0.10 ± 0.04 (0/3 settings better)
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
| SRIC-GBR | – | – | 0.51 | 0.47 | -0.21 ± 0.04 | 90/130 | 1.56 | -2.03 ± 0.84 | 10/11 |
| SRIC-stat-GBR | – | – | 0.69 | 0.65 | -0.03 ± 0.04 | 69/130 | 2.10 | -1.48 ± 0.81 | 7/11 |
| GBR (curve + 16 statistics) | – | – | 0.49 | 0.45 | -0.23 ± 0.03 | 98/130 | 1.87 | -1.71 ± 0.79 | 9/11 |
| GBR (17 statistics) | – | – | 0.69 | 0.68 | +0.00 ± 0.03 | 63/130 | 2.47 | -1.11 ± 0.56 | 7/11 |
| GBR (window charge + 16 statistics) | – | – | – | – | – | – | – | – | – |
| GBR (SRIC without cycle index) | – | – | – | – | – | – | – | – | – |
| 25-NN (cycle index) | – | – | – | – | – | – | – | – | – |
| 25-NN (cycle index, per condition) | – | – | – | – | – | – | – | – | – |
| PI-MTL | – | – | 0.68 | 0.68 | – | – | 3.58 | – | – |
| PINN4SOH | – | – | 0.72 | 0.76 | +0.08 ± 0.02 | 41/130 | 5.54 | +1.96 ± 1.89 | 5/11 |
| Transformer | – | – | 0.65 | 0.62 | -0.06 ± 0.02 | 83/130 | 2.66 | -0.92 ± 0.67 | 6/11 |
| PI-MTL (seed ensemble) | – | – | 0.66 | 0.65 | -0.03 ± 0.00 | 124/130 | 2.92 | -0.66 ± 0.47 | 10/11 |
| PINN4SOH (seed ensemble) | – | – | 0.70 | 0.73 | +0.05 ± 0.03 | 49/130 | 4.56 | +0.98 ± 1.42 | 6/11 |
| Transformer (seed ensemble) | – | – | 0.63 | 0.59 | -0.09 ± 0.02 | 91/130 | 2.35 | -1.23 ± 0.79 | 7/11 |
| PI-MTL, extended grid | – | – | 0.69 | 0.69 | +0.01 ± 0.01 | 28/130 | 4.54 | +0.96 ± 0.87 | 1/11 |
| PI-MTL, extended grid (seed ensemble) | – | – | 0.67 | 0.67 | -0.01 ± 0.01 | 94/130 | 4.39 | +0.81 ± 0.84 | 8/11 |

- SRIC-stat-GBR vs SRIC-GBR: CV +0.18 ± 0.03 (37/130 cells better); transfer +0.54 ± 0.20 (2/11 settings better)
- GBR (curve + 16 statistics) vs SRIC-GBR: CV -0.02 ± 0.01 (74/130 cells better); transfer +0.31 ± 0.21 (5/11 settings better)
- GBR (17 statistics) vs SRIC-GBR: CV +0.21 ± 0.03 (28/130 cells better); transfer +0.91 ± 0.34 (1/11 settings better)
- PI-MTL vs SRIC-GBR: CV +0.21 ± 0.04 (40/130 cells better); transfer +2.03 ± 0.84 (1/11 settings better)
- PINN4SOH vs SRIC-GBR: CV +0.29 ± 0.05 (26/130 cells better); transfer +3.98 ± 2.28 (1/11 settings better)
- Transformer vs SRIC-GBR: CV +0.15 ± 0.03 (41/130 cells better); transfer +1.11 ± 0.33 (1/11 settings better)
- PI-MTL (seed ensemble) vs SRIC-GBR: CV +0.18 ± 0.04 (50/130 cells better); transfer +1.37 ± 0.42 (1/11 settings better)
- PINN4SOH (seed ensemble) vs SRIC-GBR: CV +0.26 ± 0.05 (33/130 cells better); transfer +3.00 ± 1.76 (2/11 settings better)
- Transformer (seed ensemble) vs SRIC-GBR: CV +0.12 ± 0.03 (53/130 cells better); transfer +0.80 ± 0.30 (1/11 settings better)
- PI-MTL, extended grid vs SRIC-GBR: CV +0.22 ± 0.04 (35/130 cells better); transfer +2.98 ± 1.67 (1/11 settings better)
- PI-MTL, extended grid (seed ensemble) vs SRIC-GBR: CV +0.20 ± 0.04 (43/130 cells better); transfer +2.84 ± 1.63 (1/11 settings better)
- PI-MTL, factor 1: transfer 2.91 (-0.67 ± 0.49 vs PI-MTL as selected)
- PINN4SOH, factor 1: transfer 4.25 (+0.66 ± 0.52 vs PI-MTL as selected)
- PI-MTL, factor 1 (seed ensemble): transfer 2.52 (-1.06 ± 0.68 vs PI-MTL as selected)
- PINN4SOH, factor 1 (seed ensemble): transfer 3.52 (-0.07 ± 0.19 vs PI-MTL as selected)
- SRIC-GBR vs PI-MTL, factor 1 (transfer): -1.35 ± 0.40 (10/11 settings better)
- SRIC-stat-GBR vs PI-MTL, factor 1 (transfer): -0.81 ± 0.42 (6/11 settings better)
- GBR (curve + 16 statistics) vs PI-MTL, factor 1 (transfer): -1.04 ± 0.34 (10/11 settings better)
- GBR (17 statistics) vs PI-MTL, factor 1 (transfer): -0.44 ± 0.25 (6/11 settings better)
- PI-MTL vs PI-MTL, factor 1 (transfer): +0.67 ± 0.49 (3/11 settings better)
- PINN4SOH vs PI-MTL, factor 1 (transfer): +2.63 ± 2.06 (3/11 settings better)
- Transformer vs PI-MTL, factor 1 (transfer): -0.25 ± 0.31 (6/11 settings better)
- PI-MTL (seed ensemble) vs PI-MTL, factor 1 (transfer): +0.01 ± 0.13 (7/11 settings better)
- PINN4SOH (seed ensemble) vs PI-MTL, factor 1 (transfer): +1.65 ± 1.55 (4/11 settings better)
- Transformer (seed ensemble) vs PI-MTL, factor 1 (transfer): -0.56 ± 0.39 (6/11 settings better)
- PI-MTL, extended grid vs PI-MTL, factor 1 (transfer): +1.63 ± 1.34 (4/11 settings better)
- PI-MTL, extended grid (seed ensemble) vs PI-MTL, factor 1 (transfer): +1.48 ± 1.30 (7/11 settings better)

