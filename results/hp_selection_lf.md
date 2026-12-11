# Hyper-parameter selection on the battery-level dev split (leakage-free (train-battery statistics) scaling)

Dev split: training batteries #3/#7 (#13 for 3C) held out as dev-test batteries; the test batteries (#4/#8/#14) are never used.
Score = mean over the 7 dev settings (6 single-protocol + all-protocol) of the 3-seed mean dev MAPE (%). Configurations with a failed, diverged (non-finite loss at some epoch) or non-finite run, or with missing runs, are ranked after every complete one.
Grid: the learning-rate axis only (plans.model_lrs + EXTRA_LF_LRS, values marked *); every other override is fixed at the main selection (results/selected_configs.json).

## Budget and selection

| model | configurations (complete / planned) | runs | selected | dev MAPE % | dev RMSE % | grid edges |
|---|---|---|---|---|---|---|
| CNN | 10 / 10 | 210 | `lr0.2_width0.5_weight_decay0` | 1.626 | 2.158 | - |
| LSTM | 7 / 7 | 147 | `lr0.02_hidden32_dropout0` | 1.053 | 1.433 | - |
| MLP | 8 / 8 | 168 | `lr0.02_hidden_dim15_dropout0` | 1.323 | 1.664 | - |
| Ours | 7 / 7 | 147 | `lr0.01_lam0.01_beta0.0001` | 1.154 | 1.565 | - |
| PINN | 7 / 7 | 147 | `lr0.05_alpha0.35_beta0.8_dropoff` | 1.213 | 1.905 | - |
| Transformer | 7 / 7 | 147 | `lr0.01_d_model32_dropout0` | 1.261 | 1.668 | - |

## CNN

- lr: 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2*, 0.5*, 1* (other overrides fixed at the main selection)

| rank | config | dev MAPE % | dev RMSE % | runs | failed or diverged | median best epoch | single:2C | single:3C | single:R2.5 | single:R3 | single:RW | single:satellite | all |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `lr0.2_width0.5_weight_decay0` | 1.626 | 2.158 | 21 | 0 | 132 | 0.742 | 1.977 | 2.029 | 1.906 | 2.385 | 1.112 | 1.227 |
| 2 | `lr0.5_width0.5_weight_decay0` | 1.635 | 2.444 | 21 | 0 | 186 | 0.777 | 1.907 | 1.791 | 1.827 | 2.655 | 1.147 | 1.343 |
| 3 | `lr0.1_width0.5_weight_decay0` | 1.736 | 2.262 | 21 | 0 | 88 | 1.068 | 2.267 | 2.502 | 2.000 | 1.848 | 1.116 | 1.355 |
| 4 | `lr0.05_width0.5_weight_decay0` | 2.203 | 2.932 | 21 | 0 | 103 | 1.051 | 4.738 | 2.232 | 2.178 | 2.635 | 1.288 | 1.295 |
| 5 | `lr0.02_width0.5_weight_decay0` | 2.623 | 3.532 | 21 | 0 | 180 | 1.596 | 3.592 | 2.413 | 3.986 | 3.767 | 1.714 | 1.294 |
| 6 | `lr1_width0.5_weight_decay0` | 2.838 | 3.781 | 21 | 0 | 48 | 2.169 | 2.884 | 3.512 | 2.748 | 3.456 | 2.325 | 2.775 |
| 7 | `lr0.01_width0.5_weight_decay0` | 3.490 | 4.798 | 21 | 0 | 186 | 2.642 | 5.810 | 2.917 | 4.521 | 5.017 | 2.180 | 1.343 |
| 8 | `lr0.005_width0.5_weight_decay0` | 4.641 | 6.088 | 21 | 0 | 189 | 3.870 | 8.253 | 3.568 | 5.747 | 6.991 | 2.607 | 1.451 |
| 9 | `lr0.002_width0.5_weight_decay0` | 6.913 | 9.222 | 21 | 0 | 193 | 5.666 | 12.646 | 5.247 | 8.564 | 10.798 | 3.776 | 1.692 |
| 10 | `lr0.001_width0.5_weight_decay0` | 8.895 | 11.704 | 21 | 0 | 195 | 7.751 | 13.606 | 6.823 | 11.157 | 15.787 | 5.168 | 1.970 |

## LSTM

- lr: 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1 (other overrides fixed at the main selection)

| rank | config | dev MAPE % | dev RMSE % | runs | failed or diverged | median best epoch | single:2C | single:3C | single:R2.5 | single:R3 | single:RW | single:satellite | all |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `lr0.02_hidden32_dropout0` | 1.053 | 1.433 | 21 | 0 | 198 | 0.571 | 1.101 | 1.967 | 1.138 | 0.488 | 0.733 | 1.373 |
| 2 | `lr0.05_hidden32_dropout0` | 1.072 | 1.466 | 21 | 0 | 170 | 0.458 | 1.178 | 2.076 | 1.232 | 0.484 | 0.849 | 1.228 |
| 3 | `lr0.1_hidden32_dropout0` | 1.119 | 1.507 | 21 | 0 | 189 | 0.443 | 1.370 | 2.085 | 1.308 | 0.464 | 0.990 | 1.171 |
| 4 | `lr0.01_hidden32_dropout0` | 1.121 | 1.517 | 21 | 0 | 198 | 0.784 | 1.061 | 1.995 | 1.211 | 0.710 | 0.981 | 1.108 |
| 5 | `lr0.005_hidden32_dropout0` | 1.232 | 1.648 | 21 | 0 | 200 | 0.866 | 1.121 | 1.882 | 1.346 | 0.959 | 1.238 | 1.214 |
| 6 | `lr0.002_hidden32_dropout0` | 1.362 | 1.779 | 21 | 0 | 199 | 0.951 | 1.213 | 1.671 | 1.184 | 1.968 | 1.304 | 1.245 |
| 7 | `lr0.001_hidden32_dropout0` | 1.427 | 1.871 | 21 | 0 | 200 | 1.070 | 1.161 | 1.715 | 1.200 | 2.460 | 1.148 | 1.232 |

## MLP

- lr: 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2* (other overrides fixed at the main selection)

| rank | config | dev MAPE % | dev RMSE % | runs | failed or diverged | median best epoch | single:2C | single:3C | single:R2.5 | single:R3 | single:RW | single:satellite | all |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `lr0.02_hidden_dim15_dropout0` | 1.323 | 1.664 | 21 | 0 | 138 | 0.879 | 1.847 | 2.092 | 1.198 | 1.067 | 1.030 | 1.145 |
| 2 | `lr0.05_hidden_dim15_dropout0` | 1.366 | 1.733 | 21 | 0 | 125 | 0.787 | 2.052 | 2.195 | 1.213 | 0.958 | 1.121 | 1.233 |
| 3 | `lr0.1_hidden_dim15_dropout0` | 1.426 | 1.825 | 21 | 0 | 110 | 0.770 | 2.317 | 2.115 | 1.532 | 1.062 | 0.953 | 1.232 |
| 4 | `lr0.2_hidden_dim15_dropout0` | 1.428 | 1.834 | 21 | 0 | 107 | 0.964 | 1.847 | 1.788 | 1.605 | 1.570 | 0.970 | 1.251 |
| 5 | `lr0.01_hidden_dim15_dropout0` | 1.453 | 1.883 | 21 | 0 | 138 | 0.920 | 1.608 | 1.890 | 1.168 | 2.361 | 1.089 | 1.137 |
| 6 | `lr0.005_hidden_dim15_dropout0` | 1.480 | 1.936 | 21 | 0 | 120 | 1.049 | 1.517 | 1.840 | 1.392 | 2.366 | 1.045 | 1.148 |
| 7 | `lr0.002_hidden_dim15_dropout0` | 1.913 | 2.485 | 21 | 0 | 136 | 1.718 | 1.976 | 1.851 | 1.960 | 3.623 | 1.101 | 1.162 |
| 8 | `lr0.001_hidden_dim15_dropout0` | 2.728 | 3.519 | 21 | 0 | 168 | 2.348 | 3.075 | 2.300 | 2.720 | 6.169 | 1.256 | 1.229 |

## Ours

- lr: 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1 (other overrides fixed at the main selection)

| rank | config | dev MAPE % | dev RMSE % | runs | failed or diverged | median best epoch | single:2C | single:3C | single:R2.5 | single:R3 | single:RW | single:satellite | all |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `lr0.01_lam0.01_beta0.0001` | 1.154 | 1.565 | 21 | 0 | 185 | 0.527 | 1.411 | 2.299 | 0.987 | 0.860 | 0.890 | 1.102 |
| 2 | `lr0.002_lam0.01_beta0.0001` | 1.194 | 1.672 | 21 | 0 | 194 | 0.555 | 1.681 | 2.377 | 0.906 | 0.807 | 0.898 | 1.134 |
| 3 | `lr0.005_lam0.01_beta0.0001` | 1.220 | 1.727 | 21 | 0 | 197 | 0.526 | 1.787 | 2.343 | 0.879 | 0.864 | 0.962 | 1.182 |
| 4 | `lr0.001_lam0.01_beta0.0001` | 1.242 | 1.719 | 21 | 0 | 195 | 0.617 | 1.764 | 2.420 | 0.908 | 0.896 | 0.885 | 1.204 |
| 5 | `lr0.02_lam0.01_beta0.0001` | 1.265 | 1.806 | 21 | 3 | 177 | 0.485 | 1.516 | 2.497 | 1.306 | 0.891 | 1.039 | 1.122 |
| 6 | `lr0.05_lam0.01_beta0.0001` | 1.823 | 2.341 | 21 | 12 | 23 | 0.800 | 1.648 | 2.005 | 1.685 | 4.469 | 0.884 | 1.272 |
| 7 | `lr0.1_lam0.01_beta0.0001` | 15.437 | 19.330 | 21 | 17 | 11 | 8.668 | 22.288 | 19.756 | 17.692 | 21.694 | 4.551 | 13.413 |

## PINN

- lr: 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1 (other overrides fixed at the main selection)

| rank | config | dev MAPE % | dev RMSE % | runs | failed or diverged | median best epoch | single:2C | single:3C | single:R2.5 | single:R3 | single:RW | single:satellite | all |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `lr0.05_alpha0.35_beta0.8_dropoff` | 1.213 | 1.905 | 21 | 0 | 67 | 0.489 | 1.458 | 2.274 | 0.951 | 1.262 | 0.820 | 1.234 |
| 2 | `lr0.02_alpha0.35_beta0.8_dropoff` | 1.235 | 1.755 | 21 | 0 | 79 | 0.468 | 1.570 | 2.302 | 1.155 | 1.135 | 0.814 | 1.204 |
| 3 | `lr0.01_alpha0.35_beta0.8_dropoff` | 1.318 | 1.884 | 21 | 0 | 128 | 0.512 | 1.513 | 2.486 | 1.457 | 1.228 | 0.833 | 1.194 |
| 4 | `lr0.005_alpha0.35_beta0.8_dropoff` | 1.512 | 2.178 | 21 | 0 | 99 | 0.638 | 1.929 | 2.382 | 2.007 | 1.461 | 0.930 | 1.240 |
| 5 | `lr0.002_alpha0.35_beta0.8_dropoff` | 1.759 | 2.575 | 21 | 0 | 178 | 1.013 | 2.302 | 2.537 | 1.855 | 2.333 | 0.964 | 1.306 |
| 6 | `lr0.1_alpha0.35_beta0.8_dropoff` | 1.796 | 2.821 | 21 | 0 | 39 | 0.822 | 2.177 | 2.274 | 1.907 | 3.218 | 0.801 | 1.371 |
| 7 | `lr0.001_alpha0.35_beta0.8_dropoff` | 2.328 | 3.260 | 21 | 0 | 192 | 1.497 | 2.982 | 2.421 | 2.332 | 4.517 | 1.221 | 1.326 |

## Transformer

- lr: 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1 (other overrides fixed at the main selection)

| rank | config | dev MAPE % | dev RMSE % | runs | failed or diverged | median best epoch | single:2C | single:3C | single:R2.5 | single:R3 | single:RW | single:satellite | all |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `lr0.01_d_model32_dropout0` | 1.261 | 1.668 | 21 | 0 | 198 | 0.694 | 1.605 | 2.108 | 1.151 | 1.031 | 0.982 | 1.253 |
| 2 | `lr0.005_d_model32_dropout0` | 1.265 | 1.686 | 21 | 0 | 198 | 0.641 | 1.606 | 2.202 | 1.138 | 0.955 | 0.996 | 1.320 |
| 3 | `lr0.001_d_model32_dropout0` | 1.268 | 1.681 | 21 | 0 | 198 | 0.734 | 1.715 | 1.956 | 1.140 | 0.978 | 1.117 | 1.234 |
| 4 | `lr0.002_d_model32_dropout0` | 1.269 | 1.690 | 21 | 0 | 198 | 0.672 | 1.675 | 2.088 | 1.157 | 0.959 | 1.061 | 1.272 |
| 5 | `lr0.02_d_model32_dropout0` | 1.309 | 1.730 | 21 | 0 | 198 | 0.693 | 1.422 | 2.281 | 1.412 | 1.029 | 1.094 | 1.231 |
| 6 | `lr0.05_d_model32_dropout0` | 1.341 | 1.800 | 21 | 0 | 198 | 0.602 | 1.279 | 2.501 | 1.914 | 0.969 | 0.914 | 1.209 |
| 7 | `lr0.1_d_model32_dropout0` | 1.528 | 1.967 | 21 | 0 | 198 | 1.070 | 1.389 | 1.765 | 2.672 | 1.339 | 1.142 | 1.317 |

