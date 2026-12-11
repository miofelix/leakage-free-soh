### Charge-start transient: w38 curve vs lead time to 3.80 V (median ratio to the local reference)

Reference: median of the same battery's rows within +-10 rows whose lead time is >= 300 s.

| protocol | current | lead time (s) | rows | first dQ/dV bin | Q(4.2)-Q(3.8) |
|---|---|---|---|---|---|
| 2C | 4A | 240-300 | 80 | 0.973 | 1.000 |
| 2C | 4A | 300-inf | 2652 | 1.000 | 1.000 |
| R2.5 | 4A | 180-240 | 22 | 1.167 | 1.135 |
| R2.5 | 4A | 240-300 | 116 | 1.161 | 1.078 |
| R2.5 | 4A | 300-inf | 4284 | 1.000 | 1.000 |
| R3 | 4A | 180-240 | 14 | 1.010 | 1.007 |
| R3 | 4A | 240-300 | 182 | 0.983 | 0.992 |
| R3 | 4A | 300-inf | 4080 | 1.000 | 1.000 |
| RW | 6A | 90-120 | 4 | 1.078 | 1.568 |
| RW | 6A | 120-180 | 5 | 1.125 | 1.549 |
| RW | 6A | 300-inf | 9 | 0.996 | 0.994 |
| satellite | 4A | 0-15 | 395 | 0.064 | 0.582 |
| satellite | 4A | 15-30 | 187 | 0.158 | 0.738 |
| satellite | 4A | 30-60 | 493 | 0.318 | 0.837 |
| satellite | 4A | 60-90 | 425 | 0.530 | 0.887 |
| satellite | 4A | 90-120 | 246 | 0.703 | 0.926 |
| satellite | 4A | 120-180 | 395 | 0.841 | 0.957 |
| satellite | 4A | 180-240 | 873 | 0.939 | 0.985 |
| satellite | 4A | 240-300 | 838 | 0.978 | 0.990 |
| satellite | 4A | 300-inf | 1599 | 1.000 | 1.000 |

### Share of filtered rows whose charge starts < 60 / 120 / 180 s before the window bottom (not covered: starts above it)

| window | 2C | 3C | R2.5 | R3 | RW | satellite |
|---|---|---|---|---|---|---|
| w40 | 0 / 0 / 0 (nc 0) | 0 / 0 / 0 (nc 0) | 0 / 0 / 0 (nc 0) | 0 / 0 / 0 (nc 0) | 0 / 0 / 0 (nc 0) | 0 / 0 / 1 (nc 0) |
| w39 | 0 / 0 / 0 (nc 0) | 0 / 0 / 0 (nc 0) | 0 / 0 / 0 (nc 0) | 0 / 0 / 0 (nc 0) | 0 / 0 / 0 (nc 0) | 2 / 6 / 8 (nc 0) |
| w38 | 0 / 0 / 0 (nc 0) | 3 / 15 / 39 (nc 0) | 0 / 0 / 0 (nc 0) | 0 / 0 / 1 (nc 0) | 2 / 18 / 71 (nc 0) | 19 / 31 / 39 (nc 1) |
| w38b | 0 / 0 / 0 (nc 0) | 3 / 15 / 39 (nc 0) | 0 / 0 / 0 (nc 0) | 0 / 0 / 1 (nc 0) | 2 / 18 / 71 (nc 0) | 19 / 31 / 39 (nc 1) |
| w375 | 0 / 4 / 22 (nc 0) | 23 / 84 / 100 (nc 0) | 0 / 1 / 6 (nc 0) | 0 / 6 / 17 (nc 0) | 55 / 100 / 100 (nc 0) | 36 / 69 / 74 (nc 5) |
| w37 | 17 / 38 / 47 (nc 0) | 100 / 100 / 100 (nc 0) | 1 / 21 / 41 (nc 0) | 12 / 48 / 68 (nc 0) | 100 / 100 / 100 (nc 0) | 67 / 70 / 82 (nc 11) |
