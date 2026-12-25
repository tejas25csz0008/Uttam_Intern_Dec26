### Entity-level F1 on the 50 test pages (primary)
| Run | Seeds | Known F1 | Unknown F1 | All F1 | Paper (Known / Unknown / All) |
|---|---|---|---|---|---|
| Fully supervised (upper bound) | 5 | 91.64 ± 0.52 | 65.95 ± 1.54 | 90.14 ± 0.48 | 93.03 / 63.88 / 90.71 |
| 5 % supervised only | 5 | 85.53 ± 0.32 | 0.00 ± 0.00 | 83.01 ± 0.30 | not reported |
| Baseline: SimMatch + OOD + K-means | 5 | 76.92 ± 3.78 | 6.58 ± 2.59 | 64.70 ± 8.33 | 43.78 / 24.32 / 42.63 |
| + PPE | 2 | 83.40 ± 4.49 | 26.28 ± 6.48 | 78.66 ± 5.10 | 48.56 / 31.43 / 47.54 |
| + PPE + kNN | 2 | 82.99 ± 1.36 | 21.30 ± 1.59 | 74.70 ± 1.60 | 50.23 / 33.27 / 49.23 |
| + PPE + kNN + DTHR | 1 | 85.67 | 19.95 | 79.48 | 52.37 / 34.61 / 51.32 |
| + PPE + kNN + SC | 1 | 85.02 | 19.51 | 76.20 | 54.56 / 36.26 / 53.47 |
| + PPE + kNN + DTHR + SC | 1 | 86.14 | 16.10 | 79.31 | 57.84 / 38.02 / 56.67 |
| Full SRE (+ ML) | 5 | 82.80 ± 1.66 | 23.34 ± 6.19 | 74.55 ± 3.71 | 62.14 / 40.34 / 60.82 |
| Full SRE, Eq. 2 read literally | 1 | 83.27 | 10.22 | 74.20 | not reported |
| Full SRE without Eq. 6 | 1 | 87.01 | 26.58 | 79.98 | not reported |

### Entity-level F1, last epoch instead of the dev-selected one
| Run | Seeds | Known F1 | Unknown F1 | All F1 |
|---|---|---|---|---|
| Fully supervised (upper bound) | 5 | 92.27 ± 0.48 | 64.93 ± 2.30 | 90.69 ± 0.36 |
| 5 % supervised only | 5 | 85.72 ± 1.08 | 0.00 ± 0.00 | 83.19 ± 1.05 |
| Baseline: SimMatch + OOD + K-means | 5 | 68.03 ± 8.38 | 4.88 ± 2.47 | 53.64 ± 11.65 |
| + PPE | 2 | 79.76 ± 0.16 | 21.77 ± 1.94 | 70.80 ± 0.91 |
| + PPE + kNN | 2 | 78.02 ± 0.30 | 19.52 ± 0.63 | 68.43 ± 0.69 |
| + PPE + kNN + DTHR | 1 | 79.85 | 20.16 | 72.96 |
| + PPE + kNN + SC | 1 | 81.89 | 19.81 | 72.82 |
| + PPE + kNN + DTHR + SC | 1 | 83.48 | 23.99 | 75.77 |
| Full SRE (+ ML) | 5 | 82.19 ± 2.07 | 21.38 ± 1.98 | 72.12 ± 2.43 |
| Full SRE, Eq. 2 read literally | 1 | 79.59 | 6.57 | 67.36 |
| Full SRE without Eq. 6 | 1 | 77.88 | 24.66 | 70.54 |

### Token-level macro F1 (secondary, not comparable with the table above)
| Run | Seeds | Known F1 | Unknown F1 | All F1 |
|---|---|---|---|---|
| Fully supervised (upper bound) | 5 | 85.03 ± 1.04 | 65.97 ± 4.47 | 79.58 ± 1.29 |
| 5 % supervised only | 5 | 82.30 ± 0.58 | 0.00 ± 0.00 | 58.79 ± 0.42 |
| Baseline: SimMatch + OOD + K-means | 5 | 78.89 ± 2.44 | 11.64 ± 2.43 | 59.68 ± 1.43 |
| + PPE | 2 | 81.27 ± 2.92 | 36.33 ± 8.48 | 68.43 ± 4.51 |
| + PPE + kNN | 2 | 79.42 ± 2.39 | 32.25 ± 0.44 | 65.94 ± 1.58 |
| + PPE + kNN + DTHR | 1 | 79.64 | 28.64 | 65.07 |
| + PPE + kNN + SC | 1 | 80.26 | 25.12 | 64.51 |
| + PPE + kNN + DTHR + SC | 1 | 81.96 | 25.06 | 65.70 |
| Full SRE (+ ML) | 5 | 80.19 ± 1.45 | 29.81 ± 7.33 | 65.80 ± 2.53 |
| Full SRE, Eq. 2 read literally | 1 | 81.23 | 19.32 | 63.54 |
| Full SRE without Eq. 6 | 1 | 81.39 | 31.25 | 67.07 |