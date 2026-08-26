### isot (5 splits: [42, 1, 2, 3, 4])

| model | mean | SD | 95% CI |
|---|---|---|---|
| CAFE-FND | 99.87 | 0.06 | [99.80, 99.95] |
| NBSVM | 99.77 | 0.06 | [99.69, 99.84] |
| TFIDF+LinearSVM | 99.68 | 0.04 | [99.63, 99.72] |
| TFIDF+PassiveAggressive | 99.65 | 0.05 | [99.59, 99.71] |
| DeltaTFIDF | 99.61 | 0.04 | [99.56, 99.67] |
| TFIDF+RandomForest | 99.40 | 0.14 | [99.23, 99.58] |
| TFIDF+LogReg | 99.30 | 0.10 | [99.18, 99.42] |
| VotingEnsemble_Verma | 97.03 | 0.27 | [96.68, 97.37] |
| TFIDF+ComplementNB | 95.83 | 0.18 | [95.60, 96.06] |

delta vs best per split: +0.11 (SD 0.01); delta vs fixed best (NBSVM): +0.11 [+0.09, +0.13], d=7.37, paired t p=7.95e-05

### isot_clean (5 splits: [42, 1, 2, 3, 4])

| model | mean | SD | 95% CI |
|---|---|---|---|
| CAFE-FND | 99.51 | 0.06 | [99.44, 99.58] |
| TFIDF+PassiveAggressive | 99.19 | 0.05 | [99.12, 99.26] |
| TFIDF+LinearSVM | 99.18 | 0.06 | [99.11, 99.25] |
| NBSVM | 98.95 | 0.15 | [98.77, 99.14] |
| TFIDF+LogReg | 98.92 | 0.07 | [98.83, 99.01] |
| DeltaTFIDF | 98.61 | 0.10 | [98.49, 98.73] |
| TFIDF+RandomForest | 97.08 | 0.17 | [96.87, 97.29] |
| VotingEnsemble_Verma | 96.04 | 0.21 | [95.78, 96.30] |
| TFIDF+ComplementNB | 95.03 | 0.18 | [94.81, 95.25] |

delta vs best per split: +0.31 (SD 0.05); delta vs fixed best (TFIDF+PassiveAggressive): +0.32 [+0.23, +0.42], d=4.31, paired t p=0.000649

### kaggle (5 splits: [42, 1, 2, 3, 4])

| model | mean | SD | 95% CI |
|---|---|---|---|
| CAFE-FND | 98.68 | 0.13 | [98.51, 98.84] |
| NBSVM | 98.26 | 0.24 | [97.96, 98.56] |
| TFIDF+LinearSVM | 97.80 | 0.11 | [97.66, 97.94] |
| DeltaTFIDF | 97.79 | 0.15 | [97.60, 97.98] |
| TFIDF+PassiveAggressive | 97.77 | 0.17 | [97.57, 97.98] |
| TFIDF+LogReg | 97.23 | 0.09 | [97.11, 97.34] |
| TFIDF+RandomForest | 95.92 | 0.36 | [95.48, 96.37] |
| VotingEnsemble_Verma | 93.30 | 0.32 | [92.90, 93.69] |
| TFIDF+ComplementNB | 92.10 | 0.31 | [91.72, 92.49] |

delta vs best per split: +0.42 (SD 0.18); delta vs fixed best (NBSVM): +0.42 [+0.19, +0.64], d=2.29, paired t p=0.00684

### kaggle_clean (5 splits: [42, 1, 2, 3, 4])

| model | mean | SD | 95% CI |
|---|---|---|---|
| CAFE-FND | 97.83 | 0.15 | [97.64, 98.02] |
| NBSVM | 96.78 | 0.26 | [96.46, 97.10] |
| TFIDF+LinearSVM | 96.71 | 0.18 | [96.49, 96.94] |
| TFIDF+PassiveAggressive | 96.67 | 0.20 | [96.43, 96.92] |
| TFIDF+LogReg | 96.14 | 0.08 | [96.04, 96.25] |
| DeltaTFIDF | 96.01 | 0.25 | [95.70, 96.32] |
| TFIDF+RandomForest | 92.37 | 0.10 | [92.24, 92.50] |
| VotingEnsemble_Verma | 91.43 | 0.45 | [90.86, 91.99] |
| TFIDF+ComplementNB | 91.32 | 0.20 | [91.08, 91.57] |

delta vs best per split: +0.96 (SD 0.25); delta vs fixed best (NBSVM): +1.05 [+0.67, +1.43], d=3.46, paired t p=0.0015

### liar (5 splits: [42, 1, 2, 3, 4])

| model | mean | SD | 95% CI |
|---|---|---|---|
| CAFE-FND | 62.89 | 0.93 | [61.73, 64.05] |
| TFIDF+ComplementNB | 62.20 | 0.80 | [61.20, 63.20] |
| TFIDF+RandomForest | 62.12 | 0.98 | [60.91, 63.33] |
| TFIDF+LogReg | 60.96 | 0.95 | [59.77, 62.14] |
| TFIDF+LinearSVM | 60.13 | 0.94 | [58.96, 61.29] |
| VotingEnsemble_Verma | 60.06 | 0.45 | [59.50, 60.63] |
| NBSVM | 57.91 | 0.60 | [57.17, 58.65] |
| TFIDF+PassiveAggressive | 57.90 | 1.41 | [56.15, 59.65] |
| DeltaTFIDF | 57.41 | 0.73 | [56.51, 58.32] |

delta vs best per split: +0.60 (SD 0.37); delta vs fixed best (TFIDF+ComplementNB): +0.69 [+0.19, +1.19], d=1.72, paired t p=0.0182

### megafake (5 splits: [42, 1, 2, 3, 4])

| model | mean | SD | 95% CI |
|---|---|---|---|
| CAFE-FND | 92.43 | 0.34 | [92.01, 92.85] |
| TFIDF+LinearSVM | 91.15 | 0.92 | [90.01, 92.29] |
| TFIDF+LogReg | 90.92 | 0.86 | [89.85, 92.00] |
| TFIDF+PassiveAggressive | 90.73 | 0.82 | [89.72, 91.75] |
| NBSVM | 89.62 | 0.52 | [88.98, 90.26] |
| DeltaTFIDF | 89.39 | 0.24 | [89.09, 89.68] |
| TFIDF+RandomForest | 87.79 | 0.69 | [86.93, 88.65] |
| VotingEnsemble_Verma | 86.08 | 0.78 | [85.10, 87.05] |
| TFIDF+ComplementNB | 84.42 | 0.82 | [83.39, 85.44] |

delta vs best per split: +1.28 (SD 0.71); delta vs fixed best (TFIDF+LinearSVM): +1.28 [+0.40, +2.17], d=1.80, paired t p=0.0157

### welfake_recon (5 splits: [42, 1, 2, 3, 4])

| model | mean | SD | 95% CI |
|---|---|---|---|
| CAFE-FND | 98.27 | 0.05 | [98.21, 98.34] |
| TFIDF+LinearSVM | 96.90 | 0.11 | [96.76, 97.04] |
| NBSVM | 96.83 | 0.21 | [96.57, 97.10] |
| TFIDF+PassiveAggressive | 96.77 | 0.19 | [96.53, 97.01] |
| TFIDF+LogReg | 96.38 | 0.25 | [96.07, 96.70] |
| DeltaTFIDF | 96.36 | 0.15 | [96.18, 96.54] |
| TFIDF+RandomForest | 93.88 | 0.25 | [93.57, 94.20] |
| VotingEnsemble_Verma | 91.75 | 0.25 | [91.44, 92.05] |
| TFIDF+ComplementNB | 86.94 | 0.25 | [86.63, 87.26] |

delta vs best per split: +1.31 (SD 0.12); delta vs fixed best (TFIDF+LinearSVM): +1.38 [+1.21, +1.54], d=10.33, paired t p=2.08e-05

### welfake_recon_clean (5 splits: [42, 1, 2, 3, 4])

| model | mean | SD | 95% CI |
|---|---|---|---|
| CAFE-FND | 97.13 | 0.23 | [96.84, 97.42] |
| TFIDF+LinearSVM | 95.47 | 0.09 | [95.36, 95.59] |
| TFIDF+LogReg | 95.15 | 0.07 | [95.06, 95.24] |
| TFIDF+PassiveAggressive | 95.01 | 0.04 | [94.97, 95.06] |
| NBSVM | 94.78 | 0.21 | [94.52, 95.05] |
| DeltaTFIDF | 94.23 | 0.26 | [93.90, 94.55] |
| TFIDF+RandomForest | 90.06 | 0.34 | [89.63, 90.48] |
| VotingEnsemble_Verma | 89.32 | 0.38 | [88.84, 89.79] |
| TFIDF+ComplementNB | 85.90 | 0.40 | [85.40, 86.39] |

delta vs best per split: +1.65 (SD 0.21); delta vs fixed best (TFIDF+LinearSVM): +1.65 [+1.39, +1.91], d=7.91, paired t p=5.99e-05
