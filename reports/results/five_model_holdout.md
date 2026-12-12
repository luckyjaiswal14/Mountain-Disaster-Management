# Five-model comparison, grouped 70/30 hold-out (EXPLORATORY)

Test set: 789 rows, 138 positives. **Majority-class baseline accuracy: 0.825** (predict 'no landslide' everywhere). Accuracy alone is therefore a weak measure here; read PR-AUC, recall and balanced accuracy.
Thresholds are chosen on the TRAIN out-of-fold predictions only. Intervals: 95 % block bootstrap (500 resamples, whole 10 km blocks).

## Threshold-free metrics (test)

| Model | PR-AUC [95 % CI] | ROC-AUC [95 % CI] | Brier |
|---|---|---|---|
| RF | 0.638 [0.544, 0.708] | 0.850 [0.809, 0.879] | 0.098 |
| XGBoost | 0.629 [0.542, 0.703] | 0.847 [0.813, 0.878] | 0.118 |
| MLP | 0.574 [0.487, 0.656] | 0.819 [0.787, 0.857] | 0.152 |
| LightGBM | 0.643 [0.561, 0.713] | 0.847 [0.815, 0.880] | 0.124 |
| ExtraTrees | 0.654 [0.551, 0.720] | 0.849 [0.810, 0.879] | 0.096 |

## Operating point: p>=0.5

| Model | thr | Accuracy [95 % CI] | Balanced acc. | Precision | Recall | F1 | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|---|---|---|
| RF | 0.50 | 0.868 [0.826, 0.916] | 0.672 | 0.750 | 0.370 | 0.495 | 634 | 17 | 87 | 51 |
| XGBoost | 0.50 | 0.837 [0.803, 0.876] | 0.758 | 0.527 | 0.638 | 0.577 | 572 | 79 | 50 | 88 |
| MLP | 0.50 | 0.779 [0.735, 0.833] | 0.735 | 0.418 | 0.667 | 0.514 | 523 | 128 | 46 | 92 |
| LightGBM | 0.50 | 0.820 [0.787, 0.862] | 0.748 | 0.489 | 0.638 | 0.553 | 559 | 92 | 50 | 88 |
| ExtraTrees | 0.50 | 0.875 [0.843, 0.913] | 0.661 | 0.868 | 0.333 | 0.482 | 644 | 7 | 92 | 46 |

## Operating point: max accuracy (train OOF)

| Model | thr | Accuracy [95 % CI] | Balanced acc. | Precision | Recall | F1 | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|---|---|---|
| RF | 0.60 | 0.858 [0.818, 0.906] | 0.623 | 0.783 | 0.261 | 0.391 | 641 | 10 | 102 | 36 |
| XGBoost | 0.85 | 0.866 [0.829, 0.910] | 0.662 | 0.750 | 0.348 | 0.475 | 635 | 16 | 90 | 48 |
| MLP | 0.84 | 0.859 [0.818, 0.905] | 0.661 | 0.690 | 0.355 | 0.469 | 629 | 22 | 89 | 49 |
| LightGBM | 0.84 | 0.876 [0.840, 0.918] | 0.688 | 0.786 | 0.399 | 0.529 | 636 | 15 | 83 | 55 |
| ExtraTrees | 0.63 | 0.867 [0.830, 0.910] | 0.628 | 0.923 | 0.261 | 0.407 | 648 | 3 | 102 | 36 |

## Operating point: max F1 (train OOF)

| Model | thr | Accuracy [95 % CI] | Balanced acc. | Precision | Recall | F1 | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|---|---|---|
| RF | 0.35 | 0.866 [0.835, 0.902] | 0.739 | 0.636 | 0.543 | 0.586 | 608 | 43 | 63 | 75 |
| XGBoost | 0.48 | 0.831 [0.797, 0.872] | 0.758 | 0.514 | 0.645 | 0.572 | 567 | 84 | 49 | 89 |
| MLP | 0.62 | 0.801 [0.752, 0.859] | 0.711 | 0.446 | 0.572 | 0.502 | 553 | 98 | 59 | 79 |
| LightGBM | 0.68 | 0.859 [0.819, 0.902] | 0.732 | 0.612 | 0.536 | 0.571 | 604 | 47 | 64 | 74 |
| ExtraTrees | 0.55 | 0.871 [0.837, 0.909] | 0.642 | 0.909 | 0.290 | 0.440 | 647 | 4 | 98 | 40 |

## Operating point: max balanced acc. (train OOF)

| Model | thr | Accuracy [95 % CI] | Balanced acc. | Precision | Recall | F1 | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|---|---|---|
| RF | 0.34 | 0.866 [0.835, 0.903] | 0.742 | 0.633 | 0.551 | 0.589 | 607 | 44 | 62 | 76 |
| XGBoost | 0.16 | 0.706 [0.669, 0.752] | 0.765 | 0.358 | 0.855 | 0.504 | 439 | 212 | 20 | 118 |
| MLP | 0.26 | 0.658 [0.615, 0.711] | 0.730 | 0.319 | 0.841 | 0.462 | 403 | 248 | 22 | 116 |
| LightGBM | 0.25 | 0.729 [0.691, 0.777] | 0.759 | 0.372 | 0.804 | 0.509 | 464 | 187 | 27 | 111 |
| ExtraTrees | 0.39 | 0.869 [0.832, 0.912] | 0.718 | 0.677 | 0.486 | 0.565 | 619 | 32 | 71 | 67 |

## Reading the numbers

- Best accuracy at the train-OOF accuracy-maximising threshold: **LightGBM 0.876** against the 0.825 majority baseline. That is a modest gain over a trivial classifier, with a wide interval; it is not a 'high-accuracy' result.
- Accuracy-maximising thresholds trade recall for accuracy (most positives are missed). The F1 / balanced-accuracy rows show the other end of that trade-off.
- Differences between the top models are within the bootstrap intervals: do not claim a winner.
- One split, one season-matched sample (about 1:5), one region. Probabilities are not real-world risk. EXPLORATORY.
