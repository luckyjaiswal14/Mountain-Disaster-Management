# Phase 4: baselines (REAL panel; every row EXPLORATORY unless its note says otherwise)

Models: published I-D thresholds, road-only logistic, environmental logistic. Same test rows for all models within a scheme; out-of-fold predictions; block-bootstrap CIs on PR-AUC. Probabilities describe the sampled panel, not real-world risk. PR-AUC on a 1:5 sampled panel has a chance level near 0.17, not 0.

- **spatial_block_cv**: 2632 test rows, 461 test positives in 331 distinct (date x block) clusters -> ok (>= 30 test positives; check independence)
- **leave_one_year_out**: 2081 test rows, 461 test positives in 331 distinct (date x block) clusters -> ok (>= 30 test positives; check independence)
- **leave_rudraprayag_out**: 285 test rows, 64 test positives in 48 distinct (date x block) clusters -> ok (>= 30 test positives; check independence)

## spatial_block_cv

| model                         |    n |   n_pos |   pr_auc |   roc_auc |   brier |   recall_at_20pct_alerts |   precision |   recall |    f1 |
|:------------------------------|-----:|--------:|---------:|----------:|--------:|-------------------------:|------------:|---------:|------:|
| ID_KanungoSharma2014          | 2632 |     461 |    0.568 |     0.836 |   0.107 |                    0.551 |       0.366 |    0.794 | 0.501 |
| ID_SahaBera2024               | 2632 |     461 |    0.565 |     0.837 |   0.107 |                    0.577 |       0.417 |    0.729 | 0.531 |
| Road_only_LR                  | 2632 |     461 |    0.288 |     0.71  |   0.229 |                    0.354 |       0.248 |    0.887 | 0.387 |
| Environmental_LR              | 2632 |     461 |    0.624 |     0.849 |   0.151 |                    0.603 |       0.429 |    0.716 | 0.537 |
| Environmental_LR_roadweighted | 2632 |     461 |    0.586 |     0.833 |   0.16  |                    0.573 |       0.428 |    0.725 | 0.538 |

## leave_one_year_out

| model                         |    n |   n_pos |   pr_auc |   roc_auc |   brier |   recall_at_20pct_alerts |   precision |   recall |    f1 |
|:------------------------------|-----:|--------:|---------:|----------:|--------:|-------------------------:|------------:|---------:|------:|
| ID_KanungoSharma2014          | 2081 |     461 |    0.611 |     0.829 |   0.139 |                    0.523 |       0.42  |    0.794 | 0.55  |
| ID_SahaBera2024               | 2081 |     461 |    0.61  |     0.83  |   0.138 |                    0.527 |       0.473 |    0.729 | 0.573 |
| Road_only_LR                  | 2081 |     461 |    0.308 |     0.682 |   0.227 |                    0.273 |       0.309 |    0.885 | 0.458 |
| Environmental_LR              | 2081 |     461 |    0.631 |     0.835 |   0.161 |                    0.538 |       0.479 |    0.711 | 0.572 |
| Environmental_LR_roadweighted | 2081 |     461 |    0.585 |     0.812 |   0.172 |                    0.508 |       0.467 |    0.714 | 0.565 |

## leave_rudraprayag_out

| model                         |   n |   n_pos |   pr_auc |   roc_auc |   brier |   recall_at_20pct_alerts |   precision |   recall |    f1 |
|:------------------------------|----:|--------:|---------:|----------:|--------:|-------------------------:|------------:|---------:|------:|
| ID_KanungoSharma2014          | 285 |      64 |    0.647 |     0.827 |   0.126 |                    0.562 |       0.398 |    0.797 | 0.531 |
| ID_SahaBera2024               | 285 |      64 |    0.638 |     0.82  |   0.127 |                    0.562 |       0.475 |    0.734 | 0.577 |
| Road_only_LR                  | 285 |      64 |    0.306 |     0.639 |   0.233 |                    0.297 |       0.294 |    0.828 | 0.434 |
| Environmental_LR              | 285 |      64 |    0.703 |     0.852 |   0.168 |                    0.578 |       0.481 |    0.812 | 0.605 |
| Environmental_LR_roadweighted | 285 |      64 |    0.66  |     0.836 |   0.18  |                    0.562 |       0.462 |    0.859 | 0.601 |

## PR-AUC block-bootstrap intervals and paired differences vs the Kanungo & Sharma threshold

| scheme                | model                         | metric   |   point |   ci_low |   ci_high | vs                                        |   no_demonstrated_improvement |
|:----------------------|:------------------------------|:---------|--------:|---------:|----------:|:------------------------------------------|------------------------------:|
| spatial_block_cv      | ID_KanungoSharma2014          | pr_auc   |   0.568 |    0.51  |     0.623 |                                           |                           nan |
| spatial_block_cv      | ID_SahaBera2024               | pr_auc   |   0.565 |    0.504 |     0.622 |                                           |                           nan |
| spatial_block_cv      | ID_SahaBera2024               | pr_auc   |  -0.003 |   -0.01  |     0.004 | paired difference vs ID_KanungoSharma2014 |                             1 |
| spatial_block_cv      | Road_only_LR                  | pr_auc   |   0.288 |    0.271 |     0.302 |                                           |                           nan |
| spatial_block_cv      | Road_only_LR                  | pr_auc   |  -0.279 |   -0.334 |    -0.227 | paired difference vs ID_KanungoSharma2014 |                             0 |
| spatial_block_cv      | Environmental_LR              | pr_auc   |   0.624 |    0.569 |     0.674 |                                           |                           nan |
| spatial_block_cv      | Environmental_LR              | pr_auc   |   0.056 |    0.031 |     0.08  | paired difference vs ID_KanungoSharma2014 |                             0 |
| spatial_block_cv      | Environmental_LR_roadweighted | pr_auc   |   0.586 |    0.525 |     0.638 |                                           |                           nan |
| spatial_block_cv      | Environmental_LR_roadweighted | pr_auc   |   0.018 |   -0.008 |     0.041 | paired difference vs ID_KanungoSharma2014 |                             1 |
| leave_one_year_out    | ID_KanungoSharma2014          | pr_auc   |   0.611 |    0.548 |     0.672 |                                           |                           nan |
| leave_one_year_out    | ID_SahaBera2024               | pr_auc   |   0.61  |    0.543 |     0.669 |                                           |                           nan |
| leave_one_year_out    | ID_SahaBera2024               | pr_auc   |  -0.001 |   -0.008 |     0.006 | paired difference vs ID_KanungoSharma2014 |                             1 |
| leave_one_year_out    | Road_only_LR                  | pr_auc   |   0.308 |    0.287 |     0.333 |                                           |                           nan |
| leave_one_year_out    | Road_only_LR                  | pr_auc   |  -0.303 |   -0.363 |    -0.234 | paired difference vs ID_KanungoSharma2014 |                             0 |
| leave_one_year_out    | Environmental_LR              | pr_auc   |   0.631 |    0.575 |     0.684 |                                           |                           nan |
| leave_one_year_out    | Environmental_LR              | pr_auc   |   0.02  |   -0.002 |     0.044 | paired difference vs ID_KanungoSharma2014 |                             1 |
| leave_one_year_out    | Environmental_LR_roadweighted | pr_auc   |   0.585 |    0.528 |     0.641 |                                           |                           nan |
| leave_one_year_out    | Environmental_LR_roadweighted | pr_auc   |  -0.025 |   -0.051 |     0.001 | paired difference vs ID_KanungoSharma2014 |                             1 |
| leave_rudraprayag_out | ID_KanungoSharma2014          | pr_auc   |   0.647 |    0.493 |     0.805 |                                           |                           nan |
| leave_rudraprayag_out | ID_SahaBera2024               | pr_auc   |   0.638 |    0.484 |     0.806 |                                           |                           nan |
| leave_rudraprayag_out | ID_SahaBera2024               | pr_auc   |  -0.009 |   -0.034 |     0.02  | paired difference vs ID_KanungoSharma2014 |                             1 |
| leave_rudraprayag_out | Road_only_LR                  | pr_auc   |   0.306 |    0.252 |     0.321 |                                           |                           nan |
| leave_rudraprayag_out | Road_only_LR                  | pr_auc   |  -0.341 |   -0.504 |    -0.207 | paired difference vs ID_KanungoSharma2014 |                             0 |
| leave_rudraprayag_out | Environmental_LR              | pr_auc   |   0.703 |    0.544 |     0.829 |                                           |                           nan |
| leave_rudraprayag_out | Environmental_LR              | pr_auc   |   0.056 |    0.003 |     0.09  | paired difference vs ID_KanungoSharma2014 |                             0 |
| leave_rudraprayag_out | Environmental_LR_roadweighted | pr_auc   |   0.66  |    0.489 |     0.822 |                                           |                           nan |
| leave_rudraprayag_out | Environmental_LR_roadweighted | pr_auc   |   0.013 |   -0.052 |     0.046 | paired difference vs ID_KanungoSharma2014 |                             1 |

A paired interval that contains 0 means: no demonstrated improvement over the threshold.

**Units not verified from the paper text for: saha_bera_2024.** Treat those rows as provisional.
