# Predicted-mask coverage, val split

Depth-plane proposer, one-to-one IoU match at >= 0.5. Diagnosis only; no tuning.

## Ground-truth objects

- gold objects: 2780, matched: 1688 (0.607)

| reason | objects | share of unmatched |
|---|---|---|
| no_depth | 0 | 0.000 |
| below_height_threshold | 0 | 0.000 |
| assignment_conflict | 0 | 0.000 |
| no_proposal_out_of_height_band | 0 | 0.000 |
| no_proposal_on_depth_edges | 0 | 0.000 |
| no_proposal_component_too_large | 0 | 0.000 |
| no_proposal_component_too_small | 0 | 0.000 |
| no_proposal_no_core | 0 | 0.000 |
| no_proposal_other | 0 | 0.000 |
| merged_with_other | 1023 | 0.937 |
| fragment | 13 | 0.012 |
| boundary_mismatch | 56 | 0.051 |

By object size (area in px):

| size | objects | missed |
|---|---|---|
| <500 | 25 | 14 |
| 500-1500 | 1046 | 526 |
| 1500-3000 | 809 | 358 |
| >3000 | 900 | 194 |

## Questions

- total 1354, answerable 887, unanswerable 467
- answerable-flag disagreements with the written file: 0 (rows found 1354)

Unanswerable questions by first blocking reason:

| reason | questions |
|---|---|
| merged_with_other | 436 |
| fragment | 12 |
| boundary_mismatch | 19 |

## By task

| group | questions | unanswerable | unanswerable rate |
|---|---|---|---|
| closest_center | 117 | 27 | 0.231 |
| closest_corner | 171 | 55 | 0.322 |
| count | 201 | 0 | 0.000 |
| depth_extreme | 114 | 30 | 0.263 |
| depth_pair | 151 | 89 | 0.589 |
| extreme | 156 | 44 | 0.282 |
| neighbor | 148 | 79 | 0.534 |
| relative_ab | 147 | 63 | 0.429 |
| relative_lr | 149 | 80 | 0.537 |

## By subset

| group | questions | unanswerable | unanswerable rate |
|---|---|---|---|
| ARID10 | 442 | 165 | 0.373 |
| ARID20 | 616 | 153 | 0.248 |
| YCB10 | 296 | 149 | 0.503 |

## By clutter

| group | questions | unanswerable | unanswerable rate |
|---|---|---|---|
| ARID10:1-3 objects | 106 | 25 | 0.236 |
| ARID10:4-6 objects | 144 | 55 | 0.382 |
| ARID10:7+ objects | 192 | 85 | 0.443 |
| ARID20:free(1-9) | 264 | 9 | 0.034 |
| ARID20:stacked(17-20) | 128 | 65 | 0.508 |
| ARID20:touching(10-16) | 224 | 79 | 0.353 |
| YCB10:1-3 objects | 72 | 15 | 0.208 |
| YCB10:4-6 objects | 96 | 53 | 0.552 |
| YCB10:7+ objects | 128 | 81 | 0.633 |

## By object count

| group | questions | unanswerable | unanswerable rate |
|---|---|---|---|
| 1 | 28 | 0 | 0.000 |
| 2 | 110 | 25 | 0.227 |
| 3 | 112 | 20 | 0.179 |
| 4 | 112 | 32 | 0.286 |
| 5 | 112 | 34 | 0.304 |
| 6 | 112 | 43 | 0.384 |
| 7 | 112 | 38 | 0.339 |
| 8 | 112 | 41 | 0.366 |
| 9 | 112 | 46 | 0.411 |
| 10 | 112 | 50 | 0.446 |
| 11 | 32 | 8 | 0.250 |
| 12 | 32 | 9 | 0.281 |
| 13 | 32 | 11 | 0.344 |
| 14 | 32 | 15 | 0.469 |
| 15 | 32 | 13 | 0.406 |
| 16 | 32 | 17 | 0.531 |
| 17 | 32 | 17 | 0.531 |
| 18 | 32 | 19 | 0.594 |
| 19 | 32 | 11 | 0.344 |
| 20 | 32 | 18 | 0.562 |

## Objects by subset

| group | objects | missed | missed rate |
|---|---|---|---|
| ARID10 | 660 | 277 | 0.420 |
| ARID20 | 1680 | 576 | 0.343 |
| YCB10 | 440 | 239 | 0.543 |

## Objects by touching

| group | objects | missed | missed rate |
|---|---|---|---|
| False | 467 | 2 | 0.004 |
| True | 2313 | 1090 | 0.471 |
