# TrackNetV3 Baseline — Full Test-Set Results

**Date**: 2026-12-27 11:26
**Git commit**: `059db9ff`
**GPU**: Tesla T4
**Inference time**: 4273s
**Seed**: 42
**Eval mode**: weight (temporal ensemble)
**Threshold**: 4.0 px internal (288x512), scaled per video
**Labels**: corrected_test_label (shipped with TrackNetV3 repo)

## Overall

| Metric | Value |
|--------|-------|
| Rallies | 29 |
| Total frames | 12656 |
| TP | 10106 |
| TN | 1359 |
| FP1 (wrong location) | 463 |
| FP2 (hallucinated) | 612 |
| FN (missed) | 116 |
| **Accuracy** | **0.9059** |
| **Precision** | **0.9039** |
| **Recall** | **0.9887** |
| **F1** | **0.9444** |

## Distance Errors (visible frames with detections)

| Stat | Value |
|------|-------|
| Mean | 6.75 px |
| Median | 2.24 px |
| Std | 31.44 px |
| Max | 923.62 px |
| <5 px | 9577/10569 (90.6%) |
| <10 px | 10103/10569 (95.6%) |

## Comparison with Paper

Paper: TrackNetV3 (Liang et al., ACM MM Asia 2023), Table from README.

| Metric | Paper | Ours | Delta |
|--------|-------|------|-------|
| Accuracy | 0.9751 | 0.9059 | -0.0692 |
| Precision | 0.9779 | 0.9039 | -0.0740 |
| Recall | 0.9933 | 0.9887 | -0.0046 |
| F1 | 0.9856 | 0.9444 | -0.0412 |

**WARNING**: Deviation > 1 point in: accuracy, precision, f1.

Likely causes (not tuned or fixed — listed for investigation):

1. **Threshold scaling**: Paper evaluates at tolerance=4.0 in 288x512 space.
   We scale to original resolution; rounding at the boundary can flip TP/FP1.
2. **Label version**: We use corrected_test_label/ from the TrackNetV3 repo.
   If the paper used original labels, ground truth differs.
3. **Ensemble mode**: We use 'weight' mode. A different mode changes fusion.
4. **Preprocessing**: Minor codec/OS differences can shift pixel values.
5. **PyTorch version**: Paper used torch 1.10.0; newer versions may differ.

## Per-Rally Results

| match   |   rally_id |   frames |   TP |   TN |   FP1 |   FP2 |   FN |   accuracy |   precision |   recall |     f1 |
|:--------|-----------:|---------:|-----:|-----:|------:|------:|-----:|-----------:|------------:|---------:|-------:|
| match1  |    1_05_02 |      517 |  483 |   26 |     5 |     1 |    2 |     0.9845 |      0.9877 |   0.9959 | 0.9918 |
| match1  |    1_05_03 |      395 |  309 |   41 |     5 |    39 |    1 |     0.8861 |      0.8754 |   0.9968 | 0.9321 |
| match1  |    1_06_03 |      349 |  323 |    0 |     6 |    20 |    0 |     0.9255 |      0.9255 |   1.0000 | 0.9613 |
| match1  |    1_07_03 |      687 |  610 |   73 |     1 |     3 |    0 |     0.9942 |      0.9935 |   1.0000 | 0.9967 |
| match1  |    1_07_04 |      215 |  101 |   56 |     3 |    54 |    1 |     0.7302 |      0.6392 |   0.9902 | 0.7769 |
| match1  |    1_07_06 |      343 |  299 |   10 |    10 |    24 |    0 |     0.9009 |      0.8979 |   1.0000 | 0.9462 |
| match1  |    1_09_06 |      133 |   90 |    0 |    43 |     0 |    0 |     0.6767 |      0.6767 |   1.0000 | 0.8072 |
| match1  |    1_09_07 |      681 |  566 |   61 |    14 |    40 |    0 |     0.9207 |      0.9129 |   1.0000 | 0.9545 |
| match1  |    2_02_07 |      155 |  148 |    0 |     7 |     0 |    0 |     0.9548 |      0.9548 |   1.0000 | 0.9769 |
| match1  |    2_03_08 |      146 |  105 |   16 |     5 |    19 |    1 |     0.8288 |      0.8140 |   0.9906 | 0.8936 |
| match1  |    2_03_10 |      601 |  477 |   84 |     2 |    37 |    1 |     0.9334 |      0.9244 |   0.9979 | 0.9598 |
| match2  |    1_03_03 |      439 |  256 |   94 |    21 |    42 |   26 |     0.7973 |      0.8025 |   0.9078 | 0.8519 |
| match2  |    1_04_04 |      298 |  211 |   40 |    43 |     1 |    3 |     0.8423 |      0.8275 |   0.9860 | 0.8998 |
| match2  |    1_11_11 |      717 |  524 |  133 |    31 |    25 |    4 |     0.9163 |      0.9034 |   0.9924 | 0.9458 |
| match2  |    1_13_12 |      653 |  461 |   63 |    64 |    43 |   22 |     0.8025 |      0.8116 |   0.9545 | 0.8773 |
| match2  |    1_19_15 |      735 |  559 |   88 |     9 |    60 |   19 |     0.8803 |      0.8901 |   0.9671 | 0.9270 |
| match2  |    2_02_05 |      774 |  613 |  127 |     2 |     6 |   26 |     0.9561 |      0.9871 |   0.9593 | 0.9730 |
| match2  |    2_08_12 |      615 |  472 |  118 |     9 |     9 |    7 |     0.9593 |      0.9633 |   0.9854 | 0.9742 |
| match3  |    1_02_00 |      707 |  647 |   42 |     7 |     9 |    2 |     0.9745 |      0.9759 |   0.9969 | 0.9863 |
| match3  |    1_03_02 |      466 |  414 |    6 |    26 |    19 |    1 |     0.9013 |      0.9020 |   0.9976 | 0.9474 |
| match3  |    1_05_02 |      779 |  703 |   43 |    20 |    13 |    0 |     0.9576 |      0.9552 |   1.0000 | 0.9771 |
| match3  |    1_05_03 |      214 |   87 |   39 |    27 |    61 |    0 |     0.5888 |      0.4971 |   1.0000 | 0.6641 |
| match3  |    1_06_05 |      246 |  198 |   37 |    11 |     0 |    0 |     0.9553 |      0.9474 |   1.0000 | 0.9730 |
| match3  |    1_06_06 |      341 |  289 |   44 |     8 |     0 |    0 |     0.9765 |      0.9731 |   1.0000 | 0.9863 |
| match3  |    1_08_08 |      288 |  236 |   43 |     9 |     0 |    0 |     0.9688 |      0.9633 |   1.0000 | 0.9813 |
| match3  |    1_08_09 |      230 |  157 |   42 |     2 |    29 |    0 |     0.8652 |      0.8351 |   1.0000 | 0.9101 |
| match3  |    1_09_12 |      336 |  305 |    0 |    11 |    20 |    0 |     0.9077 |      0.9077 |   1.0000 | 0.9516 |
| match3  |    1_09_15 |      247 |  168 |    0 |    42 |    37 |    0 |     0.6802 |      0.6802 |   1.0000 | 0.8096 |
| match3  |    1_10_16 |      349 |  295 |   33 |    20 |     1 |    0 |     0.9398 |      0.9335 |   1.0000 | 0.9656 |
