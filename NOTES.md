# Decision Log & Notes

Running log of decisions, failed attempts, and unverified claims.

---

## 2026-12-21 — Project setup

- Chose Python 3.10 as the base version (broad PyTorch/CUDA compatibility).
- Using YAML configs via a simple dataclass-based system to avoid heavy dependencies before we need them.
- Seed utility covers `random`, `numpy`, `torch`, and `torch.cuda` (deterministic mode).
- No datasets or models downloaded yet — audit first.

## 2026-12-21 — TrackNetV3 baseline setup

- Cloned official repo: https://github.com/qaz812345/TrackNetV3 (commit at time of clone)
- **Licence**: MIT (Copyright 2024 qaz812345). Explicitly covers code AND pretrained checkpoints.
  Exact text at third_party/TrackNetV3/LICENSE: "Permission is hereby granted, free of charge, to any
  person obtaining a copy of this software, pretrained model checkpoints, and associated documentation
  files (the 'Software'), to deal in the Software without restriction..."
- **Pretrained weights**: Google Drive zip (125.6 MB).
  Contains TrackNet_best.pt and InpaintNet_best.pt.
  Source: https://drive.google.com/file/d/1CfzE87a0f6LhBp0kniSl1-89zaLCZ8cA/view?usp=sharing
  SHA-256: 8DE68D34EA2457E368E22947F1309143D60A6A7F9DDCCD31CD526D4C4571BCC4
  Trained on the Shuttlecock Trajectory Dataset (TrackNetV2 dataset).
- Architecture: TrackNet (U-Net, seq_len=8, input 288×512) + InpaintNet (1D U-Net for trajectory rectification).
  bg_mode='concat' adds median background as extra channels.
- Wrote wrapper (src/trackers/tracknetv3.py), evaluation metrics (src/eval/metrics.py), 26 unit tests (all pass).

## 2026-12-21 — TrackNetV3 smoke test (rally 1_05_02, Test/match1)

- **Environment**: Python 3.15.2, torch 2.16.0+cpu, Windows 11. Venv on D: drive.
- **Labels**: Used corrected labels from third_party/TrackNetV3/corrected_test_label/match1/.
- **Threshold**: 4.0 px internal (288×512) → 10.0 px original resolution (1280×720).
- **Results on 517 frames** (490 visible in GT, 489 detected):
  - TP=483, TN=26, FP1=5 (wrong location), FP2=1 (hallucinated), FN=2 (missed)
  - Accuracy=0.9845, Precision=0.9877, Recall=0.9959, F1=0.9918
  - Distance errors: mean=2.41px, median=2.24px, std=2.08px, max=24.52px
  - 95.5% of detections within 5px, 99.0% within 10px
- **Performance**: 2603s for 517 frames on CPU (0.2 FPS). GPU needed for batch eval.
- **Issues encountered**:
  - Windows multiprocessing MemoryError with num_workers>0 → fixed to num_workers=0
  - Required extra deps: `parse`, `pycocotools` (not in our pyproject.toml, only needed by third-party)
  - C: drive ran out of space (0.13 GB free) → moved venv and pip cache to D:

## 2026-12-27 — TrackNetV3 full test-set evaluation (Colab, T4 GPU)

- **Environment**: torch 2.14.1+cu130, Tesla T4 GPU, Google Colab.
- **Dataset**: All 29 test rallies across 3 matches (12,656 total frames).
- **Labels**: corrected_test_label/ from TrackNetV3 repo for all rallies.
- **Threshold**: 4.0 px internal (288×512), scaled to original resolution.
- **Inference time**: 4273s (71.2 min) at ~3 FPS on T4.
- **Overall results**:
  - TP=10106, TN=1359, FP1=463, FP2=612, FN=116
  - Accuracy=0.9059, Precision=0.9039, Recall=0.9887, F1=0.9444
  - Distance errors: mean=6.75px, median=2.24px, std=31.44px, max=923.62px
  - 90.6% of detections within 5px, 95.6% within 10px
- **Comparison with paper** (accuracy/precision/recall/F1):
  - Paper: 0.9751 / 0.9779 / 0.9933 / 0.9856
  - Ours:  0.9059 / 0.9039 / 0.9887 / 0.9444
  - Recall is close (−0.5 points), but accuracy (−6.9), precision (−7.4), and F1 (−4.1) are notably lower.
- **Main gap driver**: FP1 (463) and FP2 (612) are high — the model detects the shuttle in many frames where it shouldn't (FP2=hallucinations) or places it too far from GT (FP1). Recall is strong because FN is only 116.
- **8 rallies with F1 < 0.90**: match3/1_05_03 (F1=0.66, 61 FP2), match1/1_07_04 (F1=0.78, 54 FP2), match1/1_09_06 (F1=0.81, 43 FP1), match3/1_09_15 (F1=0.81, 42 FP1 + 37 FP2).
- **Likely causes for paper gap** (not tuned — listed for investigation):
  1. Threshold scaling from internal to original resolution may differ from paper's eval code.
  2. Corrected vs. original labels — paper may have used original labels.
  3. Ensemble mode ('weight' vs. paper's possibly different mode).
  4. Preprocessing/codec differences.
  5. PyTorch version differences (paper used 1.10.0).
- **Full results**: results/baseline_full_test.md, results/baseline_full_test_per_rally.csv

## 2026-12-27 — Gap investigation (F1 0.9444 vs paper 0.9856)

- **Root cause**: The official test code (`test.py` line 984-986) drops frames outside the
  "effective trajectory" using `drop_frame.json` (`drop=True`). We evaluate ALL frames.
  14.4% of frames (1820/12656) are dropped in the official eval.
- **Drop frames are enriched in FP2**: The model hallucinates shuttle detections in non-play
  frames (before serve, after point ends). On 3 analyzed rallies, 58 of 59 FP2s in dropped
  regions were false positives.
- **Effect on 3-rally subset**: F1 jumps from 0.9658 to 0.9930 with drop frames (exceeds paper).
- **Labels (corrected vs original)**: negligible (<0.002 F1 difference).
- **Tolerance resolution**: zero effect (scaling is exactly uniform at 2.5× for 1280×720).
- **Metric formulas**: identical between our code and official code. No bugs found.
- **match3/1_05_03 (worst rally, F1=0.66)**: 50% of frames are outside effective trajectory.
  96 frames before serve (GT invisible), model hallucinates in most of them → 61 FP2.
- **Conclusion**: The gap is a methodological difference, not a bug. Paper measures tracking
  during active play; we measure across the entire video. Both valid, different things.
- **Full analysis**: docs/gap_investigation.md
