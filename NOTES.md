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
