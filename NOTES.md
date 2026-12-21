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
- **Pretrained weights**: Google Drive zip (~25-50MB estimated, UNVERIFIED exact size).
  Contains TrackNet_best.pt and InpaintNet_best.pt.
  Source: https://drive.google.com/file/d/1CfzE87a0f6LhBp0kniSl1-89zaLCZ8cA/view?usp=sharing
  Trained on the Shuttlecock Trajectory Dataset (TrackNetV2 dataset).
- Architecture: TrackNet (U-Net, seq_len=8, input 288×512) + InpaintNet (1D U-Net for trajectory rectification).
  bg_mode='concat' adds median background as extra channels.
- Wrote wrapper (src/trackers/tracknetv3.py), evaluation metrics (src/eval/metrics.py), 26 unit tests (all pass).
- **Smoke test not yet run** — requires downloading weights and at least one video clip from TrackNetV2 dataset.
