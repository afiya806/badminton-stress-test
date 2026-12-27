# Badminton Shuttlecock Tracker Stress-Test

## Project Goal

Stress-test and confidence-calibration study of public badminton shuttlecock tracking models. We evaluate existing trackers on public datasets only — no new data collection.

## Rules

1. **Never invent results, metrics, licences or citations.** If something is unverified, write "UNVERIFIED" in NOTES.md.
2. **Never commit data, videos or weights.** These live in `data/`, `weights/`, `results/raw/` which are gitignored.
3. **Keep third-party code in `third_party/` and don't edit it.** Wrap it from `src/`.
4. **Every script must take a config file and a seed**, and log what it did.
5. **Ask before installing anything large or running anything over ~10 minutes.**

## Repo Layout

- `src/` — our code (wrappers, evaluation, analysis)
- `third_party/` — cloned baselines, untouched
- `configs/` — YAML experiment configs
- `scripts/` — shell/CLI entry points
- `notebooks/` — exploratory Jupyter notebooks
- `results/` — outputs (raw/ is gitignored, summaries are committed)
- `docs/` — dataset audits, design docs, findings

## Current Status

- **2026-12-21**: Repo skeleton created. Dataset audit completed (docs/dataset_audit.md). TrackNet V2 and RacketVision identified as primary tracker evaluation candidates. Doubles analysis blocked — no accessible dataset has both shuttle tracking + doubles footage.
- **2026-12-21**: TrackNetV3 baseline set up. Repo cloned to third_party/. Wrapper, eval metrics, and 26 unit tests written and passing.
- **2026-12-21**: TrackNetV3 smoke test passed. Rally 1_05_02 (Test/match1): F1=0.9918, accuracy=0.9845 at 10px threshold. Mean distance error 2.41px. CPU-only (0.2 FPS). Venv at D:\badminton\.venv.
- **2026-12-27**: TrackNetV3 full test-set evaluation completed on Colab (T4 GPU). 29 rallies, 12656 frames. F1=0.9444, accuracy=0.9059, precision=0.9039, recall=0.9887. Notable gap vs. paper (F1=0.9856) driven by FP1+FP2. Results in results/baseline_full_test.md.
