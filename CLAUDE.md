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
- **2026-12-21**: TrackNetV3 baseline set up. Repo cloned to third_party/. Wrapper, eval metrics, and 26 unit tests written and passing. Weights not yet downloaded — pending user approval. Smoke test blocked on weights + data.
