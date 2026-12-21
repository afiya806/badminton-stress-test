# Badminton Shuttlecock Tracker Stress-Test

A stress-test and confidence-calibration study of public badminton shuttlecock tracking models, using only public datasets.

## Status

**Work in progress.** What exists so far:

- [x] Repo skeleton, config system, seed utility
- [x] Dataset audit (accessibility, licences, annotations) — see [docs/dataset_audit.md](docs/dataset_audit.md)
- [ ] Baseline model integration (TrackNet, MonoTrack, etc.)
- [ ] Evaluation pipeline
- [ ] Confidence calibration analysis
- [ ] Doubles-specific analysis
- [ ] Write-up

## Setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -e ".[dev]"
```

Requires Python 3.10+.

## Repo Layout

| Folder | Purpose |
|---|---|
| `src/` | Our code: wrappers, evaluation, analysis |
| `third_party/` | Cloned baselines (not edited) |
| `configs/` | YAML experiment configs |
| `scripts/` | CLI entry points |
| `notebooks/` | Exploratory notebooks |
| `results/` | Outputs (raw/ gitignored) |
| `docs/` | Dataset audits, design docs |

## Rules

See [CLAUDE.md](CLAUDE.md) for project rules and current status.
