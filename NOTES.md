# Decision Log & Notes

Running log of decisions, failed attempts, and unverified claims.

---

## 2026-12-21 — Project setup

- Chose Python 3.10 as the base version (broad PyTorch/CUDA compatibility).
- Using YAML configs via a simple dataclass-based system to avoid heavy dependencies before we need them.
- Seed utility covers `random`, `numpy`, `torch`, and `torch.cuda` (deterministic mode).
- No datasets or models downloaded yet — audit first.
