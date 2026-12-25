# Deviation log

Entries are appended with date, what changed, and why. Nothing has been run on real data yet.

- 2026-12-25: implementation note, not a deviation. F8 is specified as 84 channels = F0 (12) + F1 (12) + F3 (60). F3 already contains the raw channels, so raw appears twice in F8. Implemented exactly as frozen.
- 2026-12-25: test-design note, not a grid deviation. The smoke test uses a shuffled-label negative control instead of a fixed AUC threshold alone, because the synthetic low-amplitude label is separable by any amplitude-sensitive network (untrained nets scored AUC 0.0 or 1.0 on it).
