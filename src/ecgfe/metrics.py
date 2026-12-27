"""Backwards-compatible re-exports. The implementations live in ecgbench.metrics, which mirrors
the upstream benchmark's definitions (verified against its committed results)."""
from ecgbench.metrics import (  # noqa: F401
    bootstrap_ci,
    bootstrap_indices,
    bootstrap_summary,
    fmax_cafa as fmax,
    macro_auc,
    paired_diff_ci,
    percentile_ci,
)
