import hashlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.unit
def test_grid_note_unchanged_since_freeze():
    recorded = (ROOT / "notes/grid_v1.sha256").read_text().split()[0]
    actual = hashlib.sha256((ROOT / "notes/02_experiment_grid.md").read_bytes()).hexdigest()
    assert actual == recorded, "The frozen grid changed. Log it in notes/deviation_log.md and create a v2 instead of editing."
