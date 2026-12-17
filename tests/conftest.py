"""Make the project modules importable and share one executed analysis across tests."""
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def analysis():
    # tempfile is used directly: pytest's shared base directory can be unreadable on Windows.
    from run_analysis import calculate
    with tempfile.TemporaryDirectory(prefix="qsp_nsaid_") as folder:
        out = Path(folder)
        experiment, tables, summary = calculate(out, ROOT / "inputs", .05)
        yield out, experiment, tables, summary
