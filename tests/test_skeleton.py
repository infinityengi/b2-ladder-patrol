import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_package_imports():
    import lp_core

    assert lp_core.STATE == "implemented"


@pytest.mark.gpu
def test_gpu_smoke_placeholder():
    """GPU smoke marker; excluded by default (run with `-m gpu`)."""
    assert True
