import pytest


@pytest.mark.slow
def test_all_17_preregistered_checks_pass():
    """Full validation suite (several minutes). Run with: pytest -m slow"""
    from obsceiling.validate import RESULTS, main
    assert main() == 0
    assert len(RESULTS) == 17
