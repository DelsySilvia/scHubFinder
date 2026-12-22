import pytest

from _sim import simulate


@pytest.fixture
def sim():
    return simulate()
