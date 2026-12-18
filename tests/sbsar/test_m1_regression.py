"""M1 gate (05 sec 5): SPBSearchEnv with LegacyPF reproduces OceanForcedSAR bit for bit. Short version; the full
run is scripts/m1_regression.py."""
import pytest

pytest.importorskip("torch")
from sbsar.validation import m1  # noqa: E402


@pytest.fixture(scope="module")
def test_split():
    return m1.load("test")


@pytest.mark.parametrize("policy", ["anchor", "pvf-greedy"])
@pytest.mark.parametrize("rep", [0, 1])
def test_lockstep_bit_exact(test_split, policy, rep):
    pool, cases = test_split
    err, steps, rec = m1.lockstep(pool, cases[0], 0, rep, policy)
    assert err is None, err
    assert steps > 0 and rec is not None