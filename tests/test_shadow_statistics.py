"""Regression checks for independent basis draws in classical shadows."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from fieldqkit import QuantumCircuit, run_shadow_with_backend


def _shadow(samples, scaled=None):
    client = Mock()
    client._run_with_backend.return_value = SimpleNamespace(
        task_ids=None, samples=samples, samples_zne=scaled,
    )
    return run_shadow_with_backend(
        client, QuantumCircuit(1), name="shadow", num_qubits=1,
        backend=object(), chip_name="Simulator", observables=["Z", "I"],
        shots=len(samples) * len(samples[0]), shots_per_basis=len(samples[0]),
        seed=12, zne=scaled is not None,
    )


def test_repeated_shots_are_one_independent_basis_draw():
    # |0> gives the same Z contributions for 1 or 100 shots per basis.
    single = _shadow([[[0]]] * 10)
    repeated = _shadow([[[0]] * 100] * 10)
    assert repeated.observable_estimates == single.observable_estimates
    assert repeated.observable_stderr == pytest.approx(single.observable_stderr)
    assert repeated.observable_stderr["Z"] == pytest.approx(0.4)
    assert repeated.observable_stderr["I"] == 0.0


@pytest.mark.parametrize("per_basis", [1, 4])
def test_zne_uses_paired_basis_batches(per_basis):
    raw = [[[0]] * per_basis] * 10
    scaled = [[[1]] * per_basis] * 10
    result = _shadow(raw, scaled)
    # The two scales always have opposite Z contributions, so extrapolation
    # doubles each draw's contribution, including its standard deviation.
    assert result.observable_estimates_raw["Z"] == pytest.approx(0.6)
    assert result.observable_estimates["Z"] == pytest.approx(1.2)
    assert result.observable_stderr_raw["Z"] == pytest.approx(0.4)
    assert result.observable_stderr["Z"] == pytest.approx(0.8)
    assert result.observable_stderr["I"] == 0.0


def test_single_basis_repetitions_cannot_estimate_between_basis_variation():
    result = _shadow([[[0]] * 20])
    assert np.isnan(result.observable_stderr["Z"])
    assert result.observable_stderr["I"] == 0.0


def test_unequal_returned_shot_counts_keep_shot_weighted_mean():
    # The four basis draws are Y, X, Z, Z. The last two batches have
    # opposite signs and different numbers of returned shots.
    result = _shadow([[[0], [0]], [[0], [0]], [[0]], [[1], [1], [1]]])
    assert result.observable_estimates["Z"] == pytest.approx((3 - 9) / 8)
    assert result.num_samples == 8
