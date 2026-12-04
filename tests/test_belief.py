"""Tests for uncertainty/belief.py (Table 3.5)."""
import itertools

import pytest

from uncertainty.belief import BeliefFilter, update_belief


def test_prior_of_half_with_likelihood_ratio_four_gives_point_eight():
    # Odds 1:1 times 4 gives odds 4:1, which is a probability of 4/5.
    assert update_belief(0.5, 4) == pytest.approx(0.8)


def test_belief_always_stays_between_zero_and_one():
    priors = [0.0, 1e-9, 0.1, 0.5, 0.9, 1 - 1e-9, 1.0]
    ratios = [0.0, 1e-6, 0.25, 1.0, 4.0, 1e6, float("inf")]
    for prior, ratio in itertools.product(priors, ratios):
        assert 0.0 <= update_belief(prior, ratio) <= 1.0


def test_ratio_of_one_changes_nothing():
    assert update_belief(0.3, 1.0) == pytest.approx(0.3)


def test_filter_builds_up_evidence_for_each_object_separately():
    beliefs = BeliefFilter(prior=0.5)
    beliefs.update("gun-1", 4)              # 0.5 -> 0.8
    after_two = beliefs.update("gun-1", 4)  # odds 4 x 4 = 16, so 16/17
    assert after_two == pytest.approx(16 / 17)
    assert beliefs.belief("knife-2") == pytest.approx(0.5)  # untouched object keeps the prior


def test_bad_inputs_are_refused():
    with pytest.raises(ValueError):
        update_belief(1.5, 2)
    with pytest.raises(ValueError):
        update_belief(0.5, -1)
