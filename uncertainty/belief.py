"""
The belief filter: keeps a running belief for each tracked object and updates it with
new evidence every frame, using Bayes' rule (Thrun et al., 2005).

Written with help from Claude (see the Acknowledgement of AI in the report).
"""
from __future__ import annotations

import math


def update_belief(prior: float, likelihood_ratio: float) -> float:
    """
    Bayes' rule in odds form: new odds = old odds x likelihood ratio.

    The likelihood ratio says how much more likely this frame's evidence is if the object
    really is a weapon than if it is not. A ratio above 1 raises the belief, below 1
    lowers it, and exactly 1 leaves it unchanged.
    """
    if not 0.0 <= prior <= 1.0:
        raise ValueError("prior must be between 0 and 1")
    if likelihood_ratio < 0 or math.isnan(likelihood_ratio):
        raise ValueError("likelihood ratio must be 0 or more")

    # A belief of exactly 0 or 1 is certain, and no evidence can move it.
    if prior in (0.0, 1.0):
        return float(prior)
    if math.isinf(likelihood_ratio):
        return 1.0

    odds = prior / (1.0 - prior) * likelihood_ratio
    return odds / (1.0 + odds)


class BeliefFilter:
    """One belief per tracker ID, so the same object builds up evidence across frames."""

    def __init__(self, prior: float = 0.5):
        self.prior = prior
        self.beliefs = {}

    def update(self, track_id, likelihood_ratio: float) -> float:
        belief = update_belief(self.belief(track_id), likelihood_ratio)
        self.beliefs[track_id] = belief
        return belief

    def belief(self, track_id) -> float:
        """The current belief for an object, or the prior if it has not been seen yet."""
        return self.beliefs.get(track_id, self.prior)

    def forget(self, track_id) -> None:
        """Drop an object once the tracker has lost it."""
        self.beliefs.pop(track_id, None)
