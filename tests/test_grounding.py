import numpy as np

from src.grounding.grounder import ConfidenceGrounder


def test_confidence_grounder_assigns_three_tiers() -> None:
    grounder = ConfidenceGrounder(hard_threshold=0.8, soft_threshold=0.5)
    grounded = grounder.ground(["a", "b", "c"], np.array([0.2, 0.6, 0.95]))
    assert [item["tier"] for item in grounded] == ["normal", "soft", "hard"]
