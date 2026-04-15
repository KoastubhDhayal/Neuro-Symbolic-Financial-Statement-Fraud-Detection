"""Convert anomaly scores into discrete confidence tiers and KB facts."""

from __future__ import annotations

from dataclasses import asdict
from typing import Iterable, List

import numpy as np

from config import HARD_THRESHOLD, SOFT_THRESHOLD
from src.grounding.knowledge_base import FraudKnowledgeBase, GroundedFact


class ConfidenceGrounder:
    """Three-tier grounding for neural anomaly outputs."""

    def __init__(
        self,
        hard_threshold: float = HARD_THRESHOLD,
        soft_threshold: float = SOFT_THRESHOLD,
        knowledge_base: FraudKnowledgeBase | None = None,
    ) -> None:
        self.hard_threshold = hard_threshold
        self.soft_threshold = soft_threshold
        self.knowledge_base = knowledge_base or FraudKnowledgeBase()

    def tier_for_score(self, score: float) -> str:
        if score >= self.hard_threshold:
            return "hard"
        if score >= self.soft_threshold:
            return "soft"
        return "normal"

    def ground(self, sample_ids: Iterable[str], scores: np.ndarray) -> List[dict]:
        grounded = []
        for sample_id, score in zip(sample_ids, scores):
            tier = self.tier_for_score(float(score))
            reason = f"Neural anomaly confidence mapped to {tier} tier"
            fact = GroundedFact(sample_id=str(sample_id), score=float(score), tier=tier, reason=reason)
            self.knowledge_base.add_fact(fact)
            grounded.append(asdict(fact))
        return grounded
