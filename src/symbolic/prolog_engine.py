"""Symbolic fraud reasoning with a Python fallback for environments without SWI-Prolog."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List

from config import BENEISH_MSCORE_CUTOFF, BENEISH_THRESHOLDS, FRAUD_RISK_CUTOFF


@dataclass
class SymbolicAssessment:
    beneish_m_score: float
    dechow_f_score_proxy: float
    risk_score: float
    fraud_risk: bool
    reasons: List[str]


class PrologFraudEngine:
    """Apply symbolic rules to the final year in each sequence."""

    def __init__(self, fraud_risk_cutoff: float = FRAUD_RISK_CUTOFF) -> None:
        self.fraud_risk_cutoff = fraud_risk_cutoff

    def assess(self, record: Dict[str, float], anomaly_tier: str = "normal") -> SymbolicAssessment:
        reasons: List[str] = []
        beneish = self._beneish_m_score(record)
        dechow = self._dechow_proxy_score(record)
        risk = 0.45 * self._normalize_beneish(beneish) + 0.35 * dechow + 0.20 * self._tier_weight(anomaly_tier)

        if beneish > BENEISH_MSCORE_CUTOFF:
            reasons.append(f"Beneish M-Score {beneish:.2f} exceeds {BENEISH_MSCORE_CUTOFF:.2f}")
        for feature, threshold in BENEISH_THRESHOLDS.items():
            value = float(record.get(feature, 0.0))
            if value > threshold:
                reasons.append(f"{feature.upper()} elevated at {value:.2f}")
        if record.get("ch_rsst", 0.0) > 0.12:
            reasons.append("Accrual pressure is elevated")
        if record.get("soft_assets", 0.0) > 0.65:
            reasons.append("Soft assets ratio is elevated")
        if anomaly_tier != "normal":
            reasons.append(f"Neural detector contributed {anomaly_tier} confidence")
        if not reasons:
            reasons.append("No symbolic red flags crossed the configured thresholds")

        return SymbolicAssessment(
            beneish_m_score=beneish,
            dechow_f_score_proxy=dechow,
            risk_score=risk,
            fraud_risk=risk >= self.fraud_risk_cutoff,
            reasons=reasons,
        )

    def assess_many(self, records: Iterable[Dict[str, float]], anomaly_tiers: Iterable[str]) -> List[dict]:
        results = []
        for record, tier in zip(records, anomaly_tiers):
            assessment = self.assess(record, anomaly_tier=tier)
            results.append(
                {
                    "beneish_m_score": assessment.beneish_m_score,
                    "dechow_f_score_proxy": assessment.dechow_f_score_proxy,
                    "symbolic_risk_score": assessment.risk_score,
                    "symbolic_fraud_flag": assessment.fraud_risk,
                    "symbolic_reasons": " | ".join(assessment.reasons),
                }
            )
        return results

    def _beneish_m_score(self, record: Dict[str, float]) -> float:
        dsri = float(record.get("dsri", 1.0))
        gmi = float(record.get("gmi", 1.0))
        aqi = float(record.get("aqi", 1.0))
        sgi = float(record.get("sgi", 1.0))
        depi = float(record.get("depi", 1.0))
        lvgi = float(record.get("lvgi", 1.0))
        sgai = float(record.get("sgai", 1.0))
        tata = float(record.get("tata", max(float(record.get("ch_rsst", 0.0)), 0.0)))
        return (
            -4.84
            + 0.92 * dsri
            + 0.528 * gmi
            + 0.404 * aqi
            + 0.892 * sgi
            + 0.115 * depi
            - 0.172 * sgai
            + 4.679 * tata
            - 0.327 * lvgi
        )

    def _dechow_proxy_score(self, record: Dict[str, float]) -> float:
        weighted_sum = (
            0.30 * max(float(record.get("ch_rsst", 0.0)), 0.0)
            + 0.15 * max(float(record.get("dch_rec", 0.0)), 0.0)
            + 0.10 * max(float(record.get("dch_inv", 0.0)), 0.0)
            + 0.20 * max(float(record.get("soft_assets", 0.0)), 0.0)
            + 0.10 * max(float(record.get("ch_cs", 0.0)), 0.0)
            + 0.075 * max(-float(record.get("ch_cm", 0.0)), 0.0)
            + 0.075 * max(-float(record.get("ch_roa", 0.0)), 0.0)
        )
        return max(0.0, min(1.0, weighted_sum))

    def _normalize_beneish(self, score: float) -> float:
        return max(0.0, min(1.0, (score + 5.5) / 4.5))

    def _tier_weight(self, tier: str) -> float:
        return {"normal": 0.0, "soft": 0.5, "hard": 1.0}.get(tier, 0.0)
