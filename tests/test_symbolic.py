from src.symbolic.prolog_engine import PrologFraudEngine


def test_symbolic_engine_flags_high_risk_record() -> None:
    engine = PrologFraudEngine(fraud_risk_cutoff=0.6)
    assessment = engine.assess(
        {
            "dsri": 1.8,
            "gmi": 1.2,
            "aqi": 1.5,
            "sgi": 1.9,
            "depi": 1.1,
            "lvgi": 1.2,
            "ch_rsst": 0.18,
            "dch_rec": 0.1,
            "dch_inv": 0.08,
            "soft_assets": 0.72,
            "ch_cs": 0.04,
            "ch_cm": -0.05,
            "ch_roa": -0.03,
        },
        anomaly_tier="hard",
    )

    assert assessment.fraud_risk is True
    assert assessment.beneish_m_score > -2.22
    assert assessment.reasons
