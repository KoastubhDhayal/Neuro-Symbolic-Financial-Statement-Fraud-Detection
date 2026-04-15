% Reference Prolog rules for the neuro-symbolic fraud detector.
% The current Python pipeline uses a built-in fallback reasoning layer so the
% project can run even when SWI-Prolog is unavailable.

hard_anomaly(Sample) :-
    anomaly_tier(Sample, hard).

soft_anomaly(Sample) :-
    anomaly_tier(Sample, soft).

beneish_flag(Sample) :-
    beneish_m_score(Sample, Score),
    Score > -2.22.

accrual_pressure(Sample) :-
    feature_value(Sample, ch_rsst, Value),
    Value > 0.12.

soft_assets_flag(Sample) :-
    feature_value(Sample, soft_assets, Value),
    Value > 0.65.

fraud_risk(Sample) :-
    beneish_flag(Sample),
    accrual_pressure(Sample).

fraud_risk(Sample) :-
    beneish_flag(Sample),
    soft_assets_flag(Sample),
    hard_anomaly(Sample).
