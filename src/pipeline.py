"""End-to-end neuro-symbolic fraud detection pipeline."""

from __future__ import annotations

import json
import logging

import pandas as pd

from config import FEATURE_COLUMNS, OUTPUTS_DIR
from src.grounding.grounder import ConfidenceGrounder
from src.neural.trainer import AutoencoderTrainer
from src.preprocessing.pipeline import PreprocessingPipeline
from src.symbolic.prolog_engine import PrologFraudEngine

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _top_feature_names(feature_scores, top_k: int = 3) -> list[str]:
    ranked_indices = feature_scores.argsort()[::-1][:top_k]
    return [FEATURE_COLUMNS[idx] for idx in ranked_indices]


def run_pipeline(save_outputs: bool = True) -> pd.DataFrame:
    preprocessor = PreprocessingPipeline()
    data = preprocessor.run(save=save_outputs)

    trainer = AutoencoderTrainer()
    artifacts = trainer.fit(data["X_train"], data["y_train"], data["X_val"], data["y_val"])
    test_scores = trainer.score_samples(data["X_test"])
    test_risk_scores = trainer.to_risk_scores(test_scores)
    test_feature_scores = trainer.score_feature_contributions(data["X_test"])
    trainer.save()

    test_metadata = data["metadata_test"].reset_index(drop=True)
    test_last_steps = data["raw_X_test"][:, -1, :]
    test_records = pd.DataFrame(test_last_steps, columns=FEATURE_COLUMNS).to_dict(orient="records")
    sample_ids = [f"{int(row['gvkey'])}_{int(row['fyear'])}" for _, row in test_metadata.iterrows()]

    grounder = ConfidenceGrounder()
    grounded = pd.DataFrame(grounder.ground(sample_ids, test_risk_scores))

    symbolic_engine = PrologFraudEngine()
    symbolic = pd.DataFrame(symbolic_engine.assess_many(test_records, grounded["tier"].tolist()))

    results = test_metadata.copy()
    results["sample_id"] = sample_ids
    results["true_label"] = data["y_test"]
    results["anomaly_score"] = test_scores
    results["risk_score"] = test_risk_scores
    results["predicted_anomaly"] = trainer.predict(data["X_test"])
    results["grounding_tier"] = grounded["tier"]
    results["top_reconstruction_features"] = [
        ", ".join(_top_feature_names(scores)) for scores in test_feature_scores
    ]
    results = pd.concat([results, symbolic], axis=1)

    if save_outputs:
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        results.to_csv(OUTPUTS_DIR / "pipeline_results.csv", index=False)
        grounder.knowledge_base.serialize(OUTPUTS_DIR / "fraud_kb.ttl")
        summary = {
            "num_test_samples": int(len(results)),
            "threshold": artifacts.threshold,
            "predicted_anomalies": int(results["predicted_anomaly"].sum()),
            "symbolic_flags": int(results["symbolic_fraud_flag"].sum()),
        }
        (OUTPUTS_DIR / "pipeline_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return results


def main() -> None:
    results = run_pipeline(save_outputs=True)
    logger.info("Pipeline complete with %s test samples", len(results))


if __name__ == "__main__":
    main()
