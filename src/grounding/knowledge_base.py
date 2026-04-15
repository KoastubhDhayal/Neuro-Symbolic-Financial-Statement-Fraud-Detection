"""RDF-backed knowledge base for grounded fraud assessments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rdflib import Graph, Literal, Namespace, RDF

FRAUD = Namespace("http://example.org/fraud/")


@dataclass
class GroundedFact:
    sample_id: str
    score: float
    tier: str
    reason: str


class FraudKnowledgeBase:
    """Stores grounded anomaly assessments as RDF triples."""

    def __init__(self) -> None:
        self.graph = Graph()
        self.graph.bind("fraud", FRAUD)

    def add_fact(self, fact: GroundedFact) -> None:
        sample_uri = FRAUD[f"sample/{fact.sample_id}"]
        assessment_uri = FRAUD[f"assessment/{fact.sample_id}"]
        self.graph.add((assessment_uri, RDF.type, FRAUD.AnomalyAssessment))
        self.graph.add((assessment_uri, FRAUD.sample, sample_uri))
        self.graph.add((assessment_uri, FRAUD.score, Literal(float(fact.score))))
        self.graph.add((assessment_uri, FRAUD.tier, Literal(fact.tier)))
        self.graph.add((assessment_uri, FRAUD.reason, Literal(fact.reason)))

    def serialize(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.graph.serialize(destination=str(path), format="turtle")
        return path
