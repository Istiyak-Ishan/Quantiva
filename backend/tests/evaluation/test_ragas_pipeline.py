"""Unit tests verifying Quantiva's standardized RAGAS evaluation pipeline."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
import re

import pytest

from app.evaluation.ragas_pipeline import (
    DeterministicRagasJudgeLLM,
    RagasEvalSample,
    RagasEvaluationPipeline,
)
from app.providers.interfaces.embedding import EmbeddingProvider
from app.providers.interfaces.types import ConnectionTestResult


class _HashSemanticEmbedding(EmbeddingProvider):
    """Deterministic unit-test embedding preserving word-level cosine similarity."""

    def __init__(self, dimensions: int = 128) -> None:
        self._dimensions = dimensions

    def provider_name(self) -> str:
        return "test-hash-embedding"

    def model_name(self) -> str:
        return f"test-hash-{self._dimensions}d"

    def get_dimensions(self) -> int:
        return self._dimensions

    def validate_dimensions(self, vector) -> None:
        assert len(vector) == self._dimensions

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self._dimensions
        tokens = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec
        for tok in tokens:
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self._dimensions
            vec[idx] += 1.0 if (digest[4] & 1) == 0 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    async def embed_documents(self, texts, batch_size: int = 32):
        return [self._embed(t) for t in texts]

    async def embed_query(self, query: str):
        return self._embed(query)

    async def test_embedding(self) -> ConnectionTestResult:
        return ConnectionTestResult(
            success=True,
            latency_ms=0.0,
            provider=self.provider_name(),
            model=self.model_name(),
            detected_dimensions=self._dimensions,
        )


@pytest.mark.asyncio
async def test_ragas_pipeline_scores_faithfulness_relevancy_and_precision() -> None:
    """Grounded relevant samples score high; hallucinated ungrounded samples score low."""
    pipeline = RagasEvaluationPipeline(
        judge_llm=DeterministicRagasJudgeLLM(),
        embedding_provider=_HashSemanticEmbedding(128),
        answer_relevancy_strictness=1,
        max_concurrency=2,
        pass_threshold=0.70,
    )

    grounded = RagasEvalSample(
        sample_id="grounded-1",
        question="What was ACME Corp revenue and operating margin in Q3 2024?",
        answer=(
            "ACME Corp recorded $54.2M in revenue and a 62.0% operating margin in Q3 2024 [1]."
        ),
        contexts=[
            "ACME Corp Q3 2024 financial results: Revenue was $54.2M and operating margin reached 62.0%.",
            "Headquarters office lease renewed through 2027.",
        ],
        reference="ACME Corp Q3 2024 revenue was $54.2M with a 62.0% operating margin.",
        source_documents=["acme_q3_report.pdf"],
        retrieval_latency_ms=12.4,
        generation_latency_ms=45.0,
    )

    hallucinated = RagasEvalSample(
        sample_id="hallucinated-1",
        question="What was ACME Corp revenue in Q3 2024?",
        answer=(
            "ACME Corp acquired Globex Robotics for $999B and colonized Mars in Q3 2024."
        ),
        contexts=[
            "Cafeteria menu updated on Tuesday with new salad options.",
            "Employee parking permits expire at the end of December.",
        ],
        reference="ACME Corp Q3 2024 revenue was $54.2M.",
        source_documents=["unrelated_memo.pdf"],
        retrieval_latency_ms=8.1,
        generation_latency_ms=30.0,
    )

    report = await pipeline.evaluate_dataset([grounded, hallucinated], dataset_name="Unit Test")
    assert report.framework == "RAGAS"
    assert report.total_samples == 2

    res_grounded, res_hallucinated = report.samples
    assert res_grounded.faithfulness >= 0.9
    assert res_grounded.context_precision >= 0.9
    assert res_grounded.answer_relevancy > 0.3

    assert res_hallucinated.faithfulness <= 0.1
    assert res_hallucinated.context_precision <= 0.1

    report_dict = report.to_dict()
    assert set(report_dict["summary_metrics"]) >= {
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "overall_ragas_score",
    }

    markdown = report.to_markdown()
    assert "Quantiva RAG Evaluation Report v2 (RAGAS Framework)" in markdown
    assert "Faithfulness" in markdown
    assert "Answer Relevancy" in markdown
    assert "Context Precision" in markdown
    assert "grounded-1" in markdown
    assert "hallucinated-1" in markdown


def test_ragas_pipeline_obeys_provider_decoupling_invariant() -> None:
    """AGENTS.md Rule 2: app/evaluation/ragas_pipeline.py never imports LLM SDKs directly."""
    src_path = Path(__file__).resolve().parents[2] / "app" / "evaluation" / "ragas_pipeline.py"
    source = src_path.read_text(encoding="utf-8")
    for forbidden in (
        "import openai",
        "from openai",
        "google.genai",
        "google.generativeai",
        "import anthropic",
        "from anthropic",
        "import ollama",
        "from ollama",
    ):
        assert forbidden not in source
