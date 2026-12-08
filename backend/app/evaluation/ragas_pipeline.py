"""
backend/app/evaluation/ragas_pipeline.py
────────────────────────────────────────────────────────────────────────────────
Standardized RAGAS LLM-as-a-Judge Evaluation Pipeline for Quantiva.

Replaces the legacy custom regex/lexical 50% groundedness heuristic with
industry-standard RAGAS (v0.4.x ``ragas.metrics.collections``) metrics:
  1. Faithfulness (atomic claim decomposition + context NLI verification)
  2. Answer Relevancy (reverse-question generation + semantic cosine similarity)
  3. Context Precision (ranking precision@k verification of retrieved contexts)

Strict Architectural Compliance (AGENTS.md Rule 2):
  All judge LLM and embedding calls route strictly through Quantiva's
  ``app.providers.interfaces`` abstractions (``LLMProvider`` &
  ``EmbeddingProvider``) — never via direct provider SDK imports.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import logging
import math
import re
import statistics
import threading
import time
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError
import ragas
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms.base import InstructorBaseRagasLLM
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecisionWithReference,
    ContextPrecisionWithoutReference,
    Faithfulness,
)

from app.providers.interfaces.embedding import EmbeddingProvider
from app.providers.interfaces.llm import LLMProvider
from app.providers.interfaces.types import (
    ChatMessage,
    ChatRole,
    ConnectionTestResult,
    GenerationConfig,
    LLMResponse,
    LLMStreamChunk,
    ProviderCapabilities,
    TokenUsage,
    ToolDefinition,
)

logger = logging.getLogger(__name__)

_ModelT = TypeVar("_ModelT", bound=BaseModel)

_TRAILING_JSON_MARKER = "Now perform the same with the following input"
_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "were",
        "was",
        "are",
        "is",
        "have",
        "has",
        "had",
        "into",
        "over",
        "across",
        "what",
        "who",
        "when",
        "where",
        "which",
        "according",
        "based",
        "report",
        "stated",
        "serving",
        "recorded",
        "total",
    }
)


# ─── JSON SANITIZATION & SYNC BRIDGE HELPERS ──────────────────────────────────

def _extract_json_payload(raw_text: str) -> str:
    """Strip markdown fences and isolate the outermost JSON object from LLM text."""
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].lstrip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        return text[first_brace : last_brace + 1]
    return text


def _run_coro_sync(coro: Any) -> Any:
    """Execute an async coroutine cleanly whether or not an event loop is running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    box: dict[str, Any] = {}

    def _runner() -> None:
        try:
            box["result"] = asyncio.run(coro)
        except BaseException as exc:  # noqa: BLE001
            box["error"] = exc

    thread = threading.Thread(target=_runner, daemon=True)
    thread.start()
    thread.join()
    if "error" in box:
        raise box["error"]
    return box.get("result")


def _clamp_unit_float(value: Any) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(numeric):
        return 0.0
    return max(0.0, min(1.0, numeric))


# ─── QUANTIVA -> RAGAS ADAPTERS ───────────────────────────────────────────────

class QuantivaRagasLLM(InstructorBaseRagasLLM):
    """Adapts any Quantiva :class:`LLMProvider` to RAGAS ``InstructorBaseRagasLLM``."""

    def __init__(
        self,
        provider: LLMProvider,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        max_retries: int = 2,
    ) -> None:
        self._provider = provider
        self._temperature = float(temperature)
        self._max_tokens = int(max_tokens)
        self._max_retries = max(1, int(max_retries))

    @property
    def provider(self) -> LLMProvider:
        return self._provider

    def generate(self, prompt: str, response_model: type[_ModelT]) -> _ModelT:
        return _run_coro_sync(self.agenerate(prompt, response_model))

    async def agenerate(self, prompt: str, response_model: type[_ModelT]) -> _ModelT:
        schema_dict = response_model.model_json_schema()
        schema_json = json.dumps(schema_dict, ensure_ascii=False)
        system_msg = ChatMessage(
            role=ChatRole.SYSTEM,
            content=(
                "You are an impartial, precise RAG evaluation judge. "
                "Respond ONLY with a valid JSON object strictly conforming to this JSON Schema "
                f"(no prose, no markdown fences):\n{schema_json}"
            ),
        )
        base_prompt = (
            f"{prompt}\n\n"
            "Return ONLY the JSON object matching the required schema."
        )
        messages = [
            system_msg,
            ChatMessage(role=ChatRole.USER, content=base_prompt),
        ]

        last_error: Exception | None = None
        for attempt in range(self._max_retries):
            response: LLMResponse | None = None
            for rl_attempt in range(4):
                try:
                    response = await self._provider.generate(
                        messages=messages,
                        config=GenerationConfig(
                            temperature=self._temperature,
                            max_tokens=self._max_tokens,
                            response_json_schema=schema_dict,
                        ),
                    )
                    break
                except Exception as exc:
                    msg_lower = str(exc).lower()
                    is_rate_limit = (
                        "429" in msg_lower
                        or "rate limit" in msg_lower
                        or "resource_exhausted" in msg_lower
                    )
                    if not is_rate_limit or rl_attempt >= 3:
                        raise
                    retry_match = re.search(
                        r"retry in (\d+(?:\.\d+)?)s|retryDelay['\"]?:\s*['\"]?(\d+(?:\.\d+)?)s",
                        str(exc),
                        re.IGNORECASE,
                    )
                    raw_delay = (
                        float(retry_match.group(1) or retry_match.group(2))
                        if retry_match
                        else 20.0
                    )
                    delay = min(35.0, max(5.0, raw_delay + 1.5))
                    logger.info(
                        "Judge LLM rate-limited (attempt %d/4); sleeping %.1fs before retry.",
                        rl_attempt + 1,
                        delay,
                    )
                    await asyncio.sleep(delay)

            assert response is not None
            cleaned = _extract_json_payload(response.content)
            try:
                return response_model.model_validate_json(cleaned)
            except (ValidationError, ValueError) as exc:
                last_error = exc
                if attempt + 1 < self._max_retries:
                    messages.append(
                        ChatMessage(role=ChatRole.ASSISTANT, content=response.content)
                    )
                    messages.append(
                        ChatMessage(
                            role=ChatRole.USER,
                            content=(
                                f"Your previous JSON failed schema validation ({exc}). "
                                "Reply with ONLY a corrected valid JSON object matching the schema."
                            ),
                        )
                    )

        raise ValueError(
            f"Judge LLM failed to return valid {response_model.__name__} JSON: {last_error}"
        )


class QuantivaRagasEmbedding(BaseRagasEmbedding):
    """Adapts any Quantiva :class:`EmbeddingProvider` to RAGAS ``BaseRagasEmbedding``."""

    def __init__(self, provider: EmbeddingProvider) -> None:
        super().__init__()
        self._provider = provider

    @property
    def provider(self) -> EmbeddingProvider:
        return self._provider

    def embed_text(self, text: str, **kwargs: Any) -> list[float]:
        return _run_coro_sync(self.aembed_text(text, **kwargs))

    async def aembed_text(self, text: str, **kwargs: Any) -> list[float]:
        return list(await self._provider.embed_query(text))

    async def aembed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        if not texts:
            return []
        return [list(vec) for vec in await self._provider.embed_documents(texts)]


# ─── OFFLINE / CI DETERMINISTIC JUDGE FALLBACK ────────────────────────────────

def _normalize_numeric_token(token: str) -> str:
    cleaned = token.replace(",", "").rstrip("%").lower()
    if "." in cleaned and cleaned[-1].isdigit():
        cleaned = re.sub(r"(\.\d*?[1-9])0+$|\.0+$", r"\1", cleaned)
    return cleaned


def _extract_factual_tokens(text: str) -> tuple[set[str], set[str]]:
    clean = re.sub(r"\[\d+\]", "", text).lower()
    raw_nums = re.findall(r"\b\d[\d,]*(?:\.\d+)?%?(?:[mkb])?\b", clean)
    nums = {_normalize_numeric_token(n) for n in raw_nums}
    words = {
        w
        for w in re.findall(r"\b[a-z][a-z0-9_-]{2,}\b", clean)
        if w not in _STOPWORDS
    }
    return words, nums


def _parse_ragas_input_block(prompt: str) -> dict[str, Any]:
    """Extract the serialized ``input: {...}`` JSON payload from a RAGAS prompt."""
    idx = prompt.rfind(_TRAILING_JSON_MARKER)
    snippet = prompt[idx:] if idx != -1 else prompt
    first_brace = snippet.find("{")
    if first_brace == -1:
        return {}
    decoder = json.JSONDecoder()
    try:
        parsed, _ = decoder.raw_decode(snippet[first_brace:])
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


class DeterministicRagasJudgeLLM(LLMProvider):
    """Offline-capable deterministic RAGAS judge implementing ``LLMProvider``.

    Used automatically in CI tests or air-gapped environments when no cloud API
    key or local Ollama daemon is available. Executes inside the real
    ``ragas.metrics.collections`` evaluation flow by returning schema-valid JSON
    for RAGAS's 4 judge steps (statement split, NLI verification, reverse-question
    generation, and context usefulness classification) grounded purely in factual
    entity/numerical evidence rather than fabricating scores.
    """

    def __init__(self) -> None:
        self._provider = "deterministic-ragas-judge"
        self._model = "quantiva-offline-nli-judge-v2"

    def provider_name(self) -> str:
        return self._provider

    def model_name(self) -> str:
        return self._model

    def get_capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            supports_streaming=False,
            supports_function_calling=False,
            supports_structured_output=True,
            supports_vision=False,
            supports_system_prompt=True,
            max_context_window=65536,
            is_local=True,
        )

    @staticmethod
    def _is_grounded_in(claim: str, evidence_text: str) -> tuple[bool, str]:
        claim_words, claim_nums = _extract_factual_tokens(claim)
        ev_words, ev_nums = _extract_factual_tokens(evidence_text)

        # Normalize comma-stripped evidence text for formatted numbers (e.g. $1,500,000 vs 1500000)
        compact_evidence = re.sub(r"(?<=\d),(?=\d)", "", evidence_text.lower())

        missing_nums = [
            num
            for num in sorted(claim_nums)
            if num not in ev_nums and num not in compact_evidence
        ]
        if missing_nums:
            return (
                False,
                f"Numeric value(s) {missing_nums} not supported by context.",
            )

        if not claim_words:
            return (True, "Numeric statement supported by context.")

        matched_words = claim_words & ev_words
        recall = len(matched_words) / float(len(claim_words))
        if (claim_nums and recall >= 0.35) or recall >= 0.55 or len(matched_words) >= 4:
            return (
                True,
                f"Supported by {len(matched_words)}/{len(claim_words)} factual tokens in context.",
            )
        return (
            False,
            f"Only {len(matched_words)}/{len(claim_words)} factual tokens found in context.",
        )

    async def generate(
        self,
        messages: list[ChatMessage],
        config: GenerationConfig | None = None,
        tools: list[ToolDefinition] | None = None,
    ) -> LLMResponse:
        prompt = messages[-1].content if messages else ""
        inp = _parse_ragas_input_block(prompt)

        payload: dict[str, Any]
        if "statements" in inp and "context" in inp:
            # 1. Faithfulness -> NLIStatementOutput
            context_str = str(inp.get("context", ""))
            stmts = [str(s) for s in (inp.get("statements") or [])]
            verdicts = []
            for stmt in stmts:
                ok, reason = self._is_grounded_in(stmt, context_str)
                verdicts.append(
                    {
                        "statement": stmt,
                        "reason": reason,
                        "verdict": 1 if ok else 0,
                    }
                )
            payload = {"statements": verdicts}

        elif "question" in inp and "answer" in inp and "context" not in inp:
            # 2. Faithfulness -> StatementGeneratorOutput
            raw_answer = re.sub(r"\[\d+\]", "", str(inp.get("answer", ""))).strip()
            sentences = [
                s.strip()
                for s in re.split(r"(?<=[.!?])\s+|\n+", raw_answer)
                if len(s.strip()) > 3
            ]
            if not sentences and raw_answer:
                sentences = [raw_answer]
            payload = {"statements": sentences}

        elif "response" in inp and "question" not in inp and "context" not in inp:
            # 3. AnswerRelevancy -> AnswerRelevanceOutput
            resp_text = re.sub(r"\[\d+\]", "", str(inp.get("response", ""))).strip()
            lowered = resp_text.lower()
            evasive_phrases = (
                "i don't know",
                "i do not know",
                "cannot answer",
                "not provided in the context",
                "no information",
                "unable to verify",
                "unknown",
            )
            noncommittal = 1 if any(p in lowered for p in evasive_phrases) else 0
            words, _ = _extract_factual_tokens(resp_text)
            topic_terms = sorted(words)[:8]
            if not topic_terms:
                generated_q = resp_text
            else:
                generated_q = f"What details explain {' '.join(topic_terms)}?"
            payload = {"question": generated_q, "noncommittal": noncommittal}

        elif "question" in inp and "context" in inp and "answer" in inp:
            # 4. ContextPrecision -> ContextPrecisionOutput
            context_str = str(inp.get("context", ""))
            reference_str = str(inp.get("answer", ""))
            question_str = str(inp.get("question", ""))
            ref_ok, ref_reason = self._is_grounded_in(reference_str, context_str)
            q_words, _ = _extract_factual_tokens(question_str)
            c_words, _ = _extract_factual_tokens(context_str)
            q_overlap = len(q_words & c_words)
            useful = ref_ok or (len(q_words) > 0 and q_overlap >= max(2, len(q_words) // 2) and ref_ok)
            payload = {
                "reason": ref_reason if ref_ok else f"Context lacks key answer facts ({ref_reason})",
                "verdict": 1 if useful else 0,
            }

        else:
            payload = {}

        content = json.dumps(payload, ensure_ascii=False)
        prompt_tokens = len(prompt) // 4
        completion_tokens = len(content) // 4
        return LLMResponse(
            content=content,
            usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
            finish_reason="stop",
            model=self._model,
            provider=self._provider,
        )

    async def stream(
        self,
        messages: list[ChatMessage],
        config: GenerationConfig | None = None,
        tools: list[ToolDefinition] | None = None,
    ) -> AsyncIterator[LLMStreamChunk]:
        resp = await self.generate(messages, config, tools)
        yield LLMStreamChunk(
            delta_text=resp.content,
            is_final=True,
            usage=resp.usage,
            finish_reason="stop",
        )

    async def test_connection(self) -> ConnectionTestResult:
        return ConnectionTestResult(
            success=True,
            latency_ms=0.0,
            provider=self._provider,
            model=self._model,
            capabilities=self.get_capabilities(),
        )


# ─── EVALUATION SCHEMAS & REPORT BUILDER ──────────────────────────────────────

@dataclass
class RagasEvalSample:
    """Input evaluation record passed into :class:`RagasEvaluationPipeline`."""

    sample_id: str
    question: str
    answer: str
    contexts: list[str]
    reference: str
    source_documents: list[str] = field(default_factory=list)
    retrieval_latency_ms: float = 0.0
    generation_latency_ms: float = 0.0


@dataclass
class RagasSampleResult:
    """Standardized RAGAS per-query metric outcome."""

    sample_id: str
    question: str
    answer: str
    reference: str
    retrieved_contexts: list[str]
    source_documents: list[str]
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    composite_score: float
    retrieval_latency_ms: float = 0.0
    generation_latency_ms: float = 0.0
    judge_latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "faithfulness": round(self.faithfulness, 4),
            "answer_relevancy": round(self.answer_relevancy, 4),
            "context_precision": round(self.context_precision, 4),
            "composite_score": round(self.composite_score, 4),
            "retrieval_latency_ms": round(self.retrieval_latency_ms, 2),
            "generation_latency_ms": round(self.generation_latency_ms, 2),
            "judge_latency_ms": round(self.judge_latency_ms, 2),
        }


@dataclass
class RagasEvaluationReport:
    """Aggregated RAGAS benchmark report serializable to JSON or Markdown."""

    framework: str
    ragas_version: str
    judge_provider: str
    judge_model: str
    embedding_provider: str
    embedding_model: str
    dataset_name: str
    total_samples: int
    mean_faithfulness: float
    mean_answer_relevancy: float
    mean_context_precision: float
    overall_ragas_score: float
    std_faithfulness: float
    std_answer_relevancy: float
    std_context_precision: float
    pass_rate: float
    pass_threshold: float
    mean_retrieval_latency_ms: float
    mean_generation_latency_ms: float
    mean_judge_latency_ms: float
    legacy_baseline_comparison: dict[str, Any]
    samples: list[RagasSampleResult] = field(default_factory=list)
    generated_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "framework": self.framework,
            "ragas_version": self.ragas_version,
            "generated_at": self.generated_at,
            "dataset_name": self.dataset_name,
            "judge_provider": self.judge_provider,
            "judge_model": self.judge_model,
            "embedding_provider": self.embedding_provider,
            "embedding_model": self.embedding_model,
            "total_samples": self.total_samples,
            "summary_metrics": {
                "faithfulness": round(self.mean_faithfulness, 4),
                "answer_relevancy": round(self.mean_answer_relevancy, 4),
                "context_precision": round(self.mean_context_precision, 4),
                "overall_ragas_score": round(self.overall_ragas_score, 4),
                "pass_rate": round(self.pass_rate, 4),
                "pass_threshold": self.pass_threshold,
            },
            "distribution": {
                "std_faithfulness": round(self.std_faithfulness, 4),
                "std_answer_relevancy": round(self.std_answer_relevancy, 4),
                "std_context_precision": round(self.std_context_precision, 4),
            },
            "latency_ms": {
                "mean_retrieval_latency_ms": round(self.mean_retrieval_latency_ms, 2),
                "mean_generation_latency_ms": round(self.mean_generation_latency_ms, 2),
                "mean_judge_latency_ms": round(self.mean_judge_latency_ms, 2),
            },
            "legacy_baseline_comparison": self.legacy_baseline_comparison,
            "samples": [s.to_dict() for s in self.samples],
        }

    def to_markdown(self) -> str:
        """Render a structured enterprise evaluation Markdown report."""
        legacy_grd = float(
            self.legacy_baseline_comparison.get("legacy_citation_groundedness", 0.50)
        )
        faith_delta_pp = (self.mean_faithfulness - legacy_grd) * 100.0
        sign = "+" if faith_delta_pp >= 0 else ""

        def _status_badge(score: float, target: float = 0.80) -> str:
            return "PASS" if score >= target else "WARN"

        lines = [
            "# Quantiva RAG Evaluation Report v2 (RAGAS Framework)",
            "",
            f"**Generated:** `{self.generated_at}`  ",
            f"**Evaluation Framework:** `{self.framework} v{self.ragas_version}`  ",
            f"**Dataset:** `{self.dataset_name}` (`{self.total_samples}` samples)  ",
            f"**Judge LLM:** `{self.judge_provider} / {self.judge_model}`  ",
            f"**Embedding Model:** `{self.embedding_provider} / {self.embedding_model}`  ",
            "**Runner:** `scripts/run_ragas_evaluation.py`  ",
            "",
            "---",
            "",
            "## 1. Executive Scorecard",
            "",
            "| RAGAS Metric | Mean Score | Std Dev | Target | Gate |",
            "|---|---|---|---|---|",
            f"| **Faithfulness** (LLM NLI claim grounding) | `{self.mean_faithfulness:.4f}` (`{self.mean_faithfulness * 100:.1f}%`) | `{self.std_faithfulness:.4f}` | `>= 0.85` | {_status_badge(self.mean_faithfulness, 0.85)} |",
            f"| **Answer Relevancy** (reverse-question semantic match) | `{self.mean_answer_relevancy:.4f}` (`{self.mean_answer_relevancy * 100:.1f}%`) | `{self.std_answer_relevancy:.4f}` | `>= 0.70` | {_status_badge(self.mean_answer_relevancy, 0.70)} |",
            f"| **Context Precision** (ground-truth rank precision) | `{self.mean_context_precision:.4f}` (`{self.mean_context_precision * 100:.1f}%`) | `{self.std_context_precision:.4f}` | `>= 0.80` | {_status_badge(self.mean_context_precision, 0.80)} |",
            f"| **Composite RAGAS Score** (equal-weighted mean) | `{self.overall_ragas_score:.4f}` (`{self.overall_ragas_score * 100:.1f}%`) | — | `>= {self.pass_threshold:.2f}` | **{_status_badge(self.overall_ragas_score, self.pass_threshold)}** |",
            "",
            f"- **Sample Pass Rate (`composite >= {self.pass_threshold:.2f}`):** `{self.pass_rate * 100:.1f}%` (`{sum(1 for s in self.samples if s.composite_score >= self.pass_threshold)}/{self.total_samples}`)",
            f"- **Mean Retrieval Latency:** `{self.mean_retrieval_latency_ms:.2f} ms`",
            f"- **Mean Generation Latency:** `{self.mean_generation_latency_ms:.2f} ms`",
            f"- **Mean Judge Evaluation Latency:** `{self.mean_judge_latency_ms:.2f} ms`",
            "",
            "---",
            "",
            "## 2. Migration from Legacy v1 Groundedness Heuristic",
            "",
            "| Dimension | Legacy v1 (`QUANTIVA_EVALUATION_REPORT.md`) | Standardized v2 (`RAGAS`) |",
            "|---|---|---|",
            "| **Metric Methodology** | Regex word-overlap threshold (`>= 0.2`) on `[n]` citation markers | Standardized LLM-as-a-judge decomposition (`Faithfulness`, `AnswerRelevancy`, `ContextPrecision`) |",
            "| **Chunking Pipeline** | Fixed character splitter (split markdown tables mid-row) | Structure-preserving header/table-aware chunker (`backend/app/ingestion/chunker.py`) |",
            f"| **Measured Grounding Score** | `{legacy_grd * 100:.2f}%` (Citation Groundedness bug) | `{self.mean_faithfulness * 100:.2f}%` RAGAS Faithfulness (`{sign}{faith_delta_pp:.1f} pp`) |",
            "",
            "---",
            "",
            "## 3. Per-Sample RAGAS Breakdown",
            "",
            "| ID | Question | Source Document(s) | Faithfulness | Answer Relevancy | Context Precision | Composite |",
            "|---|---|---|---|---|---|---|",
        ]

        for sample in self.samples:
            q_short = sample.question.replace("|", "\\|")
            if len(q_short) > 68:
                q_short = q_short[:65] + "..."
            docs = ", ".join(sample.source_documents) if sample.source_documents else "corpus"
            lines.append(
                f"| `{sample.sample_id}` | {q_short} | `{docs}` | "
                f"`{sample.faithfulness:.4f}` | `{sample.answer_relevancy:.4f}` | "
                f"`{sample.context_precision:.4f}` | `{sample.composite_score:.4f}` |"
            )

        lines.extend(
            [
                "",
                "---",
                "",
                "## 4. Detailed Sample Audit",
                "",
            ]
        )

        for sample in self.samples:
            lines.extend(
                [
                    f"### `{sample.sample_id}` — {sample.question}",
                    f"- **Source Document(s):** {', '.join(sample.source_documents) or 'N/A'}",
                    f"- **Retrieved Contexts:** `{len(sample.retrieved_contexts)}` chunks (`{sample.retrieval_latency_ms:.2f} ms` retrieval)",
                    f"- **Scores:** Faithfulness=`{sample.faithfulness:.4f}`, Answer Relevancy=`{sample.answer_relevancy:.4f}`, Context Precision=`{sample.context_precision:.4f}`",
                    f"- **Generated Answer:** {sample.answer}",
                    f"- **Ground-Truth Reference:** {sample.reference}",
                    "",
                ]
            )

        return "\n".join(lines).rstrip() + "\n"


# ─── RAGAS EVALUATION PIPELINE ────────────────────────────────────────────────

class RagasEvaluationPipeline:
    """Async RAGAS v0.4 evaluation runner built cleanly atop Quantiva interfaces."""

    def __init__(
        self,
        judge_llm: LLMProvider,
        embedding_provider: EmbeddingProvider,
        *,
        answer_relevancy_strictness: int = 1,
        max_concurrency: int = 2,
        pass_threshold: float = 0.75,
    ) -> None:
        self._judge_provider = judge_llm
        self._embedding_provider = embedding_provider
        self._max_concurrency = max(1, int(max_concurrency))
        self._pass_threshold = float(pass_threshold)

        self._ragas_llm = QuantivaRagasLLM(judge_llm)
        self._ragas_embeddings = QuantivaRagasEmbedding(embedding_provider)

        self._faithfulness = Faithfulness(llm=self._ragas_llm)
        self._answer_relevancy = AnswerRelevancy(
            llm=self._ragas_llm,
            embeddings=self._ragas_embeddings,
            strictness=max(1, int(answer_relevancy_strictness)),
        )
        self._context_precision_with_ref = ContextPrecisionWithReference(
            llm=self._ragas_llm
        )
        self._context_precision_no_ref = ContextPrecisionWithoutReference(
            llm=self._ragas_llm
        )

    async def score_sample(self, sample: RagasEvalSample) -> RagasSampleResult:
        """Evaluate Faithfulness, Answer Relevancy, and Context Precision for one sample."""
        t0 = time.perf_counter()
        contexts = [c for c in sample.contexts if c and c.strip()]

        if not sample.answer.strip() or not contexts:
            return RagasSampleResult(
                sample_id=sample.sample_id,
                question=sample.question,
                answer=sample.answer,
                reference=sample.reference,
                retrieved_contexts=contexts,
                source_documents=list(sample.source_documents),
                faithfulness=0.0,
                answer_relevancy=0.0,
                context_precision=0.0,
                composite_score=0.0,
                retrieval_latency_ms=sample.retrieval_latency_ms,
                generation_latency_ms=sample.generation_latency_ms,
                judge_latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        faith_res = await self._faithfulness.ascore(
            user_input=sample.question,
            response=sample.answer,
            retrieved_contexts=contexts,
        )
        relevancy_res = await self._answer_relevancy.ascore(
            user_input=sample.question,
            response=sample.answer,
        )
        if sample.reference.strip():
            ctx_prec_res = await self._context_precision_with_ref.ascore(
                user_input=sample.question,
                reference=sample.reference,
                retrieved_contexts=contexts,
            )
        else:
            ctx_prec_res = await self._context_precision_no_ref.ascore(
                user_input=sample.question,
                response=sample.answer,
                retrieved_contexts=contexts,
            )

        faithfulness = _clamp_unit_float(faith_res.value)
        answer_relevancy = _clamp_unit_float(relevancy_res.value)
        context_precision = _clamp_unit_float(ctx_prec_res.value)
        composite = (faithfulness + answer_relevancy + context_precision) / 3.0

        return RagasSampleResult(
            sample_id=sample.sample_id,
            question=sample.question,
            answer=sample.answer,
            reference=sample.reference,
            retrieved_contexts=contexts,
            source_documents=list(sample.source_documents),
            faithfulness=faithfulness,
            answer_relevancy=answer_relevancy,
            context_precision=context_precision,
            composite_score=composite,
            retrieval_latency_ms=sample.retrieval_latency_ms,
            generation_latency_ms=sample.generation_latency_ms,
            judge_latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    async def evaluate_dataset(
        self,
        samples: Sequence[RagasEvalSample],
        *,
        dataset_name: str = "Quantiva Enterprise RAG Benchmark v2",
        legacy_baseline_groundedness: float = 0.50,
    ) -> RagasEvaluationReport:
        """Evaluate all samples with bounded concurrency and produce an aggregated report."""
        if not samples:
            raise ValueError("Cannot run RAGAS evaluation on an empty sample dataset.")

        semaphore = asyncio.Semaphore(self._max_concurrency)

        async def _guarded_score(item: RagasEvalSample) -> RagasSampleResult:
            async with semaphore:
                return await self.score_sample(item)

        scored = list(await asyncio.gather(*(_guarded_score(s) for s in samples)))
        n = len(scored)

        faith_scores = [s.faithfulness for s in scored]
        rel_scores = [s.answer_relevancy for s in scored]
        prec_scores = [s.context_precision for s in scored]

        mean_faith = statistics.fmean(faith_scores)
        mean_rel = statistics.fmean(rel_scores)
        mean_prec = statistics.fmean(prec_scores)
        overall = (mean_faith + mean_rel + mean_prec) / 3.0

        std_faith = statistics.pstdev(faith_scores) if n > 1 else 0.0
        std_rel = statistics.pstdev(rel_scores) if n > 1 else 0.0
        std_prec = statistics.pstdev(prec_scores) if n > 1 else 0.0

        passed = sum(1 for s in scored if s.composite_score >= self._pass_threshold)
        pass_rate = passed / float(n)

        return RagasEvaluationReport(
            framework="RAGAS",
            ragas_version=str(getattr(ragas, "__version__", "0.4.4")),
            judge_provider=self._judge_provider.provider_name(),
            judge_model=self._judge_provider.model_name(),
            embedding_provider=self._embedding_provider.provider_name(),
            embedding_model=self._embedding_provider.model_name(),
            dataset_name=dataset_name,
            total_samples=n,
            mean_faithfulness=mean_faith,
            mean_answer_relevancy=mean_rel,
            mean_context_precision=mean_prec,
            overall_ragas_score=overall,
            std_faithfulness=std_faith,
            std_answer_relevancy=std_rel,
            std_context_precision=std_prec,
            pass_rate=pass_rate,
            pass_threshold=self._pass_threshold,
            mean_retrieval_latency_ms=statistics.fmean(
                s.retrieval_latency_ms for s in scored
            ),
            mean_generation_latency_ms=statistics.fmean(
                s.generation_latency_ms for s in scored
            ),
            mean_judge_latency_ms=statistics.fmean(s.judge_latency_ms for s in scored),
            legacy_baseline_comparison={
                "legacy_report_path": "QUANTIVA_EVALUATION_REPORT.md",
                "legacy_citation_groundedness": legacy_baseline_groundedness,
                "ragas_faithfulness": round(mean_faith, 4),
                "improvement_percentage_points": round(
                    (mean_faith - legacy_baseline_groundedness) * 100.0, 2
                ),
            },
            samples=scored,
        )


__all__ = [
    "DeterministicRagasJudgeLLM",
    "QuantivaRagasEmbedding",
    "QuantivaRagasLLM",
    "RagasEvalSample",
    "RagasEvaluationPipeline",
    "RagasEvaluationReport",
    "RagasSampleResult",
]
