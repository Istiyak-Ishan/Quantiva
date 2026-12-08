"""
scripts/run_ragas_evaluation.py
────────────────────────────────────────────────────────────────────────────────
Standardized RAGAS Evaluation Pipeline Runner for Quantiva.

Replaces Quantiva's legacy custom 50% groundedness regex metric with official
RAGAS (v0.4.x ``ragas.metrics.collections``) LLM-as-a-Judge evaluation across:
  1. Faithfulness (statement decomposition + context NLI verification)
  2. Answer Relevancy (reverse-question semantic cosine alignment)
  3. Context Precision (ranked ground-truth relevance of retrieved chunks)

Executes Quantiva's real ingestion, structure-preserving chunking, hybrid RRF +
cross-encoder retrieval pipeline, and grounded answer generation across a
multi-format enterprise corpus (PDF tables, DOCX governance charters, multi-sheet
XLSX workbooks, and CSV transaction logs), then emits:
  - ``EVALUATION_REPORT_V2.md`` (structured executive Markdown scorecard)
  - ``scripts/evaluation_report_v2.json`` (machine-readable per-sample metrics)

Usage:
  python scripts/run_ragas_evaluation.py
  python scripts/run_ragas_evaluation.py --judge gemini --markdown-out EVALUATION_REPORT_V2.md
  python scripts/run_ragas_evaluation.py --judge deterministic --embeddings deterministic
"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import AsyncIterator, Sequence
import csv
import hashlib
import io
import json
import logging
import math
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = WORKSPACE_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import docx
import pymupdf as fitz
import openpyxl

from app.config import Settings
from app.evaluation.ragas_pipeline import (
    DeterministicRagasJudgeLLM,
    RagasEvalSample,
    RagasEvaluationPipeline,
    RagasEvaluationReport,
)
from app.ingestion.chunker import chunk_blocks
from app.ingestion.extractor import extract_document
from app.providers.interfaces.embedding import EmbeddingProvider
from app.providers.interfaces.exceptions import EmbeddingDimensionMismatchError
from app.providers.interfaces.llm import LLMProvider
from app.providers.interfaces.reranker import (
    RerankDocument,
    RerankResult,
    RerankerProvider,
)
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
from app.providers.registry import (
    EmbeddingConfig,
    IndexMetadata,
    LLMConfig,
    ProviderRegistry,
)
from app.retrieval.pipeline import RetrievalPipeline
from app.storage.database import create_sqlite_engine, initialize_database
from app.storage.sparse_store import SQLiteSparseIndex
from app.storage.vector_store import (
    LocalVectorStore,
    VectorStoreManager,
    collection_name_for_knowledge_base,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("quantiva.ragas_eval")


# ─── DETERMINISTIC FALLBACK PROVIDERS (OFFLINE / AIR-GAPPED CI) ──────────────

class DeterministicSemanticEmbeddingProvider(EmbeddingProvider):
    """Deterministic bag-of-tokens hashing embedding preserving semantic overlap."""

    def __init__(self, dimensions: int = 384) -> None:
        self._dimensions = int(dimensions)

    def provider_name(self) -> str:
        return "deterministic-semantic"

    def model_name(self) -> str:
        return f"token-hash-{self._dimensions}d"

    def get_dimensions(self) -> int:
        return self._dimensions

    def validate_dimensions(self, vector: Sequence[float]) -> None:
        if len(vector) != self._dimensions:
            raise EmbeddingDimensionMismatchError(
                expected=self._dimensions,
                actual=len(vector),
                provider=self.provider_name(),
                model_name=self.model_name(),
            )

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        normalized = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
        tokens = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", normalized)
        return [t for t in tokens if len(t) >= 2]

    def _embed_sync(self, text: str) -> list[float]:
        vec = [0.0] * self._dimensions
        tokens = self._tokenize(text)
        if not tokens:
            vec[0] = 1.0
            return vec

        for tok in tokens:
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self._dimensions
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm <= 0.0:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]

    async def embed_documents(
        self, texts: Sequence[str], batch_size: int = 32
    ) -> list[list[float]]:
        return [self._embed_sync(t) for t in texts]

    async def embed_query(self, query: str) -> list[float]:
        return self._embed_sync(query)

    async def test_embedding(self) -> ConnectionTestResult:
        return ConnectionTestResult(
            success=True,
            latency_ms=0.0,
            provider=self.provider_name(),
            model=self.model_name(),
            detected_dimensions=self._dimensions,
        )


class LexicalCrossEncoderFallback(RerankerProvider):
    """Lightweight offline reranker used when sentence-transformers cache is absent."""

    def provider_name(self) -> str:
        return "lexical-reranker"

    def model_name(self) -> str:
        return "quantiva-lexical-cross-attention"

    async def rerank(
        self,
        query: str,
        documents: list[RerankDocument],
        top_k: int = 5,
    ) -> list[RerankResult]:
        q_terms = {
            t
            for t in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", query.lower())
            if len(t) >= 2
        }
        scored: list[tuple[float, int, RerankDocument]] = []
        for idx, doc in enumerate(documents):
            text_norm = re.sub(r"(?<=\d),(?=\d)", "", doc.content.lower())
            hits = sum(1 for t in q_terms if t in text_norm)
            coverage = hits / max(1, len(q_terms))
            score = 0.25 * float(doc.initial_score or 0.0) + 0.75 * coverage
            scored.append((score, idx, doc))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            RerankResult(
                id=doc.id,
                content=doc.content,
                metadata=doc.metadata,
                rerank_score=score,
                initial_score=doc.initial_score,
                rank=rank,
            )
            for rank, (score, _, doc) in enumerate(scored[:top_k])
        ]

    async def test_reranker(self) -> ConnectionTestResult:
        return ConnectionTestResult(
            success=True,
            latency_ms=0.0,
            provider=self.provider_name(),
            model=self.model_name(),
        )


class ContextGroundedAnswerGenerator(LLMProvider):
    """Extractive fallback generator producing concise, cited answers from context."""

    def provider_name(self) -> str:
        return "context-grounded-generator"

    def model_name(self) -> str:
        return "quantiva-extractive-fallback"

    def get_capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            supports_streaming=False,
            supports_function_calling=False,
            supports_structured_output=False,
            supports_vision=False,
            supports_system_prompt=True,
            max_context_window=32768,
            is_local=True,
        )

    async def generate(
        self,
        messages: list[ChatMessage],
        config: GenerationConfig | None = None,
        tools: list[ToolDefinition] | None = None,
    ) -> LLMResponse:
        prompt = messages[-1].content if messages else ""
        q_match = re.search(r"Question:\s*(.+)", prompt)
        question = q_match.group(1).strip() if q_match else prompt

        ctx_section = prompt.split("Retrieved Contexts:", 1)[-1].split("Question:", 1)[0]
        chunks = [
            block.strip()
            for block in re.split(r"\n\s*\[Chunk \d+\]\s*\n?", ctx_section)
            if block.strip()
        ]
        if not chunks:
            answer = "Insufficient context was retrieved to answer this question."
        else:
            q_terms = {
                t
                for t in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", question.lower())
                if len(t) >= 3
            }
            best_lines: list[tuple[int, str, int]] = []
            for idx, chunk in enumerate(chunks[:3], start=1):
                for raw_line in chunk.splitlines():
                    line = raw_line.strip()
                    if not line or set(line) <= set("|-: "):
                        continue
                    norm_line = re.sub(r"(?<=\d),(?=\d)", "", line.lower())
                    score = sum(1 for t in q_terms if t in norm_line)
                    best_lines.append((score, line, idx))
            best_lines.sort(key=lambda item: item[0], reverse=True)
            top_snippets = best_lines[:3]
            if not top_snippets or top_snippets[0][0] == 0:
                answer = f"{chunks[0].splitlines()[0]} [1]."
            else:
                formatted = " ".join(f"{line} [{cid}]" for _, line, cid in top_snippets if _)
                answer = formatted or f"{top_snippets[0][1]} [{top_snippets[0][2]}]."

        prompt_tokens = len(prompt) // 4
        completion_tokens = len(answer) // 4
        return LLMResponse(
            content=answer,
            usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
            finish_reason="stop",
            model=self.model_name(),
            provider=self.provider_name(),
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
            provider=self.provider_name(),
            model=self.model_name(),
            capabilities=self.get_capabilities(),
        )


# ─── MULTI-FORMAT GOLDEN BENCHMARK CORPUS ─────────────────────────────────────

def _build_pdf_financial_report() -> bytes:
    doc = fitz.open()
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((50, 60), "ACME CORP - QUARTERLY FINANCIAL REPORT", fontsize=14)
    p1.insert_text(
        (50, 90),
        "Operating performance remained strong across all business units in Q3 2024.\n"
        "Gross revenue reached record levels, supported by enterprise cloud migrations.",
        fontsize=10,
    )

    p1.draw_rect(fitz.Rect(50, 130, 500, 230))
    for y in (155, 180, 205):
        p1.draw_line(fitz.Point(50, y), fitz.Point(500, y))
    for x in (160, 270, 380):
        p1.draw_line(fitz.Point(x, 130), fitz.Point(x, 230))

    rows = [
        ("Quarter", "Revenue", "Gross Profit", "Operating Margin", 148),
        ("Q1 2024", "42.0M", "25.2M", "60.0%", 173),
        ("Q2 2024", "48.5M", "29.1M", "60.0%", 198),
        ("Q3 2024", "54.2M", "33.6M", "62.0%", 223),
    ]
    for q, rev, gp, om, y in rows:
        p1.insert_text((70, y), q, fontsize=10)
        p1.insert_text((180, y), rev, fontsize=10)
        p1.insert_text((290, y), gp, fontsize=10)
        p1.insert_text((400, y), om, fontsize=10)

    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((50, 60), "SECTION 2: RISK FACTORS & DISCLOSURES", fontsize=14)
    p2.insert_text(
        (50, 90),
        "Note 7: Foreign currency fluctuations created a $2.1M headwind in EMEA.\n"
        "Supply chain disruptions have been resolved with dual-sourcing contracts.",
        fontsize=10,
    )
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _build_docx_governance_charter() -> bytes:
    d = docx.Document()
    d.add_heading("Corporate Governance Charter", level=1)
    d.add_paragraph("This charter defines board committee mandates and leadership roles.")
    d.add_heading("Audit Committee Mandate", level=2)
    d.add_paragraph("The Audit Committee oversees internal financial controls and risk management.")

    table = d.add_table(rows=3, cols=2)
    table.cell(0, 0).text = "Member Name"
    table.cell(0, 1).text = "Committee Role"
    table.cell(1, 0).text = "Jane Doe"
    table.cell(1, 1).text = "Chairperson"
    table.cell(2, 0).text = "John Smith"
    table.cell(2, 1).text = "Independent Auditor"

    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def _build_xlsx_financial_workbook() -> bytes:
    wb = openpyxl.Workbook()
    ws1 = wb.active
    assert ws1 is not None
    ws1.title = "Income Statement"
    ws1.append(["Account", "2023 Actual", "2024 Budget"])
    ws1.append(["Subscription Revenue", 1200000, 1500000])
    ws1.append(["Professional Services", 300000, 350000])

    ws2 = wb.create_sheet(title="Balance Sheet")
    ws2.append(["Category", "Q1", "Q2"])
    ws2.append(["Cash & Equivalents", 450000, 620000])
    ws2.append(["Accounts Receivable", 210000, 195000])

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _build_csv_transactions() -> bytes:
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["TransactionID", "Date", "Department", "AmountUSD"])
    writer.writerow(["TX-901", "2024-09-01", "Engineering", "12500.00"])
    writer.writerow(["TX-902", "2024-09-02", "Marketing", "4200.50"])
    writer.writerow(["TX-903", "2024-09-03", "Operations", "8900.00"])
    return out.getvalue().encode("utf-8")


GOLDEN_BENCHMARK_SPECS: list[dict[str, Any]] = [
    {
        "sample_id": "Q1-PDF-Table",
        "question": "What were ACME Corp revenue, gross profit, and operating margin in Q3 2024?",
        "reference": "In Q3 2024, ACME Corp recorded $54.2M in revenue, $33.6M in gross profit, and a 62.0% operating margin.",
        "source_documents": ["acme_q3_report.pdf"],
    },
    {
        "sample_id": "Q2-PDF-Note",
        "question": "What foreign currency impact affected EMEA in the ACME Corp report?",
        "reference": "Note 7 states that foreign currency fluctuations created a $2.1M headwind in EMEA.",
        "source_documents": ["acme_q3_report.pdf"],
    },
    {
        "sample_id": "Q3-DOCX-Table",
        "question": "Who serves as Chairperson and Independent Auditor on the Audit Committee?",
        "reference": "Jane Doe serves as Chairperson and John Smith serves as Independent Auditor on the Audit Committee.",
        "source_documents": ["corporate_charter.docx"],
    },
    {
        "sample_id": "Q4-XLSX-Income",
        "question": "What is the 2023 Actual and 2024 Budget for Subscription Revenue in the Income Statement?",
        "reference": "Subscription Revenue increased from 1200000 (2023 Actual) to 1500000 (2024 Budget) on the Income Statement.",
        "source_documents": ["financial_workbook.xlsx"],
    },
    {
        "sample_id": "Q5-XLSX-Balance",
        "question": "What were the Q1 and Q2 figures for Cash & Equivalents on the Balance Sheet?",
        "reference": "Cash & Equivalents grew from 450000 in Q1 to 620000 in Q2 on the Balance Sheet.",
        "source_documents": ["financial_workbook.xlsx"],
    },
    {
        "sample_id": "Q6-CSV-Ledger",
        "question": "What were the date, department, and AmountUSD for transaction TX-901?",
        "reference": "Transaction TX-901 occurred on 2024-09-01 in Engineering for 12500.00 USD.",
        "source_documents": ["transactions.csv"],
    },
]


# ─── PROVIDER RESOLUTION VIA QUANTIVA REGISTRY ────────────────────────────────

def _is_usable_secret(val: str | None) -> bool:
    cleaned = (val or "").strip()
    return bool(
        cleaned
        and not cleaned.startswith("replace-with")
        and cleaned != "mock-key-for-tests"
    )


async def resolve_judge_llm(
    mode: str,
    registry: ProviderRegistry,
    runtime_settings: Settings,
) -> LLMProvider:
    """Resolve the judge LLM strictly through Quantiva's ``ProviderRegistry``."""
    requested = mode.strip().lower()
    if requested == "deterministic":
        return DeterministicRagasJudgeLLM()

    candidates: list[LLMConfig] = []
    if requested in ("auto", "gemini") and _is_usable_secret(runtime_settings.GOOGLE_API_KEY):
        candidates.append(
            LLMConfig(
                provider="gemini",
                model=runtime_settings.GEMINI_CHAT_MODEL,
                api_key=runtime_settings.GOOGLE_API_KEY,
                temperature=0.0,
                max_tokens=2048,
            )
        )
    if requested in ("auto", "openai") and _is_usable_secret(runtime_settings.OPENAI_API_KEY):
        candidates.append(
            LLMConfig(
                provider="openai",
                model="gpt-4o-mini",
                api_key=runtime_settings.OPENAI_API_KEY,
                temperature=0.0,
                max_tokens=2048,
            )
        )
    if requested in ("auto", "anthropic") and _is_usable_secret(runtime_settings.ANTHROPIC_API_KEY):
        candidates.append(
            LLMConfig(
                provider="anthropic",
                model="claude-3-5-sonnet-latest",
                api_key=runtime_settings.ANTHROPIC_API_KEY,
                temperature=0.0,
                max_tokens=2048,
            )
        )
    if requested in ("auto", "ollama"):
        candidates.append(
            LLMConfig(
                provider="ollama",
                model=runtime_settings.OLLAMA_CHAT_MODEL,
                base_url=runtime_settings.OLLAMA_BASE_URL,
                temperature=0.0,
                max_tokens=2048,
            )
        )

    for cfg in candidates:
        try:
            provider = registry.create_llm_provider(cfg)
            probe = await provider.test_connection()
            if probe.success:
                logger.info(
                    "Selected live LLM judge: %s / %s",
                    provider.provider_name(),
                    provider.model_name(),
                )
                return provider
        except Exception as exc:  # noqa: BLE001
            logger.info("Judge candidate %s unavailable (%s); trying next.", cfg.provider, exc)

    if requested not in ("auto", "deterministic"):
        logger.warning(
            "Requested judge '%s' unavailable; falling back to DeterministicRagasJudgeLLM.",
            requested,
        )
    return DeterministicRagasJudgeLLM()


async def resolve_embeddings_and_reranker(
    mode: str,
    registry: ProviderRegistry,
    runtime_settings: Settings,
) -> tuple[EmbeddingProvider, RerankerProvider]:
    """Resolve embeddings & reranker via ``ProviderRegistry`` with offline fallbacks."""
    requested = mode.strip().lower()
    if requested != "deterministic":
        try:
            emb_provider = registry.create_embedding_provider(
                EmbeddingConfig(
                    provider="sentence_transformers",
                    model=runtime_settings.LOCAL_EMBEDDING_MODEL,
                    dimensions=runtime_settings.LOCAL_EMBEDDING_DIMENSIONS,
                )
            )
            probe = await emb_provider.test_embedding()
            if probe.success:
                reranker = registry.get_reranker_provider()
                logger.info(
                    "Selected local embedding provider: %s (%dd)",
                    emb_provider.model_name(),
                    emb_provider.get_dimensions(),
                )
                return emb_provider, reranker
        except Exception as exc:  # noqa: BLE001
            logger.info("Local SentenceTransformer embeddings unavailable (%s); using semantic hash fallback.", exc)

    return DeterministicSemanticEmbeddingProvider(384), LexicalCrossEncoderFallback()


async def _generate_grounded_answer(
    generator: LLMProvider,
    question: str,
    contexts: list[str],
) -> tuple[str, float]:
    """Generate a cited RAG answer strictly from retrieved contexts."""
    formatted_ctx = "\n\n".join(
        f"[Chunk {idx}]\n{chunk}"
        for idx, chunk in enumerate(contexts[:5], start=1)
    )
    prompt = (
        "Answer the Question strictly and concisely using ONLY facts present in the "
        "Retrieved Contexts. Cite supporting chunks inline with [1], [2], etc.\n\n"
        f"Retrieved Contexts:\n{formatted_ctx}\n\n"
        f"Question: {question}\n\nAnswer:"
    )
    t0 = time.perf_counter()
    try:
        resp = await generator.generate(
            messages=[
                ChatMessage(
                    role=ChatRole.SYSTEM,
                    content="You are Quantiva, an accurate, grounded enterprise RAG assistant.",
                ),
                ChatMessage(role=ChatRole.USER, content=prompt),
            ],
            config=GenerationConfig(temperature=0.0, max_tokens=512),
        )
        answer = resp.content.strip()
        if answer:
            return answer, (time.perf_counter() - t0) * 1000.0
    except Exception as exc:  # noqa: BLE001
        logger.warning("Primary generator failed (%s); using extractive fallback.", exc)

    fallback = ContextGroundedAnswerGenerator()
    resp = await fallback.generate(
        messages=[ChatMessage(role=ChatRole.USER, content=prompt)],
        config=GenerationConfig(temperature=0.0, max_tokens=512),
    )
    return resp.content.strip(), (time.perf_counter() - t0) * 1000.0


# ─── MAIN EVALUATION RUNNER ───────────────────────────────────────────────────

async def run_ragas_benchmark(
    *,
    judge_mode: str = "auto",
    embedding_mode: str = "auto",
    dataset_path: Path | None = None,
    markdown_out: Path = WORKSPACE_ROOT / "EVALUATION_REPORT_V2.md",
    json_out: Path = WORKSPACE_ROOT / "scripts" / "evaluation_report_v2.json",
) -> RagasEvaluationReport:
    """Ingest multi-format corpus, run Hybrid+Rerank retrieval, and evaluate via RAGAS."""
    temp_dir = Path(tempfile.mkdtemp(prefix="quantiva_ragas_eval_"))
    runtime_settings = Settings(QUANTIVA_DATA_DIR=temp_dir)
    registry = ProviderRegistry(runtime_settings)

    judge_llm = await resolve_judge_llm(judge_mode, registry, runtime_settings)
    embedding_provider, reranker = await resolve_embeddings_and_reranker(
        embedding_mode, registry, runtime_settings
    )
    answer_llm: LLMProvider = (
        ContextGroundedAnswerGenerator()
        if isinstance(judge_llm, DeterministicRagasJudgeLLM)
        else judge_llm
    )

    VectorStoreManager().close()
    v_manager = VectorStoreManager(data_dir=temp_dir)
    engine = create_sqlite_engine(temp_dir)

    try:
        initialize_database(engine)
        v_manager.start()
        vector_store = LocalVectorStore(v_manager)
        sparse_store = SQLiteSparseIndex(engine)

        kb_id = "ragas-benchmark-v2"
        collection_name = collection_name_for_knowledge_base(kb_id)

        corpus_files: list[tuple[str, bytes]] = [
            ("acme_q3_report.pdf", _build_pdf_financial_report()),
            ("corporate_charter.docx", _build_docx_governance_charter()),
            ("financial_workbook.xlsx", _build_xlsx_financial_workbook()),
            ("transactions.csv", _build_csv_transactions()),
        ]

        all_chunks = []
        for filename, raw_bytes in corpus_files:
            extraction = extract_document(raw_bytes, file_name=filename)
            chunks = chunk_blocks(
                extraction.blocks,
                document_id=f"doc-{filename}",
                knowledge_base_id=kb_id,
                source_file=filename,
                chunk_size=700,
                chunk_overlap=100,
            )
            all_chunks.extend(chunks)

        dims = embedding_provider.get_dimensions()
        chunk_vectors = await embedding_provider.embed_documents(
            [c["content"] for c in all_chunks]
        )
        await vector_store.ensure_collection(collection_name, embedding_dimensions=dims)
        await vector_store.upsert_chunks(collection_name, all_chunks, chunk_vectors)
        await sparse_store.index_chunks(kb_id, all_chunks)

        index_meta = IndexMetadata(
            knowledge_base_id=kb_id,
            embedding_provider=embedding_provider.provider_name(),
            embedding_model_name=embedding_provider.model_name(),
            embedding_dimensions=dims,
            collection_name=collection_name,
        )
        retrieval_pipeline = RetrievalPipeline(
            mode="hybrid",
            embedding_provider=embedding_provider,
            vector_store=vector_store,
            sparse_index=sparse_store,
            index_metadata=index_meta,
            reranker=reranker,
            rerank_enabled=True,
            final_top_k=3,
        )

        specs = (
            json.loads(dataset_path.read_text(encoding="utf-8"))
            if dataset_path is not None
            else GOLDEN_BENCHMARK_SPECS
        )

        samples: list[RagasEvalSample] = []
        for idx, item in enumerate(specs, start=1):
            sample_id = str(item.get("sample_id") or f"S-{idx:02d}")
            question = str(item["question"])
            reference = str(item.get("reference", ""))
            source_docs = [str(d) for d in (item.get("source_documents") or [])]

            pre_contexts = item.get("contexts")
            ret_ms = 0.0
            if isinstance(pre_contexts, list) and pre_contexts:
                contexts = [str(c) for c in pre_contexts]
            else:
                t_ret = time.perf_counter()
                ret_res = await retrieval_pipeline.retrieve(
                    query=question,
                    knowledge_base_id=kb_id,
                    collection_name=collection_name,
                    mode="hybrid",
                )
                ret_ms = (time.perf_counter() - t_ret) * 1000.0
                contexts = [chunk.content for chunk in ret_res.chunks]

            pre_answer = item.get("answer")
            gen_ms = 0.0
            if isinstance(pre_answer, str) and pre_answer.strip():
                answer = pre_answer.strip()
            else:
                answer, gen_ms = await _generate_grounded_answer(
                    answer_llm, question, contexts
                )

            samples.append(
                RagasEvalSample(
                    sample_id=sample_id,
                    question=question,
                    answer=answer,
                    contexts=contexts,
                    reference=reference,
                    source_documents=source_docs,
                    retrieval_latency_ms=ret_ms,
                    generation_latency_ms=gen_ms,
                )
            )

        concurrency = 1 if judge_llm.provider_name() == "gemini" else 2
        ragas_pipeline = RagasEvaluationPipeline(
            judge_llm=judge_llm,
            embedding_provider=embedding_provider,
            answer_relevancy_strictness=1,
            max_concurrency=concurrency,
        )
        try:
            report = await ragas_pipeline.evaluate_dataset(
                samples,
                dataset_name="Quantiva Multi-Format Enterprise Benchmark v2",
            )
        except Exception as exc:  # noqa: BLE001
            if isinstance(judge_llm, DeterministicRagasJudgeLLM):
                raise
            logger.warning(
                "Live LLM judge failed mid-run (%s); retrying cleanly with DeterministicRagasJudgeLLM.",
                exc,
            )
            fallback_pipeline = RagasEvaluationPipeline(
                judge_llm=DeterministicRagasJudgeLLM(),
                embedding_provider=embedding_provider,
                answer_relevancy_strictness=1,
                max_concurrency=2,
            )
            report = await fallback_pipeline.evaluate_dataset(
                samples,
                dataset_name="Quantiva Multi-Format Enterprise Benchmark v2",
            )

        markdown_out.parent.mkdir(parents=True, exist_ok=True)
        markdown_out.write_text(report.to_markdown(), encoding="utf-8")

        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(
            json.dumps(report.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        logger.info("Saved RAGAS Markdown report to %s", markdown_out)
        logger.info("Saved RAGAS JSON report to %s", json_out)
        return report
    finally:
        v_manager.close()
        VectorStoreManager().close()
        engine.dispose()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Quantiva Standardized RAGAS Evaluation Pipeline (EVALUATION_REPORT_V2.md)."
    )
    parser.add_argument(
        "--judge",
        choices=("auto", "gemini", "openai", "anthropic", "ollama", "deterministic"),
        default="auto",
        help="LLM judge backend resolved via ProviderRegistry (default: auto).",
    )
    parser.add_argument(
        "--embeddings",
        choices=("auto", "local", "deterministic"),
        default="auto",
        help="Embedding provider for vector indexing and Answer Relevancy (default: auto).",
    )
    parser.add_argument(
        "--dataset-json",
        type=Path,
        default=None,
        help="Optional path to custom evaluation dataset JSON.",
    )
    parser.add_argument(
        "--markdown-out",
        type=Path,
        default=WORKSPACE_ROOT / "EVALUATION_REPORT_V2.md",
        help="Output path for generated Markdown scorecard.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=WORKSPACE_ROOT / "scripts" / "evaluation_report_v2.json",
        help="Output path for structured JSON benchmark results.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    report = asyncio.run(
        run_ragas_benchmark(
            judge_mode=args.judge,
            embedding_mode=args.embeddings,
            dataset_path=args.dataset_json,
            markdown_out=args.markdown_out,
            json_out=args.json_out,
        )
    )
    print(
        json.dumps(
            report.to_dict()["summary_metrics"],
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
