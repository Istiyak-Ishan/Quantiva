"""
backend/app/api/routes/chat.py
────────────────────────────────────────────────────────────────────────────────
FastAPI routes for Conversation & RAG Chat management (Prompt P5.3).
"""
from __future__ import annotations

import asyncio
from dataclasses import asdict
from datetime import datetime, timezone
import logging
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import select, text
from sqlalchemy.orm import selectinload

from app.api.routes.dependencies import verify_desktop_token
from app.config import settings
from app.core.application_context import get_application_context, get_sparse_index
from app.core.orchestrator import (
    RAGOrchestrator,
    RAGResponse,
    build_sqlite_table_extractor,
    format_sse,
)
from app.providers.interfaces.types import ChatMessage, ChatRole
from app.providers.registry import IndexMetadata as ProviderIndexMetadata, LLMConfig
from app.security.credentials import get_credential_manager
from app.storage.database import SessionLocal, write_session_scope
from app.storage.models import (
    Conversation,
    EmbeddingConfiguration,
    IndexMetadata,
    KnowledgeBase,
    Message,
    ModelConfiguration,
    RetrievalConfiguration,
)
from app.storage.sparse_store import SQLiteSparseIndex
from app.storage.vector_store import LocalVectorStore

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/conversations", tags=["Chat"], dependencies=[Depends(verify_desktop_token)])


# ── Pydantic Schemas ──────────────────────────────────────────────────────────

class ConversationCreate(BaseModel):
    knowledge_base_id: str
    title: str = Field(default="New Conversation", max_length=512)
    model_config_id: str | None = None
    is_pinned: bool = False


class AskRequest(BaseModel):
    query: str = Field(min_length=1)
    stream: bool = False
    mode: Literal["direct", "agentic"] | None = Field(default=None, description="'direct' or 'agentic'")
    model_config_id: str | None = None
    filters: dict[str, Any] | None = None


def _serialize_conversation(conv: Conversation) -> dict[str, Any]:
    return {
        "id": conv.id,
        "knowledge_base_id": conv.knowledge_base_id,
        "title": conv.title,
        "model_config_id": conv.model_config_id,
        "is_pinned": conv.is_pinned,
        "created_at": conv.created_at,
        "updated_at": conv.updated_at,
        "message_count": len(conv.messages) if conv.messages else 0,
    }


def _serialize_message(msg: Message) -> dict[str, Any]:
    return {
        "id": msg.id,
        "conversation_id": msg.conversation_id,
        "role": msg.role,
        "content": msg.content,
        "citations": msg.citations_json or [],
        "reasoning_trace": msg.reasoning_trace_json,
        "retrieved_chunks": msg.retrieved_chunks_json or [],
        "token_usage": msg.token_usage_json or {},
        "latency_ms": msg.latency_ms,
        "provider_used": msg.provider_used,
        "model_used": msg.model_used,
        "created_at": msg.created_at,
    }


# ── Conversation CRUD Endpoints ───────────────────────────────────────────────

@router.get("", response_model=list[dict[str, Any]])
def list_conversations(
    kb_id: str | None = Query(default=None, alias="kb_id"),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> list[dict[str, Any]]:
    """List conversations, optionally filtered by knowledge_base_id, ordered by pin status & activity."""
    with SessionLocal() as session:
        stmt = (
            select(Conversation)
            .options(selectinload(Conversation.messages))
            .order_by(Conversation.is_pinned.desc(), Conversation.updated_at.desc())
            .offset(offset)
            .limit(limit)
        )
        if kb_id:
            stmt = stmt.where(Conversation.knowledge_base_id == kb_id)

        convs = session.scalars(stmt).all()
        return [_serialize_conversation(c) for c in convs]


@router.post("", response_model=dict[str, Any], status_code=status.HTTP_201_CREATED)
def create_conversation(payload: ConversationCreate) -> dict[str, Any]:
    """Create a new conversation bound to a knowledge base."""
    with write_session_scope(SessionLocal) as session:
        kb = session.get(KnowledgeBase, payload.knowledge_base_id)
        if kb is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Knowledge base not found: {payload.knowledge_base_id}",
            )

        model_id = payload.model_config_id
        if not model_id:
            default_model = session.scalar(
                select(ModelConfiguration).where(ModelConfiguration.is_default == True)
            )
            if default_model:
                model_id = default_model.id

        conv = Conversation(
            knowledge_base_id=payload.knowledge_base_id,
            title=payload.title.strip() or "New Conversation",
            model_config_id=model_id,
            is_pinned=payload.is_pinned,
        )
        session.add(conv)
        session.flush()
        session.refresh(conv)
        return _serialize_conversation(conv)


@router.get("/{conv_id}/messages", response_model=list[dict[str, Any]])
def get_conversation_messages(
    conv_id: str,
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
) -> list[dict[str, Any]]:
    """Retrieve full message history for a conversation in chronological order."""
    with SessionLocal() as session:
        conv = session.get(Conversation, conv_id)
        if conv is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Conversation not found: {conv_id}",
            )

        messages = session.scalars(
            select(Message)
            .where(Message.conversation_id == conv_id)
            .order_by(Message.created_at.asc())
            .offset(offset)
            .limit(limit)
        ).all()
        return [_serialize_message(m) for m in messages]


@router.delete("/{conv_id}")
def delete_conversation(conv_id: str) -> dict[str, Any]:
    """Delete a conversation and its messages."""
    with write_session_scope(SessionLocal) as session:
        conv = session.get(Conversation, conv_id)
        if conv is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Conversation not found: {conv_id}",
            )
        session.delete(conv)
    return {"success": True, "id": conv_id, "message": "Conversation deleted."}


# ── Chat Execution Endpoint ───────────────────────────────────────────────────

@router.post("/{conv_id}/ask")
async def ask_question(
    conv_id: str,
    payload: AskRequest,
    sparse_store: SQLiteSparseIndex = Depends(get_sparse_index),
) -> Any:
    """Execute a RAG query within a conversation, persisting citations and turns."""
    query_clean = payload.query.strip()
    if not query_clean:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Query cannot be empty.",
        )

    def _prepare_turn() -> tuple[
        str,
        str,
        ProviderIndexMetadata,
        LLMConfig | None,
        dict[str, Any] | None,
        list[ChatMessage],
    ]:
        with write_session_scope(SessionLocal) as session:
            conv = session.get(Conversation, conv_id)
            if conv is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Conversation not found: {conv_id}",
                )
            kb_id_local = conv.knowledge_base_id

            kb = session.get(KnowledgeBase, kb_id_local)
            if kb is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Associated knowledge base not found: {kb_id_local}",
                )

            index_meta = session.scalar(
                select(IndexMetadata).where(IndexMetadata.knowledge_base_id == kb_id_local)
            )
            if index_meta is None:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Index metadata missing for knowledge base: {kb_id_local}",
                )

            emb_base_url = None
            emb_api_key = None
            if kb.embedding_config_id:
                emb_config = session.get(EmbeddingConfiguration, kb.embedding_config_id)
                if emb_config is not None:
                    emb_base_url = emb_config.base_url
                    if emb_config.has_api_key and emb_config.credential_key_id:
                        emb_api_key = get_credential_manager().get_api_key(
                            emb_config.credential_key_id
                        )

            collection_name_local = index_meta.vector_collection_name
            prov_index_meta_local = ProviderIndexMetadata(
                knowledge_base_id=kb.id,
                embedding_provider=index_meta.embedding_provider,
                embedding_model_name=index_meta.embedding_model_name,
                embedding_dimensions=index_meta.embedding_dimensions,
                collection_name=collection_name_local,
                base_url=emb_base_url,
                api_key=emb_api_key,
            )

            selected_llm_local: LLMConfig | None = None
            effective_model_config_id = payload.model_config_id or conv.model_config_id
            if effective_model_config_id:
                model_cfg = session.get(ModelConfiguration, effective_model_config_id)
                if model_cfg is None:
                    if payload.model_config_id:
                        raise HTTPException(
                            status_code=status.HTTP_404_NOT_FOUND,
                            detail=f"Model configuration not found: {payload.model_config_id}",
                        )
                else:
                    model_api_key = None
                    if model_cfg.has_api_key and model_cfg.credential_key_id:
                        model_api_key = get_credential_manager().get_api_key(
                            model_cfg.credential_key_id
                        )
                    selected_llm_local = LLMConfig(
                        provider=model_cfg.provider_type,
                        model=model_cfg.model_name,
                        base_url=model_cfg.base_url,
                        api_key=model_api_key,
                        temperature=model_cfg.temperature,
                        max_tokens=model_cfg.max_tokens,
                    )

            ret_cfg = (
                session.get(RetrievalConfiguration, kb.retrieval_config_id)
                if kb.retrieval_config_id
                else None
            )
            if ret_cfg is None:
                ret_cfg = session.scalar(
                    select(RetrievalConfiguration).where(RetrievalConfiguration.is_default.is_(True))
                )
            if ret_cfg is None:
                ret_cfg = session.scalar(select(RetrievalConfiguration))

            ret_snapshot: dict[str, Any] | None = None
            if ret_cfg is not None:
                ret_snapshot = {
                    "search_mode": ret_cfg.search_mode,
                    "dense_top_k": ret_cfg.dense_top_k,
                    "sparse_top_k": ret_cfg.sparse_top_k,
                    "rrf_k": ret_cfg.rrf_k,
                    "dense_weight": ret_cfg.dense_weight,
                    "sparse_weight": ret_cfg.sparse_weight,
                    "enable_reranking": ret_cfg.enable_reranking,
                    "reranker_provider": ret_cfg.reranker_provider,
                    "reranker_model": ret_cfg.reranker_model,
                    "reranker_base_url": ret_cfg.reranker_base_url,
                    "reranker_credential_key_id": ret_cfg.reranker_credential_key_id,
                    "reranker_has_api_key": ret_cfg.reranker_has_api_key,
                    "final_top_k": ret_cfg.final_top_k,
                    "enable_agentic_mode": ret_cfg.enable_agentic_mode,
                    "max_agent_iterations": ret_cfg.max_agent_iterations,
                    "enable_python_sandbox": getattr(ret_cfg, "enable_python_sandbox", True),
                    "enable_data_analyst": getattr(ret_cfg, "enable_data_analyst", True),
                    "citation_strictness": getattr(ret_cfg, "citation_strictness", "strict"),
                    "is_default": ret_cfg.is_default,
                }

            max_hist_msgs = max(0, int(getattr(settings, "CHAT_HISTORY_MAX_MESSAGES", 20)))
            max_hist_chars = max(0, int(getattr(settings, "CHAT_HISTORY_MAX_CHARS", 24000)))
            history_local: list[ChatMessage] = []
            if max_hist_msgs > 0 and max_hist_chars > 0:
                recent_records = list(
                    session.scalars(
                        select(Message)
                        .where(
                            Message.conversation_id == conv_id,
                            Message.role.in_(("user", "assistant")),
                        )
                        .order_by(Message.created_at.desc(), text("rowid DESC"))
                        .limit(max_hist_msgs)
                    ).all()
                )
                bounded: list[ChatMessage] = []
                used_chars = 0
                for record in recent_records:
                    text_content = record.content or ""
                    if bounded and used_chars + len(text_content) > max_hist_chars:
                        break
                    if not bounded and len(text_content) > max_hist_chars:
                        text_content = text_content[-max_hist_chars:]
                    used_chars += len(text_content)
                    bounded.append(
                        ChatMessage(
                            role=ChatRole.USER if record.role == "user" else ChatRole.ASSISTANT,
                            content=text_content,
                        )
                    )
                bounded.reverse()
                history_local = bounded

            session.add(
                Message(
                    conversation_id=conv_id,
                    role="user",
                    content=query_clean,
                )
            )
            return (
                kb_id_local,
                collection_name_local,
                prov_index_meta_local,
                selected_llm_local,
                ret_snapshot,
                history_local,
            )

    (
        kb_id,
        collection_name,
        prov_index_meta,
        selected_llm_config,
        retrieval_cfg_snapshot,
        history,
    ) = await asyncio.to_thread(_prepare_turn)

    # Build RAG Orchestrator
    app_ctx = get_application_context()
    registry = app_ctx.provider_registry
    vector_store = LocalVectorStore()
    llm_override = (
        registry.create_llm_provider(selected_llm_config)
        if selected_llm_config is not None
        else None
    )

    orchestrator = RAGOrchestrator(
        provider_registry=registry,
        vector_store=vector_store,
        sparse_index=sparse_store,
        index_metadata=prov_index_meta,
        table_extractor=build_sqlite_table_extractor(kb_id),
        default_mode="agentic" if payload.mode == "agentic" else "direct",
        llm_provider=llm_override,
        retrieval_config=retrieval_cfg_snapshot,
    )

    llm = orchestrator.get_llm_provider()
    provider_name = llm.provider_name() if hasattr(llm, "provider_name") else "unknown"
    model_name = llm.model_name() if hasattr(llm, "model_name") else "unknown"

    # Non-streaming JSON response
    if not payload.stream:
        response: RAGResponse = await orchestrator.query(
            query=query_clean,
            knowledge_base_id=kb_id,
            collection_name=collection_name,
            filters=payload.filters,
            history=history,
            mode="agentic" if payload.mode == "agentic" else "direct",
        )

        citations_list = [
            asdict(c) if hasattr(c, "__dataclass_fields__") else (c.model_dump() if hasattr(c, "model_dump") else getattr(c, "__dict__", {}))
            for c in response.citations
        ]
        sources_list = [
            asdict(s) if hasattr(s, "__dataclass_fields__") else (s.model_dump() if hasattr(s, "model_dump") else getattr(s, "__dict__", {}))
            for s in response.sources
        ]
        usage_dict = asdict(response.usage) if response.usage else {}

        def _save_non_streaming_turn() -> None:
            with write_session_scope(SessionLocal) as session:
                asst_msg = Message(
                    conversation_id=conv_id,
                    role="assistant",
                    content=response.answer,
                    citations_json=citations_list,
                    retrieved_chunks_json=sources_list,
                    reasoning_trace_json={"reasoning": response.reasoning} if response.reasoning else None,
                    token_usage_json=usage_dict,
                    latency_ms=int(response.latency_ms),
                    provider_used=provider_name,
                    model_used=model_name,
                )
                session.add(asst_msg)

                target_conv = session.get(Conversation, conv_id)
                if target_conv:
                    target_conv.updated_at = datetime.now(timezone.utc)

        await asyncio.to_thread(_save_non_streaming_turn)

        return {
            "conversation_id": conv_id,
            "answer": response.answer,
            "citations": citations_list,
            "sources": sources_list,
            "reasoning": response.reasoning,
            "usage": usage_dict,
            "latency_ms": response.latency_ms,
            "provider_used": provider_name,
            "model_used": model_name,
        }

    # Streaming SSE response
    async def sse_event_stream():
        answer_parts: list[str] = []
        reasoning_parts: list[str] = []
        collected_sources: list[dict[str, Any]] = []
        seen_source_ids: set[str] = set()
        collected_citations: list[dict[str, Any]] = []
        collected_usage: dict[str, Any] = {}
        latency_ms = 0.0
        saw_error_event = False

        try:
            async for event in orchestrator.stream_query(
                query=query_clean,
                knowledge_base_id=kb_id,
                collection_name=collection_name,
                filters=payload.filters,
                history=history,
                mode=payload.mode or "direct",
            ):
                yield format_sse(event)
                event_type = event.get("event")
                data = event.get("data", {})
                if event_type == "error":
                    saw_error_event = True
                elif event_type == "token_delta":
                    answer_parts.append(data.get("text", ""))
                elif event_type == "reasoning_delta":
                    reasoning_parts.append(data.get("text", ""))
                elif event_type == "sources":
                    if isinstance(data, list):
                        for src in data:
                            if isinstance(src, dict):
                                chunk_id = src.get("chunk_id")
                                if isinstance(chunk_id, str) and chunk_id:
                                    if chunk_id in seen_source_ids:
                                        continue
                                    seen_source_ids.add(chunk_id)
                                collected_sources.append(src)
                elif event_type == "citations":
                    collected_citations = data if isinstance(data, list) else []
                elif event_type == "done":
                    collected_usage = data.get("usage", {})
                    latency_ms = float(data.get("latency_ms", 0.0))

            full_answer = "".join(answer_parts)
            full_reasoning = "".join(reasoning_parts) if reasoning_parts else None

            if not saw_error_event or full_answer.strip():
                # Persist assistant turn off the event loop with BEGIN IMMEDIATE
                def _save_stream_turn() -> None:
                    with write_session_scope(SessionLocal) as session:
                        asst_msg = Message(
                            conversation_id=conv_id,
                            role="assistant",
                            content=full_answer,
                            citations_json=collected_citations,
                            retrieved_chunks_json=collected_sources,
                            reasoning_trace_json={"reasoning": full_reasoning} if full_reasoning else None,
                            token_usage_json=collected_usage,
                            latency_ms=int(latency_ms),
                            provider_used=provider_name,
                            model_used=model_name,
                        )
                        session.add(asst_msg)

                        target_conv = session.get(Conversation, conv_id)
                        if target_conv:
                            target_conv.updated_at = datetime.now(timezone.utc)

                await asyncio.to_thread(_save_stream_turn)
        except Exception as exc:
            logger.exception("Error in SSE chat stream: %s", exc)
            yield format_sse({"event": "error", "data": {"message": str(exc)}})

    return StreamingResponse(sse_event_stream(), media_type="text/event-stream")
