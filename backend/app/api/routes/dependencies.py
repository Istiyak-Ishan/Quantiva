"""
backend/app/api/routes/dependencies.py
────────────────────────────────────────────────────────────────────────────────
Shared dependencies for Quantiva desktop FastAPI routes.
"""
from __future__ import annotations

import logging
from typing import Annotated

from fastapi import Header, HTTPException

from app.security.local_api import (
    is_insecure_dev_allowed,
    resolve_ipc_token,
    verify_ipc_token_value,
)

logger = logging.getLogger(__name__)


def require_desktop_token(
    x_quantiva_token: Annotated[str | None, Header(alias="X-Quantiva-Token")] = None,
) -> str:
    """Validate X-Quantiva-Token injected by the Tauri desktop shell (AGENTS.md Rule 6).

    Unifies token verification with ``IPCTokenAuthMiddleware`` on ``QUANTIVA_IPC_TOKEN``
    and fails closed unless ``QUANTIVA_ALLOW_INSECURE_DEV=1`` is explicitly set.
    """
    expected = resolve_ipc_token()
    if not expected:
        if is_insecure_dev_allowed():
            return x_quantiva_token or ""
        raise HTTPException(
            status_code=401,
            detail="Missing or unconfigured X-Quantiva-Token authentication.",
        )

    if not verify_ipc_token_value(x_quantiva_token, expected):
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid X-Quantiva-Token header.",
        )
    assert x_quantiva_token is not None
    return x_quantiva_token


# Compatibility alias used across existing desktop route modules and tests.
verify_desktop_token = require_desktop_token

__all__ = ["require_desktop_token", "verify_desktop_token"]
