"""Local security boundaries used by the Quantiva desktop backend."""
from app.security.sandbox import (
    LocalPythonSandbox,
    SandboxResult,
    SandboxValidationError,
)
from app.security.credentials import (
    CredentialManager,
    CredentialStorageError,
    get_credential_manager,
    reset_credential_manager,
    mask_api_key,
)
from app.security.url_validation import (
    SSRFValidationError,
    validate_provider_base_url,
)
from app.security.local_api import (
    DESKTOP_CORS_ORIGINS,
    IPCTokenAuthMiddleware,
    LoopbackGuardMiddleware,
    configure_desktop_security,
)

__all__ = [
    "CredentialManager",
    "CredentialStorageError",
    "DESKTOP_CORS_ORIGINS",
    "IPCTokenAuthMiddleware",
    "LocalPythonSandbox",
    "LoopbackGuardMiddleware",
    "SSRFValidationError",
    "SandboxResult",
    "SandboxValidationError",
    "configure_desktop_security",
    "get_credential_manager",
    "mask_api_key",
    "reset_credential_manager",
    "validate_provider_base_url",
]
