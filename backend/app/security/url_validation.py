"""SSRF protection utilities for Quantiva outbound HTTP model/reranker clients."""
from __future__ import annotations

import ipaddress
from urllib.parse import urlsplit

_ALLOWED_SCHEMES = frozenset({"http", "https"})

_BLOCKED_METADATA_HOSTS = frozenset(
    {
        "169.254.169.254",
        "fd00:ec2::254",
        "metadata.google.internal",
        "metadata.goog",
        "metadata",
    }
)

_EC2_IPV6_METADATA = ipaddress.ip_address("fd00:ec2::254")


class SSRFValidationError(ValueError):
    """Raised when a configured provider base URL fails SSRF safety checks."""


def _parse_ip_literal(host_norm: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        ip = ipaddress.ip_address(host_norm)
    except ValueError:
        # Catch decimal/hex/octal single-integer IPv4 obfuscation (e.g. 2852039166 or 0x7f000001).
        if host_norm.isdigit() or host_norm.startswith("0x"):
            try:
                value = int(host_norm, 0)
            except ValueError:
                return None
            if 0 <= value <= 0xFFFFFFFF:
                return ipaddress.IPv4Address(value)
        return None

    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    return ip


def validate_provider_base_url(url: str, *, allow_loopback: bool = False) -> str:
    """Validate an outbound provider base URL against SSRF vectors.

    Rules:
    - Only ``http://`` and ``https://`` schemes are permitted.
    - Empty hosts and embedded credentials (``user:pass@host``) are rejected.
    - Link-local / cloud metadata ranges (``169.254.0.0/16``, ``fe80::/10``,
      ``fd00:ec2::254``, ``metadata.google.internal``) and wildcard addresses
      (``0.0.0.0``, ``::``) are always rejected.
    - Loopback targets (``127.0.0.0/8``, ``::1``, ``localhost``) are rejected
      unless ``allow_loopback=True`` (Ollama / local OpenAI-compatible runtimes).
    """
    if not isinstance(url, str):
        raise SSRFValidationError("Provider base URL must be a string")

    cleaned = url.strip().rstrip("/")
    if not cleaned:
        raise SSRFValidationError("Provider base URL must not be empty")
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in cleaned):
        raise SSRFValidationError("Provider base URL contains invalid whitespace or control characters")

    parsed = urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in _ALLOWED_SCHEMES:
        raise SSRFValidationError(
            f"Unsupported provider URL scheme '{parsed.scheme}'; only http and https are allowed"
        )

    if parsed.username is not None or parsed.password is not None:
        raise SSRFValidationError("Provider base URL must not embed credentials")

    raw_host = parsed.hostname
    if not raw_host:
        raise SSRFValidationError("Provider base URL must include a non-empty hostname")

    try:
        parsed.port  # Validates numeric port range (0..65535) if specified
    except ValueError as exc:
        raise SSRFValidationError(f"Invalid port in provider base URL: {exc}") from exc

    host_norm = raw_host.strip("[]").split("%", 1)[0].rstrip(".").lower()
    if not host_norm:
        raise SSRFValidationError("Provider base URL must include a valid hostname")

    if host_norm in _BLOCKED_METADATA_HOSTS or host_norm.endswith(".metadata.google.internal"):
        raise SSRFValidationError(
            f"Provider base URL host '{host_norm}' is blocked (cloud metadata / link-local)"
        )

    ip = _parse_ip_literal(host_norm)
    if ip is not None:
        if ip.is_unspecified:
            raise SSRFValidationError(
                f"Provider base URL host '{host_norm}' cannot be an unspecified address"
            )
        if ip.is_link_local or ip == _EC2_IPV6_METADATA:
            raise SSRFValidationError(
                f"Provider base URL host '{host_norm}' is blocked (link-local / metadata IP)"
            )
        if ip.is_multicast:
            raise SSRFValidationError(
                f"Provider base URL host '{host_norm}' cannot be a multicast address"
            )
        if ip.is_loopback and not allow_loopback:
            raise SSRFValidationError(
                f"Loopback host '{host_norm}' is not allowed for this remote provider"
            )
    elif (host_norm == "localhost" or host_norm.endswith(".localhost")) and not allow_loopback:
        raise SSRFValidationError(
            f"Loopback host '{host_norm}' is not allowed for this remote provider"
        )

    return cleaned


__all__ = ["SSRFValidationError", "validate_provider_base_url"]
