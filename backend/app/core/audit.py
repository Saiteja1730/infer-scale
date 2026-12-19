"""Audit logging for security-relevant events.

Every event is a row in ``audit_log``: who, what, on what, from where, whether
it worked, and the correlation id that ties it to the request log line and the
trace. The table is append-only in the application; nothing in the codebase
updates or deletes a row.

Two rules the module enforces:

* **No secrets.** ``detail`` is filtered: any key that looks like a password,
  token, key or secret is replaced with ``"[redacted]"`` before it is written.
  Callers cannot accidentally persist a credential by passing the whole payload.
* **Auditing never breaks the request.** A failure to write an audit row is
  logged as a warning and swallowed; the caller's operation has already been
  decided by the time the row is written.
"""

from __future__ import annotations

from typing import Any

from app.core.logging import get_logger, request_id_var, user_id_var

log = get_logger("app.audit")

_SENSITIVE_MARKERS = (
    "password",
    "secret",
    "token",
    "api_key",
    "apikey",
    "key_hash",
    "authorization",
    "credential",
    "private",
)


def redact(payload: dict[str, Any] | None) -> dict[str, Any]:
    """Replace values whose key looks like a credential."""
    if not payload:
        return {}
    cleaned: dict[str, Any] = {}
    for key, value in payload.items():
        lowered = str(key).lower()
        if any(marker in lowered for marker in _SENSITIVE_MARKERS):
            cleaned[key] = "[redacted]"
        elif isinstance(value, dict):
            cleaned[key] = redact(value)
        else:
            cleaned[key] = value
    return cleaned


class AuditLogger:
    """Writes audit rows on its own session so a rollback cannot erase them."""

    def __init__(self, database, *, enabled: bool = True) -> None:
        self._database = database
        self.enabled = enabled
        self.write_failures = 0

    async def record(
        self,
        action: str,
        *,
        outcome: str = "success",
        user_id: str | None = None,
        target_type: str | None = None,
        target_id: str | None = None,
        ip_address: str | None = None,
        user_agent: str | None = None,
        request_id: str | None = None,
        detail: dict[str, Any] | None = None,
    ) -> None:
        if not self.enabled:
            return
        # Import here: the models module imports the database base, and this
        # keeps app.core free of a circular import at module load time.
        from app.database.models import AuditLog  # noqa: PLC0415

        row = AuditLog(
            user_id=user_id or user_id_var.get(),
            action=action,
            outcome=outcome,
            target_type=target_type,
            target_id=target_id,
            ip_address=ip_address,
            user_agent=(user_agent or "")[:200] or None,
            request_id=request_id or request_id_var.get(),
            detail=redact(detail),
        )
        try:
            async with self._database.session_factory() as session:
                session.add(row)
                await session.commit()
        except Exception as exc:  # noqa: BLE001 - auditing must not fail the request
            self.write_failures += 1
            log.warning(
                "audit_write_failed",
                extra={"action": action, "error": type(exc).__name__},
            )
            return
        log.info(
            "audit_event",
            extra={
                "action": action,
                "outcome": outcome,
                "target_type": target_type,
                "target_id": target_id,
            },
        )
