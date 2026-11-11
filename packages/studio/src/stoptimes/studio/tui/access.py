"""Who may change things: one place that turns the caller's role into a reason."""

from __future__ import annotations

from stoptimes.studio.schemas import AuthMode, Me, RegistryInfo, Role

VIEWER_REASON = "Read-only: this token is a viewer. Ask for an operator token to change things."


def operator_block(me: Me | None) -> str | None:
    """Why the caller cannot run operator actions, or None when they can.

    An unknown identity (not loaded, or the server is older) is let through; the
    server still enforces the role.
    """
    if me is not None and me.role is Role.VIEWER:
        return VIEWER_REASON
    return None


def registry_block(me: Me | None, registry: RegistryInfo | None) -> str | None:
    """Why promote and rollback are unavailable, or None."""
    block = operator_block(me)
    if block:
        return block
    if registry is not None and not registry.can_promote:
        return registry.reason or "This registry cannot be promoted from here."
    return None


def identity_line(me: Me | None) -> str:
    """`name · role`, with a quiet read-only marker for a viewer token."""
    if me is None:
        return ""
    line = f"{me.name} · {me.role.value}"
    if me.auth is AuthMode.TOKEN and me.role is Role.VIEWER:
        line += " · read-only"
    return line
