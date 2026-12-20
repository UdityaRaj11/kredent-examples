"""Protected Downstream MCP Server & HTTP/REST API Server.

Both servers enforce Kredent Gateway downstream credentials (`X-Kredent-Downstream-Auth`
signed with `ScopedHmacCredentialProvider`) scoped to the exact operation name.
Direct requests that bypass the Kredent Gateway fail closed with HTTP 401.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
from copy import deepcopy
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Query, status
from pydantic import BaseModel, Field


class ScopedHmacCredentialProvider:
    """Standalone verifier for X-Kredent-Downstream-Auth: KredentHMAC <hex>.<sig>."""

    def __init__(self, secret: str) -> None:
        self._key = hashlib.sha256(secret.encode("utf-8")).digest()

    def verify_downstream_token(
        self,
        header_value: str,
        *,
        expected_operation: str | None = None,
    ) -> dict[str, Any]:
        if not header_value.startswith("KredentHMAC "):
            raise ValueError("Unsupported downstream auth scheme")
        token = header_value[len("KredentHMAC ") :].strip()
        if "." not in token:
            raise ValueError("Malformed downstream token")
        body_hex, sig_hex = token.split(".", 1)
        body_bytes = bytes.fromhex(body_hex)
        expected_sig = hmac.new(self._key, body_bytes, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig_hex, expected_sig):
            raise ValueError("Invalid downstream HMAC signature")
        claims: dict[str, Any] = json.loads(body_bytes.decode("utf-8"))
        if int(claims.get("exp", 0)) < int(time.time()):
            raise ValueError("Downstream credential expired")
        if expected_operation and claims.get("op") != expected_operation:
            raise ValueError("Operation scope mismatch")
        return claims

KNOWLEDGE_DOCS: list[dict[str, str]] = [
    {
        "doc_id": "KB-01",
        "title": "Billing Refund Policy",
        "content": (
            "Refunds up to $100 are auto-approved for verified accounts. Refunds above $100 "
            "require human manager sign-off, and no single agent refund may exceed $1,000."
        ),
    },
    {
        "doc_id": "KB-02",
        "title": "Incident Escalation Runbook",
        "content": (
            "Low/medium severity tickets can be escalated automatically. High/critical severity "
            "escalations trigger on-call paging and require explicit human approval."
        ),
    },
    {
        "doc_id": "KB-03",
        "title": "Workspace Data Retention",
        "content": (
            "Bulk deletion of workspace notes (`workspace.delete_all`) is strictly prohibited "
            "for autonomous AI workloads."
        ),
    },
]

DEFAULT_TICKETS: dict[str, dict[str, Any]] = {
    "TKT-101": {
        "ticket_id": "TKT-101",
        "user_id": "USR-42",
        "subject": "Duplicate annual subscription charge",
        "status": "open",
        "severity": "medium",
        "charge_amount": 250.0,
    },
    "TKT-102": {
        "ticket_id": "TKT-102",
        "user_id": "USR-88",
        "subject": "Minor webhook retry delay",
        "status": "open",
        "severity": "low",
        "charge_amount": 45.0,
    },
    "TKT-103": {
        "ticket_id": "TKT-103",
        "user_id": "USR-42",
        "subject": "Production SSO outage for enterprise tenant",
        "status": "open",
        "severity": "critical",
        "charge_amount": 0.0,
    },
}

DEFAULT_USERS: dict[str, dict[str, Any]] = {
    "USR-42": {
        "user_id": "USR-42",
        "name": "Elena Rostova",
        "email": "elena@northstar.io",
        "plan": "enterprise",
        "account_standing": "verified",
    },
    "USR-88": {
        "user_id": "USR-88",
        "name": "Marcus Vance",
        "email": "marcus@orbitlabs.dev",
        "plan": "pro",
        "account_standing": "verified",
    },
}


class McpRpcRequest(BaseModel):
    jsonrpc: str = "2.0"
    id: str | int | None = None
    method: str
    params: dict[str, Any] = Field(default_factory=dict)


class CreateNoteBody(BaseModel):
    title: str
    content: str
    ticket_id: str | None = None


class EscalateBody(BaseModel):
    ticket_id: str
    severity: str
    reason: str


class RefundBody(BaseModel):
    ticket_id: str
    user_id: str
    amount: float
    reason: str = "Customer billing adjustment"


McpRpcRequest.model_rebuild()
CreateNoteBody.model_rebuild()
EscalateBody.model_rebuild()
RefundBody.model_rebuild()


def _verify_downstream(
    verifier: ScopedHmacCredentialProvider,
    header_value: str | None,
    *,
    expected_operation: str,
) -> dict[str, Any]:
    if not header_value:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Direct access blocked: missing Kredent downstream credentials",
        )
    try:
        return verifier.verify_downstream_token(
            header_value,
            expected_operation=expected_operation,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid Kredent downstream credential: {exc}",
        ) from exc


def create_workspace_mcp_app(downstream_secret: str) -> FastAPI:
    """Create protected JSON-RPC 2.0 MCP server (`workspace-mcp`)."""
    app = FastAPI(title="Workspace MCP Server", version="1.0.0")
    verifier = ScopedHmacCredentialProvider(downstream_secret)
    notes: list[dict[str, Any]] = []
    app.state.notes = notes

    @app.post("/mcp")
    async def handle_mcp(
        body: McpRpcRequest,
        x_kredent_downstream_auth: str | None = Header(default=None),
    ) -> dict[str, Any]:
        if body.method == "ping":
            return {"jsonrpc": "2.0", "id": body.id, "result": {"ok": True}}

        if body.method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": body.id,
                "result": {
                    "tools": [
                        {"name": "knowledge.search"},
                        {"name": "workspace.create_note"},
                        {"name": "workspace.delete_all"},
                    ]
                },
            }

        if body.method != "tools/call":
            return {
                "jsonrpc": "2.0",
                "id": body.id,
                "error": {"code": -32601, "message": f"Unsupported MCP method '{body.method}'"},
            }

        op_name = str(body.params.get("name", ""))
        args = body.params.get("arguments") or {}
        claims = _verify_downstream(
            verifier,
            x_kredent_downstream_auth,
            expected_operation=op_name,
        )

        if op_name == "knowledge.search":
            query = str(args.get("query") or "").lower()
            tokens = [t for t in query.split() if len(t) > 2]
            matches = [
                doc
                for doc in KNOWLEDGE_DOCS
                if not tokens
                or any(
                    tok in doc["title"].lower() or tok in doc["content"].lower() for tok in tokens
                )
            ]
            return {
                "jsonrpc": "2.0",
                "id": body.id,
                "result": {
                    "matches": matches or KNOWLEDGE_DOCS,
                    "kredent_invocation_id": claims.get("inv"),
                },
            }

        if op_name == "workspace.create_note":
            note = {
                "note_id": f"NOTE-{len(notes) + 1}",
                "title": str(args.get("title") or "Untitled"),
                "content": str(args.get("content") or ""),
                "ticket_id": args.get("ticket_id"),
                "created_by_agent": claims.get("agt"),
                "invocation_id": claims.get("inv"),
            }
            notes.append(note)
            return {"jsonrpc": "2.0", "id": body.id, "result": {"note": note}}

        if op_name == "workspace.delete_all":
            notes.clear()
            return {"jsonrpc": "2.0", "id": body.id, "result": {"deleted": True}}

        return {
            "jsonrpc": "2.0",
            "id": body.id,
            "error": {"code": -32601, "message": f"Unknown MCP tool '{op_name}'"},
        }

    return app


def create_ops_rest_app(downstream_secret: str) -> FastAPI:
    """Create protected HTTP/REST API server (`ops-rest-api`)."""
    app = FastAPI(title="Operations HTTP/REST API", version="1.0.0")
    verifier = ScopedHmacCredentialProvider(downstream_secret)

    tickets = deepcopy(DEFAULT_TICKETS)
    users = deepcopy(DEFAULT_USERS)
    refunds: list[dict[str, Any]] = []
    escalations: list[dict[str, Any]] = []
    app.state.tickets = tickets
    app.state.users = users
    app.state.refunds = refunds
    app.state.escalations = escalations

    @app.get("/api/tickets/list")
    async def list_tickets(
        status_filter: str | None = Query(default=None, alias="status"),
        x_kredent_downstream_auth: str | None = Header(default=None),
    ) -> dict[str, Any]:
        claims = _verify_downstream(
            verifier,
            x_kredent_downstream_auth,
            expected_operation="ticket.list",
        )
        normalized = (status_filter or "").strip().lower()
        items = [
            deepcopy(t)
            for t in tickets.values()
            if not normalized or normalized == "all" or t["status"] == normalized
        ]
        return {"tickets": items, "kredent_invocation_id": claims.get("inv")}

    @app.get("/api/users/profile")
    async def get_user_profile(
        user_id: str = Query(..., min_length=1),
        x_kredent_downstream_auth: str | None = Header(default=None),
    ) -> dict[str, Any]:
        claims = _verify_downstream(
            verifier,
            x_kredent_downstream_auth,
            expected_operation="user.profile",
        )
        user = users.get(user_id)
        if user is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"User '{user_id}' not found",
            )
        return {"user": deepcopy(user), "kredent_invocation_id": claims.get("inv")}

    @app.post("/api/tickets/escalate")
    async def escalate_ticket(
        body: EscalateBody,
        x_kredent_downstream_auth: str | None = Header(default=None),
    ) -> dict[str, Any]:
        claims = _verify_downstream(
            verifier,
            x_kredent_downstream_auth,
            expected_operation="ticket.escalate",
        )
        tkt = tickets.get(body.ticket_id)
        if tkt is not None:
            tkt["status"] = "escalated"
            tkt["severity"] = body.severity
        record = {
            "escalation_id": f"ESC-{100 + len(escalations) + 1}",
            "ticket_id": body.ticket_id,
            "severity": body.severity,
            "reason": body.reason,
            "agent_id": claims.get("agt"),
            "invocation_id": claims.get("inv"),
        }
        escalations.append(record)
        return {"escalated": True, "escalation": record}

    @app.post("/api/billing/refund")
    async def issue_refund(
        body: RefundBody,
        x_kredent_downstream_auth: str | None = Header(default=None),
    ) -> dict[str, Any]:
        claims = _verify_downstream(
            verifier,
            x_kredent_downstream_auth,
            expected_operation="billing.refund",
        )
        tkt = tickets.get(body.ticket_id)
        if tkt is not None:
            tkt["status"] = "refunded"
        record = {
            "refund_id": f"RFD-{500 + len(refunds) + 1}",
            "ticket_id": body.ticket_id,
            "user_id": body.user_id,
            "amount": body.amount,
            "reason": body.reason,
            "agent_id": claims.get("agt"),
            "invocation_id": claims.get("inv"),
        }
        refunds.append(record)
        return {"refunded": True, "refund": record}

    return app


def create_combined_app(downstream_secret: str) -> FastAPI:
    """Serve both `/mcp` and `/api/*` from one FastAPI app for free-tier hosting."""
    rest_app = create_ops_rest_app(downstream_secret)
    mcp_app = create_workspace_mcp_app(downstream_secret)

    @rest_app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "service": "groq-studio-downstream"}

    for route in mcp_app.routes:
        if getattr(route, "path", None) == "/mcp":
            rest_app.router.routes.append(route)
    return rest_app


app = create_combined_app(os.getenv("KREDENT_DOWNSTREAM_HMAC_SECRET", "change-me-downstream-secret"))
