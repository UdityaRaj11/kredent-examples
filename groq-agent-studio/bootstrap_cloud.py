"""Bootstrap Groq Agent Studio against Kredent Hosted Cloud (or Private VPC).

Uses ONLY the public `kredent-sdk` (`AsyncControlPlaneClient` + `AsyncKredentClient`)
and `cryptography` — zero private Kredent server packages required.

Usage:
    export KREDENT_TOKEN="<your-control-plane-bearer-token>"
    python bootstrap_cloud.py \
        --cp-url https://cp.beta.kredent.dev \
        --gateway-url https://gw.beta.kredent.dev \
        --downstream-base-url https://your-downstream-demo.example.com
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path

import httpx
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from kredent import AsyncControlPlaneClient, AsyncKredentClient, KredentApiError


def _generate_ed25519_pem() -> tuple[str, str]:
    priv = Ed25519PrivateKey.generate()
    priv_pem = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("utf-8")
    pub_pem = priv.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode("utf-8")
    return priv_pem, pub_pem


def _build_rules_spec() -> dict:
    return {
        "rules": [
            {
                "id": "allow-mcp-list",
                "actions": ["mcp.tools.list"],
                "effect": "ALLOW",
                "reason_code": "MCP_DISCOVERY_ALLOWED",
            },
            {
                "id": "allow-reads",
                "actions": ["knowledge.search", "ticket.list", "user.profile"],
                "effect": "ALLOW",
                "reason_code": "READ_TOOL_ALLOWED",
            },
            {
                "id": "allow-workspace-note",
                "actions": ["workspace.create_note"],
                "effect": "ALLOW",
                "reason_code": "WORKSPACE_NOTE_ALLOWED",
            },
            {
                "id": "allow-low-med-escalation",
                "actions": ["ticket.escalate"],
                "conditions": [
                    {"field": "arguments.severity", "op": "in", "value": ["low", "medium"]}
                ],
                "effect": "ALLOW",
                "reason_code": "STANDARD_ESCALATION_ALLOWED",
            },
            {
                "id": "approve-high-crit-escalation",
                "actions": ["ticket.escalate"],
                "conditions": [
                    {"field": "arguments.severity", "op": "in", "value": ["high", "critical"]}
                ],
                "effect": "REQUIRE_APPROVAL",
                "reason_code": "HIGH_SEVERITY_ESCALATION_REQUIRES_HUMAN_APPROVAL",
            },
            {
                "id": "allow-small-refund",
                "actions": ["billing.refund"],
                "conditions": [{"field": "arguments.amount", "op": "lte", "value": 100}],
                "effect": "ALLOW",
                "reason_code": "SMALL_REFUND_AUTO_ALLOWED",
            },
            {
                "id": "approve-large-refund",
                "actions": ["billing.refund"],
                "conditions": [{"field": "arguments.amount", "op": "gt", "value": 100}],
                "effect": "REQUIRE_APPROVAL",
                "reason_code": "REFUND_EXCEEDS_AUTO_LIMIT",
            },
            {
                "id": "deny-delete-all",
                "actions": ["workspace.delete_all"],
                "effect": "DENY",
                "reason_code": "DESTRUCTIVE_WORKSPACE_ACTION_BLOCKED",
            },
        ]
    }


async def _prewarm_services(cp_url: str, gateway_url: str, downstream_base_url: str) -> None:
    """Wake sleeping free-tier services (e.g., Render) before API calls."""
    targets = [
        f"{cp_url.rstrip('/')}/api/v1/health",
        f"{gateway_url.rstrip('/')}/api/v1/health",
        f"{downstream_base_url.rstrip('/')}/health",
    ]
    print("Waking hosted services (may take up to ~50s on free tier)...")
    async with httpx.AsyncClient(timeout=90.0) as client:
        await asyncio.gather(*(client.get(url) for url in targets), return_exceptions=True)


async def bootstrap(
    cp_url: str,
    gateway_url: str,
    token: str,
    downstream_base_url: str,
    out_path: Path,
) -> None:
    issuer = "https://auth.acme.internal"
    rego_path = Path(__file__).resolve().with_name("policy.rego")
    rego_source = rego_path.read_text(encoding="utf-8")

    await _prewarm_services(cp_url, gateway_url, downstream_base_url)

    async with AsyncControlPlaneClient(
        control_plane_url=cp_url, token=token, timeout_seconds=60.0
    ) as cp:
        # 1. Register 3 agents with distinct Ed25519 keypairs
        agents_cfg: dict[str, dict[str, str]] = {}
        existing_agents: list[dict] | None = None
        run_tag = int(time.time())
        for idx, name in enumerate(
            ("groq-orchestrator", "groq-research-agent", "groq-operator-agent"), start=1
        ):
            priv_pem, pub_pem = _generate_ed25519_pem()
            key_id = f"kid_groq_{idx:02d}_{run_tag}"
            try:
                agent = await cp.register_agent(
                    name=name,
                    framework="groq",
                    environment="production",
                    owner="team_ops",
                )
            except KredentApiError as exc:
                if exc.status_code != 409:
                    raise
                if existing_agents is None:
                    existing_agents = await cp.list_agents()
                agent = next(
                    a
                    for a in existing_agents
                    if a["name"] == name and a["environment"] == "production"
                )
            await cp.register_credential(
                agent["id"],
                issuer=issuer,
                subject=agent["id"],
                key_id=key_id,
                public_key=pub_pem,
                ttl_days=30,
            )
            agents_cfg[name] = {
                "agent_id": agent["id"],
                "issuer": issuer,
                "key_id": key_id,
                "private_key_pem": priv_pem,
                "delegation_id": "",
            }

        # 2. Create 2-hop attenuated delegation DAG
        orch_id = agents_cfg["groq-orchestrator"]["agent_id"]
        res_id = agents_cfg["groq-research-agent"]["agent_id"]
        op_id = agents_cfg["groq-operator-agent"]["agent_id"]

        hop1 = await cp.create_delegation(
            parent_subject="usr_vp_ops",
            parent_type="human",
            child_agent_id=orch_id,
            ttl_hours=24,
            scope={
                "actions": [
                    "mcp.tools.list",
                    "knowledge.*",
                    "workspace.*",
                    "ticket.*",
                    "user.*",
                    "billing.*",
                ],
                "environments": ["production"],
                "max_amount": 1000,
            },
        )
        hop2_research = await cp.create_delegation(
            parent_subject=orch_id,
            parent_type="agent",
            child_agent_id=res_id,
            parent_delegation_id=hop1["id"],
            ttl_hours=12,
            scope={
                "actions": ["mcp.tools.list", "knowledge.search", "ticket.list", "user.profile"],
                "environments": ["production"],
                "max_amount": 0,
            },
        )
        hop2_operator = await cp.create_delegation(
            parent_subject=orch_id,
            parent_type="agent",
            child_agent_id=op_id,
            parent_delegation_id=hop1["id"],
            ttl_hours=12,
            scope={
                "actions": [
                    "mcp.tools.list",
                    "knowledge.search",
                    "workspace.create_note",
                    "workspace.delete_all",
                    "ticket.list",
                    "ticket.escalate",
                    "user.profile",
                    "billing.refund",
                ],
                "environments": ["production"],
                "max_amount": 1000,
            },
        )
        agents_cfg["groq-orchestrator"]["delegation_id"] = hop1["id"]
        agents_cfg["groq-research-agent"]["delegation_id"] = hop2_research["id"]
        agents_cfg["groq-operator-agent"]["delegation_id"] = hop2_operator["id"]

        # 3. Register MCP & REST tools
        base = downstream_base_url.rstrip("/")

        async def _register_tool(**kwargs: object) -> None:
            try:
                await cp.register_tool(**kwargs)  # type: ignore[arg-type]
            except KredentApiError as exc:
                if exc.status_code != 409:
                    raise

        await _register_tool(
            name="workspace-mcp",
            protocol="mcp",
            endpoint=f"{base}/mcp",
            operations=[
                {
                    "operation": "knowledge.search",
                    "risk_level": "low",
                    "input_schema": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                },
                {
                    "operation": "workspace.create_note",
                    "risk_level": "medium",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string"},
                            "body": {"type": "string"},
                        },
                        "required": ["title", "body"],
                    },
                },
                {
                    "operation": "workspace.delete_all",
                    "risk_level": "critical",
                    "input_schema": {
                        "type": "object",
                        "properties": {"confirm": {"type": "boolean"}},
                        "required": ["confirm"],
                    },
                },
            ],
        )
        await _register_tool(
            name="ops-rest-api",
            protocol="http",
            endpoint=base,
            operations=[
                {
                    "operation": "ticket.list",
                    "http_method": "GET",
                    "http_path": "/api/tickets/list",
                    "risk_level": "low",
                    "input_schema": {"type": "object", "properties": {}},
                },
                {
                    "operation": "user.profile",
                    "http_method": "GET",
                    "http_path": "/api/users/profile",
                    "risk_level": "low",
                    "input_schema": {
                        "type": "object",
                        "properties": {"user_id": {"type": "string"}},
                        "required": ["user_id"],
                    },
                },
                {
                    "operation": "ticket.escalate",
                    "http_method": "POST",
                    "http_path": "/api/tickets/escalate",
                    "risk_level": "high",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "ticket_id": {"type": "string"},
                            "severity": {"type": "string"},
                            "reason": {"type": "string"},
                        },
                        "required": ["ticket_id", "severity", "reason"],
                    },
                },
                {
                    "operation": "billing.refund",
                    "http_method": "POST",
                    "http_path": "/api/billing/refund",
                    "risk_level": "high",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "ticket_id": {"type": "string"},
                            "user_id": {"type": "string"},
                            "amount": {"type": "number", "minimum": 0},
                            "reason": {"type": "string"},
                        },
                        "required": ["ticket_id", "amount"],
                    },
                },
            ],
        )

        # 4. Publish policy & sync signed bundle to Gateway
        try:
            pol = await cp.create_policy(name="groq-studio-guardrails")
        except KredentApiError as exc:
            if exc.status_code != 409:
                raise
            pol = next(
                p for p in await cp.list_policies() if p["name"] == "groq-studio-guardrails"
            )
        await cp.publish_policy_version(
            pol["id"],
            rego_source=rego_source,
            rules_spec=_build_rules_spec(),
        )
        bundle = await cp.issue_bundle()

    async with AsyncKredentClient(
        gateway_url=gateway_url, token_provider=token, timeout_seconds=60.0
    ) as gw:
        await gw.sync_bundle(bundle, token=token)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"gateway_url": gateway_url, "agents": agents_cfg}, indent=2),
        encoding="utf-8",
    )
    print(f"Bootstrapped Groq Agent Studio config -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap Groq Agent Studio on Kredent Cloud.")
    parser.add_argument("--cp-url", default="https://cp.beta.kredent.dev")
    parser.add_argument("--gateway-url", default="https://gw.beta.kredent.dev")
    parser.add_argument("--token", default=os.getenv("KREDENT_TOKEN", ""))
    parser.add_argument("--downstream-base-url", required=True)
    parser.add_argument("--out", default=".kredent/groq_studio_agent.json")
    args = parser.parse_args()
    if not args.token:
        raise SystemExit("Pass --token or set KREDENT_TOKEN.")
    asyncio.run(
        bootstrap(
            cp_url=args.cp_url,
            gateway_url=args.gateway_url,
            token=args.token,
            downstream_base_url=args.downstream_base_url,
            out_path=Path(args.out),
        )
    )


if __name__ == "__main__":
    main()
