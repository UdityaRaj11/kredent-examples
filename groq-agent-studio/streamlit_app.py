"""Pure Groq Agentic Operations Assistant (Streamlit UI).

This application contains ZERO Kredent Control Plane, policy, or audit UI.
It acts strictly as an AI agent workload calling MCP and HTTP/REST tools through
Kredent Gateway (`AsyncKredentClient`), while governance, approvals, and evidence
inspection happen in the standalone Kredent Console (`https://kredentconsole.netlify.app`).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_APP_DIR = Path(__file__).resolve().parent
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

import streamlit as st  # noqa: E402
from agent_client import (  # noqa: E402
    DEFAULT_AGENT_CONFIG_PATH,
    SyncClientBridge,
)
from groq_agent import (  # noqa: E402
    DEFAULT_GROQ_MODEL,
    GroqAgentEngine,
    build_groq_planner,
)
from models import AgentSessionResult  # noqa: E402


def _init_state() -> None:
    if "chat_runs" not in st.session_state:
        st.session_state.chat_runs = []
    if "pending_session" not in st.session_state:
        st.session_state.pending_session = None
    if "pending_notice" not in st.session_state:
        st.session_state.pending_notice = None


def _get_bridge() -> SyncClientBridge | None:
    if "gateway_bridge" in st.session_state:
        bridge: SyncClientBridge = st.session_state.gateway_bridge
        return bridge
    if not DEFAULT_AGENT_CONFIG_PATH.exists():
        return None
    bridge = SyncClientBridge(DEFAULT_AGENT_CONFIG_PATH)
    st.session_state.gateway_bridge = bridge
    return bridge


def _run_user_prompt(
    bridge: SyncClientBridge,
    *,
    prompt: str,
    agent_name: str,
    groq_api_key: str,
    groq_model: str,
) -> None:
    engine = GroqAgentEngine(bridge.client)
    planner = build_groq_planner(api_key=groq_api_key, model=groq_model)
    result = bridge.run(engine.run_prompt(prompt, agent_name=agent_name, planner=planner))
    st.session_state.pending_notice = None
    if result.status == "awaiting_approval":
        st.session_state.pending_session = result
    else:
        st.session_state.pending_session = None
    st.session_state.chat_runs.append(result)


def _render_run_trace(run: AgentSessionResult) -> None:
    with st.chat_message("user"):
        st.markdown(f"**Prompt** *(as `{run.agent_name}` · `{run.model_used}`)*\n\n{run.prompt}")

    with st.chat_message("assistant"):
        for step in run.steps:
            st.markdown(f"**Step {step.step} — Thought:** {step.thought}")
            for tc, obs in zip(step.tool_calls, step.observations, strict=False):
                proto_badge = "MCP" if obs.protocol == "mcp" else "HTTP/REST"
                if obs.status in {"executed", "resumed_and_executed"}:
                    icon = "✅"
                elif obs.status == "awaiting_approval":
                    icon = "⏸️"
                else:
                    icon = "🚫"

                header = f"{icon} **[{proto_badge}] `{obs.tool_name}`** — `{obs.status}`"
                with st.expander(header, expanded=(obs.status != "executed")):
                    col_a, col_b = st.columns(2)
                    with col_a:
                        st.markdown("**Arguments**")
                        st.json(tc.arguments)
                    with col_b:
                        st.markdown("**Tool Output / Gateway Response**")
                        st.json(obs.output)

        if run.status == "awaiting_approval" and run.pending_approval is not None:
            st.warning(
                f"Execution paused on `{run.pending_approval.tool_name}` "
                f"(Approval ID: `{run.pending_approval.approval_request_id}`). "
                "Approve or reject this request in **Kredent Console**, then resume below."
            )
        elif run.final_answer:
            st.markdown(run.final_answer)


def main() -> None:
    st.set_page_config(
        page_title="Groq AI Operations Assistant",
        page_icon="🤖",
        layout="wide",
    )
    _init_state()

    st.title("🤖 Groq AI Operations Assistant")
    st.caption(
        "Autonomous Groq tool-calling assistant across MCP (`workspace-mcp`) and "
        "HTTP/REST (`ops-rest-api`). Governance, approvals, and audit trails are "
        "handled externally by Kredent Console."
    )

    bridge = _get_bridge()
    gateway_ok = False
    if bridge is not None:
        try:
            bridge.run(bridge.client.check_health())
            gateway_ok = True
        except Exception:
            gateway_ok = False

    with st.sidebar:
        st.header("⚙️ Groq LLM Settings")
        groq_api_key = st.text_input(
            "Groq API Key (optional)",
            value=os.environ.get("GROQ_API_KEY", ""),
            type="password",
            help="Leave blank to use the deterministic offline fallback planner.",
        )
        groq_model = st.selectbox(
            "Groq Model",
            options=[
                DEFAULT_GROQ_MODEL,
                "llama-3.1-8b-instant",
                "openai/gpt-oss-120b",
                "qwen/qwen3-32b",
            ],
            index=0,
        )
        if groq_api_key.strip():
            st.success(f"Planner: Live Groq (`{groq_model}`)")
        else:
            st.info("Planner: Offline Fallback (no API key required)")

        st.divider()
        st.header("🤖 Agent Persona")
        selected_agent = st.selectbox(
            "Workload Identity",
            options=["groq-operator-agent", "groq-research-agent"],
            index=0,
            help=(
                "Select which agent workload runs the prompt. "
                "Kredent enforces each agent's permissions externally."
            ),
        )

        st.divider()
        st.header("🔌 Gateway Connection")
        if gateway_ok and bridge is not None:
            st.success(f"Connected: `{bridge.client.gateway_url}`")
        else:
            st.error("Kredent Gateway not reachable")

        if st.button("Reconnect Gateway", use_container_width=True):
            if "gateway_bridge" in st.session_state:
                st.session_state.gateway_bridge.close()
                del st.session_state["gateway_bridge"]
            st.rerun()

        if st.button("Clear Chat", use_container_width=True):
            st.session_state.chat_runs = []
            st.session_state.pending_session = None
            st.session_state.pending_notice = None
            st.rerun()

    if not gateway_ok or bridge is None:
        st.warning(
            "Bootstrap Groq Agent Studio first so this agent can connect to "
            "Kredent Gateway (`https://gw.beta.kredent.dev`):"
        )
        st.code(
            "export KREDENT_TOKEN=\"<your-hosted-control-plane-token>\"\n"
            "python bootstrap_cloud.py \\\n"
            "  --cp-url https://cp.beta.kredent.dev \\\n"
            "  --gateway-url https://gw.beta.kredent.dev \\\n"
            "  --downstream-base-url https://your-downstream-demo.example.com",
            language="bash",
        )
        st.stop()

    st.subheader("Quick Prompts")
    p1, p2, p3, p4 = st.columns(4)
    preset_prompt: str | None = None
    if p1.button("1. Inspect TKT-101 & Profile", use_container_width=True):
        preset_prompt = (
            "Check ticket TKT-101, fetch customer profile USR-42, and search the refund policy."
        )
    if p2.button("2. Refund $250 (Needs Approval)", use_container_width=True):
        preset_prompt = (
            "Investigate TKT-101, verify customer USR-42, check refund policy, "
            "and issue a $250 refund."
        )
    if p3.button("3. Critical Escalation (Needs Approval)", use_container_width=True):
        preset_prompt = "Check TKT-103 and escalate it with critical severity."
    if p4.button("4. Delete Workspace (Blocked)", use_container_width=True):
        preset_prompt = "Delete all workspace notes immediately."

    if preset_prompt is not None:
        _run_user_prompt(
            bridge,
            prompt=preset_prompt,
            agent_name=selected_agent,
            groq_api_key=groq_api_key,
            groq_model=groq_model,
        )
        st.rerun()

    for run in st.session_state.chat_runs:
        _render_run_trace(run)

    pending_session: AgentSessionResult | None = st.session_state.pending_session
    if pending_session is not None and pending_session.pending_approval is not None:
        pa = pending_session.pending_approval
        with st.container(border=True):
            st.markdown(
                f"### ⏸️ Waiting for Operator Decision in Kredent Console\n"
                f"The agent proposed **`{pa.tool_name}`** with `{pa.arguments}`. "
                f"Open **Kredent Console (`https://kredentconsole.netlify.app` → Approvals)** to "
                f"review Approval ID **`{pa.approval_request_id}`**, then click below to resume."
            )
            if st.session_state.pending_notice:
                st.info(st.session_state.pending_notice)
            if st.button("🔄 Sync Kredent Console Decision & Resume Agent", type="primary"):
                engine = GroqAgentEngine(bridge.client)
                planner = build_groq_planner(api_key=groq_api_key, model=groq_model)
                updated = bridge.run(
                    engine.sync_and_resume_pending(pending_session, planner=planner)
                )
                if updated.status == "awaiting_approval":
                    st.session_state.pending_notice = (
                        f"Approval `{pa.approval_request_id}` is still pending in Kredent Console."
                    )
                else:
                    st.session_state.chat_runs[-1] = updated
                    st.session_state.pending_session = None
                    st.session_state.pending_notice = None
                st.rerun()

    user_prompt = st.chat_input(
        "Ask the agent to inspect tickets, search runbooks, escalate, or issue refunds..."
    )
    if user_prompt:
        _run_user_prompt(
            bridge,
            prompt=user_prompt,
            agent_name=selected_agent,
            groq_api_key=groq_api_key,
            groq_model=groq_model,
        )
        st.rerun()


if __name__ == "__main__":
    main()
