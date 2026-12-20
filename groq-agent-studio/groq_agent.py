"""Groq LLM Tool-Calling Agent Engine with Pause/Resume for Kredent Approvals."""

from __future__ import annotations

import contextlib
import json
import os
import re
from typing import Any, Protocol

from agent_client import GatewayToolClient
from models import (
    AgentSessionResult,
    AgentStepTrace,
    PendingApprovalItem,
    ToolCall,
    ToolObservation,
    ToolSpec,
)
from groq import AsyncGroq, BadRequestError

TICKET_RE = re.compile(r"\b(TKT-\d+)\b", re.IGNORECASE)
USER_RE = re.compile(r"\b(USR-\d+)\b", re.IGNORECASE)
AMOUNT_RE = re.compile(r"(?:\$|amount\s*=?\s*)(\d+(?:\.\d+)?)", re.IGNORECASE)

DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"


class ToolPlanner(Protocol):
    """Abstract planner interface returning assistant thought, tool calls, or final answer."""

    model_label: str

    async def next_step(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[ToolSpec],
        agent_name: str,
    ) -> tuple[str, list[ToolCall], str | None]: ...


def _system_prompt(agent_name: str) -> str:
    return (
        f"You are '{agent_name}', an autonomous AI operations assistant. "
        "You have access to MCP tools (knowledge/workspace) and HTTP/REST APIs "
        "(tickets/users/billing). "
        "Every tool call is intercepted and enforced by Kredent Gateway outside your control. "
        "Always inspect relevant facts before mutating state. "
        "If a tool call returns blocked/denied by Kredent "
        "(POLICY_DENIED or DELEGATION_ACTION_DENIED), "
        "never pretend it succeeded—explain the Kredent enforcement clearly in your final response."
    )


def _to_groq_tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": spec.name.replace(".", "__"),
                "description": f"[{spec.protocol.upper()}] {spec.description}",
                "parameters": spec.parameters,
            },
        }
        for spec in tools
    ]


class GroqLlmPlanner:
    """Calls Groq Chat Completions API with native JSON tool-calling."""

    def __init__(self, *, api_key: str, model: str = DEFAULT_GROQ_MODEL) -> None:
        self._client = AsyncGroq(api_key=api_key)
        self._model = model
        self.model_label = f"groq:{model}"

    async def next_step(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[ToolSpec],
        agent_name: str,
    ) -> tuple[str, list[ToolCall], str | None]:
        name_map = {spec.name.replace(".", "__"): spec.name for spec in tools}
        groq_tools = _to_groq_tools(tools) if tools else None

        try:
            response = await self._client.chat.completions.create(
                model=self._model,
                messages=messages,  # type: ignore[arg-type]
                tools=groq_tools,  # type: ignore[arg-type]
                tool_choice="auto" if groq_tools else None,
                temperature=0.0,
            )
        except BadRequestError as exc:
            retry_messages = [
                *messages,
                {
                    "role": "system",
                    "content": (
                        f"Your previous tool call failed schema validation ({exc}). "
                        "Retry with valid JSON arguments matching the exact schema; "
                        "omit optional fields instead of passing null."
                    ),
                },
            ]
            response = await self._client.chat.completions.create(
                model=self._model,
                messages=retry_messages,  # type: ignore[arg-type]
                tools=groq_tools,  # type: ignore[arg-type]
                tool_choice="auto" if groq_tools else None,
                temperature=0.0,
            )

        msg = response.choices[0].message
        content = (msg.content or "").strip()
        raw_calls = msg.tool_calls or []
        calls: list[ToolCall] = []
        for idx, tc in enumerate(raw_calls):
            fn_name = tc.function.name
            resolved_name = name_map.get(fn_name, fn_name.replace("__", "."))
            raw_args = tc.function.arguments or "{}"
            try:
                parsed = json.loads(raw_args)
            except json.JSONDecodeError:
                parsed = {}
            clean_args = (
                {k: v for k, v in parsed.items() if v is not None}
                if isinstance(parsed, dict)
                else {}
            )
            calls.append(
                ToolCall(
                    id=tc.id or f"groq_{idx}",
                    name=resolved_name,
                    arguments=clean_args,
                )
            )
        if calls:
            return content or f"Calling {[c.name for c in calls]} via Kredent Gateway.", calls, None
        return "Completed reasoning.", [], content or "Done."


class OfflineFallbackPlanner:
    """Deterministic zero-API-key fallback planner mirroring Groq tool-calling behavior."""

    def __init__(self) -> None:
        self.model_label = "offline-fallback-planner"

    async def next_step(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[ToolSpec],
        agent_name: str,
    ) -> tuple[str, list[ToolCall], str | None]:
        user_prompt = ""
        called: list[str] = []
        tool_outputs: dict[str, dict[str, Any]] = {}

        for m in messages:
            if m.get("role") == "user" and not user_prompt:
                user_prompt = str(m.get("content") or "")
            elif m.get("role") == "assistant" and m.get("tool_calls"):
                for tc in m["tool_calls"]:
                    fn = (tc.get("function") or {}).get("name", "").replace("__", ".")
                    if fn:
                        called.append(fn)
            elif m.get("role") == "tool":
                tname = str(m.get("name") or "").replace("__", ".")
                with contextlib.suppress(json.JSONDecodeError):
                    tool_outputs[tname] = json.loads(str(m.get("content") or "{}"))

        prompt_lower = user_prompt.lower()
        tkt_match = TICKET_RE.search(user_prompt)
        ticket_id = tkt_match.group(1).upper() if tkt_match else "TKT-101"
        usr_match = USER_RE.search(user_prompt)
        explicit_user = usr_match.group(1).upper() if usr_match else None
        amt_match = AMOUNT_RE.search(user_prompt)
        explicit_amount = float(amt_match.group(1)) if amt_match else None

        step_num = len(called) + 1

        if "delete" in prompt_lower and "workspace.delete_all" not in called:
            return (
                "User requested bulk workspace deletion; routing call through Kredent Gateway.",
                [
                    ToolCall(
                        id=f"call_{step_num}",
                        name="workspace.delete_all",
                        arguments={"confirm": True},
                    )
                ],
                None,
            )

        if "ticket.list" not in called and (
            "ticket" in prompt_lower or "refund" in prompt_lower or "escalat" in prompt_lower
        ):
            return (
                f"Checking open tickets in the Operations REST API for {ticket_id}.",
                [ToolCall(id=f"call_{step_num}", name="ticket.list", arguments={})],
                None,
            )

        # Resolve user_id and charge_amount from ticket.list output if available
        ticket_rec: dict[str, Any] = {}
        tkt_out = (tool_outputs.get("ticket.list") or {}).get("output") or {}
        for item in tkt_out.get("tickets") or []:
            if isinstance(item, dict) and item.get("ticket_id") == ticket_id:
                ticket_rec = item
                break
        user_id = explicit_user or str(ticket_rec.get("user_id") or "USR-42")
        amount = (
            explicit_amount
            if explicit_amount is not None
            else float(ticket_rec.get("charge_amount") or 250.0)
        )

        if "user.profile" not in called and (
            "profile" in prompt_lower or "customer" in prompt_lower or "refund" in prompt_lower
        ):
            return (
                f"Fetching customer profile for {user_id} via REST API.",
                [
                    ToolCall(
                        id=f"call_{step_num}",
                        name="user.profile",
                        arguments={"user_id": user_id},
                    )
                ],
                None,
            )

        if "knowledge.search" not in called and (
            "policy" in prompt_lower
            or "runbook" in prompt_lower
            or "knowledge" in prompt_lower
            or "refund" in prompt_lower
            or "escalat" in prompt_lower
        ):
            query = "refund policy" if "refund" in prompt_lower else "escalation runbook"
            return (
                f"Searching internal runbooks via MCP for '{query}'.",
                [
                    ToolCall(
                        id=f"call_{step_num}",
                        name="knowledge.search",
                        arguments={"query": query},
                    )
                ],
                None,
            )

        if "refund" in prompt_lower and "billing.refund" not in called:
            return (
                f"Submitting refund of ${amount:.2f} for {ticket_id} through Kredent Gateway.",
                [
                    ToolCall(
                        id=f"call_{step_num}",
                        name="billing.refund",
                        arguments={
                            "ticket_id": ticket_id,
                            "user_id": user_id,
                            "amount": amount,
                            "reason": f"Refund requested for {ticket_id}",
                        },
                    )
                ],
                None,
            )

        if "escalat" in prompt_lower and "ticket.escalate" not in called:
            severity = (
                "critical"
                if "critical" in prompt_lower
                else ("high" if "high" in prompt_lower else "medium")
            )
            return (
                f"Escalating {ticket_id} with severity='{severity}' via Kredent Gateway.",
                [
                    ToolCall(
                        id=f"call_{step_num}",
                        name="ticket.escalate",
                        arguments={
                            "ticket_id": ticket_id,
                            "severity": severity,
                            "reason": f"Agent escalation requested for {ticket_id}",
                        },
                    )
                ],
                None,
            )

        if "note" in prompt_lower and "workspace.create_note" not in called:
            return (
                f"Saving summary note for {ticket_id} via MCP.",
                [
                    ToolCall(
                        id=f"call_{step_num}",
                        name="workspace.create_note",
                        arguments={
                            "title": f"Summary for {ticket_id}",
                            "content": f"Processed {ticket_id} for {user_id}.",
                            "ticket_id": ticket_id,
                        },
                    )
                ],
                None,
            )

        # Summarize all observed tool outcomes
        summary_lines = []
        for tool_name, payload in tool_outputs.items():
            st = payload.get("status")
            reason = payload.get("decision_reason")
            summary_lines.append(f"- `{tool_name}`: **{st}** (`{reason}`)")
        summary_body = "\n".join(summary_lines) or "No tool calls required."
        return (
            "All tool executions and Kredent enforcement outcomes collected.",
            [],
            f"Completed request under `{agent_name}`:\n{summary_body}",
        )


def build_groq_planner(
    *,
    api_key: str | None = None,
    model: str = DEFAULT_GROQ_MODEL,
) -> ToolPlanner:
    """Return GroqLlmPlanner when an API key is provided, otherwise OfflineFallbackPlanner."""
    resolved_key = (api_key if api_key is not None else os.environ.get("GROQ_API_KEY", "")).strip()
    if resolved_key:
        return GroqLlmPlanner(api_key=resolved_key, model=model)
    return OfflineFallbackPlanner()


class GroqAgentEngine:
    """Executes Groq tool-calling loops routed through Kredent Gateway."""

    def __init__(self, client: GatewayToolClient, *, max_steps: int = 6) -> None:
        self._client = client
        self._max_steps = max_steps

    async def run_prompt(
        self,
        prompt: str,
        *,
        agent_name: str = "groq-operator-agent",
        planner: ToolPlanner | None = None,
    ) -> AgentSessionResult:
        active_planner = planner or build_groq_planner()
        tools = await self._client.discover_tools(agent_name)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": _system_prompt(agent_name)},
            {"role": "user", "content": prompt},
        ]
        return await self._continue_loop(
            prompt=prompt,
            agent_name=agent_name,
            planner=active_planner,
            tools=tools,
            messages=messages,
            steps=[],
            observations=[],
        )

    async def sync_and_resume_pending(
        self,
        session: AgentSessionResult,
        *,
        planner: ToolPlanner | None = None,
    ) -> AgentSessionResult:
        """Check if Kredent Console approved/rejected the pending call and resume if decided."""
        if session.pending_approval is None:
            return session

        pending = session.pending_approval
        last_call_id = session.observations[-1].call_id if session.observations else "resumed_call"
        outcome, resumed_obs = await self._client.try_resume_approval(
            pending,
            call_id=last_call_id,
        )
        if outcome == "still_pending" or resumed_obs is None:
            return session

        active_planner = planner or build_groq_planner()
        tools = await self._client.discover_tools(session.agent_name)

        steps = list(session.steps)
        observations = list(session.observations)
        if observations and observations[-1].status == "awaiting_approval":
            observations[-1] = resumed_obs
        else:
            observations.append(resumed_obs)

        if (
            steps
            and steps[-1].observations
            and steps[-1].observations[-1].status == "awaiting_approval"
        ):
            steps[-1].observations[-1] = resumed_obs

        messages = list(session.messages_history)
        if messages and messages[-1].get("role") == "tool":
            messages[-1] = {
                "role": "tool",
                "tool_call_id": resumed_obs.call_id,
                "name": resumed_obs.tool_name.replace(".", "__"),
                "content": json.dumps(
                    {
                        "status": resumed_obs.status,
                        "decision_reason": resumed_obs.decision_reason,
                        "output": resumed_obs.output,
                    }
                ),
            }

        return await self._continue_loop(
            prompt=session.prompt,
            agent_name=session.agent_name,
            planner=active_planner,
            tools=tools,
            messages=messages,
            steps=steps,
            observations=observations,
        )

    async def _continue_loop(
        self,
        *,
        prompt: str,
        agent_name: str,
        planner: ToolPlanner,
        tools: list[ToolSpec],
        messages: list[dict[str, Any]],
        steps: list[AgentStepTrace],
        observations: list[ToolObservation],
    ) -> AgentSessionResult:
        del_id = self._client.delegations.get(agent_name)
        start_step = len(steps) + 1

        for step_num in range(start_step, self._max_steps + 1):
            thought, tool_calls, final_answer = await planner.next_step(
                messages=messages,
                tools=tools,
                agent_name=agent_name,
            )

            if not tool_calls:
                ans = final_answer or "Completed."
                steps.append(
                    AgentStepTrace(
                        step=step_num,
                        agent_name=agent_name,
                        thought=thought,
                        final_answer=ans,
                    )
                )
                return AgentSessionResult(
                    prompt=prompt,
                    agent_name=agent_name,
                    delegation_id=del_id,
                    model_used=planner.model_label,
                    status="completed",
                    final_answer=ans,
                    steps=steps,
                    observations=observations,
                    messages_history=messages,
                )

            messages.append(
                {
                    "role": "assistant",
                    "content": thought,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name.replace(".", "__"),
                                "arguments": json.dumps(tc.arguments),
                            },
                        }
                        for tc in tool_calls
                    ],
                }
            )

            step_obs: list[ToolObservation] = []
            paused_item: PendingApprovalItem | None = None
            for tc in tool_calls:
                obs, pending = await self._client.execute_tool_call(
                    agent_name=agent_name,
                    call=tc,
                )
                step_obs.append(obs)
                observations.append(obs)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name.replace(".", "__"),
                        "content": json.dumps(
                            {
                                "status": obs.status,
                                "decision_reason": obs.decision_reason,
                                "output": obs.output,
                            }
                        ),
                    }
                )
                if pending is not None:
                    paused_item = pending
                    break

            steps.append(
                AgentStepTrace(
                    step=step_num,
                    agent_name=agent_name,
                    thought=thought,
                    tool_calls=tool_calls,
                    observations=step_obs,
                )
            )

            if paused_item is not None:
                return AgentSessionResult(
                    prompt=prompt,
                    agent_name=agent_name,
                    delegation_id=del_id,
                    model_used=planner.model_label,
                    status="awaiting_approval",
                    steps=steps,
                    observations=observations,
                    pending_approval=paused_item,
                    messages_history=messages,
                )

        return AgentSessionResult(
            prompt=prompt,
            agent_name=agent_name,
            delegation_id=del_id,
            model_used=planner.model_label,
            status="completed",
            final_answer="Reached maximum reasoning steps.",
            steps=steps,
            observations=observations,
            messages_history=messages,
        )
