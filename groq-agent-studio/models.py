"""Data contracts for the Groq Agentic Studio and Kredent enforcement runtime."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ToolSpec(BaseModel):
    """Unified tool definition exposed to Groq tool-calling across MCP and HTTP/REST."""

    name: str
    description: str
    protocol: Literal["mcp", "http"]
    parameters: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}, "additionalProperties": False}
    )
    resource_type: str = "tool"
    resource_id_key: str | None = None
    schema_hash: str | None = None


class ToolCall(BaseModel):
    """Single tool call emitted by the Groq LLM or offline fallback planner."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolObservation(BaseModel):
    """Structured tool execution result or Kredent denial/pause outcome."""

    call_id: str
    tool_name: str
    protocol: str
    status: Literal[
        "executed",
        "awaiting_approval",
        "resumed_and_executed",
        "denied",
        "error",
    ]
    output: dict[str, Any] = Field(default_factory=dict)
    decision_reason: str | None = None
    invocation_id: str | None = None
    approval_request_id: str | None = None


class PendingApprovalItem(BaseModel):
    """Pending argument-bound human approval paused by Kredent Gateway."""

    invocation_id: str
    approval_request_id: str
    agent_name: str
    delegation_id: str | None = None
    tool_name: str
    protocol: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    resource: dict[str, Any] = Field(default_factory=dict)
    reason_code: str = "APPROVAL_REQUIRED"
    pending_response: dict[str, Any] = Field(default_factory=dict)


class AgentStepTrace(BaseModel):
    """Single step in the Groq agent reasoning and tool-calling loop."""

    step: int
    agent_name: str
    thought: str
    tool_calls: list[ToolCall] = Field(default_factory=list)
    observations: list[ToolObservation] = Field(default_factory=list)
    final_answer: str | None = None


class AgentSessionResult(BaseModel):
    """Outcome of a single agent prompt run (completed or paused for human approval)."""

    prompt: str
    agent_name: str
    delegation_id: str | None = None
    model_used: str
    status: Literal["completed", "awaiting_approval"]
    final_answer: str | None = None
    steps: list[AgentStepTrace] = Field(default_factory=list)
    observations: list[ToolObservation] = Field(default_factory=list)
    pending_approval: PendingApprovalItem | None = None
    messages_history: list[dict[str, Any]] = Field(default_factory=list)
