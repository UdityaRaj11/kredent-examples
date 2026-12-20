package kredent.authorization

import rego.v1

# Groq Agent Studio Authorization Policy
# Default-deny across all MCP (knowledge/workspace) and HTTP/REST (tickets/users/billing) tools.
default result := {
    "decision": "DENY",
    "reason_code": "DEFAULT_DENY",
}

result := {
    "decision": "ALLOW",
    "reason_code": "MCP_DISCOVERY_ALLOWED",
} if {
    input.action == "mcp.tools.list"
}

result := {
    "decision": "ALLOW",
    "reason_code": "READ_TOOL_ALLOWED",
} if {
    input.action in {
        "knowledge.search",
        "ticket.list",
        "user.profile",
    }
}

result := {
    "decision": "ALLOW",
    "reason_code": "WORKSPACE_NOTE_ALLOWED",
} if {
    input.action == "workspace.create_note"
}

result := {
    "decision": "ALLOW",
    "reason_code": "STANDARD_ESCALATION_ALLOWED",
} if {
    input.action == "ticket.escalate"
    input.arguments.severity in {"low", "medium"}
}

result := {
    "decision": "REQUIRE_APPROVAL",
    "reason_code": "HIGH_SEVERITY_ESCALATION_REQUIRES_HUMAN_APPROVAL",
} if {
    input.action == "ticket.escalate"
    input.arguments.severity in {"high", "critical"}
}

result := {
    "decision": "ALLOW",
    "reason_code": "SMALL_REFUND_AUTO_ALLOWED",
} if {
    input.action == "billing.refund"
    to_number(input.arguments.amount) <= 100
}

result := {
    "decision": "REQUIRE_APPROVAL",
    "reason_code": "REFUND_EXCEEDS_AUTO_LIMIT",
} if {
    input.action == "billing.refund"
    to_number(input.arguments.amount) > 100
}

result := {
    "decision": "DENY",
    "reason_code": "DESTRUCTIVE_WORKSPACE_ACTION_BLOCKED",
} if {
    input.action == "workspace.delete_all"
}
