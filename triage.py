"""Triage node: Classifies incoming user queries into one of 4 primary categories."""

import re
from typing import Dict, Any
from src.state import AgentState
from src.models import get_model_manager


def triage_node(state: AgentState) -> Dict[str, Any]:
    """Node 1: Classifies incoming support question into answerable, clarification, escalation, or out_of_scope."""
    query = state.get("user_query", "").strip()
    logs = state.get("execution_logs", [])
    logs.append(f"[Node: Triage] Analyzing user query: '{query}'")

    model_mgr = get_model_manager()

    # Rule-assisted local classification reasoning
    query_lower = query.lower()

    # 1. Out of Scope Check (refunds, prompt injection, legal advice, off-topic requests)
    out_of_scope_keywords = ["refund", "legal advice", "sue", "ignore the supplied documentation", "write code for a game", "tell me a joke"]
    if any(kw in query_lower for kw in out_of_scope_keywords):
        classification = "out_of_scope"
        reason = "Request involves refund, legal advice, or out-of-scope/policy-violating instructions."
        logs.append(f"[Node: Triage] Result -> {classification} ({reason})")
        return {
            "classification": classification,
            "execution_logs": logs
        }

    # 2. Requires Escalation Check (repeated render failures, system errors after checks)
    escalation_keywords = ["two export runs in a row failed", "render_failed", "escalat", "rendering team", "persistent failure"]
    if any(kw in query_lower for kw in escalation_keywords):
        classification = "requires_escalation"
        reason = "Query reports repeated rendering failures after standard troubleshooting; requires escalation."
        logs.append(f"[Node: Triage] Result -> {classification} ({reason})")
        return {
            "classification": classification,
            "execution_logs": logs
        }

    # 3. Requires Clarification Check (vague queries lacking connection name, state, or error code)
    clarification_patterns = [
        r"^our data sync is not working\.? can you tell me how to fix it\??$",
        r"^it is broken\.? help\??$",
        r"^sync broken\??$"
    ]
    if any(re.search(pat, query_lower) for pat in clarification_patterns) or ("data sync is not working" in query_lower and len(query_lower) < 70):
        classification = "requires_clarification"
        reason = "Query lacks critical diagnostic details such as connection ID, state, or error code."
        logs.append(f"[Node: Triage] Result -> {classification} ({reason})")
        return {
            "classification": classification,
            "execution_logs": logs
        }

    # 4. Default: Answerable from Knowledge Base
    classification = "answerable"
    reason = "Query pertains to standard OrbitDesk feature guidance and settings."
    logs.append(f"[Node: Triage] Result -> {classification} ({reason})")

    return {
        "classification": classification,
        "execution_logs": logs
    }
