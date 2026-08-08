"""LangGraph Workflow definition for OrbitDesk Support Agent Network."""

import time
from typing import Dict, Any, Literal
from langgraph.graph import StateGraph, END

from src.state import AgentState
from src.nodes.triage import triage_node
from src.nodes.retrieval import retrieval_node
from src.nodes.generator import generator_node
from src.nodes.verifier import verifier_node


# Conditional Routing Functions
def route_after_triage(state: AgentState) -> Literal["retrieval", "verifier"]:
    """Routes based on Triage classification."""
    classification = state.get("classification", "answerable")
    if classification == "answerable":
        return "retrieval"
    else:
        # Non-answerable routes (clarification, escalation, out_of_scope) route straight to verifier for safe response schema
        return "verifier"


def route_after_verification(state: AgentState) -> Literal["generator", "__end__"]:
    """Routes based on Verification result (retry loop or end)."""
    passed = state.get("verification_passed", True)
    retry_count = state.get("retry_count", 0)

    if not passed and retry_count == 1:
        # Retry once: route back to generator
        return "generator"
    return END


def create_support_agent_graph():
    """Builds and compiles the OrbitDesk Support Agent LangGraph workflow."""
    builder = StateGraph(AgentState)

    # 1. Add Nodes
    builder.add_node("triage", triage_node)
    builder.add_node("retrieval", retrieval_node)
    builder.add_node("generator", generator_node)
    builder.add_node("verifier", verifier_node)

    # 2. Set Entry Point
    builder.set_entry_point("triage")

    # 3. Add Edges & Conditional Edges
    builder.add_conditional_edges(
        "triage",
        route_after_triage,
        {
            "retrieval": "retrieval",
            "verifier": "verifier"
        }
    )

    builder.add_edge("retrieval", "generator")
    builder.add_edge("generator", "verifier")

    builder.add_conditional_edges(
        "verifier",
        route_after_verification,
        {
            "generator": "generator",
            END: END
        }
    )

    # Compile with recursion limit protection against infinite graph loops
    compiled_graph = builder.compile()
    return compiled_graph


def run_support_agent(user_query: str, question_id: str = None, force_verify_fail: bool = False) -> Dict[str, Any]:
    """Helper function to execute the graph for a user query and measure metrics."""
    start_time = time.time()
    graph = create_support_agent_graph()

    initial_state: AgentState = {
        "question_id": question_id,
        "user_query": user_query + (" FORCE_VERIFY_FAIL" if force_verify_fail else ""),
        "classification": "answerable",
        "retrieved_passages": [],
        "draft_answer": "",
        "final_response": {},
        "verification_passed": True,
        "verification_feedback": "",
        "retry_count": 0,
        "execution_logs": [f"[System] Initiating OrbitDesk Agent Network for query '{question_id or 'CUSTOM'}'..."],
        "metrics": {}
    }

    # Execute graph with recursion limit protection
    final_state = graph.invoke(initial_state, config={"recursion_limit": 10})

    total_latency = round(time.time() - start_time, 4)
    metrics = final_state.get("metrics", {})
    metrics["total_latency_sec"] = total_latency
    final_state["metrics"] = metrics
    final_state["execution_logs"].append(f"[System] Graph execution completed in {total_latency}s.")

    return final_state
