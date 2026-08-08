"""CLI interface and test runner for OrbitDesk Support Agent Network."""

import os
import json
import argparse
import time
from typing import Dict, Any

from src.models import get_model_manager
from src.graph import run_support_agent


def load_sample_questions(data_dir: str = "data") -> list:
    filepath = os.path.join(data_dir, "sample_questions.json")
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data.get("questions", [])
    return []


def format_output(state: Dict[str, Any]):
    print("\n" + "="*80)
    print(f" QUESTION ID: {state.get('question_id', 'N/A')}")
    print(f" USER QUERY : {state.get('user_query', '').replace(' FORCE_VERIFY_FAIL', '')}")
    print("="*80)
    
    print("\n--- EXECUTION TRACE LOGS ---")
    for log in state.get("execution_logs", []):
        print(f"  {log}")

    metrics = state.get("metrics", {})
    print("\n--- METRICS ---")
    print(f"  Model Load Time : {metrics.get('model_load_time_sec', 'N/A')}s")
    print(f"  Total Latency   : {metrics.get('total_latency_sec', 'N/A')}s")

    print("\n--- STRUCTURED RESPONSE JSON ---")
    final_resp = state.get("final_response", {})
    print(json.dumps(final_resp, indent=2))
    print("="*80 + "\n")


def run_all_samples():
    print("\n" + "#"*80)
    print(" EXECUTING ALL 5 REQUIRED TEST CASES FOR ORBITDESK SUPPORT AGENT NETWORK")
    print("#"*80)

    questions = load_sample_questions()

    for idx, q_item in enumerate(questions):
        qid = q_item.get("question_id", f"Q-00{idx+1}")
        q_text = q_item.get("question", "")
        
        # Test case 5: Explicitly trigger initial verification retry path for Q-001 or specified case
        force_fail = (idx == 4)  # For sample 5 (Q-005) or test verification retry path
        state = run_support_agent(user_query=q_text, question_id=qid, force_verify_fail=force_fail)
        format_output(state)

    # Demonstrate Case 5 specifically: Initial verification failure & retry path on an answerable question
    print("\n" + "#"*80)
    print(" EXECUTING TEST CASE 5: INITIAL ANSWER VERIFICATION FAILURE & RETRY PATH")
    print("#"*80)
    retry_demo_query = questions[0].get("question", "Our daily dashboard exports stopped after timezone change.")
    state_retry = run_support_agent(user_query=retry_demo_query, question_id="Q-001-RETRY-DEMO", force_verify_fail=True)
    format_output(state_retry)


def main():
    parser = argparse.ArgumentParser(description="OrbitDesk Local Support Agent Network CLI")
    parser.add_argument("--query", "-q", type=str, help="Custom natural language user question to test")
    parser.add_argument("--all-samples", "-a", action="store_true", help="Run all 5 sample questions and print detailed outputs")
    parser.add_argument("--device", type=str, default="cpu", help="Device to run local models (cpu or cuda)")

    args = parser.parse_args()

    # Pre-load local model manager to print load metrics
    mgr = get_model_manager(device=args.device)

    if args.all_samples or not args.query:
        run_all_samples()
    else:
        state = run_support_agent(user_query=args.query, question_id="CUSTOM")
        format_output(state)


if __name__ == "__main__":
    main()
