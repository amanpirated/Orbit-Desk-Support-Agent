"""Retrieval node: Retrieves relevant passages from local Knowledge Base and resolved cases."""

from typing import Dict, Any
from src.state import AgentState
from src.retriever import KnowledgeBaseRetriever

_retriever_instance = None

def get_retriever(data_dir: str = "data") -> KnowledgeBaseRetriever:
    global _retriever_instance
    if _retriever_instance is None:
        _retriever_instance = KnowledgeBaseRetriever(data_dir=data_dir)
    return _retriever_instance


def retrieval_node(state: AgentState) -> Dict[str, Any]:
    """Node 2: Fetches relevant passages for answerable support questions."""
    query = state.get("user_query", "")
    logs = state.get("execution_logs", [])
    logs.append(f"[Node: Retrieval] Performing local vector search for: '{query}'")

    retriever = get_retriever()
    passages = retriever.search(query=query, top_k=4, exclude_superseded=True)

    sources_summary = [f"{p['source_id']} (score: {p['score']})" for p in passages]
    logs.append(f"[Node: Retrieval] Retrieved {len(passages)} passages: {', '.join(sources_summary)}")

    return {
        "retrieved_passages": passages,
        "execution_logs": logs
    }
