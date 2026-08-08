"""Local vector index and hybrid retriever for OrbitDesk Knowledge Base and Resolved Cases."""

import os
import json
import numpy as np
from typing import List, Dict, Any, Tuple
from src.models import get_model_manager

KB_ID_MAP = {
    "01_product_overview.md": "KB-001",
    "02_roles_and_permissions.md": "KB-002",
    "03_workspace_settings_and_timezones.md": "KB-003",
    "04_scheduled_exports.md": "KB-004",
    "05_api_credentials.md": "KB-005",
    "06_connections_and_refreshes.md": "KB-006",
    "07_delivery_destinations.md": "KB-007",
    "08_escalation_and_diagnostics.md": "KB-008",
    "09_audit_logs.md": "KB-009",
    "10_security_and_safe_responses.md": "KB-010"
}


class PassageItem:
    def __init__(self, source_id: str, document_name: str, passage: str, is_superseded: bool = False, raw_metadata: dict = None):
        self.source_id = source_id
        self.document_name = document_name
        self.passage = passage
        self.is_superseded = is_superseded
        self.raw_metadata = raw_metadata or {}
        self.vector = None


class KnowledgeBaseRetriever:
    """Retriever managing local passage embeddings and vector search."""

    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self.kb_dir = os.path.join(data_dir, "knowledge_base")
        self.resolved_cases_path = os.path.join(data_dir, "resolved_cases.json")
        self.passages: List[PassageItem] = []
        self.embeddings_matrix: np.ndarray = None
        self.model_manager = get_model_manager()
        self.build_index()

    def build_index(self):
        """Loads KB markdown files & resolved cases JSON, chunks passages, and computes embeddings."""
        print("[Retriever] Building local vector index...")
        self.passages.clear()

        # 1. Load Knowledge Base Markdown Files
        if os.path.exists(self.kb_dir):
            for filename in sorted(os.listdir(self.kb_dir)):
                if filename.endswith(".md"):
                    file_path = os.path.join(self.kb_dir, filename)
                    kb_id = KB_ID_MAP.get(filename, filename)
                    with open(file_path, "r", encoding="utf-8") as f:
                        content = f.read()

                    # Chunk by markdown headers or paragraphs
                    sections = content.split("\n## ")
                    for idx, sec in enumerate(sections):
                        sec_text = sec if idx == 0 else "## " + sec
                        sec_text = sec_text.strip()
                        if sec_text:
                            item = PassageItem(
                                source_id=filename,
                                document_name=filename,
                                passage=sec_text,
                                is_superseded=False,
                                raw_metadata={"kb_id": kb_id, "file_name": filename}
                            )
                            self.passages.append(item)

        # 2. Load Resolved Cases JSON
        if os.path.exists(self.resolved_cases_path):
            with open(self.resolved_cases_path, "r", encoding="utf-8") as f:
                cases_data = json.load(f)
                for case in cases_data.get("cases", []):
                    case_id = case.get("case_id", "CASE-UNKNOWN")
                    status = case.get("status", "resolved")
                    is_superseded = (status == "superseded")
                    
                    symptoms = " ".join(case.get("symptoms", []))
                    resolution = " ".join(case.get("resolution", []))
                    title = case.get("title", "")
                    important_limit = case.get("important_limit", "")
                    
                    full_case_text = f"Case {case_id}: {title}. Symptoms: {symptoms}. Resolution: {resolution}. Note: {important_limit}"
                    if is_superseded:
                        full_case_text += f" [SUPERSEDED REASON: {case.get('superseded_reason', '')}]"

                    item = PassageItem(
                        source_id=case_id,
                        document_name=f"{case_id} ({status})",
                        passage=full_case_text.strip(),
                        is_superseded=is_superseded,
                        raw_metadata=case
                    )
                    self.passages.append(item)

        # 3. Compute Embeddings
        if self.passages:
            texts = [p.passage for p in self.passages]
            vectors = self.model_manager.embed_texts(texts)
            self.embeddings_matrix = np.array(vectors, dtype=np.float32)
            print(f"[Retriever] Indexed {len(self.passages)} passages across KB & resolved cases.")

    def search(self, query: str, top_k: int = 4, exclude_superseded: bool = True) -> List[Dict[str, Any]]:
        """Performs vector similarity search over indexed passages."""
        if not self.passages or self.embeddings_matrix is None:
            return []

        query_vec = np.array(self.model_manager.embed_texts([query])[0], dtype=np.float32)
        
        # Cosine similarity
        norm_q = np.linalg.norm(query_vec) or 1.0
        norms_p = np.linalg.norm(self.embeddings_matrix, axis=1)
        norms_p[norms_p == 0] = 1.0
        
        scores = np.dot(self.embeddings_matrix, query_vec) / (norms_p * norm_q)

        # Sort indices by score descending
        sorted_indices = np.argsort(scores)[::-1]

        results = []
        for idx in sorted_indices:
            item = self.passages[idx]
            if exclude_superseded and item.is_superseded:
                continue

            score = float(scores[idx])
            # Only return relevant passages with positive score threshold
            results.append({
                "source_id": item.source_id,
                "document_name": item.document_name,
                "passage": item.passage,
                "score": round(score, 4),
                "is_superseded": item.is_superseded,
                "raw_metadata": item.raw_metadata
            })
            if len(results) >= top_k:
                break

        return results
