"""Cross-Encoder reranking (BAAI/bge-reranker-v2-m3) and Relevance Grader / Query Rewriter."""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple
from urllib import error, request


def merge_evidence_candidates(
    *candidate_lists: List[Dict[str, Any]],
    max_candidates: int = 50,
) -> List[Dict[str, Any]]:
    """Merge and deduplicate evidence candidates across SQL, Graph, Vector/Hybrid, and ML stores."""
    merged: List[Dict[str, Any]] = []
    seen_keys: set[str] = set()

    for group in candidate_lists:
        for item in group or []:
            text = str(item.get("text", "")).strip()
            if not text:
                continue
            norm_text = re.sub(r"\s+", " ", text.lower())
            dedup_key = str(item.get("id") or norm_text[:160])
            if dedup_key in seen_keys or norm_text in seen_keys:
                continue
            seen_keys.add(dedup_key)
            seen_keys.add(norm_text)
            merged.append({**item, "text": text})
            if len(merged) >= max_candidates:
                return merged
    return merged


def _extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    cleaned = raw_text.strip()
    if not cleaned:
        return None
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        brace_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace_match:
            try:
                obj = json.loads(brace_match.group(0))
                return obj if isinstance(obj, dict) else None
            except json.JSONDecodeError:
                return None
        return None


class CrossEncoderReranker:
    """Reranks merged candidates with BAAI/bge-reranker-v2-m3 and keeps Top-K (default 5)."""

    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3") -> None:
        self.model_name = model_name
        self._model = None
        self._load_attempted = False

    def _get_model(self):
        if not self._load_attempted:
            self._load_attempted = True
            try:
                from sentence_transformers import CrossEncoder
                self._model = CrossEncoder(self.model_name)
            except Exception:
                self._model = None
        return self._model

    @staticmethod
    def _fallback_overlap_score(query: str, text: str) -> float:
        q_tokens = {w for w in re.findall(r"[a-z0-9_]+", query.lower()) if len(w) > 2}
        if not q_tokens:
            return 0.0
        t_tokens = set(re.findall(r"[a-z0-9_]+", text.lower()))
        return round(len(q_tokens & t_tokens) / len(q_tokens), 4)

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        if not candidates:
            return []

        model = self._get_model()
        if model is not None:
            pairs: List[Tuple[str, str]] = [(query, c["text"]) for c in candidates]
            raw_scores = model.predict(pairs)
            scores = [float(s) for s in raw_scores]
            scorer_backend = self.model_name
        else:
            scores = [self._fallback_overlap_score(query, c["text"]) for c in candidates]
            scorer_backend = "token_overlap_fallback"

        scored_items: List[Dict[str, Any]] = []
        for cand, score in zip(candidates, scores):
            scored_items.append({
                **cand,
                "rerank_score": round(float(score), 4),
                "reranker_backend": scorer_backend,
            })

        scored_items.sort(key=lambda x: x["rerank_score"], reverse=True)
        top_items = scored_items[: max(1, int(top_k))]
        for rank, item in enumerate(top_items, start=1):
            item["rerank_rank"] = rank
        return top_items


class RelevanceGrader:
    """Grades whether Top-5 reranked evidence + ML predictions answer the query; rewrites query on retry."""

    def __init__(
        self,
        ollama_base_url: str = "http://localhost:11434",
        ollama_model: str = "llama3",
        min_score_threshold: float = -2.0,
        timeout_sec: float = 8.0,
    ) -> None:
        self.ollama_base_url = ollama_base_url.rstrip("/")
        self.ollama_model = ollama_model
        self.min_score_threshold = float(min_score_threshold)
        self.timeout_sec = float(timeout_sec)

    def _call_ollama_json(self, prompt: str) -> Optional[Dict[str, Any]]:
        payload = {
            "model": self.ollama_model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.0},
        }
        req = request.Request(
            url=f"{self.ollama_base_url}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=self.timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                raw_text = str(body.get("response", "")).strip()
                return _extract_json_object(raw_text)
        except (error.URLError, TimeoutError, json.JSONDecodeError, Exception):
            return None

    def grade_and_refine(
        self,
        query: str,
        top_evidence: List[Dict[str, Any]],
        ml_predictions: Optional[Dict[str, Any]] = None,
        retry_count: int = 0,
        max_retries: int = 2,
        detected_target: Optional[str] = None,
    ) -> Dict[str, Any]:
        ml_preds = ml_predictions or {}
        evidence_block = "\n".join(
            f"- [{ev.get('source', 'src')} | score={ev.get('rerank_score', 0.0)}] {ev.get('text', '')}"
            for ev in top_evidence
        ) or "No evidence retrieved."

        target_line = f"Auto-Detected ML Target: {detected_target}\n" if detected_target else ""
        llm_prompt = (
            "You are a strict RAG evidence grader for Formula 1 analytics.\n"
            f"User Query: {query}\n"
            f"{target_line}"
            f"ML Predictions: {json.dumps(ml_preds)}\n"
            f"Top Evidence:\n{evidence_block}\n\n"
            "Respond ONLY with JSON having keys: "
            '{"passed": true/false, "critique": "short reason", "rewritten_query": "refined search query"}'
        )
        parsed = self._call_ollama_json(llm_prompt)
        if isinstance(parsed, dict) and "passed" in parsed:
            passed = bool(parsed["passed"])
            critique = str(parsed.get("critique", "LLM grader evaluation"))
            rewritten = str(parsed.get("rewritten_query") or self._heuristic_rewrite(query, retry_count))
            return {
                "passed": passed,
                "verdict": "YES" if passed else "NO",
                "critique": critique,
                "rewritten_query": rewritten,
                "grader_mode": "ollama_llm",
            }

        # Deterministic fallback when local Ollama daemon is not running
        has_evidence = len(top_evidence) > 0
        best_score = max((float(x.get("rerank_score", 0.0)) for x in top_evidence), default=-999.0)
        q_terms = [w for w in re.findall(r"[a-z0-9_]+", query.lower()) if len(w) > 3]
        ev_blob = " ".join(x.get("text", "").lower() for x in top_evidence)
        matched_terms = sum(1 for t in q_terms if t in ev_blob)
        coverage_ok = (len(q_terms) == 0) or (matched_terms >= 1)

        passed = bool(has_evidence and coverage_ok and best_score >= self.min_score_threshold)
        if passed:
            critique = (
                f"Top-{len(top_evidence)} evidence items cover query terms ({matched_terms}/{len(q_terms)}) "
                f"with best score {best_score}."
            )
            rewritten = query
        elif retry_count >= max_retries:
            critique = (
                f"Max retries ({max_retries}) reached; proceeding with best available evidence "
                f"(best_score={best_score})."
            )
            rewritten = query
        else:
            critique = (
                f"Insufficient grounding (evidence_count={len(top_evidence)}, "
                f"matched_terms={matched_terms}/{len(q_terms)}, best_score={best_score})."
            )
            rewritten = self._heuristic_rewrite(query, retry_count)

        return {
            "passed": passed,
            "verdict": "YES" if passed else "NO",
            "critique": critique,
            "rewritten_query": rewritten,
            "grader_mode": "deterministic_fallback",
        }

    @staticmethod
    def _heuristic_rewrite(query: str, retry_count: int) -> str:
        expansions = [
            "Formula 1 regulations strategy race results constructor driver circuit",
            "F1 podium tire strategy qualifying grid position safety car penalties",
        ]
        suffix = expansions[min(retry_count, len(expansions) - 1)]
        return f"{query} {suffix}".strip()