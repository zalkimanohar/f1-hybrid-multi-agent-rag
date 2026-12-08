"""Stateful LangGraph multi-agent orchestrator combining Classical NLP + Pre-Trained Hybrid routing,
Hybrid Multi-Store retrieval (DuckDB SQL, Neo4j/GraphML, ChromaDB+TF-IDF RRF),
Parallel ML Engine (F1, Precision, Recall, Accuracy & X_query), BAAI/bge-reranker-v2-m3,
Relevance Grader, and Ollama synthesis.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Tuple, TypedDict
from urllib import error, request

import numpy as np
from langgraph.graph import END, StateGraph

from nlp_rag.classical_nlp import (
    ClassicalIntentClassifier,
    HybridIntentClassifier,
    TfidfLexicalRetriever,
    load_corpus_chunks,
    load_labeled_prompts,
)
from nlp_rag.config import CONFIG, HybridRAGConfig
from nlp_rag.ml_engine.parallel_ml_runner import ParallelMultiModelEngine, compute_model_leaderboard
from nlp_rag.reranker_grader import CrossEncoderReranker, RelevanceGrader, merge_evidence_candidates
from nlp_rag.stores.chroma_vector_store import ChromaHybridTextStore
from nlp_rag.stores.duckdb_sql_store import DuckDBGoldSQLStore
from nlp_rag.stores.neo4j_graph_store import Neo4jMultiGraphStore


class HybridRAGState(TypedDict, total=False):
    query: str
    rewritten_query: str
    chat_history: List[Dict[str, str]]
    detected_target: str
    intent: str
    intent_confidence: float
    intent_mode: str
    classical_route: str
    stage_timings_ms: Dict[str, float]
    sql_candidates: List[Dict[str, Any]]
    graph_candidates: List[Dict[str, Any]]
    vector_candidates: List[Dict[str, Any]]
    ml_predictions: Dict[str, Any]
    ml_f1_metrics: Dict[str, Dict[str, Dict[str, float]]]
    ml_leaderboard: Dict[str, Any]
    reranked_top5: List[Dict[str, Any]]
    grader_passed: bool
    grader_verdict: str
    grader_critique: str
    grader_mode: str
    retry_count: int
    final_answer: str
    synthesis_mode: str


def _detect_target_variable(query: str, configured_targets: Optional[List[str]] = None) -> str:
    """Auto-detect the primary ML target variable from natural language keywords."""
    q = (query or "").lower()
    targets = list(configured_targets or ["race_win", "podium", "dnf_risk", "points_scored", "position_gain"])

    rules: List[Tuple[str, str]] = [
        ("dnf_risk", r"\b(dnf|retire|retirement|crash|reliability|mechanical|engine failure|finish rate)\b"),
        ("race_win", r"\b(race win|win the race|winner|victory|win likelihood|win probability|p1)\b"),
        ("podium", r"\b(podium|p3|top 3|top-3|top three)\b"),
        ("points_scored", r"\b(points|point total|championship points|scoring)\b"),
        ("position_gain", r"\b(position gain|gained positions|grid|overtake|overtaking|start position|finish position)\b"),
    ]
    for candidate_target, pattern in rules:
        if candidate_target in targets and re.search(pattern, q):
            return candidate_target

    if "podium" in targets:
        return "podium"
    return targets[0] if targets else "position_gain"


def _infer_rule_intent(query: str) -> Optional[Tuple[str, float]]:
    """Deterministic intent disambiguation for explicit SQL, graph, ML, or rules queries."""
    q = (query or "").lower().strip()
    if not q:
        return None
    if re.search(
        r"\b(fact_session_results|dim_drivers|dim_constructors|dim_races|sql|average position gain|gained positions|1950 to 2025|1950–2025|starts)\b",
        q,
    ):
        return ("sql_stats", 0.85)
    if re.search(
        r"\b(multi-hop|subgraph|lineage|constructor.*season|season.*constructor|circuit.*race|graph)\b",
        q,
    ):
        return ("graph_lineage", 0.82)
    if re.search(
        r"\b(which ml model|ml model|predict.*probability|dnf risk|win likelihood|grid slot)\b",
        q,
    ):
        return ("ml_prediction", 0.82)
    if re.search(
        r"\b(drs|safety car|virtual safety car|vsc|steward|penalty|penalties|track limits|collision|tire compound|tyre compound|wet tires|wet tyres|rain)\b",
        q,
    ) and not re.search(r"\b(1950|2025|sql|graph|ml model|podium probability|win likelihood)\b", q):
        return ("text_rules", 0.84)
    return None


def _should_query_graph(intent: str, query: str) -> bool:
    if intent in {"graph_lineage", "hybrid"}:
        return True
    return bool(
        re.search(
            r"\b(silverstone|hamilton|verstappen|leclerc|alonso|norris|constructor|circuit|lineage|subgraph|graph)\b",
            (query or "").lower(),
        )
    )


def _extract_graph_entity(query: str) -> str:
    q = (query or "").lower()
    entity_map = [
        ("silverstone", "Silverstone"),
        ("monza", "Monza"),
        ("monaco", "Monaco"),
        ("spa", "Spa"),
        ("hamilton", "Hamilton"),
        ("verstappen", "Verstappen"),
        ("leclerc", "Leclerc"),
        ("alonso", "Alonso"),
        ("ferrari", "Ferrari"),
        ("mercedes", "Mercedes"),
        ("mclaren", "McLaren"),
        ("red bull", "Red Bull"),
    ]
    for needle, label in entity_map:
        if needle in q:
            return label
    return "Silverstone"


def _format_ml_predictions(
    ml_predictions: Dict[str, Any],
    detected_target: Optional[str] = None,
    ml_f1_metrics: Optional[Dict[str, Dict[str, Dict[str, float]]]] = None,
) -> str:
    if not ml_predictions and not ml_f1_metrics:
        return "No ML predictions generated."
    lines: List[str] = []
    source_keys = list((ml_f1_metrics or ml_predictions).keys())
    ordered_keys = list(source_keys)
    if detected_target and detected_target in ordered_keys:
        ordered_keys.remove(detected_target)
        ordered_keys.insert(0, detected_target)

    for target in ordered_keys:
        badge = " *(auto-detected target)*" if target == detected_target else ""
        t_metrics = (ml_f1_metrics or {}).get(target)
        if isinstance(t_metrics, dict) and t_metrics:
            parts: List[str] = []
            for model, m_vals in t_metrics.items():
                if isinstance(m_vals, dict):
                    parts.append(
                        f"{model}(F1={float(m_vals.get('f1', 0.0)):.4f}, "
                        f"P={float(m_vals.get('precision', 0.0)):.4f}, "
                        f"R={float(m_vals.get('recall', 0.0)):.4f}, "
                        f"Acc={float(m_vals.get('accuracy', 0.0)):.4f}, "
                        f"X_query={float(m_vals.get('query_prediction', 0.0)):.4f})"
                    )
            lines.append(f"- **{target}**{badge}: " + ", ".join(parts))
        else:
            scores = (ml_predictions or {}).get(target, {})
            if isinstance(scores, dict):
                formatted = ", ".join(
                    f"{model}={float(val):.4f}" if isinstance(val, (int, float)) else f"{model}={val}"
                    for model, val in scores.items()
                )
                lines.append(f"- **{target}**{badge}: {formatted}")
            else:
                lines.append(f"- **{target}**{badge}: {scores}")
    return "\n".join(lines)


def _format_history_for_prompt(chat_history: Optional[List[Dict[str, str]]], max_turns: int = 4) -> str:
    if not chat_history:
        return "None (first turn)."
    recent = chat_history[-max_turns * 2 :]
    lines: List[str] = []
    for msg in recent:
        role = "User" if msg.get("role") == "user" else "Assistant"
        content = str(msg.get("content", "")).strip()
        if content:
            lines.append(f"{role}: {content[:600]}")
    return "\n".join(lines) if lines else "None (first turn)."


def _clean_concise_answer(text: str) -> str:
    """Trim robotic preambles, raw subgraph dumps, and performance metric lines from the answer."""
    cleaned = str(text or "").strip()
    if not cleaned:
        return ""

    cleaned = re.sub(
        r"^(?:here is a (?:direct |concise )?answer[:\s-]*|based on the provided evidence[^.\n]*[.\n]\s*)",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()

    drop_patterns = [
        r"\n+here are the relevant graph subgraphs:.*",
        r"\n+\[graphml_fallback[^\n]*(\n+.*)?",
        r"\n+note that this information is based on historical data.*",
        r"\n+(?:latency|rerank_score|grader_verdict|intent_confidence|turn latency)[:\s].*",
    ]
    for pat in drop_patterns:
        cleaned = re.sub(pat, "", cleaned, flags=re.DOTALL | re.IGNORECASE).strip()

    return cleaned


def _build_synthesis_prompt(
    query: str,
    intent: str,
    top_evidence: List[Dict[str, Any]],
    ml_predictions: Dict[str, Any],
    detected_target: Optional[str] = None,
    chat_history: Optional[List[Dict[str, str]]] = None,
    ml_leaderboard: Optional[Dict[str, Any]] = None,
    ml_f1_metrics: Optional[Dict[str, Dict[str, Dict[str, float]]]] = None,
) -> str:
    ev_lines = "\n".join(
        f"- [{item.get('source', 'evidence')}] {item.get('text', '')}"
        for item in top_evidence
    ) or "No supporting evidence retrieved."

    ml_formatted = _format_ml_predictions(
        ml_predictions,
        detected_target=detected_target,
        ml_f1_metrics=ml_f1_metrics,
    )
    history_formatted = _format_history_for_prompt(chat_history)
    lb = ml_leaderboard or compute_model_leaderboard(
        ml_predictions,
        detected_target=detected_target,
        ml_f1_metrics=ml_f1_metrics,
    )
    lb_text = (
        f"Top model: {lb.get('winner_model')} (score={lb.get('winner_score')}, "
        f"mean={lb.get('overall_mean')}, models={lb.get('model_count')})"
    )

    return (
        "You are a concise Formula 1 data assistant.\n"
        "Give a **to-the-point answer with a little explanation** strictly grounded in the facts below.\n"
        "Rules:\n"
        "1. Start immediately with a direct, to-the-point answer in 1–2 sentences.\n"
        "2. Add only a brief explanation (2–3 short sentences or up to 3 concise bullets) explaining why based on the retrieved evidence or ML output.\n"
        "3. Do NOT include performance metrics, latency/timing numbers, rerank scores, confidence scores, raw graph/SQL dumps, or disclaimers.\n"
        "4. Never invent facts, drivers, seasons, or numbers not present in the context below.\n\n"
        f"Recent Conversation:\n{history_formatted}\n\n"
        f"User Question: {query}\n"
        f"Target Focus: {detected_target or 'position_gain'} | {lb_text}\n\n"
        f"Retrieved Evidence:\n{ev_lines}\n\n"
        f"Model Outputs:\n{ml_formatted}\n\n"
        "Concise Answer:"
    )


def _synthesize_with_ollama(
    base_url: str,
    model: str,
    query: str,
    intent: str,
    top_evidence: List[Dict[str, Any]],
    ml_predictions: Dict[str, Any],
    detected_target: Optional[str] = None,
    chat_history: Optional[List[Dict[str, str]]] = None,
    ml_leaderboard: Optional[Dict[str, Any]] = None,
    ml_f1_metrics: Optional[Dict[str, Dict[str, Dict[str, float]]]] = None,
    timeout_sec: float = 45.0,
) -> Optional[str]:
    prompt = _build_synthesis_prompt(
        query,
        intent,
        top_evidence,
        ml_predictions,
        detected_target=detected_target,
        chat_history=chat_history,
        ml_leaderboard=ml_leaderboard,
        ml_f1_metrics=ml_f1_metrics,
    )
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.2, "num_predict": 220},
    }
    req = request.Request(
        url=f"{base_url.rstrip('/')}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            ans = _clean_concise_answer(str(data.get("response", "")))
            return ans or None
    except (error.URLError, TimeoutError, json.JSONDecodeError, Exception):
        return None


def _stream_with_ollama(
    base_url: str,
    model: str,
    query: str,
    intent: str,
    top_evidence: List[Dict[str, Any]],
    ml_predictions: Dict[str, Any],
    detected_target: Optional[str] = None,
    chat_history: Optional[List[Dict[str, str]]] = None,
    ml_leaderboard: Optional[Dict[str, Any]] = None,
    ml_f1_metrics: Optional[Dict[str, Dict[str, Dict[str, float]]]] = None,
    timeout_sec: float = 60.0,
) -> Iterator[str]:
    prompt = _build_synthesis_prompt(
        query,
        intent,
        top_evidence,
        ml_predictions,
        detected_target=detected_target,
        chat_history=chat_history,
        ml_leaderboard=ml_leaderboard,
        ml_f1_metrics=ml_f1_metrics,
    )
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "options": {"temperature": 0.2, "num_predict": 220},
    }
    req = request.Request(
        url=f"{base_url.rstrip('/')}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with request.urlopen(req, timeout=timeout_sec) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line:
                continue
            chunk = json.loads(line)
            token = str(chunk.get("response", ""))
            if token:
                yield token
            if chunk.get("done"):
                break


def _synthesize_deterministic_fallback(
    query: str,
    intent: str,
    top_evidence: List[Dict[str, Any]],
    ml_predictions: Dict[str, Any],
    detected_target: Optional[str] = None,
    ml_f1_metrics: Optional[Dict[str, Dict[str, Dict[str, float]]]] = None,
) -> str:
    """Short, to-the-point fallback answer with brief explanation when Ollama is unavailable."""
    brief_points: List[str] = []
    for item in (top_evidence or [])[:2]:
        txt = re.sub(r"\s+", " ", str(item.get("text", "")).strip())
        if txt:
            brief_points.append(txt[:220] + ("..." if len(txt) > 220 else ""))

    target_key = detected_target or "position_gain"
    target_scores = (ml_predictions or {}).get(target_key)
    top_model_note = ""
    if isinstance(target_scores, dict) and target_scores:
        numeric_items = [
            (k, float(v)) for k, v in target_scores.items() if isinstance(v, (int, float))
        ]
        if numeric_items:
            best_m, best_v = max(numeric_items, key=lambda kv: kv[1])
            top_model_note = f"For **{target_key}**, **{best_m}** leads with `{best_v:.4f}`."

    if brief_points and top_model_note:
        lead = f"{brief_points[0]} {top_model_note}".strip()
        extra = f"Additional context: {brief_points[1]}" if len(brief_points) > 1 else ""
        return _clean_concise_answer(f"{lead}\n\n{extra}".strip())
    if brief_points:
        return _clean_concise_answer(
            f"{brief_points[0]}\n\n{brief_points[1] if len(brief_points) > 1 else ''}".strip()
        )
    if top_model_note:
        return _clean_concise_answer(f"{top_model_note} Computed across active models for `{intent}`.")
    return f"No grounded evidence or model output was returned for: {query}"


@dataclass
class HybridRAGRunner:
    config: HybridRAGConfig = field(default_factory=lambda: CONFIG)
    intent_classifier: Optional[ClassicalIntentClassifier] = None
    hybrid_intent_classifier: Optional[HybridIntentClassifier] = None
    tfidf_retriever: Optional[TfidfLexicalRetriever] = None
    sql_store: Optional[DuckDBGoldSQLStore] = None
    graph_store: Optional[Neo4jMultiGraphStore] = None
    vector_store: Optional[ChromaHybridTextStore] = None
    ml_engine: Optional[ParallelMultiModelEngine] = None
    reranker: Optional[CrossEncoderReranker] = None
    grader: Optional[RelevanceGrader] = None
    include_six_ml_models: bool = True
    _compiled_graph: Any = field(default=None, init=False, repr=False)

    @property
    def _max_retries(self) -> int:
        raw = getattr(self.config, "max_grader_loops", 2)
        try:
            return max(0, min(2, int(raw)))
        except (TypeError, ValueError):
            return 2

    def setup(self) -> "HybridRAGRunner":
        chunks = load_corpus_chunks(self.config.nlp_corpus_dir)

        if self.tfidf_retriever is None:
            self.tfidf_retriever = TfidfLexicalRetriever(ngram_range=(1, 2)).fit_chunks(chunks)

        texts, labels = load_labeled_prompts(self.config.eval_prompts_path)
        if self.intent_classifier is None:
            self.intent_classifier = ClassicalIntentClassifier(
                classifier_type="logreg", ngram_range=(1, 2)
            ).fit(texts, labels)

        if self.hybrid_intent_classifier is None and getattr(self.config, "enable_hybrid_intent", True):
            self.hybrid_intent_classifier = HybridIntentClassifier(
                classifier_type="logreg",
                embedding_model_name=self.config.embedding_model,
                classical_weight=getattr(self.config, "classical_intent_weight", 0.55),
                pretrained_weight=getattr(self.config, "pretrained_intent_weight", 0.45),
            ).fit(texts, labels)

        if self.sql_store is None:
            self.sql_store = DuckDBGoldSQLStore(self.config.gold_dir)

        if self.graph_store is None:
            graphml_path = self.config.project_root / "f1_graph.graphml"
            self.graph_store = Neo4jMultiGraphStore(
                uri=self.config.neo4j_uri,
                user=self.config.neo4j_user,
                password=self.config.neo4j_password,
                fallback_graphml=graphml_path if graphml_path.exists() else None,
                connection_timeout_sec=2.0,
            )

        if self.vector_store is None:
            self.vector_store = ChromaHybridTextStore(
                persist_dir=self.config.chroma_dir,
                collection_name=self.config.chroma_collection,
                embedding_model=self.config.embedding_model,
            )
            self.vector_store.index_chunks(chunks)

        if self.ml_engine is None:
            workers = 6 if self.include_six_ml_models else 3
            self.ml_engine = ParallelMultiModelEngine(
                max_workers=workers,
                include_six_models=self.include_six_ml_models,
            )

        if self.reranker is None:
            self.reranker = CrossEncoderReranker(model_name=self.config.reranker_model)

        if self.grader is None:
            self.grader = RelevanceGrader(
                ollama_base_url=self.config.ollama_base_url,
                ollama_model=self.config.ollama_model,
            )

        self._compiled_graph = self._build_state_graph()
        return self

    def _build_ml_training_and_query_arrays(
        self,
        active_query: str,
        target_name: str,
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
        """Build X, y, and target-aware X_query from Gold DuckDB session data when available."""
        task: str = "regression" if target_name in {"points_scored", "position_gain"} else "classification"
        if self.sql_store is not None and hasattr(self.sql_store, "query_df"):
            try:
                rows = self.sql_store.query_df(
                    """
                    SELECT
                        COALESCE(CAST(grid AS DOUBLE), 10.0) AS grid_pos,
                        COALESCE(CAST(positionOrder AS DOUBLE), 12.0) AS finish_pos,
                        COALESCE(CAST(points AS DOUBLE), 0.0) AS pts,
                        CASE WHEN LOWER(COALESCE(CAST(status AS VARCHAR), '')) LIKE '%finished%'
                             OR CAST(positionOrder AS DOUBLE) > 0 THEN 0 ELSE 1 END AS dnf_flag
                    FROM fact_session_results
                    LIMIT 400
                    """
                )
                if rows is not None and len(rows) >= 20:
                    X = rows[["grid_pos", "finish_pos", "pts", "dnf_flag"]].to_numpy(dtype=float)
                    if target_name == "race_win":
                        y = (rows["finish_pos"].to_numpy(dtype=float) == 1.0).astype(int)
                        base_q = np.array([1.5, 1.0, 25.0, 0.12], dtype=float)
                    elif target_name == "podium":
                        y = (
                            (rows["finish_pos"].to_numpy(dtype=float) > 0)
                            & (rows["finish_pos"].to_numpy(dtype=float) <= 3.0)
                        ).astype(int)
                        base_q = np.array([2.5, 3.0, 15.0, 0.15], dtype=float)
                    elif target_name == "dnf_risk":
                        y = rows["dnf_flag"].to_numpy(dtype=int)
                        base_q = np.array([9.0, 14.0, 2.0, 0.75], dtype=float)
                    elif target_name == "points_scored":
                        y = rows["pts"].to_numpy(dtype=float)
                        base_q = np.array([5.0, 6.0, 10.0, 0.20], dtype=float)
                    else:
                        y = (
                            rows["grid_pos"].to_numpy(dtype=float)
                            - rows["finish_pos"].to_numpy(dtype=float)
                        )
                        base_q = np.array([12.0, 7.0, 6.0, 0.18], dtype=float)

                    q_lower = (active_query or "").lower()
                    if any(k in q_lower for k in ("pole", "front", "p1")):
                        base_q[0] = max(1.0, base_q[0] - 1.0)
                    if "p3" in q_lower:
                        base_q[1] = 3.0
                    if "win" in q_lower:
                        base_q[1] = 1.0
                        base_q[2] = max(base_q[2], 25.0)
                    if any(k in q_lower for k in ("dnf", "reliability", "retire")):
                        base_q[3] = max(base_q[3], 0.85)

                    jitter = rng.normal(0.0, 0.15, size=(8, 4))
                    X_query = np.clip(np.tile(base_q, (8, 1)) + jitter, 0.0, None)
                    return X, y, X_query, task
            except Exception:
                pass

        X_fb = rng.normal(0.0, 1.0, size=(120, 4))
        if task == "regression":
            y_fb = (X_fb[:, 0] * -2.5) + (X_fb[:, 1] * 1.4) + rng.normal(0.0, 0.5, size=120)
        else:
            y_fb = ((X_fb[:, 0] * 0.8 + X_fb[:, 1] * 0.5 + rng.normal(0.0, 0.35, size=120)) > 0.2).astype(int)
        X_q_fb = rng.normal(0.25, 0.8, size=(8, 4))
        return X_fb, y_fb, X_q_fb, task

    def _record_timing(self, state: HybridRAGState, stage: str, elapsed_ms: float) -> Dict[str, float]:
        timings = dict(state.get("stage_timings_ms") or {})
        timings[stage] = round(float(timings.get(stage, 0.0)) + float(elapsed_ms), 2)
        return timings

    def _node_classical_and_intent(self, state: HybridRAGState) -> HybridRAGState:
        t0 = time.perf_counter()
        active_q = state.get("rewritten_query") or state["query"]
        mode_cfg = str(getattr(self.config, "hybrid_intent_mode", "combined") or "combined").lower()
        use_hybrid = bool(getattr(self.config, "enable_hybrid_intent", True)) and mode_cfg != "classical_only"

        rule_pred = _infer_rule_intent(active_q)
        if rule_pred is not None:
            intent, conf = rule_pred
            intent_mode = "rule_guard"
        elif use_hybrid and self.hybrid_intent_classifier is not None:
            pred = self.hybrid_intent_classifier.predict_with_confidence([active_q])[0]
            intent = str(pred["intent"])
            conf = float(pred["confidence"])
            intent_mode = str(pred.get("mode", "combined_classical_pretrained"))
        elif self.intent_classifier is not None:
            pred = self.intent_classifier.predict_with_confidence([active_q])[0]
            intent = str(pred["intent"])
            conf = float(pred["confidence"])
            intent_mode = "classical_only"
        else:
            intent = "hybrid"
            conf = 0.5
            intent_mode = "fallback"

        detected_target = _detect_target_variable(
            active_q, getattr(self.config, "ml_targets", None)
        )
        route_map = {
            "sql_stats": "duckdb_sql",
            "graph_lineage": "neo4j_graph",
            "text_rules": "chroma_hybrid_tfidf",
            "ml_prediction": "parallel_ml_engine",
            "hybrid": "all_stores_and_ml",
        }
        retries = min(int(state.get("retry_count", 0) or 0), self._max_retries)
        timings = self._record_timing(state, "classical_and_intent", (time.perf_counter() - t0) * 1000.0)
        return {
            "intent": intent,
            "intent_confidence": conf,
            "intent_mode": intent_mode,
            "detected_target": detected_target,
            "classical_route": route_map.get(intent, "all_stores_and_ml"),
            "retry_count": retries,
            "stage_timings_ms": timings,
        }

    def _node_retrieve_hybrid_and_ml(self, state: HybridRAGState) -> HybridRAGState:
        t0 = time.perf_counter()
        active_q = state.get("rewritten_query") or state["query"]
        intent = state.get("intent", "hybrid")
        detected_target = state.get("detected_target") or _detect_target_variable(
            active_q, getattr(self.config, "ml_targets", None)
        )

        sql_cands: List[Dict[str, Any]] = []
        graph_cands: List[Dict[str, Any]] = []
        vector_cands: List[Dict[str, Any]] = []
        ml_preds: Dict[str, Any] = {}
        ml_f1_metrics: Dict[str, Dict[str, Dict[str, float]]] = {}

        if intent in {"sql_stats", "hybrid"} and self.sql_store is not None:
            gain_rows = self.sql_store.position_gain_summary(limit=5)
            sql_cands = self.sql_store.to_evidence_candidates(gain_rows, label="position_gain")

        if _should_query_graph(intent, active_q) and self.graph_store is not None:
            entity_term = _extract_graph_entity(active_q)
            sub_rows = self.graph_store.get_multi_hop_subgraph(entity_term, hops=2, limit=10)
            graph_cands = self.graph_store.to_evidence_candidates(sub_rows)

        if (intent in {"text_rules", "hybrid"} or not (sql_cands or graph_cands)) and self.vector_store is not None:
            vector_cands = self.vector_store.query_hybrid_rrf(
                active_q,
                n_results=max(10, int(getattr(self.config, "top_k_per_store", 15))),
            )

        if self.ml_engine is not None:
            rng = np.random.default_rng(42)
            targets = list(
                getattr(self.config, "ml_targets", None)
                or ["race_win", "podium", "dnf_risk", "points_scored", "position_gain"]
            )
            for target in targets:
                X_tr, y_tr, X_q, task_type = self._build_ml_training_and_query_arrays(active_q, target, rng)
                if hasattr(self.ml_engine, "fit_predict_and_score"):
                    bundle = self.ml_engine.fit_predict_and_score(
                        X_tr,
                        y_tr,
                        X_q,
                        task=task_type,  # type: ignore[arg-type]
                        include_six_models=self.include_six_ml_models,
                    )
                    scores = bundle["predictions"]
                    ml_f1_metrics[target] = bundle["metrics"]
                else:
                    scores = self.ml_engine.fit_and_predict_demo(
                        X_tr,
                        y_tr,
                        X_q,
                        task=task_type,  # type: ignore[arg-type]
                        include_six_models=self.include_six_ml_models,
                    )
                ml_preds[target] = scores

        leaderboard = compute_model_leaderboard(
            ml_preds,
            detected_target=detected_target,
            ml_f1_metrics=ml_f1_metrics,
        )
        timings = self._record_timing(state, "retrieve_hybrid_and_ml", (time.perf_counter() - t0) * 1000.0)
        return {
            "detected_target": detected_target,
            "sql_candidates": sql_cands,
            "graph_candidates": graph_cands,
            "vector_candidates": vector_cands,
            "ml_predictions": ml_preds,
            "ml_f1_metrics": ml_f1_metrics,
            "ml_leaderboard": leaderboard,
            "stage_timings_ms": timings,
        }

    def _node_rerank_candidates(self, state: HybridRAGState) -> HybridRAGState:
        t0 = time.perf_counter()
        active_q = state.get("rewritten_query") or state["query"]
        ml_cands: List[Dict[str, Any]] = []
        if self.ml_engine is not None:
            for target, scores in (state.get("ml_predictions") or {}).items():
                ml_cands.extend(self.ml_engine.to_evidence_candidates(target, scores))

        merged = merge_evidence_candidates(
            state.get("vector_candidates") or [],
            state.get("sql_candidates") or [],
            state.get("graph_candidates") or [],
            ml_cands,
            max_candidates=50,
        )
        if self.reranker is not None:
            top5 = self.reranker.rerank(active_q, merged, top_k=self.config.rerank_top_k)
        else:
            top5 = merged[: self.config.rerank_top_k]
        timings = self._record_timing(state, "rerank_candidates", (time.perf_counter() - t0) * 1000.0)
        return {"reranked_top5": top5, "stage_timings_ms": timings}

    def _node_grade_evidence(self, state: HybridRAGState) -> HybridRAGState:
        t0 = time.perf_counter()
        active_q = state.get("rewritten_query") or state["query"]
        detected_target = state.get("detected_target") or _detect_target_variable(
            active_q, getattr(self.config, "ml_targets", None)
        )
        retry_count = min(int(state.get("retry_count", 0) or 0), self._max_retries)
        if self.grader is not None:
            grading = self.grader.grade_and_refine(
                query=active_q,
                top_evidence=state.get("reranked_top5") or [],
                ml_predictions=state.get("ml_predictions") or {},
                retry_count=retry_count,
                max_retries=self._max_retries,
                detected_target=detected_target,
            )
        else:
            grading = {
                "passed": bool(state.get("reranked_top5")),
                "verdict": "YES" if state.get("reranked_top5") else "NO",
                "critique": "Grader uninitialized; using fallback evidence check.",
                "grader_mode": "deterministic_fallback",
                "rewritten_query": active_q,
            }
        passed = bool(grading.get("passed", False))
        verdict = str(grading.get("verdict", "YES" if passed else "NO"))
        if retry_count >= self._max_retries and not passed:
            verdict = f"{verdict} (max_retries_reached)"
        timings = self._record_timing(state, "grade_evidence", (time.perf_counter() - t0) * 1000.0)
        return {
            "grader_passed": passed,
            "grader_verdict": verdict,
            "grader_critique": str(grading.get("critique", "")),
            "grader_mode": str(grading.get("grader_mode", "deterministic_fallback")),
            "rewritten_query": str(grading.get("rewritten_query") or active_q),
            "stage_timings_ms": timings,
        }

    def _node_rewrite_query(self, state: HybridRAGState) -> HybridRAGState:
        t0 = time.perf_counter()
        current_retry = min(int(state.get("retry_count", 0) or 0), self._max_retries)
        next_retry = min(current_retry + 1, self._max_retries)
        base_q = state.get("rewritten_query") or state["query"]
        rewritten = (
            base_q
            if base_q != state["query"]
            else f"{state['query']} Formula 1 race telemetry regulations strategy statistics"
        )
        timings = self._record_timing(state, "rewrite_query", (time.perf_counter() - t0) * 1000.0)
        return {
            "retry_count": next_retry,
            "rewritten_query": rewritten,
            "stage_timings_ms": timings,
        }

    def _node_synthesize_answer(self, state: HybridRAGState) -> HybridRAGState:
        t0 = time.perf_counter()
        q = state["query"]
        intent = state.get("intent", "hybrid")
        detected_target = state.get("detected_target")
        top5 = state.get("reranked_top5") or []
        ml_preds = state.get("ml_predictions") or {}
        ml_f1 = state.get("ml_f1_metrics") or {}
        history = state.get("chat_history") or []
        leaderboard = state.get("ml_leaderboard") or compute_model_leaderboard(
            ml_preds,
            detected_target=detected_target,
            ml_f1_metrics=ml_f1,
        )

        ollama_ans = _synthesize_with_ollama(
            base_url=self.config.ollama_base_url,
            model=self.config.ollama_model,
            query=q,
            intent=intent,
            top_evidence=top5,
            ml_predictions=ml_preds,
            detected_target=detected_target,
            chat_history=history,
            ml_leaderboard=leaderboard,
            ml_f1_metrics=ml_f1,
        )
        timings = self._record_timing(state, "synthesize_answer", (time.perf_counter() - t0) * 1000.0)
        if ollama_ans:
            return {
                "final_answer": ollama_ans,
                "synthesis_mode": "ollama_llm",
                "ml_leaderboard": leaderboard,
                "stage_timings_ms": timings,
            }

        fallback_ans = _synthesize_deterministic_fallback(
            query=q,
            intent=intent,
            top_evidence=top5,
            ml_predictions=ml_preds,
            detected_target=detected_target,
            ml_f1_metrics=ml_f1,
        )
        return {
            "final_answer": fallback_ans,
            "synthesis_mode": "deterministic_fallback",
            "ml_leaderboard": leaderboard,
            "stage_timings_ms": timings,
        }

    def stream_synthesis(self, state: HybridRAGState) -> Tuple[Iterator[str], str]:
        """Yield streamed response tokens for UI rendering and report synthesis mode."""
        q = state["query"]
        intent = state.get("intent", "hybrid")
        detected_target = state.get("detected_target")
        top5 = state.get("reranked_top5") or []
        ml_preds = state.get("ml_predictions") or {}
        ml_f1 = state.get("ml_f1_metrics") or {}
        history = state.get("chat_history") or []
        leaderboard = state.get("ml_leaderboard") or compute_model_leaderboard(
            ml_preds,
            detected_target=detected_target,
            ml_f1_metrics=ml_f1,
        )

        def _generator() -> Iterator[str]:
            emitted_any = False
            try:
                for token in _stream_with_ollama(
                    base_url=self.config.ollama_base_url,
                    model=self.config.ollama_model,
                    query=q,
                    intent=intent,
                    top_evidence=top5,
                    ml_predictions=ml_preds,
                    detected_target=detected_target,
                    chat_history=history,
                    ml_leaderboard=leaderboard,
                    ml_f1_metrics=ml_f1,
                ):
                    emitted_any = True
                    yield token
            except Exception:
                pass

            if not emitted_any:
                fallback_text = _synthesize_deterministic_fallback(
                    query=q,
                    intent=intent,
                    top_evidence=top5,
                    ml_predictions=ml_preds,
                    detected_target=detected_target,
                    ml_f1_metrics=ml_f1,
                )
                for line in fallback_text.splitlines(keepends=True):
                    yield line

        return _generator(), "ollama_stream"

    def _build_state_graph(self):
        builder = StateGraph(HybridRAGState)
        builder.add_node("classical_and_intent", self._node_classical_and_intent)
        builder.add_node("retrieve_hybrid_and_ml", self._node_retrieve_hybrid_and_ml)
        builder.add_node("rerank_candidates", self._node_rerank_candidates)
        builder.add_node("grade_evidence", self._node_grade_evidence)
        builder.add_node("rewrite_query", self._node_rewrite_query)
        builder.add_node("synthesize_answer", self._node_synthesize_answer)

        builder.add_edge("classical_and_intent", "retrieve_hybrid_and_ml")
        builder.add_edge("retrieve_hybrid_and_ml", "rerank_candidates")
        builder.add_edge("rerank_candidates", "grade_evidence")

        def _after_grader(state: HybridRAGState) -> str:
            if state.get("grader_passed", False):
                return "synthesize_answer"
            retries = int(state.get("retry_count", 0) or 0)
            if retries < self._max_retries:
                return "rewrite_query"
            return "synthesize_answer"

        builder.add_conditional_edges(
            "grade_evidence",
            _after_grader,
            {
                "synthesize_answer": "synthesize_answer",
                "rewrite_query": "rewrite_query",
            },
        )
        builder.add_edge("rewrite_query", "retrieve_hybrid_and_ml")
        builder.add_edge("synthesize_answer", END)
        builder.set_entry_point("classical_and_intent")
        return builder.compile()

    def run_query(
        self,
        prompt: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> HybridRAGState:
        if self._compiled_graph is None:
            self.setup()
        detected_target = _detect_target_variable(prompt, getattr(self.config, "ml_targets", None))
        init_state: HybridRAGState = {
            "query": prompt,
            "rewritten_query": prompt,
            "chat_history": chat_history or [],
            "detected_target": detected_target,
            "retry_count": 0,
            "stage_timings_ms": {},
        }
        safe_recursion_limit = max(50, (self._max_retries + 3) * 8)
        return self._compiled_graph.invoke(
            init_state,
            config={"recursion_limit": safe_recursion_limit},
        )

    def close(self) -> None:
        if self.graph_store is not None:
            self.graph_store.close()