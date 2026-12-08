"""Streamlit workbench for the Unified Multi-Agentic Multi-Graph +
Hybrid Multi-Store + Multi-Model F1 Pipeline with Component Health Monitoring,
Multi-Turn Streaming Chat, and Per-Question Agent, Graph, and ML Telemetry.
"""
from __future__ import annotations

import html
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib import error, request

import numpy as np
import pandas as pd
import streamlit as st

try:
    from langgraph.errors import GraphRecursionError
except ImportError:
    try:
        from langgraph.pregel import GraphRecursionError
    except ImportError:
        from langgraph import GraphRecursionError

# Prevent OpenMP / BLAS thread contention on macOS
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nlp_rag.classical_nlp import (
    ClassicalIntentClassifier,
    HybridIntentClassifier,
    TfidfLexicalRetriever,
    extract_topics,
    load_corpus_chunks,
    load_labeled_prompts,
)
from nlp_rag.config import CONFIG
from nlp_rag.evaluate_pipeline import compare_classical_vs_hybrid_intent, run_ablation_suite
from nlp_rag.graph_orchestrator import HybridRAGRunner

APP_BUILD_VERSION = 7

st.set_page_config(
    page_title="F1 Hybrid NLP & Multi-Agent Workbench",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1380px;
    }
    .hero-banner {
        background: linear-gradient(135deg, #161922 0%, #1f2433 65%, #2a1419 100%);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-left: 4px solid #e10600;
        border-radius: 12px;
        padding: 1.1rem 1.35rem;
        margin-bottom: 1rem;
    }
    .hero-title {
        font-size: 1.5rem;
        font-weight: 700;
        letter-spacing: -0.01em;
        margin: 0 0 0.2rem 0;
        color: #f8fafc;
    }
    .hero-sub {
        font-size: 0.88rem;
        color: #cbd5e1;
        margin: 0;
    }
    .stage-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 10px;
        padding: 0.65rem 0.75rem;
        text-align: center;
    }
    .stage-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8;
        margin-bottom: 0.2rem;
    }
    .stage-value {
        font-size: 0.9rem;
        font-weight: 600;
        color: #f1f5f9;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .answer-highlight-box {
        background: linear-gradient(135deg, rgba(34, 197, 94, 0.12), rgba(16, 185, 129, 0.05));
        border: 1px solid rgba(34, 197, 94, 0.35);
        border-left: 5px solid #22c55e;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        color: #f8fafc;
        font-size: 1rem;
        line-height: 1.58;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.18);
    }
    .answer-badge {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #86efac;
        margin-bottom: 0.45rem;
    }
    .topic-pill {
        display: inline-block;
        background: rgba(225, 6, 0, 0.14);
        border: 1px solid rgba(225, 6, 0, 0.35);
        color: #fecaca;
        border-radius: 999px;
        padding: 0.18rem 0.6rem;
        font-size: 0.8rem;
        margin: 0.15rem 0.25rem 0.15rem 0;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.25rem;
    }
</style>
"""

SAMPLE_F1_PROMPTS: List[Dict[str, str]] = [
    {
        "tier": "Simple (Rules & Classification)",
        "question": "Classify and explain DRS activation rules and when DRS is disabled during a race.",
    },
    {
        "tier": "SQL Stats (1950–2025)",
        "question": "What is the average position gain across drivers in fact_session_results from 1950 to 2025?",
    },
    {
        "tier": "Graph Lineage (1950–2025)",
        "question": "Show multi-hop Driver, Constructor, Race, Circuit, and Season relationships around Silverstone.",
    },
    {
        "tier": "ML Prediction",
        "question": "Predict podium probability, DNF risk, points scored, and position gain for a Silverstone contender.",
    },
    {
        "tier": "Complex Hybrid (1950–2025)",
        "question": "Predict P3 likelihood and expected position gain at Silverstone considering historical Gold SQL trends (1950-2025), 2-hop Silverstone graph connections, tire strategy, DRS rules, and parallel ML outputs.",
    },
]

DEFAULT_QUERY = SAMPLE_F1_PROMPTS[-1]["question"]


def _extract_highlighted_answer(raw_answer: str, query_text: str = "") -> str:
    """Return only a concise, to-the-point answer with a little explanation (no raw dumps/metrics)."""
    text = str(raw_answer or "").strip()
    if not text:
        return "No answer returned."

    strip_patterns = [
        r"\n+here are the relevant graph subgraphs:.*",
        r"\n+\[graphml_fallback[^\n]*(\n+.*)?",
        r"\n+note that this information is based on historical data.*",
        r"\n+(?:latency|turn latency|rerank_score|grader_verdict|intent_confidence)[:\s].*",
    ]
    for pat in strip_patterns:
        text = re.sub(pat, "", text, flags=re.DOTALL | re.IGNORECASE).strip()

    q_clean = re.sub(r"\s+", " ", str(query_text or "").strip()).lower()
    lines = text.splitlines()
    if lines and q_clean and re.sub(r"\s+", " ", lines[0].strip()).lower() == q_clean:
        lines = lines[1:]
    text = "\n".join(lines).strip()

    paragraphs = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    filtered_paras = [
        p
        for p in paragraphs
        if not re.match(r"^\[?(?:graphml_fallback|neo4j|duckdb|chroma|rerank_score)", p, flags=re.IGNORECASE)
    ]
    concise = "\n\n".join((filtered_paras or paragraphs)[:2]).strip()
    return concise or "No concise answer available."


def _render_highlighted_answer_box(answer_text: str, target_slot: Any = None) -> None:
    escaped = html.escape(answer_text).replace("\n\n", "<br><br>").replace("\n", "<br>")
    markup = (
        f'<div class="answer-highlight-box">'
        f'<div class="answer-badge">Concise Answer &amp; Brief Explanation</div>'
        f'<div>{escaped}</div>'
        f'</div>'
    )
    if target_slot is not None:
        target_slot.markdown(markup, unsafe_allow_html=True)
    else:
        st.markdown(markup, unsafe_allow_html=True)


def _build_runner_with_six_models() -> HybridRAGRunner:
    try:
        runner = HybridRAGRunner(config=CONFIG, include_six_ml_models=True)
    except TypeError:
        runner = HybridRAGRunner(config=CONFIG)
        if hasattr(runner, "include_six_ml_models"):
            try:
                runner.include_six_ml_models = True
            except Exception:
                pass
    return runner


@st.cache_resource(show_spinner="Initializing Hybrid RAG runner, stores & models...")
def get_cached_runner(_version: int = APP_BUILD_VERSION) -> HybridRAGRunner:
    return _build_runner_with_six_models().setup()


@st.cache_data(show_spinner=False)
def get_classical_artifacts(_version: int = APP_BUILD_VERSION) -> Dict[str, Any]:
    chunks = load_corpus_chunks(CONFIG.nlp_corpus_dir)
    tfidf = TfidfLexicalRetriever(ngram_range=(1, 2)).fit_chunks(chunks)
    texts, labels = load_labeled_prompts(CONFIG.eval_prompts_path)
    clf_lr = ClassicalIntentClassifier(classifier_type="logreg", ngram_range=(1, 2)).fit(texts, labels)
    clf_svm = ClassicalIntentClassifier(classifier_type="linearsvc", ngram_range=(1, 2)).fit(texts, labels)
    clf_hybrid = HybridIntentClassifier(
        classifier_type="logreg",
        embedding_model_name=CONFIG.embedding_model,
        classical_weight=getattr(CONFIG, "classical_intent_weight", 0.55),
        pretrained_weight=getattr(CONFIG, "pretrained_intent_weight", 0.45),
    ).fit(texts, labels)
    hybrid_eval = compare_classical_vs_hybrid_intent(texts, labels, clf_lr, clf_hybrid)
    nmf_topics = extract_topics([c["text"] for c in chunks], method="nmf", n_topics=3, top_terms=5)
    lda_topics = extract_topics([c["text"] for c in chunks], method="lda", n_topics=3, top_terms=5)
    return {
        "chunks": chunks,
        "tfidf": tfidf,
        "clf_lr": clf_lr,
        "clf_svm": clf_svm,
        "clf_hybrid": clf_hybrid,
        "lr_eval": clf_lr.evaluate(texts, labels, cv_splits=2),
        "svm_eval": clf_svm.evaluate(texts, labels, cv_splits=2),
        "hybrid_eval": hybrid_eval,
        "nmf_topics": nmf_topics,
        "lda_topics": lda_topics,
    }


@st.cache_data(ttl=15.0, show_spinner=False)
def _cached_neo4j_status(_version: int = APP_BUILD_VERSION) -> bool:
    runner = get_cached_runner(_version)
    return bool(runner.graph_store and runner.graph_store.is_available())


def _check_ollama_health(base_url: str, timeout_sec: float = 1.5) -> Tuple[bool, str]:
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        with request.urlopen(url, timeout=timeout_sec) as resp:
            if resp.status == 200:
                payload = json.loads(resp.read().decode("utf-8"))
                models = [m.get("name", "") for m in payload.get("models", []) if m.get("name")]
                return True, f"Online ({', '.join(models[:3]) or 'models ready'})"
            return False, f"HTTP {resp.status}"
    except (error.URLError, TimeoutError, json.JSONDecodeError, Exception) as exc:
        return False, f"Offline / Fallback ({type(exc).__name__})"


def collect_component_health(runner: HybridRAGRunner, art: Dict[str, Any], neo_online: bool) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []

    corpus_n = len(art.get("chunks") or [])
    lr_acc = art.get("lr_eval", {}).get("accuracy", "N/A")
    h_info = art.get("hybrid_eval", {}).get("combined_hybrid") or {}
    h_acc = h_info.get("accuracy", "N/A")
    rows.append({
        "Component": "1. Classical + Pre-Trained Hybrid NLP",
        "Status": "Healthy" if corpus_n > 0 else "Empty Corpus",
        "Details": f"{corpus_n} chunks | Classical Acc={lr_acc} | Hybrid Acc={h_acc}",
    })

    try:
        t0 = time.perf_counter()
        gain_rows = runner.sql_store.position_gain_summary(limit=3) if runner.sql_store else []
        dt_ms = (time.perf_counter() - t0) * 1000.0
        rows.append({
            "Component": "2. DuckDB Gold Star Schema",
            "Status": "Healthy",
            "Details": f"{len(gain_rows)} sample rows in {dt_ms:.1f} ms ({CONFIG.gold_dir.name}/)",
        })
    except Exception as exc:
        rows.append({
            "Component": "2. DuckDB Gold Star Schema",
            "Status": "Error",
            "Details": str(exc),
        })

    has_graphml = bool(runner.graph_store and getattr(runner.graph_store, "fallback_graphml", None))
    graph_status = "Neo4j Bolt Connected" if neo_online else ("GraphML Fallback" if has_graphml else "Offline / Empty Fallback")
    rows.append({
        "Component": "3. Neo4j / GraphML Subgraph Store",
        "Status": graph_status,
        "Details": f"URI={CONFIG.neo4j_uri} | GraphML={has_graphml}",
    })

    try:
        t0 = time.perf_counter()
        vec_hits = runner.vector_store.query_hybrid_rrf("DRS safety car tire strategy", n_results=3) if runner.vector_store else []
        dt_ms = (time.perf_counter() - t0) * 1000.0
        rows.append({
            "Component": "4. ChromaDB + TF-IDF Hybrid RRF",
            "Status": "Healthy" if len(vec_hits) > 0 else "No Hits",
            "Details": f"{len(vec_hits)} RRF hits in {dt_ms:.1f} ms | Embed={CONFIG.embedding_model}",
        })
    except Exception as exc:
        rows.append({
            "Component": "4. ChromaDB + TF-IDF Hybrid RRF",
            "Status": "Error",
            "Details": str(exc),
        })

    ml_ready = runner.ml_engine is not None
    model_cnt = 6 if getattr(runner, "include_six_ml_models", True) else 3
    rows.append({
        "Component": "5. Parallel Multi-Model ML Engine",
        "Status": "Healthy" if ml_ready else "Not Initialized",
        "Details": f"{model_cnt} models/target | Targets={', '.join(CONFIG.ml_targets)}",
    })

    reranker_ready = runner.reranker is not None
    grader_ready = runner.grader is not None
    rows.append({
        "Component": "6. Reranker & Relevance Grader",
        "Status": "Healthy" if (reranker_ready and grader_ready) else "Degraded",
        "Details": f"Reranker={CONFIG.reranker_model.split('/')[-1]} (Top-{CONFIG.rerank_top_k}) | MaxRetries={CONFIG.max_grader_loops}",
    })

    oll_ok, oll_msg = _check_ollama_health(CONFIG.ollama_base_url)
    rows.append({
        "Component": "7. Local Ollama Synthesis",
        "Status": "Online" if oll_ok else "Fallback Mode",
        "Details": f"{oll_msg} | Model={CONFIG.ollama_model}",
    })

    return rows


def extract_supporting_agents(res: Dict[str, Any]) -> List[str]:
    intent = str(res.get("intent", "hybrid"))
    intent_mode = str(res.get("intent_mode", "classical_only"))
    route = str(res.get("classical_route", ""))
    detected_target = str(res.get("detected_target") or "position_gain")
    sql_n = len(res.get("sql_candidates") or [])
    graph_n = len(res.get("graph_candidates") or [])
    vec_n = len(res.get("vector_candidates") or [])
    ml_preds = res.get("ml_predictions") or {}
    ml_n = len(ml_preds)
    first_target_scores = next((v for v in ml_preds.values() if isinstance(v, dict)), {})
    model_n = len(first_target_scores)
    top5_n = len(res.get("reranked_top5") or [])
    retries = int(res.get("retry_count", 0) or 0)

    agents = [f"Hybrid Intent Router ({intent} [{intent_mode}] -> {route or 'default'})"]
    if sql_n > 0 or intent in {"sql_stats", "hybrid"}:
        agents.append(f"SQL Tabular Agent ({sql_n} rows)")
    if graph_n > 0 or intent in {"graph_lineage", "hybrid"}:
        agents.append(f"Graph Lineage Agent ({graph_n} paths)")
    if vec_n > 0 or intent in {"text_rules", "hybrid"}:
        agents.append(f"Hybrid RRF Text Agent ({vec_n} chunks)")
    if ml_n > 0:
        agents.append(f"Parallel ML Agent ({ml_n} targets x {model_n} models | target={detected_target})")
    if top5_n > 0:
        agents.append(f"Cross-Encoder Reranker (Top-{top5_n})")
    agents.append(f"Relevance Grader & Loop Guard ({res.get('grader_verdict', 'N/A')}, retries={retries})")
    agents.append(f"Synthesizer ({res.get('synthesis_mode', 'N/A')})")
    return agents


def summarize_graph_performance(res: Dict[str, Any], neo_online: bool, elapsed_ms: float) -> Dict[str, str]:
    graph_cands = res.get("graph_candidates") or []
    sources = {str(item.get("source", "")) for item in graph_cands if isinstance(item, dict)}
    if "graphml_fallback" in sources:
        mode = "GraphML Fallback"
    elif len(graph_cands) > 0 and neo_online:
        mode = "Neo4j Live Subgraph"
    elif len(graph_cands) == 0 and str(res.get("intent", "")) == "text_rules":
        mode = "Skipped (Rules Intent)"
    else:
        mode = "Neo4j / GraphML"

    scores = [
        float(item.get("rerank_score", item.get("score", 0.0)))
        for item in graph_cands
        if isinstance(item, dict) and (item.get("rerank_score") is not None or item.get("score") is not None)
    ]
    top_score = f"{max(scores):.4f}" if scores else "N/A"
    return {
        "Graph Mode": mode,
        "Subgraph Rows": str(len(graph_cands)),
        "Top Graph Score": top_score,
        "Turn Latency": f"{elapsed_ms:.1f} ms",
    }


def summarize_ml_winner_and_accuracy(
    res: Dict[str, Any],
    art: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str, List[Dict[str, Any]]]:
    ml_f1_metrics: Dict[str, Any] = res.get("ml_f1_metrics") or {}
    ml_preds: Dict[str, Any] = res.get("ml_predictions") or {}
    if not ml_f1_metrics and not ml_preds:
        return (
            "Pending ML Engine",
            "No ML scores returned",
            [],
        )

    detected_target = str(res.get("detected_target") or "")
    target_rows: List[Dict[str, Any]] = []

    if isinstance(ml_f1_metrics, dict) and ml_f1_metrics:
        model_f1_totals: Dict[str, List[float]] = {}
        model_acc_totals: Dict[str, List[float]] = {}
        model_q_totals: Dict[str, List[float]] = {}

        for target, per_model in ml_f1_metrics.items():
            if not isinstance(per_model, dict) or not per_model:
                continue
            best_m: Optional[str] = None
            best_tuple: Tuple[float, float, float, float] = (-1.0, -1.0, -1.0, -1.0)
            best_stats: Dict[str, float] = {}

            for model_name, stats in per_model.items():
                if not isinstance(stats, dict):
                    continue
                f1_v = float(stats.get("f1", 0.0))
                p_v = float(stats.get("precision", 0.0))
                r_v = float(stats.get("recall", 0.0))
                a_v = float(stats.get("accuracy", 0.0))
                q_v = float(stats.get("query_prediction", 0.0))

                m_key = str(model_name)
                model_f1_totals.setdefault(m_key, []).append(f1_v)
                model_acc_totals.setdefault(m_key, []).append(a_v)
                model_q_totals.setdefault(m_key, []).append(q_v)

                cand_tuple = (f1_v, a_v, p_v, r_v)
                if best_m is None or cand_tuple > best_tuple:
                    best_m = m_key
                    best_tuple = cand_tuple
                    best_stats = {"f1": f1_v, "precision": p_v, "recall": r_v, "accuracy": a_v, "query_prediction": q_v}

            if best_m is not None:
                target_rows.append({
                    "Target": target,
                    "Winner Model": best_m,
                    "F1": round(best_stats["f1"], 4),
                    "Precision": round(best_stats["precision"], 4),
                    "Recall": round(best_stats["recall"], 4),
                    "Accuracy": round(best_stats["accuracy"], 4),
                    "X_query": round(best_stats["query_prediction"], 4),
                    "Winner Score": round(best_stats["f1"], 4),
                })

        if model_f1_totals:
            overall_winner = max(
                model_f1_totals.keys(),
                key=lambda m: (
                    float(np.mean(model_f1_totals[m])),
                    float(np.mean(model_acc_totals.get(m, [0.0]))),
                ),
            )
            winner_mean_f1 = float(np.mean(model_f1_totals[overall_winner]))
            winner_mean_acc = float(np.mean(model_acc_totals.get(overall_winner, [0.0])))
            winner_mean_q = float(np.mean(model_q_totals.get(overall_winner, [0.0])))

            target_row = next((r for r in target_rows if r["Target"] == detected_target), None)
            if target_row:
                winner_label = f"{target_row['Winner Model']} ({detected_target})"
                metric_primary = (
                    f"{detected_target} F1: {target_row['F1']:.4f} | Acc: {target_row['Accuracy']:.4f} | "
                    f"X_query: {target_row['X_query']:.4f}"
                )
            else:
                winner_label = overall_winner
                metric_primary = f"Mean F1: {winner_mean_f1:.4f} | Mean Acc: {winner_mean_acc:.4f}"

            acc_str = f"{metric_primary} | Overall F1: {winner_mean_f1:.4f} | X_query Mean: {winner_mean_q:.4f}"
            return (winner_label, acc_str, target_rows)

    model_totals: Dict[str, List[float]] = {}
    for target, scores in ml_preds.items():
        if not isinstance(scores, dict) or not scores:
            continue
        numeric_scores: Dict[str, float] = {}
        for model_name, val in scores.items():
            if isinstance(val, (int, float)):
                fval = float(val)
                numeric_scores[str(model_name)] = fval
                model_totals.setdefault(str(model_name), []).append(fval)
            elif isinstance(val, (list, tuple)) and len(val) > 0:
                try:
                    fval = float(np.mean([float(x) for x in val]))
                    numeric_scores[str(model_name)] = fval
                    model_totals.setdefault(str(model_name), []).append(fval)
                except Exception:
                    pass
        if numeric_scores:
            best_model, best_val = max(numeric_scores.items(), key=lambda kv: kv[1])
            target_rows.append({
                "Target": target,
                "Winner Model": best_model,
                "X_query": round(best_val, 4),
                "Winner Score": round(best_val, 4),
            })

    if not model_totals:
        return ("Parallel ML Engine", "See ML table", target_rows)

    avg_by_model = {m: float(sum(vals) / len(vals)) for m, vals in model_totals.items() if vals}
    overall_winner, winner_mean = max(avg_by_model.items(), key=lambda kv: kv[1])
    target_row = next((r for r in target_rows if r["Target"] == detected_target), None)
    winner_label = f"{target_row['Winner Model']} ({detected_target})" if target_row else overall_winner
    metric_primary = f"X_query: {target_row['Winner Score']:.4f}" if target_row else f"Mean X_query: {winner_mean:.4f}"
    intent_acc = art.get("lr_eval", {}).get("accuracy") if art else None
    acc_str = f"{metric_primary} | Overall Mean: {winner_mean:.4f}"
    if intent_acc is not None:
        acc_str += f" | Router Acc: {float(intent_acc):.2f}"
    return (winner_label, acc_str, target_rows)


def _load_eval_cases() -> List[Dict[str, Any]]:
    kw_map = {
        "sql_stats": ["position_gain", "avg_position_gain", "sql"],
        "graph_lineage": ["graph", "silverstone", "hamilton", "circuit"],
        "text_rules": ["drs", "track limits", "penalty", "safety car", "tire"],
        "ml_prediction": ["podium", "position_gain", "ml", "random_forest"],
        "hybrid": ["silverstone", "tire", "drs", "position_gain", "podium"],
    }
    cases: List[Dict[str, Any]] = []
    if CONFIG.eval_prompts_path.exists():
        for line in CONFIG.eval_prompts_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                cases.append({**row, "expected_keywords": kw_map.get(row.get("intent", ""), [])})
    return cases


def _render_pipeline_trace(res: Dict[str, Any], elapsed_ms: float) -> None:
    sql_n = len(res.get("sql_candidates") or [])
    graph_n = len(res.get("graph_candidates") or [])
    vec_n = len(res.get("vector_candidates") or [])
    ml_n = len(res.get("ml_predictions") or {})
    top5_n = len(res.get("reranked_top5") or [])
    detected_target = str(res.get("detected_target") or "position_gain")
    verdict = str(res.get("grader_verdict", "N/A"))
    synth = str(res.get("synthesis_mode", "N/A")).replace("deterministic_fallback", "local_fallback")
    i_mode = str(res.get("intent_mode", "classical_only"))

    stages = [
        ("1. Hybrid Intent", f"{res.get('intent', 'N/A')} ({float(res.get('intent_confidence', 0.0)):.2f}) [{i_mode[:8]}]"),
        ("2. Multi-Store & ML", f"SQL:{sql_n} G:{graph_n} V:{vec_n} ML:{ml_n} [{detected_target}]"),
        ("3. Reranker", f"Top-{top5_n} bge-v2-m3"),
        ("4. Grader Loop", f"{verdict} (retry {res.get('retry_count', 0)})"),
        ("5. Synthesis & Time", f"{synth} | {elapsed_ms:.0f}ms"),
    ]
    cols = st.columns(len(stages))
    for col, (label, val) in zip(cols, stages):
        col.markdown(
            f'<div class="stage-card"><div class="stage-label">{label}</div>'
            f'<div class="stage-value" title="{val}">{val}</div></div>',
            unsafe_allow_html=True,
        )


def _render_topics_grid(topics: List[Dict[str, Any]], title_prefix: str) -> None:
    for t in topics:
        terms_html = "".join(
            f'<span class="topic-pill">{term} ({w:.2f})</span>'
            for term, w in zip(t.get("top_terms", []), t.get("top_weights", []))
        )
        st.markdown(f"**{title_prefix} #{t.get('topic_id', 0) + 1}:** {terms_html}", unsafe_allow_html=True)


def _execute_query_safely(
    runner: HybridRAGRunner,
    prompt: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> Tuple[Dict[str, Any], float]:
    t0 = time.perf_counter()
    try:
        try:
            out = runner.run_query(prompt, chat_history=chat_history or [])
        except TypeError:
            out = runner.run_query(prompt)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return dict(out), elapsed_ms
    except GraphRecursionError as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "query": prompt,
            "intent": "hybrid",
            "intent_confidence": 0.0,
            "intent_mode": "error_guard",
            "grader_verdict": "RECURSION_GUARD",
            "grader_critique": f"Graph recursion limit hit: {exc}",
            "retry_count": getattr(CONFIG, "max_grader_loops", 2),
            "synthesis_mode": "error_guard",
            "final_answer": f"LangGraph hit the recursion limit before completion: {exc}",
            "sql_candidates": [],
            "graph_candidates": [],
            "vector_candidates": [],
            "ml_predictions": {},
            "ml_f1_metrics": {},
            "reranked_top5": [],
            "stage_timings_ms": {},
        }, elapsed_ms


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-title">F1 Unified Multi-Agentic &amp; Hybrid NLP Workbench</div>
            <p class="hero-sub">
                Combined Classical NLP &amp; Pre-Trained Hybrid Routing &bull; DuckDB Gold Star Schema (1950–2025) &bull;
                Neo4j/GraphML Subgraphs &bull; Chroma + TF-IDF RRF &bull; Parallel ML (6 Models: F1 &amp; X_query) &bull;
                <code>BAAI/bge-reranker-v2-m3</code> &amp; Relevance Grader
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    runner = get_cached_runner(APP_BUILD_VERSION)
    art = get_classical_artifacts(APP_BUILD_VERSION)
    neo_online = _cached_neo4j_status(APP_BUILD_VERSION)
    health_rows = collect_component_health(runner, art, neo_online=neo_online)

    with st.sidebar:
        st.markdown("### Runtime & Stores")
        st.caption(f"Gold Tables: `{CONFIG.gold_dir.name}/` (1950–2025)")
        st.caption(f"NLP Corpus: `{CONFIG.nlp_corpus_dir.name}/`")
        st.caption(f"Intent Mode: `{getattr(CONFIG, 'hybrid_intent_mode', 'combined')}`")
        st.caption(f"Reranker: `{CONFIG.reranker_model.split('/')[-1]}` (Top-{CONFIG.rerank_top_k})")
        st.caption(f"Ollama: `{CONFIG.ollama_model}` @ `{CONFIG.ollama_base_url}`")
        if neo_online:
            st.success("Neo4j: Connected", icon="🟢")
        else:
            st.warning("Neo4j: GraphML / Offline Fallback", icon="🟡")

        st.markdown("#### Component Status")
        for r in health_rows:
            badge_icon = "✅" if r["Status"] in {"Healthy", "Online", "Neo4j Bolt Connected"} else "⚠️"
            st.caption(f"{badge_icon} **{r['Component'].split('. ', 1)[-1]}**: `{r['Status']}`")

        c_btn1, c_btn2 = st.columns(2)
        with c_btn1:
            if st.button("Reset Cache", use_container_width=True):
                st.cache_resource.clear()
                st.cache_data.clear()
                st.rerun()
        with c_btn2:
            if st.button("Clear Chat", use_container_width=True):
                st.session_state["chat_history"] = []
                st.session_state.pop("last_rag_result", None)
                st.rerun()

        with st.expander("Sample F1 Prompts (Optional)", expanded=False):
            sample_labels = [f"{item['tier']}" for item in SAMPLE_F1_PROMPTS]
            selected_idx = st.selectbox(
                "Pick a reference prompt",
                options=list(range(len(SAMPLE_F1_PROMPTS))),
                format_func=lambda idx: sample_labels[idx],
            )
            st.caption(SAMPLE_F1_PROMPTS[selected_idx]["question"])
            if st.button("Insert Into Question Box", use_container_width=True):
                st.session_state["query_input"] = SAMPLE_F1_PROMPTS[selected_idx]["question"]
                st.rerun()

    if "query_input" not in st.session_state:
        st.session_state["query_input"] = DEFAULT_QUERY

    with st.container():
        q_col, btn_col = st.columns([5, 1], vertical_alignment="bottom")
        with q_col:
            query = st.text_area(
                "Ask a Formula 1 question or follow-up (1950–2025): rules, SQL stats, graph lineage, ML predictions, or hybrid strategy",
                key="query_input",
                height=78,
            )
        with btn_col:
            run_btn = st.button("Run Pipeline", type="primary", use_container_width=True)

    tab_orch, tab_health, tab_classical, tab_eval = st.tabs([
        "Orchestration & Response",
        "Component Health Monitor",
        "Classical NLP & Topics",
        "Ablation & Error Analysis",
    ])

    with tab_orch:
        is_initial_run = "last_rag_result" not in st.session_state
        should_stream = run_btn and hasattr(runner, "stream_synthesis")

        if run_btn or is_initial_run:
            with st.spinner("Retrieving multi-store evidence, running 6 ML models, reranking & grading..."):
                history_snapshot = list(st.session_state["chat_history"])
                res_obj, elapsed_ms = _execute_query_safely(runner, query, chat_history=history_snapshot)
                res_obj["chat_history"] = history_snapshot
                st.session_state["last_rag_result"] = res_obj
                st.session_state["last_rag_elapsed_ms"] = elapsed_ms

                if not should_stream:
                    clean_ans = _extract_highlighted_answer(res_obj.get("final_answer", ""), query_text=query)
                    if clean_ans:
                        st.session_state["chat_history"].append({"role": "user", "content": query})
                        st.session_state["chat_history"].append({"role": "assistant", "content": clean_ans})

        res: Dict[str, Any] = st.session_state["last_rag_result"]
        elapsed_ms: float = float(st.session_state.get("last_rag_elapsed_ms", 0.0))

        _render_pipeline_trace(res, elapsed_ms)

        st.markdown("")
        ans_col, meta_col = st.columns([3, 2], gap="medium")

        with ans_col:
            st.markdown("#### Assistant Response")
            answer_slot = st.empty()
            if should_stream:
                t_stream0 = time.perf_counter()
                token_gen, synth_label = runner.stream_synthesis(res)
                accumulated = ""
                for token in token_gen:
                    accumulated += token
                    _render_highlighted_answer_box(
                        _extract_highlighted_answer(accumulated, query_text=query),
                        target_slot=answer_slot,
                    )
                stream_ms = (time.perf_counter() - t_stream0) * 1000.0
                concise_text = _extract_highlighted_answer(accumulated, query_text=query)
                res["final_answer"] = concise_text
                res["synthesis_mode"] = synth_label
                st.session_state["last_rag_elapsed_ms"] = elapsed_ms + stream_ms
                _render_highlighted_answer_box(concise_text, target_slot=answer_slot)
                if concise_text:
                    st.session_state["chat_history"].append({"role": "user", "content": query})
                    st.session_state["chat_history"].append({"role": "assistant", "content": concise_text})
            else:
                concise_ans = _extract_highlighted_answer(str(res.get("final_answer", "")), query_text=query)
                _render_highlighted_answer_box(concise_ans, target_slot=answer_slot)

            turns_n = len(st.session_state["chat_history"]) // 2
            if turns_n > 0:
                with st.expander(f"Conversation Memory ({turns_n} turn{'s' if turns_n != 1 else ''})", expanded=False):
                    for turn in st.session_state["chat_history"][-8:]:
                        role_label = "user" if turn.get("role") == "user" else "assistant"
                        with st.chat_message(role_label):
                            st.markdown(turn.get("content", ""))

        with meta_col:
            st.markdown("#### Grader & Routing Telemetry")
            m1, m2 = st.columns(2)
            m1.metric("Intent", str(res.get("intent", "N/A")))
            m2.metric("Confidence", f"{float(res.get('intent_confidence', 0.0)):.3f}")
            m3, m4 = st.columns(2)
            m3.metric("Grader", str(res.get("grader_verdict", "N/A")))
            m4.metric("Retries", f"{res.get('retry_count', 0)} / {CONFIG.max_grader_loops}")

            st.caption(f"**Intent Mode:** `{res.get('intent_mode') or 'classical_only'}`")
            st.caption(f"**Auto Target:** `{res.get('detected_target') or 'position_gain'}`")
            st.caption(f"**Critique:** {res.get('grader_critique', 'N/A')}")
            if res.get("rewritten_query") and res.get("rewritten_query") != res.get("query"):
                st.caption(f"**Rewritten Query:** {res.get('rewritten_query')}")
            timings = res.get("stage_timings_ms") or {}
            if isinstance(timings, dict) and timings:
                timing_str = " | ".join(f"{k}={v:.1f}ms" for k, v in timings.items())
                st.caption(f"**Stage Latency:** `{timing_str}`")

        st.markdown("")
        st.markdown("#### Question Execution Breakdown: Supporting Agents, Graph, Winner ML (F1) & Accuracy")
        agents_list = extract_supporting_agents(res)
        graph_perf = summarize_graph_performance(res, neo_online=neo_online, elapsed_ms=elapsed_ms)
        winner_model, ml_acc_summary, target_breakdown = summarize_ml_winner_and_accuracy(res, art=art)

        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Supporting Agents", f"{len(agents_list)} active")
        b2.metric("Graph Rows / Turn", f"{graph_perf['Subgraph Rows']} rows ({graph_perf['Turn Latency']})")
        b3.metric("Winner ML Model (F1)", winner_model)
        b4.metric("F1 / Accuracy / X_query", ml_acc_summary.split("|")[0].strip())

        with st.expander("Supporting Agents, Graph Store Metrics & ML F1 Leaderboard", expanded=False):
            d1, d2, d3 = st.columns(3)
            with d1:
                st.markdown("**Supporting Agents & Stages**")
                for ag in agents_list:
                    st.markdown(f"- {ag}")
            with d2:
                st.markdown("**Graph Store Performance**")
                for k, v in graph_perf.items():
                    st.markdown(f"- **{k}:** `{v}`")
            with d3:
                st.markdown("**ML Model Winner & Metrics**")
                st.markdown(f"- **Winner Model:** `{winner_model}`")
                st.markdown(f"- **Summary:** `{ml_acc_summary}`")
                if target_breakdown:
                    cols_to_show = [
                        c
                        for c in ["Target", "Winner Model", "F1", "Precision", "Recall", "Accuracy", "X_query"]
                        if c in target_breakdown[0]
                    ]
                    st.dataframe(
                        pd.DataFrame(target_breakdown)[cols_to_show],
                        use_container_width=True,
                        hide_index=True,
                    )

        ml_f1_metrics = res.get("ml_f1_metrics") or {}
        if isinstance(ml_f1_metrics, dict) and ml_f1_metrics:
            st.markdown("#### Parallel ML Held-Out F1, Precision, Recall, Accuracy & X_query")
            flat_rows: List[Dict[str, Any]] = []
            for tgt, m_map in ml_f1_metrics.items():
                if not isinstance(m_map, dict):
                    continue
                for m_name, vals in m_map.items():
                    if isinstance(vals, dict):
                        flat_rows.append({
                            "Target": tgt,
                            "Model": m_name,
                            "F1": vals.get("f1"),
                            "Precision": vals.get("precision"),
                            "Recall": vals.get("recall"),
                            "Accuracy": vals.get("accuracy"),
                            "X_query": vals.get("query_prediction"),
                        })
            if flat_rows:
                st.dataframe(pd.DataFrame(flat_rows), use_container_width=True, hide_index=True)

        ml_preds = res.get("ml_predictions") or {}
        if ml_preds:
            st.markdown("#### Parallel ML X_query Predictions Matrix")
            ml_df = pd.DataFrame.from_dict(ml_preds, orient="index")
            st.dataframe(ml_df, use_container_width=True)

        st.markdown("#### Top-5 Reranked Evidence")
        top5 = res.get("reranked_top5") or []
        if top5:
            ev_df = pd.DataFrame([
                {
                    "Rank": item.get("rerank_rank"),
                    "Score": round(float(item.get("rerank_score", 0.0)), 4),
                    "Source": item.get("source"),
                    "ID": item.get("id"),
                    "Evidence Snippet": item.get("text"),
                }
                for item in top5
            ])
            st.dataframe(
                ev_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Score": st.column_config.NumberColumn("Score", format="%.4f"),
                },
            )

        with st.expander("Inspect Raw Store Candidates (SQL, Graph, Vector RRF)"):
            s_tab, g_tab, v_tab = st.tabs(["DuckDB SQL", "Neo4j / GraphML", "Chroma + TF-IDF RRF"])
            with s_tab:
                st.dataframe(pd.DataFrame(res.get("sql_candidates") or []), use_container_width=True, hide_index=True)
            with g_tab:
                st.dataframe(pd.DataFrame(res.get("graph_candidates") or []), use_container_width=True, hide_index=True)
            with v_tab:
                st.dataframe(pd.DataFrame(res.get("vector_candidates") or []), use_container_width=True, hide_index=True)

    with tab_health:
        st.markdown("#### Architecture Component Health Check")
        st.caption("Monitors whether every layer of the unified multi-agent, multi-store, and multi-model RAG stack is live and responding.")
        if st.button("Refresh Component Health", type="primary"):
            st.cache_resource.clear()
            st.cache_data.clear()
            st.rerun()

        st.dataframe(pd.DataFrame(health_rows), use_container_width=True, hide_index=True)

    with tab_classical:
        st.markdown("#### Intent Classification (TF-IDF 1–2 N-grams vs. Combined Classical + Pre-Trained Hybrid)")

        h_eval = art.get("hybrid_eval") or {}
        c_only = h_eval.get("classical_only") or {}
        h_comb = h_eval.get("combined_hybrid") or {}
        if h_comb:
            st.caption(
                f"Classical-Only Acc: `{c_only.get('accuracy', 0.0):.4f}` (F1 `{c_only.get('macro_f1', 0.0):.4f}`) vs. "
                f"Combined Hybrid Acc: `{h_comb.get('accuracy', 0.0):.4f}` (F1 `{h_comb.get('macro_f1', 0.0):.4f}`) | "
                f"Backend: `{art['clf_hybrid']._encoder_backend}`"
            )

        c1, c2 = st.columns(2, gap="medium")
        lr_pred = art["clf_lr"].predict_with_confidence([query])[0]
        svm_pred = art["clf_svm"].predict_with_confidence([query])[0]
        hyb_pred = art["clf_hybrid"].predict_with_confidence([query])[0]

        with c1:
            st.markdown("**LogisticRegression (Classical)**")
            st.write(f"Predicted: **`{lr_pred['intent']}`** (confidence: `{lr_pred['confidence']:.3f}`)")
            if "probs" in lr_pred:
                prob_df = pd.DataFrame(
                    [{"Intent": k, "Probability": v} for k, v in lr_pred["probs"].items()]
                ).sort_values("Probability", ascending=False)
                st.bar_chart(prob_df.set_index("Intent"), height=170)
            st.caption(
                f"Train Acc: {art['lr_eval']['accuracy']:.2f} | Macro-F1: {art['lr_eval']['macro_f1']:.2f} | "
                f"CV F1: {art['lr_eval']['cv_macro_f1']}"
            )

        with c2:
            st.markdown("**LinearSVC (Classical) & Combined Hybrid**")
            st.write(f"LinearSVC: **`{svm_pred['intent']}`** (conf: `{svm_pred['confidence']:.3f}`)")
            st.write(
                f"Combined Hybrid: **`{hyb_pred['intent']}`** (conf: `{hyb_pred['confidence']:.3f}`, "
                f"classical=`{hyb_pred.get('classical_top_intent')}`, semantic=`{hyb_pred.get('pretrained_top_intent')}`)"
            )
            st.metric("LinearSVC Margin", f"{svm_pred.get('raw_margin', 0.0):.4f}")
            st.caption(
                f"SVM Train Acc: {art['svm_eval']['accuracy']:.2f} | Macro-F1: {art['svm_eval']['macro_f1']:.2f}"
            )
            with st.expander("Confusion Matrix (LinearSVC)"):
                cm_df = pd.DataFrame(
                    art["svm_eval"]["confusion_matrix"],
                    index=art["svm_eval"]["labels"],
                    columns=art["svm_eval"]["labels"],
                )
                st.dataframe(cm_df, use_container_width=True)

        st.divider()
        st.markdown("#### TF-IDF + N-gram Lexical Matches")
        lex_hits = art["tfidf"].retrieve(query, top_k=5)
        if lex_hits:
            st.dataframe(
                pd.DataFrame(lex_hits)[["rank", "score", "chunk_id", "source_type", "text"]],
                use_container_width=True,
                hide_index=True,
            )

        st.divider()
        st.markdown("#### Corpus Topic Modeling (NMF & LDA)")
        t1, t2 = st.columns(2, gap="medium")
        with t1:
            st.markdown("**NMF Topics**")
            _render_topics_grid(art["nmf_topics"], "NMF Topic")
        with t2:
            st.markdown("**LDA Topics**")
            _render_topics_grid(art["lda_topics"], "LDA Topic")

    with tab_eval:
        st.markdown("#### TF-IDF Lexical Baseline vs. Hybrid Reranked RAG & ML F1")
        run_eval_btn = st.button("Run Benchmark Suite", type="primary")
        if run_eval_btn:
            cases = _load_eval_cases()
            with st.spinner(f"Evaluating {len(cases)} benchmark prompts..."):
                try:
                    st.session_state["ablation_out"] = run_ablation_suite(cases, runner)
                except GraphRecursionError as exc:
                    st.error(f"Benchmark hit LangGraph recursion limit: {exc}")

        if "ablation_out" in st.session_state:
            ab = st.session_state["ablation_out"]
            s = ab["summary"]

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Queries", s["total_queries"])
            k2.metric("TF-IDF Hit Rate", f"{s['tfidf_baseline_hit_rate']:.2f}")
            k3.metric("Hybrid Hit Rate", f"{s['hybrid_reranked_hit_rate']:.2f}")
            k4.metric("Intent Accuracy", f"{s['intent_accuracy']:.2f}")
            k5.metric("Grader Pass Rate", f"{s['grader_pass_rate']:.2f}")

            if s.get("avg_stage_timings_ms"):
                st.caption(
                    "Avg Stage Latency (ms): "
                    + " | ".join(f"{k}={v:.1f}ms" for k, v in s["avg_stage_timings_ms"].items())
                )

            chart_df = pd.DataFrame({
                "Score": [
                    s["tfidf_baseline_hit_rate"],
                    s["hybrid_reranked_hit_rate"],
                    s["intent_accuracy"],
                    s["grader_pass_rate"],
                ]
            }, index=["TF-IDF Baseline", "Hybrid Reranked", "Intent Accuracy", "Grader Pass"])
            st.bar_chart(chart_df, height=200)

            st.dataframe(pd.DataFrame(ab["records"]), use_container_width=True, hide_index=True)

            st.markdown("#### Error & Edge-Case Log")
            if ab["error_cases"]:
                st.dataframe(pd.DataFrame(ab["error_cases"]), use_container_width=True, hide_index=True)
            else:
                st.success("No failed queries or intent mismatches recorded on the current prompt suite.")


if __name__ == "__main__":
    main()