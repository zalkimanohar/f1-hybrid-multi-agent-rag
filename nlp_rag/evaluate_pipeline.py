"""Evaluation and ablation harness for TF-IDF lexical retrieval vs. Hybrid GraphRAG + 6-model ML,
including Classical vs. Combined Classical + Pre-Trained intent comparisons and stage timings.
"""
from __future__ import annotations

import time
from typing import Any, Callable, Dict, Iterable, List, Optional

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def compare_classical_vs_hybrid_intent(
    texts: List[str],
    true_labels: List[str],
    classical_clf: Any,
    hybrid_clf: Optional[Any] = None,
) -> Dict[str, Any]:
    """Compare Classical-only vs. Combined Classical + Pre-Trained intent accuracy and macro-F1."""
    if not texts or not true_labels or classical_clf is None:
        return {
            "sample_count": len(texts or []),
            "classical_only": {"accuracy": 0.0, "macro_f1": 0.0},
            "combined_hybrid": None,
        }

    c_preds = [str(p) for p in classical_clf.predict(texts)]
    c_acc = round(float(accuracy_score(true_labels, c_preds)), 4)
    c_f1 = round(float(f1_score(true_labels, c_preds, average="macro", zero_division=0)), 4)

    hybrid_summary: Optional[Dict[str, Any]] = None
    if hybrid_clf is not None and hasattr(hybrid_clf, "predict"):
        h_preds = [str(p) for p in hybrid_clf.predict(texts)]
        h_acc = round(float(accuracy_score(true_labels, h_preds)), 4)
        h_f1 = round(float(f1_score(true_labels, h_preds, average="macro", zero_division=0)), 4)
        hybrid_summary = {
            "accuracy": h_acc,
            "macro_f1": h_f1,
            "accuracy_delta": round(h_acc - c_acc, 4),
            "macro_f1_delta": round(h_f1 - c_f1, 4),
        }

    return {
        "sample_count": len(texts),
        "classical_only": {"accuracy": c_acc, "macro_f1": c_f1},
        "combined_hybrid": hybrid_summary,
    }


def _summarize_ml_from_state(state: Dict[str, Any]) -> Dict[str, Any]:
    """Extract F1 winner, Precision, Recall, Accuracy, and X_query score from orchestrator state."""
    f1_metrics = state.get("ml_f1_metrics") or {}
    predictions = state.get("ml_predictions") or {}
    leaderboard = state.get("ml_leaderboard") or {}
    detected_target = state.get("detected_ml_target") or state.get("detected_target")

    winner_model = str(leaderboard.get("winner_model", "none"))
    winner_f1: Optional[float] = None
    winner_precision: Optional[float] = None
    winner_recall: Optional[float] = None
    winner_accuracy: Optional[float] = None
    winner_query_pred: Optional[float] = None

    if isinstance(f1_metrics, dict) and f1_metrics:
        per_model_f1: Dict[str, List[float]] = {}
        per_model_prec: Dict[str, List[float]] = {}
        per_model_rec: Dict[str, List[float]] = {}
        per_model_acc: Dict[str, List[float]] = {}
        per_model_q: Dict[str, List[float]] = {}

        for _target, m_map in f1_metrics.items():
            if not isinstance(m_map, dict):
                continue
            for m_name, vals in m_map.items():
                if not isinstance(vals, dict):
                    continue
                per_model_f1.setdefault(m_name, []).append(float(vals.get("f1", 0.0)))
                per_model_prec.setdefault(m_name, []).append(float(vals.get("precision", 0.0)))
                per_model_rec.setdefault(m_name, []).append(float(vals.get("recall", 0.0)))
                per_model_acc.setdefault(m_name, []).append(float(vals.get("accuracy", 0.0)))
                per_model_q.setdefault(m_name, []).append(float(vals.get("query_prediction", 0.0)))

        if per_model_f1:
            target_map = (
                f1_metrics.get(detected_target)
                if detected_target and isinstance(f1_metrics.get(detected_target), dict)
                else None
            )
            if target_map:
                winner_model, w_row = max(
                    target_map.items(),
                    key=lambda kv: (
                        float(kv[1].get("f1", 0.0)),
                        float(kv[1].get("accuracy", 0.0)),
                        float(kv[1].get("precision", 0.0)),
                        float(kv[1].get("recall", 0.0)),
                    ),
                )
                winner_f1 = round(float(w_row.get("f1", 0.0)), 4)
                winner_precision = round(float(w_row.get("precision", 0.0)), 4)
                winner_recall = round(float(w_row.get("recall", 0.0)), 4)
                winner_accuracy = round(float(w_row.get("accuracy", 0.0)), 4)
                winner_query_pred = round(float(w_row.get("query_prediction", 0.0)), 4)
            else:
                winner_model = max(
                    per_model_f1.keys(),
                    key=lambda m: (
                        float(np.mean(per_model_f1[m])),
                        float(np.mean(per_model_acc.get(m, [0.0]))),
                        float(np.mean(per_model_prec.get(m, [0.0]))),
                    ),
                )
                winner_f1 = round(float(np.mean(per_model_f1[winner_model])), 4)
                winner_precision = round(float(np.mean(per_model_prec.get(winner_model, [0.0]))), 4)
                winner_recall = round(float(np.mean(per_model_rec.get(winner_model, [0.0]))), 4)
                winner_accuracy = round(float(np.mean(per_model_acc.get(winner_model, [0.0]))), 4)
                winner_query_pred = round(float(np.mean(per_model_q.get(winner_model, [0.0]))), 4)

    if winner_query_pred is None and isinstance(predictions, dict) and predictions:
        q_vals: List[float] = []
        for _t, t_map in predictions.items():
            if not isinstance(t_map, dict):
                continue
            if winner_model in t_map and isinstance(t_map[winner_model], (int, float)):
                q_vals.append(float(t_map[winner_model]))
            else:
                q_vals.extend(float(v) for v in t_map.values() if isinstance(v, (int, float)))
        if q_vals:
            winner_query_pred = round(float(np.mean(q_vals)), 4)

    return {
        "ml_winner_model": winner_model,
        "ml_winner_f1": winner_f1,
        "ml_winner_precision": winner_precision,
        "ml_winner_recall": winner_recall,
        "ml_winner_accuracy": winner_accuracy,
        "ml_query_prediction": winner_query_pred,
    }


def run_ablation_suite(
    eval_cases: Iterable[Dict[str, Any]],
    runner: Any,
    tfidf_retriever: Optional[Any] = None,
    query_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run benchmark cases through lexical baseline and HybridRAGRunner, returning summary + records."""
    records: List[Dict[str, Any]] = []
    error_cases: List[Dict[str, Any]] = []
    stage_buckets: Dict[str, List[float]] = {}

    tfidf_hits = 0
    hybrid_hits = 0
    grader_passes = 0
    intent_matches = 0
    total = 0

    for case in eval_cases:
        total += 1
        query = str(case.get("query", "")).strip()
        expected_intent = str(case.get("intent") or case.get("expected_intent") or "").strip()
        expected_keywords = [str(kw).lower() for kw in (case.get("expected_keywords") or [])]

        t0 = time.perf_counter()
        try:
            state = query_fn(query) if query_fn is not None else runner.run_query(query)
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            err_item = {
                "query": query,
                "expected_intent": expected_intent,
                "error": str(exc),
                "elapsed_ms": elapsed_ms,
            }
            error_cases.append(err_item)
            records.append(
                {
                    "query": query,
                    "expected_intent": expected_intent,
                    "predicted_intent": "error",
                    "intent_mode": "error",
                    "intent_match": False,
                    "tfidf_hit": False,
                    "hybrid_hit": False,
                    "grader_verdict": "NO",
                    "grader_mode": "error",
                    "synthesis_mode": "error",
                    "retries": 0,
                    "ml_winner_model": "none",
                    "ml_winner_f1": None,
                    "ml_winner_precision": None,
                    "ml_winner_recall": None,
                    "ml_winner_accuracy": None,
                    "ml_query_prediction": None,
                    "elapsed_ms": elapsed_ms,
                    "error": str(exc),
                }
            )
            continue

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        stage_timings = state.get("stage_timings_ms") or {}
        if isinstance(stage_timings, dict):
            for s_name, s_val in stage_timings.items():
                if isinstance(s_val, (int, float)):
                    stage_buckets.setdefault(str(s_name), []).append(float(s_val))

        pred_intent = str(state.get("intent", "")).strip()
        intent_mode = str(state.get("intent_mode", "classical_only")).strip()
        is_intent_match = bool(expected_intent and pred_intent == expected_intent)
        if is_intent_match:
            intent_matches += 1

        # Lexical TF-IDF baseline check
        tfidf_texts: List[str] = []
        ret = tfidf_retriever if tfidf_retriever is not None else getattr(runner, "tfidf_retriever", None)
        if ret is not None and hasattr(ret, "retrieve"):
            try:
                tfidf_hits_list = ret.retrieve(query, top_k=3) or []
                tfidf_texts = [str(h.get("text", "")).lower() for h in tfidf_hits_list]
            except Exception:
                tfidf_texts = []
        if not tfidf_texts:
            tfidf_texts = [
                str(c.get("text", "")).lower()
                for c in (state.get("vector_candidates") or [])
                if str(c.get("source", "")).startswith("tfidf")
            ]
        combined_tfidf = "\n".join(tfidf_texts)
        tfidf_hit = any(kw in combined_tfidf for kw in expected_keywords) if expected_keywords else bool(combined_tfidf.strip())
        if tfidf_hit:
            tfidf_hits += 1

        # Hybrid reranked + synthesized answer check
        reranked_texts = "\n".join(
            str(item.get("text", "")).lower() for item in (state.get("reranked_top5") or [])
        )
        answer_text = str(state.get("final_answer", "")).lower()
        combined_hybrid = f"{reranked_texts}\n{answer_text}"
        hybrid_hit = any(kw in combined_hybrid for kw in expected_keywords) if expected_keywords else bool(answer_text.strip())
        if hybrid_hit:
            hybrid_hits += 1

        verdict = str(state.get("grader_verdict", "NO")).upper()
        passed = bool(state.get("grader_passed")) or verdict.startswith("YES")
        if passed:
            grader_passes += 1

        ml_stats = _summarize_ml_from_state(state)
        rec = {
            "query": query,
            "expected_intent": expected_intent,
            "predicted_intent": pred_intent,
            "intent_mode": intent_mode,
            "intent_match": is_intent_match,
            "tfidf_hit": tfidf_hit,
            "hybrid_hit": hybrid_hit,
            "grader_verdict": verdict,
            "grader_mode": str(state.get("grader_mode", "deterministic_fallback")),
            "synthesis_mode": str(state.get("synthesis_mode", "deterministic_fallback")),
            "retries": int(state.get("retry_count", 0) or 0),
            **ml_stats,
            "elapsed_ms": elapsed_ms,
        }
        records.append(rec)

    denom = max(1, total)
    f1_vals = [r["ml_winner_f1"] for r in records if isinstance(r.get("ml_winner_f1"), (int, float))]
    prec_vals = [r["ml_winner_precision"] for r in records if isinstance(r.get("ml_winner_precision"), (int, float))]
    rec_vals = [r["ml_winner_recall"] for r in records if isinstance(r.get("ml_winner_recall"), (int, float))]
    acc_vals = [r["ml_winner_accuracy"] for r in records if isinstance(r.get("ml_winner_accuracy"), (int, float))]
    q_vals = [r["ml_query_prediction"] for r in records if isinstance(r.get("ml_query_prediction"), (int, float))]
    avg_stage_timings_ms = {
        k: round(float(np.mean(vals)), 2) for k, vals in stage_buckets.items() if vals
    }

    summary = {
        "total_queries": total,
        "tfidf_baseline_hit_rate": round(tfidf_hits / denom, 4),
        "hybrid_reranked_hit_rate": round(hybrid_hits / denom, 4),
        "grader_pass_rate": round(grader_passes / denom, 4),
        "intent_accuracy": round(intent_matches / denom, 4),
        "error_count": len(error_cases),
        "avg_ml_winner_f1": round(float(np.mean(f1_vals)), 4) if f1_vals else None,
        "avg_ml_winner_precision": round(float(np.mean(prec_vals)), 4) if prec_vals else None,
        "avg_ml_winner_recall": round(float(np.mean(rec_vals)), 4) if rec_vals else None,
        "avg_ml_winner_accuracy": round(float(np.mean(acc_vals)), 4) if acc_vals else None,
        "avg_ml_query_prediction": round(float(np.mean(q_vals)), 4) if q_vals else None,
        "avg_latency_ms": round(float(np.mean([r["elapsed_ms"] for r in records])), 2) if records else 0.0,
        "avg_stage_timings_ms": avg_stage_timings_ms,
    }

    return {
        "summary": summary,
        "records": records,
        "error_cases": error_cases,
    }