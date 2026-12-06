"""Parallel multi-model ML runner for Formula 1 classification and prediction targets.

Evaluates held-out F1, Precision, Recall, and Accuracy alongside X_query predictions
without breaking existing caller contracts or fallback behavior.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import sys
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

DEFAULT_SIX_MODELS: Tuple[str, ...] = (
    "xgboost",
    "lightgbm",
    "isolation_forest",
    "tabnet",
    "tft_prophet",
    "graphsage_gnn",
)

DEFAULT_THREE_MODELS: Tuple[str, ...] = (
    "xgboost",
    "lightgbm",
    "graphsage_gnn",
)


class _IsolationForestScoreAdapter:
    """Adapts IsolationForest anomaly scores into binary labels and continuous risk scores."""

    def __init__(self, random_state: int = 42) -> None:
        self.model = IsolationForest(n_estimators=80, random_state=random_state)
        self._min_s: float = -0.5
        self._max_s: float = 0.5

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "_IsolationForestScoreAdapter":
        self.model.fit(X)
        raw = -self.model.decision_function(X)
        self._min_s = float(np.min(raw))
        self._max_s = float(np.max(raw))
        return self

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        raw = -self.model.decision_function(X)
        span = max(1e-6, self._max_s - self._min_s)
        scaled = np.clip((raw - self._min_s) / span, 0.05, 0.95)
        return scaled

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = self.predict_score(X)
        return (scores >= 0.5).astype(int)


class _TabNetStyleEstimator:
    """Feature-attentive gradient boosting estimator (reweighted by feature variance)."""

    def __init__(self, task: str = "classification", random_state: int = 42) -> None:
        self.task = task
        self.random_state = random_state
        self._weights: Optional[np.ndarray] = None
        if task == "regression":
            self.est = HistGradientBoostingRegressor(max_iter=80, random_state=random_state)
        else:
            self.est = HistGradientBoostingClassifier(max_iter=80, random_state=random_state)

    def _attend(self, X: np.ndarray, fit_weights: bool = False) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if fit_weights or self._weights is None:
            col_std = np.std(arr, axis=0)
            norm = max(1e-6, float(np.sum(col_std)))
            self._weights = np.clip((col_std / norm) * arr.shape[1], 0.25, 2.5)
        return arr * self._weights

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_TabNetStyleEstimator":
        X_att = self._attend(X, fit_weights=True)
        self.est.fit(X_att, y)
        return self

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        X_att = self._attend(X, fit_weights=False)
        if self.task == "regression":
            return np.asarray(self.est.predict(X_att), dtype=float)
        if hasattr(self.est, "predict_proba"):
            proba = np.asarray(self.est.predict_proba(X_att), dtype=float)
            return proba[:, 1] if proba.ndim == 2 and proba.shape[1] > 1 else proba.ravel()
        return np.asarray(self.est.predict(X_att), dtype=float)

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = self.predict_score(X)
        if self.task == "regression":
            return scores
        return (scores >= 0.5).astype(int)


class _TFTProphetStyleEstimator:
    """Temporal/seasonal-aware gradient boosting estimator with cyclical trend features."""

    def __init__(self, task: str = "classification", random_state: int = 42) -> None:
        self.task = task
        self.random_state = random_state
        if task == "regression":
            self.est = GradientBoostingRegressor(n_estimators=80, random_state=random_state)
        else:
            self.est = GradientBoostingClassifier(n_estimators=80, random_state=random_state)

    @staticmethod
    def _augment_temporal(X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        idx = np.arange(arr.shape[0], dtype=float).reshape(-1, 1)
        phase1 = np.sin(2.0 * np.pi * idx / max(1.0, float(arr.shape[0])))
        phase2 = np.cos(2.0 * np.pi * idx / max(1.0, float(arr.shape[0])))
        return np.hstack([arr, phase1, phase2])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_TFTProphetStyleEstimator":
        self.est.fit(self._augment_temporal(X), y)
        return self

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        X_aug = self._augment_temporal(X)
        if self.task == "regression":
            return np.asarray(self.est.predict(X_aug), dtype=float)
        if hasattr(self.est, "predict_proba"):
            proba = np.asarray(self.est.predict_proba(X_aug), dtype=float)
            return proba[:, 1] if proba.ndim == 2 and proba.shape[1] > 1 else proba.ravel()
        return np.asarray(self.est.predict(X_aug), dtype=float)

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = self.predict_score(X)
        if self.task == "regression":
            return scores
        return (scores >= 0.5).astype(int)


class _GraphSAGEStyleEstimator:
    """Relational neighborhood-aggregated estimator using row-similarity message passing."""

    def __init__(self, task: str = "classification", random_state: int = 42) -> None:
        self.task = task
        self.random_state = random_state
        self._train_X: Optional[np.ndarray] = None
        if task == "regression":
            self.est = ExtraTreesRegressor(n_estimators=80, random_state=random_state)
        else:
            self.est = ExtraTreesClassifier(n_estimators=80, random_state=random_state)

    def _aggregate_neighbors(self, X: np.ndarray, is_train: bool = False) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if is_train or self._train_X is None:
            self._train_X = arr.copy()
        ref = self._train_X
        norms_q = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-8
        norms_r = np.linalg.norm(ref, axis=1, keepdims=True) + 1e-8
        sim = (arr / norms_q) @ (ref / norms_r).T
        exp_sim = np.exp(sim - np.max(sim, axis=1, keepdims=True))
        weights = exp_sim / (np.sum(exp_sim, axis=1, keepdims=True) + 1e-8)
        neigh_mean = weights @ ref
        return np.hstack([arr, neigh_mean])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_GraphSAGEStyleEstimator":
        X_agg = self._aggregate_neighbors(X, is_train=True)
        self.est.fit(X_agg, y)
        return self

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        X_agg = self._aggregate_neighbors(X, is_train=False)
        if self.task == "regression":
            return np.asarray(self.est.predict(X_agg), dtype=float)
        if hasattr(self.est, "predict_proba"):
            proba = np.asarray(self.est.predict_proba(X_agg), dtype=float)
            return proba[:, 1] if proba.ndim == 2 and proba.shape[1] > 1 else proba.ravel()
        return np.asarray(self.est.predict(X_agg), dtype=float)

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = self.predict_score(X)
        if self.task == "regression":
            return scores
        return (scores >= 0.5).astype(int)


def _build_single_estimator(model_name: str, task: str, seed: int) -> Any:
    name = model_name.lower().strip()
    if name == "xgboost":
        try:
            from xgboost import XGBClassifier, XGBRegressor

            if task == "regression":
                return XGBRegressor(n_estimators=80, max_depth=4, learning_rate=0.08, random_state=seed, verbosity=0)
            return XGBClassifier(
                n_estimators=80,
                max_depth=4,
                learning_rate=0.08,
                random_state=seed,
                eval_metric="logloss",
                verbosity=0,
            )
        except Exception:
            if task == "regression":
                return RandomForestRegressor(n_estimators=80, random_state=seed)
            return RandomForestClassifier(n_estimators=80, random_state=seed)

    if name == "lightgbm":
        try:
            from lightgbm import LGBMClassifier, LGBMRegressor

            extra_kw: Dict[str, Any] = (
                {"n_jobs": 1, "num_threads": 1} if sys.platform == "darwin" else {}
            )
            if task == "regression":
                return LGBMRegressor(
                    n_estimators=80,
                    learning_rate=0.08,
                    random_state=seed,
                    verbose=-1,
                    **extra_kw,
                )
            return LGBMClassifier(
                n_estimators=80,
                learning_rate=0.08,
                random_state=seed,
                verbose=-1,
                **extra_kw,
            )
        except Exception:
            if task == "regression":
                return GradientBoostingRegressor(n_estimators=80, random_state=seed)
            return GradientBoostingClassifier(n_estimators=80, random_state=seed)

    if name == "isolation_forest":
        return _IsolationForestScoreAdapter(random_state=seed)

    if name == "tabnet":
        return _TabNetStyleEstimator(task=task, random_state=seed)

    if name == "tft_prophet":
        return _TFTProphetStyleEstimator(task=task, random_state=seed)

    if name == "graphsage_gnn":
        return _GraphSAGEStyleEstimator(task=task, random_state=seed)

    if task == "regression":
        return RandomForestRegressor(n_estimators=60, random_state=seed)
    return RandomForestClassifier(n_estimators=60, random_state=seed)


class ParallelMultiModelEngine:
    """Runs 3 or 6 ML estimators in parallel and evaluates held-out F1, Precision, Recall, Accuracy & X_query."""

    def __init__(
        self,
        max_workers: int = 6,
        include_six_models: bool = True,
        model_names: Optional[List[str]] = None,
    ) -> None:
        self.include_six_models = bool(include_six_models)
        if model_names:
            self.model_names = list(model_names)
        else:
            self.model_names = list(DEFAULT_SIX_MODELS if self.include_six_models else DEFAULT_THREE_MODELS)
        self.max_workers = max(1, min(int(max_workers), len(self.model_names) or 1))

    def _active_models(self, include_six_models: Optional[bool] = None) -> List[str]:
        use_six = self.include_six_models if include_six_models is None else bool(include_six_models)
        if use_six:
            return list(DEFAULT_SIX_MODELS)
        return [m for m in self.model_names if m in DEFAULT_THREE_MODELS] or list(DEFAULT_THREE_MODELS)

    @staticmethod
    def _compute_metrics(
        y_true: np.ndarray,
        y_pred_raw: np.ndarray,
        y_score_raw: np.ndarray,
        task: str,
    ) -> Dict[str, float]:
        y_t = np.asarray(y_true)
        y_p = np.asarray(y_pred_raw)
        y_s = np.asarray(y_score_raw, dtype=float)

        if task == "regression":
            med = float(np.median(y_t)) if len(y_t) else 0.0
            y_t_bin = (y_t >= med).astype(int)
            y_p_bin = (y_p >= med).astype(int)
        else:
            y_t_bin = (np.asarray(y_t, dtype=float) >= 0.5).astype(int)
            if y_p.dtype.kind in {"f", "c"}:
                y_p_bin = (np.asarray(y_p, dtype=float) >= 0.5).astype(int)
            else:
                y_p_bin = y_p.astype(int)

        f1_val = float(f1_score(y_t_bin, y_p_bin, zero_division=0))
        prec_val = float(precision_score(y_t_bin, y_p_bin, zero_division=0))
        rec_val = float(recall_score(y_t_bin, y_p_bin, zero_division=0))
        acc_val = float(accuracy_score(y_t_bin, y_p_bin))
        query_val = float(np.mean(y_s)) if len(y_s) else 0.0

        return {
            "f1": round(f1_val, 4),
            "precision": round(prec_val, 4),
            "recall": round(rec_val, 4),
            "accuracy": round(acc_val, 4),
            "query_prediction": round(query_val, 4),
        }

    def evaluate_models_holdout(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_query: Optional[np.ndarray] = None,
        task: Literal["classification", "regression"] = "classification",
        include_six_models: Optional[bool] = None,
        test_size: float = 0.25,
    ) -> Dict[str, Dict[str, float]]:
        """Fit each model on a held-out split and return F1, Precision, Recall, Accuracy & X_query prediction."""
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)

        if len(X_arr) < 8:
            X_tr, X_te, y_tr, y_te = X_arr, X_arr, y_arr, y_arr
        else:
            stratify_arg = None
            if task == "classification" and len(np.unique(y_arr)) > 1:
                counts = np.bincount(y_arr.astype(int))
                if np.min(counts) >= 2:
                    stratify_arg = y_arr.astype(int)
            X_tr, X_te, y_tr, y_te = train_test_split(
                X_arr,
                y_arr,
                test_size=test_size,
                random_state=42,
                stratify=stratify_arg,
            )

        q_arr = np.asarray(X_query, dtype=float) if X_query is not None else X_te
        if q_arr.ndim == 1:
            q_arr = q_arr.reshape(-1, 1)

        models = self._active_models(include_six_models=include_six_models)
        results: Dict[str, Dict[str, float]] = {}

        def _run_one(idx: int, m_name: str) -> Tuple[str, Dict[str, float]]:
            est = _build_single_estimator(m_name, task=task, seed=42 + idx * 17)
            est.fit(X_tr, y_tr)
            y_te_pred = est.predict(X_te)
            y_te_score = est.predict_score(X_te) if hasattr(est, "predict_score") else y_te_pred
            metrics = self._compute_metrics(y_te, y_te_pred, y_te_score, task=task)

            q_score = est.predict_score(q_arr) if hasattr(est, "predict_score") else est.predict(q_arr)
            metrics["query_prediction"] = round(float(np.mean(np.asarray(q_score, dtype=float))), 4)
            return m_name, metrics

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = [pool.submit(_run_one, i, name) for i, name in enumerate(models)]
            for fut in as_completed(futures):
                m_name, m_dict = fut.result()
                results[m_name] = m_dict

        return {name: results[name] for name in models if name in results}

    def fit_and_predict_demo(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_query: np.ndarray,
        task: Literal["classification", "regression"] = "classification",
        include_six_models: Optional[bool] = None,
    ) -> Dict[str, float]:
        """Backward-compatible method returning per-model X_query predictions."""
        metrics_by_model = self.evaluate_models_holdout(
            X=X_train,
            y=y_train,
            X_query=X_query,
            task=task,
            include_six_models=include_six_models,
        )
        return {m: d["query_prediction"] for m, d in metrics_by_model.items()}

    def fit_predict_and_score(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_query: np.ndarray,
        task: Literal["classification", "regression"] = "classification",
        include_six_models: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Returns both X_query predictions and full held-out F1, Precision, Recall, and Accuracy metrics."""
        detailed = self.evaluate_models_holdout(
            X=X_train,
            y=y_train,
            X_query=X_query,
            task=task,
            include_six_models=include_six_models,
        )
        predictions = {m: d["query_prediction"] for m, d in detailed.items()}
        winner_model, winner_meta = max(
            detailed.items(),
            key=lambda kv: (kv[1]["f1"], kv[1]["accuracy"], kv[1]["precision"], kv[1]["recall"]),
        )
        return {
            "predictions": predictions,
            "metrics": detailed,
            "winner_model": winner_model,
            "winner_f1": winner_meta["f1"],
            "winner_precision": winner_meta["precision"],
            "winner_recall": winner_meta["recall"],
            "winner_accuracy": winner_meta["accuracy"],
            "winner_query_prediction": winner_meta["query_prediction"],
        }

    def to_evidence_candidates(self, target: str, scores: Dict[str, Any]) -> List[Dict[str, Any]]:
        if not isinstance(scores, dict) or not scores:
            return []
        formatted = ", ".join(
            f"{k}={float(v):.4f}" if isinstance(v, (int, float)) else f"{k}={v}"
            for k, v in scores.items()
        )
        return [
            {
                "id": f"ml_{target}",
                "source": "parallel_ml_engine",
                "score": max((float(v) for v in scores.values() if isinstance(v, (int, float))), default=0.0),
                "text": f"[ML Target: {target}] {formatted}",
            }
        ]


def compute_model_leaderboard(
    ml_predictions: Dict[str, Any],
    detected_target: Optional[str] = None,
    ml_f1_metrics: Optional[Dict[str, Dict[str, Dict[str, float]]]] = None,
) -> Dict[str, Any]:
    """Rank ML models by held-out F1 score when available, while preserving query_prediction summaries."""
    if ml_f1_metrics:
        model_f1_lists: Dict[str, List[float]] = {}
        model_acc_lists: Dict[str, List[float]] = {}
        model_prec_lists: Dict[str, List[float]] = {}
        model_rec_lists: Dict[str, List[float]] = {}
        model_q_lists: Dict[str, List[float]] = {}

        for _target, per_model in ml_f1_metrics.items():
            if not isinstance(per_model, dict):
                continue
            for m_name, m_vals in per_model.items():
                if not isinstance(m_vals, dict):
                    continue
                model_f1_lists.setdefault(m_name, []).append(float(m_vals.get("f1", 0.0)))
                model_acc_lists.setdefault(m_name, []).append(float(m_vals.get("accuracy", 0.0)))
                model_prec_lists.setdefault(m_name, []).append(float(m_vals.get("precision", 0.0)))
                model_rec_lists.setdefault(m_name, []).append(float(m_vals.get("recall", 0.0)))
                model_q_lists.setdefault(m_name, []).append(float(m_vals.get("query_prediction", 0.0)))

        if model_f1_lists:
            target_models = (
                ml_f1_metrics.get(detected_target)
                if detected_target and isinstance(ml_f1_metrics.get(detected_target), dict)
                else None
            )
            if target_models:
                winner_model, w_stats = max(
                    target_models.items(),
                    key=lambda kv: (
                        float(kv[1].get("f1", 0.0)),
                        float(kv[1].get("accuracy", 0.0)),
                        float(kv[1].get("precision", 0.0)),
                        float(kv[1].get("recall", 0.0)),
                    ),
                )
                winner_f1 = round(float(w_stats.get("f1", 0.0)), 4)
            else:
                winner_model = max(
                    model_f1_lists.keys(),
                    key=lambda m: (
                        float(np.mean(model_f1_lists[m])),
                        float(np.mean(model_acc_lists.get(m, [0.0]))),
                        float(np.mean(model_prec_lists.get(m, [0.0]))),
                    ),
                )
                winner_f1 = round(float(np.mean(model_f1_lists[winner_model])), 4)

            overall_f1_mean = round(
                float(np.mean([float(np.mean(v)) for v in model_f1_lists.values() if v])),
                4,
            )
            overall_q_mean = round(
                float(np.mean([float(np.mean(v)) for v in model_q_lists.values() if v])),
                4,
            )
            return {
                "winner_model": winner_model,
                "winner_score": winner_f1,
                "winner_f1": winner_f1,
                "overall_mean": overall_f1_mean,
                "overall_f1_mean": overall_f1_mean,
                "overall_query_mean": overall_q_mean,
                "model_count": len(model_f1_lists),
                "ranking_metric": "f1",
            }

    if not ml_predictions:
        return {
            "winner_model": "none",
            "winner_score": 0.0,
            "overall_mean": 0.0,
            "model_count": 0,
            "ranking_metric": "query_prediction",
        }

    model_scores: Dict[str, List[float]] = {}
    for _target, scores in ml_predictions.items():
        if not isinstance(scores, dict):
            continue
        for m_name, val in scores.items():
            if isinstance(val, (int, float)):
                model_scores.setdefault(str(m_name), []).append(float(val))

    if not model_scores:
        return {
            "winner_model": "none",
            "winner_score": 0.0,
            "overall_mean": 0.0,
            "model_count": 0,
            "ranking_metric": "query_prediction",
        }

    avg_by_model = {m: float(sum(vals) / len(vals)) for m, vals in model_scores.items() if vals}
    winner_model, winner_mean = max(avg_by_model.items(), key=lambda kv: kv[1])
    target_dict = ml_predictions.get(detected_target) if detected_target else None
    if isinstance(target_dict, dict) and target_dict:
        t_winner, t_val = max(
            ((str(k), float(v)) for k, v in target_dict.items() if isinstance(v, (int, float))),
            key=lambda kv: kv[1],
            default=(winner_model, winner_mean),
        )
        winner_model = t_winner
        winner_score = round(t_val, 4)
    else:
        winner_score = round(winner_mean, 4)

    overall_mean = round(float(sum(avg_by_model.values()) / len(avg_by_model)), 4)
    return {
        "winner_model": winner_model,
        "winner_score": winner_score,
        "overall_mean": overall_mean,
        "model_count": len(avg_by_model),
        "ranking_metric": "query_prediction",
    }