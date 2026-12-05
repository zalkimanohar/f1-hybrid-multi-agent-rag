"""Core Classical NLP module: corpus chunking, TF-IDF + N-grams lexical retrieval,
classical ML intent classification (LogisticRegression / LinearSVC), and NMF/LDA topic modeling.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
from sklearn.decomposition import NMF, LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


def load_corpus_chunks(corpus_dir: Path, max_words: int = 85, overlap_words: int = 15) -> List[Dict[str, Any]]:
    """Load regulation markdown/text files and race report JSONL files into small chunks."""
    corpus_path = Path(corpus_dir)
    chunks: List[Dict[str, Any]] = []

    def _split_words(text: str) -> List[str]:
        words = text.split()
        if not words:
            return []
        if len(words) <= max_words:
            return [" ".join(words)]
        step = max(1, max_words - overlap_words)
        out: List[str] = []
        for start in range(0, len(words), step):
            window = words[start : start + max_words]
            if window:
                out.append(" ".join(window))
            if start + max_words >= len(words):
                break
        return out

    reg_dir = corpus_path / "regulations"
    if reg_dir.exists():
        for file_path in sorted(list(reg_dir.glob("*.md")) + list(reg_dir.glob("*.txt"))):
            raw_text = file_path.read_text(encoding="utf-8").strip()
            sections = [sec.strip() for sec in raw_text.split("\n## ") if sec.strip()]
            for sec_idx, sec in enumerate(sections):
                sec_text = sec if sec_idx == 0 else f"## {sec}"
                for ch_idx, ch_text in enumerate(_split_words(sec_text)):
                    chunks.append({
                        "chunk_id": f"reg_{file_path.stem}_{sec_idx}_{ch_idx}",
                        "source_type": "regulation",
                        "source_file": file_path.name,
                        "text": ch_text,
                    })

    rep_dir = corpus_path / "race_reports"
    if rep_dir.exists():
        for file_path in sorted(rep_dir.glob("*.jsonl")):
            for line_idx, line in enumerate(file_path.read_text(encoding="utf-8").splitlines()):
                if not line.strip():
                    continue
                rec = json.loads(line)
                text = rec.get("text", "").strip()
                if not text:
                    continue
                meta_prefix = (
                    f"[Season {rec.get('season', 'N/A')} | Circuit: {rec.get('circuit', 'N/A')} | "
                    f"Topic: {rec.get('topic', 'general')}] "
                )
                for ch_idx, ch_text in enumerate(_split_words(meta_prefix + text)):
                    chunks.append({
                        "chunk_id": rec.get("doc_id", f"rep_{file_path.stem}_{line_idx}_{ch_idx}"),
                        "source_type": "race_report",
                        "source_file": file_path.name,
                        "season": rec.get("season"),
                        "circuit": rec.get("circuit"),
                        "topic": rec.get("topic"),
                        "text": ch_text,
                    })

    return chunks


def load_labeled_prompts(eval_prompts_path: Path) -> Tuple[List[str], List[str]]:
    """Load labeled (query, intent) pairs from eval_prompts.jsonl."""
    path = Path(eval_prompts_path)
    texts: List[str] = []
    labels: List[str] = []
    if not path.exists():
        return texts, labels
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "query" in row and "intent" in row:
            texts.append(str(row["query"]))
            labels.append(str(row["intent"]))
    return texts, labels


@dataclass
class ClassicalIntentClassifier:
    """TF-IDF + N-gram classical ML intent classifier (LogisticRegression or LinearSVC)."""

    classifier_type: Literal["logreg", "linearsvc"] = "logreg"
    ngram_range: Tuple[int, int] = (1, 2)
    max_features: int = 2000
    pipeline: Pipeline = field(init=False)
    _is_fit: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.classifier_type == "linearsvc":
            clf = LinearSVC(random_state=42)
        else:
            clf = LogisticRegression(max_iter=1000, random_state=42)

        self.pipeline = Pipeline([
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=self.ngram_range,
                    stop_words="english",
                    max_features=self.max_features,
                    lowercase=True,
                ),
            ),
            ("clf", clf),
        ])

    def fit(self, texts: List[str], labels: List[str]) -> "ClassicalIntentClassifier":
        if not texts or not labels:
            self._is_fit = False
            return self
        self.pipeline.fit(texts, labels)
        self._is_fit = True
        return self

    def predict(self, texts: List[str]) -> List[str]:
        if not self._is_fit:
            return ["hybrid" for _ in texts]
        return [str(x) for x in self.pipeline.predict(texts)]

    def predict_with_confidence(self, texts: List[str]) -> List[Dict[str, Any]]:
        if not self._is_fit:
            return [{"query": q, "intent": "hybrid", "confidence": 0.5} for q in texts]
        preds = self.predict(texts)
        clf_step = self.pipeline.named_steps["clf"]
        tfidf_step = self.pipeline.named_steps["tfidf"]
        x_mat = tfidf_step.transform(texts)

        out: List[Dict[str, Any]] = []
        if hasattr(clf_step, "predict_proba"):
            probs = clf_step.predict_proba(x_mat)
            classes = list(clf_step.classes_)
            for idx, pred in enumerate(preds):
                row_probs = probs[idx]
                conf = float(np.max(row_probs))
                prob_map = {str(c): round(float(p), 4) for c, p in zip(classes, row_probs)}
                out.append({"query": texts[idx], "intent": pred, "confidence": round(conf, 4), "probs": prob_map})
        else:
            margins = clf_step.decision_function(x_mat)
            for idx, pred in enumerate(preds):
                raw_score = float(np.max(margins[idx])) if np.ndim(margins) > 1 else float(margins[idx])
                conf = float(1.0 / (1.0 + np.exp(-raw_score)))
                out.append({"query": texts[idx], "intent": pred, "confidence": round(conf, 4), "raw_margin": round(raw_score, 4)})
        return out

    def evaluate(self, texts: List[str], true_labels: List[str], cv_splits: int = 2) -> Dict[str, Any]:
        preds = self.predict(texts)
        labels_sorted = sorted(set(true_labels) | set(preds))
        acc = float(accuracy_score(true_labels, preds)) if true_labels else 0.0
        macro_f1 = float(f1_score(true_labels, preds, average="macro", zero_division=0)) if true_labels else 0.0
        cm = confusion_matrix(true_labels, preds, labels=labels_sorted).tolist() if labels_sorted else []
        report_str = (
            classification_report(true_labels, preds, labels=labels_sorted, zero_division=0)
            if labels_sorted
            else ""
        )

        cv_scores: Optional[List[float]] = None
        min_class_count = min(true_labels.count(lbl) for lbl in set(true_labels)) if true_labels else 0
        if self._is_fit and cv_splits >= 2 and min_class_count >= cv_splits:
            skf = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
            scores = cross_val_score(self.pipeline, texts, true_labels, cv=skf, scoring="f1_macro")
            cv_scores = [round(float(s), 4) for s in scores]

        return {
            "classifier_type": self.classifier_type,
            "accuracy": round(acc, 4),
            "macro_f1": round(macro_f1, 4),
            "cv_macro_f1": cv_scores,
            "labels": labels_sorted,
            "confusion_matrix": cm,
            "classification_report": report_str,
        }


class TfidfLexicalRetriever:
    """TF-IDF + N-gram cosine similarity retriever over F1 text chunks."""

    def __init__(self, ngram_range: Tuple[int, int] = (1, 2), max_features: int = 3000) -> None:
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.vectorizer = TfidfVectorizer(
            ngram_range=self.ngram_range,
            stop_words="english",
            max_features=self.max_features,
            lowercase=True,
        )
        self.chunks: List[Dict[str, Any]] = []
        self.matrix = None

    def fit_chunks(self, chunks: List[Dict[str, Any]]) -> "TfidfLexicalRetriever":
        self.chunks = list(chunks)
        texts = [c.get("text", "") for c in self.chunks]
        if any(str(t).strip() for t in texts):
            try:
                self.matrix = self.vectorizer.fit_transform(texts)
            except ValueError:
                self.matrix = None
        else:
            self.matrix = None
        return self

    def fit(self, docs: List[str]) -> "TfidfLexicalRetriever":
        wrapped = [{"chunk_id": f"doc_{i}", "source_type": "doc", "text": d} for i, d in enumerate(docs)]
        return self.fit_chunks(wrapped)

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if self.matrix is None or not self.chunks:
            return []
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.matrix).ravel()
        k = min(max(1, int(top_k)), len(self.chunks))
        top_idx = np.argsort(scores)[::-1][:k]
        results: List[Dict[str, Any]] = []
        for rank, idx in enumerate(top_idx, start=1):
            i = int(idx)
            c = self.chunks[i]
            results.append({
                "rank": rank,
                "score": round(float(scores[i]), 4),
                "chunk_id": c.get("chunk_id", f"chunk_{i}"),
                "source_type": c.get("source_type", "corpus"),
                "text": c.get("text", ""),
                "metadata": {k: v for k, v in c.items() if k not in {"chunk_id", "source_type", "text"}},
            })
        return results


def extract_topics(
    texts: List[str],
    method: Literal["nmf", "lda"] = "nmf",
    n_topics: int = 3,
    top_terms: int = 6,
) -> List[Dict[str, Any]]:
    """Extract latent topics from text documents using NMF (TF-IDF) or LDA (BoW counts)."""
    cleaned = [t.strip() for t in texts if t and t.strip()]
    if not cleaned:
        return []

    if method == "lda":
        vec = CountVectorizer(ngram_range=(1, 2), stop_words="english", max_features=500)
        try:
            mat = vec.fit_transform(cleaned)
        except ValueError:
            return []
        vocab_size = len(vec.get_feature_names_out())
        k = min(max(1, n_topics), len(cleaned), max(1, vocab_size))
        if vocab_size == 0:
            return []
        model = LatentDirichletAllocation(n_components=k, random_state=42, max_iter=25)
    else:
        vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", max_features=500)
        try:
            mat = vec.fit_transform(cleaned)
        except ValueError:
            return []
        vocab_size = len(vec.get_feature_names_out())
        k = min(max(1, n_topics), len(cleaned), max(1, vocab_size))
        if vocab_size == 0:
            return []
        model = NMF(n_components=k, random_state=42, max_iter=300)

    model.fit(mat)
    terms = np.array(vec.get_feature_names_out())
    term_limit = min(max(1, top_terms), len(terms))
    topics: List[Dict[str, Any]] = []
    for topic_idx, weights in enumerate(model.components_):
        top_idx = np.argsort(weights)[::-1][:term_limit]
        topics.append({
            "topic_id": topic_idx,
            "method": method,
            "top_terms": [str(t) for t in terms[top_idx]],
            "top_weights": [round(float(weights[i]), 4) for i in top_idx],
        })
    return topics