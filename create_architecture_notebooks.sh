#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
NOTEBOOK_DIR="${REPO_ROOT}/notebooks/07-nlp-hybrid-rag"

mkdir -p "${NOTEBOOK_DIR}"

create_notebook() {
  local filename="$1"
  local title="$2"
  local summary="$3"
  local target_path="${NOTEBOOK_DIR}/${filename}"

  cat <<EOF > "${target_path}"
{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# ${title}\n",
    "\n",
    "${summary}\n",
    "\n",
    "## Learning Blueprint (Phase-by-Phase)\n",
    "1. **Plain-English Intuition:** What this layer does and why it exists in Formula 1 analytics (1950-2025).\n",
    "2. **Inputs & Outputs:** Data shapes, contracts, and fallback behavior.\n",
    "3. **Hands-On Code:** Step-by-step runnable cells (added phase by phase).\n",
    "4. **Trade-Offs & Check:** Limitations, engineering controls, and a quick self-check."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Phase 0: Workspace & Path Setup\n",
    "from pathlib import Path\n",
    "import sys\n",
    "\n",
    "ROOT = Path.cwd().resolve()\n",
    "while not (ROOT / 'nlp_rag').exists() and ROOT != ROOT.parent:\n",
    "    ROOT = ROOT.parent\n",
    "if str(ROOT) not in sys.path:\n",
    "    sys.path.insert(0, str(ROOT))\n",
    "\n",
    "print('Project root:', ROOT)"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "name": "python",
   "version": "3.11.0"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
EOF
  echo "Created: ${target_path}"
}

create_notebook \
  "01_hybrid_classical_modern_rag_eval.ipynb" \
  "01 - End-to-End Hybrid Classical + Modern RAG Evaluation" \
  "Overview and benchmark notebook connecting Classical NLP, Hybrid Multi-Store Retrieval, Parallel ML, Reranking/Grading, and Grounded Synthesis."

create_notebook \
  "02_sec1_input_classical_orchestration.ipynb" \
  "02 - Section 1: Input & Classical Orchestration" \
  "Explores query intake, BoW/TF-IDF + n-grams, LDA/NMF topic modeling, Logistic Regression/SVM intent classification, and LangGraph stateful routing."

create_notebook \
  "03_sec2_hybrid_multi_store_retrieval.ipynb" \
  "03 - Section 2: Hybrid Multi-Store Retrieval" \
  "Explores Neo4j multi-hop subgraphs (with GraphML fallback), DuckDB / Gold Parquet SQL, and ChromaDB + TF-IDF Reciprocal Rank Fusion (RRF)."

create_notebook \
  "04_sec3_parallel_ml_engine.ipynb" \
  "04 - Section 3: Parallel Multi-Model ML Engine" \
  "Explores xgboost, lightgbm, isolation_forest, tabnet, tft_prophet, and graphsage_gnn across race_win, podium, dnf_risk, points_scored, and position_gain."

create_notebook \
  "05_sec4_compression_reranker_grader.ipynb" \
  "05 - Section 4: Compression & Evaluation (Reranker + Grader)" \
  "Explores merging ~50 candidates, cross-encoder reranking (BAAI/bge-reranker-v2-m3) to Top-5, and the Critique & Relevance Grader bounded rewrite loop."

create_notebook \
  "06_sec5_synthesis_and_benchmarks.ipynb" \
  "06 - Section 5: Grounded Synthesis & Benchmarks" \
  "Explores local Ollama synthesis, fact-vs.-forecast grounding, TF-IDF vs. Hybrid GraphRAG comparisons, error/hallucination checks, and visualizations."

echo "All 6 notebooks are ready in ${NOTEBOOK_DIR}"