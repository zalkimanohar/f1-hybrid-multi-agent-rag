# Formula 1 Racing Analytics (1950–2025): Hybrid Classical + Multi-Agentic RAG Architecture

An end-to-end Formula 1 racing analytics and predictive intelligence system spanning **1950–2025**. It pairs **classical NLP** (TF-IDF n-grams, NMF/LDA topic modeling, and `LogisticRegression` / `LinearSVC` intent classification) with **hybrid multi-store retrieval** (DuckDB Gold Parquet tables, Neo4j / GraphML lineage, and ChromaDB + lexical Reciprocal Rank Fusion), a **6-model parallel ML engine** (`xgboost`, `lightgbm`, `isolation_forest`, `tabnet`, `tft_prophet`, `graphsage_gnn`), **reranking & relevance grading**, and **local LLM synthesis via Ollama**.

---

## Architecture Overview

1. **Input, Classical NLP & LangGraph Orchestration (`nlp_rag/classical_nlp.py`, `nlp_rag/graph_orchestrator.py`)**
   - Routes queries across intents (`sql_stats`, `graph_lineage`, `text_rules`, `ml_prediction`, `hybrid`) and detects predictive targets (`race_win`, `podium`, `dnf_risk`, `points_scored`, `position_gain`).
2. **Hybrid Multi-Store Retrieval (`nlp_rag/stores/`)**
   - **DuckDB SQL Store (`duckdb_sql_store.py`):** Queries Gold Parquet datasets (`dim_constructors`, `dim_drivers`, `dim_races`, `fact_session_results`, `ref_nationality_region`).
   - **Neo4j & GraphML Store (`neo4j_graph_store.py`, `f1_graph.graphml`):** Explores multi-hop relationships across drivers, constructors, races, circuits, and seasons.
   - **ChromaDB + TF-IDF Hybrid Store (`chroma_vector_store.py`):** Combines dense vector retrieval and lexical n-grams with Reciprocal Rank Fusion (RRF) over race reports and regulations (`data/nlp_corpus/`).
3. **6-Model Parallel ML Engine (`nlp_rag/ml_engine/parallel_ml_runner.py`)**
   - Evaluates `xgboost`, `lightgbm`, `isolation_forest`, `tabnet`, `tft_prophet`, and `graphsage_gnn` in parallel, reporting held-out **F1, Precision, Recall, Accuracy** and active-query predictions (`X_query`).
4. **Reranking, Evidence Merging & Relevance Grading (`nlp_rag/reranker_grader.py`)**
   - Deduplicates and merges multi-store evidence, grades relevance, and applies bounded retry loops (`max_grader_loops`).
5. **Evaluation, Benchmarks & Interactive UI (`nlp_rag/evaluate_pipeline.py`, `streamlit_app.py`, `notebooks/07-nlp-hybrid-rag/`)**
   - Benchmarks TF-IDF baselines against hybrid reranked retrieval (`data/nlp_corpus/eval_prompts.jsonl`), provides KDD-aligned `.ipynb` notebooks (`01`–`06`), and serves an interactive Streamlit dashboard.

---

## Project Directory Structure

```text
├── streamlit_app.py
├── create_architecture_notebooks.sh
├── f1_graph.graphml
├── data/
│   ├── chroma_db/
│   ├── gold/
│   │   ├── dim_constructors/
│   │   ├── dim_drivers/
│   │   ├── dim_races/
│   │   ├── fact_session_results/
│   │   └── ref_nationality_region/
│   └── nlp_corpus/
│       ├── eval_prompts.jsonl
│       ├── race_reports/
│       └── regulations/
├── nlp_rag/
│   ├── __init__.py
│   ├── classical_nlp.py
│   ├── config.py
│   ├── evaluate_pipeline.py
│   ├── graph_orchestrator.py
│   ├── reranker_grader.py
│   ├── ml_engine/
│   │   ├── __init__.py
│   │   └── parallel_ml_runner.py
│   └── stores/
│       ├── __init__.py
│       ├── chroma_vector_store.py
│       ├── duckdb_sql_store.py
│       └── neo4j_graph_store.py
├── notebooks/
│   └── 07-nlp-hybrid-rag/
│       ├── 01_hybrid_classical_modern_rag_eval.ipynb
│       ├── 01_hybrid_classical_modern_rag_eval_kdd.ipynb
│       ├── 02_sec1_input_classical_orchestration.ipynb
│       ├── 03_sec2_hybrid_multi_store_retrieval.ipynb
│       ├── 04_sec3_parallel_ml_engine.ipynb
│       ├── 05_sec4_compression_reranker_grader.ipynb
│       └── 06_sec5_synthesis_and_benchmarks.ipynb
├── planning/
└── scripts/
    ├── logs/
    └── run_hybrid_rag.sh
```

---

## Prerequisites & Runtime Checklist

Before every run, verify that:
- **Neo4j is running and healthy** (and `f1_graph.graphml` is present if graph fallback/inspection is used).
- **Ollama** is installed and reachable locally.
- Your Python environment has the required dependencies (`duckdb`, `chromadb`, `scikit-learn`, `xgboost`, `lightgbm`, `langgraph`, `streamlit`, `pandas`, `numpy`, `matplotlib`) installed.

---

## How to Run

### 1. Ensure Neo4j Is Running & Healthy
Verify your Neo4j service/database is started and accepting connections before running graph-backed queries or scripts.

### 2. Start Ollama & Pull `llama3`
In a terminal session, start the local Ollama server and ensure the `llama3` model is available:

```bash
ollama serve
```

In a separate terminal (or once the server is listening), pull `llama3`:

```bash
ollama pull llama3
```

### 3. Run the Hybrid RAG Pipeline Script
Execute the pipeline runner script from the project root:

```bash
./scripts/run_hybrid_rag.sh
```

### 4. Launch the Streamlit Application
Start the interactive dashboard:

```bash
streamlit run streamlit_app.py
```

---

## KDD Notebooks (`notebooks/07-nlp-hybrid-rag/`)

All notebooks follow the **KDD (Knowledge Discovery in Databases)** stages (**Selection**, **Pre-Processing**, **Transformation**, **Data Mining**, and **Interpretation & Evaluation**):

- `01_hybrid_classical_modern_rag_eval.ipynb` & `01_hybrid_classical_modern_rag_eval_kdd.ipynb` — End-to-end hybrid evaluation, 6-model metrics, and ablation.
- `02_sec1_input_classical_orchestration.ipynb` — Classical NLP intent classification and target detection.
- `03_sec2_hybrid_multi_store_retrieval.ipynb` — DuckDB SQL, Neo4j/GraphML, and text corpus retrieval.
- `04_sec3_parallel_ml_engine.ipynb` — 6-model parallel ML training, held-out metrics, and `X_query` scoring.
- `05_sec4_compression_reranker_grader.ipynb` — Evidence candidate merging and relevance grading checks.
- `06_sec5_synthesis_and_benchmarks.ipynb` — Benchmark prompt evaluation and error analysis.
