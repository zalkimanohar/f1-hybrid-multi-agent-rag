# F1 Hybrid Multi-Agent RAG — Issues Encountered & Fixes Applied

**Project:** Unified Multi-Agentic, Multi-Graph, and Hybrid Multi-Store Formula 1 Analytics Architecture (1950–2025)  
**Repository:** `https://github.com/zalkimanohar/f1-hybrid-multi-agent-rag`  
**Environment Context:** macOS (`zsh`, Python `3.11.6` via `pyenv`, local ChromaDB, DuckDB, Neo4j/GraphML, `BAAI/bge-small-en-v1.5`, `BAAI/bge-reranker-v2-m3`, 6-model ML engine, Ollama `llama3`, and Streamlit UI)

---

## 1. ChromaDB SQLite Schema Mismatch (`no such column: collections.topic`)

### Symptom
During Streamlit startup (`streamlit_app.py` $\rightarrow$ `get_cached_runner` $\rightarrow$ `HybridRAGRunner.setup()` $\rightarrow$ `ChromaHybridTextStore.__init__` $\rightarrow$ `get_or_create_collection`), execution failed with:
```text
sqlite3.OperationalError: no such column: collections.topic
```

### Root Cause
The persisted ChromaDB SQLite database (`data/chroma_db/chroma.sqlite3`) was created under an older ChromaDB schema version that lacked the `collections.topic` column expected by the installed `chromadb` release.

### Fix Applied
1. Stop any running Streamlit or Python processes holding a lock on `data/chroma_db`.
2. Back up or move the incompatible persisted directory so `chromadb.PersistentClient` initializes a fresh schema:
   ```bash
   mv data/chroma_db "data/chroma_db.bak_$(date +%Y%m%d_%H%M%S)"
   ```
3. Clear Streamlit's cache (`streamlit cache clear`) and restart (`streamlit run streamlit_app.py`) so `ChromaHybridTextStore` recreates the store and indexes `data/nlp_corpus/`.

---

## 2. ChromaDB Tenant Validation Failure (`no such table: tenants` / `default_tenant`)

### Symptom
When initializing `chromadb.PersistentClient(path=str(self.persist_dir))` in `nlp_rag/stores/chroma_vector_store.py`, startup failed with:
```text
sqlite3.OperationalError: no such table: tenants
ValueError: Could not connect to tenant default_tenant. Are you sure it exists?
```

### Root Cause
`self.persist_dir` (`data/chroma_db`) contained a leftover, empty, truncated, or schema-mismatched SQLite file missing ChromaDB's tenant/schema tables during `PersistentClient` initialization.

### Fix Applied
1. Remove any leftover or broken files in `data/chroma_db` (`rm -rf data/chroma_db`) after ensuring no processes hold locks on the directory.
2. Clear Streamlit cache and restart so `PersistentClient` initializes a clean `chroma.sqlite3` database from scratch.

---

## 3. Offline HuggingFace Hub Retries & DNS Resolution Delays (`[Errno 8]`)

### Symptom
When running without external internet/DNS access, `sentence-transformers` and `transformers` logged repeated connection/DNS failures while checking `BAAI/bge-small-en-v1.5` and `BAAI/bge-reranker-v2-m3`:
```text
[Errno 8] nodename nor servname provided, or not known
```
Each check retried with exponential backoff (`1s`, `2s`, `4s`, `8s`), stalling `setup()` and `query_hybrid_rrf` / `reranker.rerank` before falling back to the local HuggingFace cache.

### Root Cause
HuggingFace Hub and `transformers` attempted online metadata/HEAD checks when network/DNS resolution was unavailable, even though the models were already cached locally.

### Fix Applied
Export offline and telemetry-disable flags in the shell before launching Python or Streamlit:
```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
```

---

## 4. macOS OpenMP Mutex Collision (`OMP: Error #179`)

### Symptom
After `setup()` succeeded, running a query (`runner.run_query(...)`) crashed with:
```text
OMP: Error #179: Function pthread_mutex_init failed:
OMP: System error #22: Invalid argument
zsh: segmentation fault
```

### Root Cause
Multiple OpenMP runtimes (`libomp.dylib`) were present across installed libraries (`torch`, `sklearn`, `faiss`, and Homebrew `libomp`), alongside active thread pools across Python environments (`pyenv` 3.11.6 with `(base)` active). On macOS, conflicting OpenMP runtimes and thread/fork interactions can fail `pthread_mutex_init` with `EINVAL` (`22`).

### Fix Applied
Export single-threaded OpenMP / BLAS / tokenizer / telemetry environment variables in `zsh` **before** starting Python or Streamlit (and persist them in `scripts/run_hybrid_rag.sh` or `~/.zshrc`):
```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export KMP_DUPLICATE_LIB_OK=TRUE
export KMP_INIT_AT_FORK=FALSE
export KMP_AFFINITY=disabled
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export ANONYMIZED_TELEMETRY=False
```

---

## 5. LightGBM Native OpenMP Segmentation Fault on macOS (`include_six_ml_models=True`)

### Symptom
Even with `OMP_NUM_THREADS=1`, `KMP_DUPLICATE_LIB_OK=TRUE`, and `max_workers=1`, running the full 6-model ML engine (`include_six_ml_models=True`) caused a segmentation fault with a leaked semaphore warning:
```text
zsh: segmentation fault
UserWarning: resource_tracker: There appear to be 1 leaked semaphore objects to clean up at shutdown
```
Isolating each of the six estimators (`xgboost`, `lightgbm`, `isolation_forest`, `tabnet`, `tft_prophet`, `graphsage_gnn`) showed that 5 of 6 models passed, while **`lightgbm`** crashed inside `est.fit(X_tr, y_tr)`.

### Root Cause
On macOS (`darwin`), `lib_lightgbm.dylib` links against OpenMP (`libomp`). When PyTorch (`torch`) is already loaded in the same process for embeddings/reranking, `LGBMRegressor` / `LGBMClassifier` spawns internal OpenMP worker threads during `fit()` unless explicitly constrained via estimator hyperparameters, triggering a native segmentation fault.

### Fix Applied
1. Updated `_build_single_estimator` in `nlp_rag/ml_engine/parallel_ml_runner.py` to import `sys` and pass `n_jobs=1` and `num_threads=1` to `LGBMRegressor` and `LGBMClassifier` on macOS (`sys.platform == "darwin"`):
   ```python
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
   ```
2. Verified that `LightGBM` with `n_jobs=1, num_threads=1` fits and predicts cleanly alongside PyTorch without crashing or leaking semaphores, allowing the full 6-model `HybridRAGRunner` pipeline to progress past ML evaluation and cross-encoder reranking (`BAAI/bge-reranker-v2-m3`).

---

## 6. Non-Fatal Log & Warning Hygiene

* **ChromaDB Telemetry Warning (`capture() takes 1 positional argument but 3 were given`):** Non-fatal telemetry client mismatch; mitigated via `ANONYMIZED_TELEMETRY=False`.
* **Neo4j Cypher Notifications (`01N52` / `01N01`):** Notifications indicating optional property keys (`name`, `driver_name`, `constructor_name`, `circuit_name`) not present on all nodes and deprecation of `id(n)` in favor of `elementId(n)` in `nlp_rag/stores/neo4j_graph_store.py`. Non-fatal; can be silenced by updating the Cypher query or redirecting verbose driver warnings (`2>/dev/null` during CLI checks).