#!/usr/bin/env bash
set -euo pipefail

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
PROMPT="${1:-Predict P3 likelihood for HAM at Silverstone considering tire strategy and DRS rules}"
LOG_DIR="$PROJECT_ROOT/scripts/logs/nlp_rag"
mkdir -p "$LOG_DIR"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="$LOG_DIR/hybrid_rag_${TIMESTAMP}.log"

echo "Running Hybrid NLP RAG end-to-end query with $PYTHON_BIN (log: $LOG_FILE)" | tee -a "$LOG_FILE"
"$PYTHON_BIN" - "$PROMPT" 2>&1 | tee -a "$LOG_FILE" <<'PY'
import sys
sys.path.insert(0, ".")
from nlp_rag.graph_orchestrator import HybridRAGRunner

prompt = sys.argv[1]
runner = HybridRAGRunner().setup()
try:
    result = runner.run_query(prompt)
    print("Intent:", result.get("intent"), "| Confidence:", result.get("intent_confidence"))
    print("Grader:", result.get("grader_verdict"), "| Retries:", result.get("retry_count"), "| Mode:", result.get("grader_mode"))
    print("Synthesis mode:", result.get("synthesis_mode"))
    print("Top-5 Reranked IDs:", [(x.get("id"), x.get("rerank_score")) for x in (result.get("reranked_top5") or [])])
    print("\n--- Final Answer ---\n" + str(result.get("final_answer", "")))
finally:
    runner.close()
PY
