import os
from dataclasses import dataclass
from pathlib import Path

# Set single-thread BLAS/OMP safeguards before importing numeric/ML libraries
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _env_int(name: str, default: int, min_val: int = 0) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(min_val, int(raw.strip()))
    except ValueError:
        return default


def _env_float(name: str, default: float, min_val: float = 0.0, max_val: float = 1.0) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return min(max_val, max(min_val, float(raw.strip())))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class HybridRAGConfig:
    project_root: Path = Path(__file__).resolve().parent.parent
    gold_dir: Path = Path(__file__).resolve().parent.parent / "data" / "gold"
    nlp_corpus_dir: Path = Path(__file__).resolve().parent.parent / "data" / "nlp_corpus"
    chroma_dir: Path = Path(__file__).resolve().parent.parent / "data" / "chroma_db"
    chroma_collection: str = "f1_nlp_corpus"

    # Local-only runtime configuration (zero paid APIs)
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    reranker_model: str = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")

    # Combined Classical + Pre-Trained Hybrid settings (Phase 1)
    enable_hybrid_intent: bool = _env_bool("ENABLE_HYBRID_INTENT", True)
    hybrid_intent_mode: str = os.getenv("HYBRID_INTENT_MODE", "combined")  # "classical_only" | "combined"
    classical_intent_weight: float = _env_float("CLASSICAL_INTENT_WEIGHT", 0.55, 0.0, 1.0)
    pretrained_intent_weight: float = _env_float("PRETRAINED_INTENT_WEIGHT", 0.45, 0.0, 1.0)
    hybrid_low_conf_threshold: float = _env_float("HYBRID_LOW_CONF_THRESHOLD", 0.65, 0.0, 1.0)

    # Neo4j connection settings
    neo4j_uri: str = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    neo4j_user: str = os.getenv("NEO4J_USER", "neo4j")
    neo4j_password: str = os.getenv("NEO4J_PASSWORD", "password")

    # Retrieval, reranking & self-correction loop parameters
    top_k_per_store: int = _env_int("TOP_K_PER_STORE", 15, min_val=1)
    rerank_top_k: int = _env_int("RERANK_TOP_K", 5, min_val=1)
    max_grader_loops: int = _env_int("MAX_GRADER_LOOPS", 2, min_val=0)
    ml_targets: tuple[str, ...] = ("race_win", "podium", "dnf_risk", "points_scored", "position_gain")

    @property
    def regulations_dir(self) -> Path:
        return self.nlp_corpus_dir / "regulations"

    @property
    def race_reports_dir(self) -> Path:
        return self.nlp_corpus_dir / "race_reports"

    @property
    def eval_prompts_path(self) -> Path:
        return self.nlp_corpus_dir / "eval_prompts.jsonl"


CONFIG = HybridRAGConfig()