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