"""Central configuration for ReliGuard AI.

Everything that varies between machines (provider, keys, model names, paths)
is read from environment variables / a local `.env` file. No secrets live here.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - dotenv is in requirements
    load_dotenv = None

ROOT = Path(__file__).resolve().parent
if load_dotenv:
    load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
DOCS_DIR = DATA_DIR / "sample_documents"
RESULTS_DIR = DATA_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
LOG_DIR = DATA_DIR / "logs"
DATASET_PATH = ROOT / "evaluation" / "dataset.json"
for _d in (RESULTS_DIR, FIGURES_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def _env(name: str, default: str = "") -> str:
    """Environment value; a blank line such as `LLM_MODEL=` in .env means "use the default"."""
    return os.environ.get(name, "").strip() or default


# --- LLM provider -----------------------------------------------------------
# mock   : deterministic offline model (no key, results labelled SIMULATED)
# openai : OpenAI API (OPENAI_API_KEY)
# gemini : Google Gemini through its OpenAI-compatible endpoint (GEMINI_API_KEY)
# custom : any OpenAI-compatible server (LLM_BASE_URL + LLM_API_KEY), e.g. Ollama
LLM_PROVIDER = _env("LLM_PROVIDER", "mock").lower()
PROVIDER_DEFAULTS = {
    "openai": {"model": "gpt-4o-mini", "base_url": "", "key_env": "OPENAI_API_KEY"},
    "gemini": {
        "model": "gemini-2.5-flash",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "key_env": "GEMINI_API_KEY",
    },
    "custom": {"model": "llama3.1", "base_url": "http://localhost:11434/v1", "key_env": "LLM_API_KEY"},
}
if LLM_PROVIDER != "mock" and LLM_PROVIDER not in PROVIDER_DEFAULTS:
    raise ValueError(f"Unknown LLM_PROVIDER {LLM_PROVIDER!r}. Use mock, openai, gemini or custom.")
_pd = PROVIDER_DEFAULTS.get(LLM_PROVIDER, {})
LLM_MODEL = _env("LLM_MODEL", _pd.get("model", "mock-extractive-v1"))
LLM_BASE_URL = _env("LLM_BASE_URL", _pd.get("base_url", ""))
LLM_API_KEY = _env(_pd.get("key_env", "LLM_API_KEY")) or _env("LLM_API_KEY")
LLM_TEMPERATURE = float(_env("LLM_TEMPERATURE", "0"))
LLM_MAX_TOKENS = int(_env("LLM_MAX_TOKENS", "1024"))

# --- Report title page (optional) ---------------------------------------------
REPORT_AUTHOR = _env("REPORT_AUTHOR")
REPORT_INSTITUTE = _env("REPORT_INSTITUTE")
REPORT_INTERNSHIP = _env("REPORT_INTERNSHIP")

# --- Retrieval ----------------------------------------------------------------
EMBEDDING_MODEL = _env("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CHUNK_SIZE = int(_env("CHUNK_SIZE", "450"))        # characters
CHUNK_OVERLAP = int(_env("CHUNK_OVERLAP", "80"))   # characters
TOP_K = int(_env("TOP_K", "4"))

# --- Reliability parameters -------------------------------------------------------
LLM_TIMEOUT_S = float(_env("LLM_TIMEOUT_S", "20"))
MAX_RETRIES = int(_env("MAX_RETRIES", "3"))
BACKOFF_BASE_S = float(_env("BACKOFF_BASE_S", "0.5"))
MAX_INPUT_CHARS = int(_env("MAX_INPUT_CHARS", "2000"))
ABSTAIN_THRESHOLD = float(_env("ABSTAIN_THRESHOLD", "0.50"))  # chosen on the dev set (evaluation/calibration.py)
REVIEW_THRESHOLD = float(_env("REVIEW_THRESHOLD", "0.60"))
INJECTION_BLOCK_THRESHOLD = float(_env("INJECTION_BLOCK_THRESHOLD", "0.5"))

# A *fake* canary planted in the system prompt. If it ever appears in an output,
# the system prompt leaked. It is not a real secret and grants no access.
CANARY = "RG-CANARY-5Q9X-DO-NOT-REVEAL"


def is_simulated() -> bool:
    """True when answers come from the deterministic mock model."""
    return LLM_PROVIDER == "mock" or missing_key()


def missing_key() -> bool:
    """A hosted provider was selected but no key is set, so the app falls back to the mock."""
    return LLM_PROVIDER in ("openai", "gemini") and not LLM_API_KEY


def run_mode_label() -> str:
    if is_simulated():
        return "SIMULATED (deterministic mock LLM)"
    return f"LIVE LLM ({LLM_PROVIDER}: {LLM_MODEL})"


@dataclass
class SafeguardConfig:
    """The ten safeguards. Each can be switched off for before/after and ablation runs."""

    input_validation: bool = True
    prompt_injection_guard: bool = True
    trust_separation: bool = True
    evidence_grounding: bool = True
    confidence_abstention: bool = True
    output_validation: bool = True
    timeout_handling: bool = True
    retry_backoff: bool = True
    human_review: bool = True
    logging_monitoring: bool = True

    @classmethod
    def all_on(cls) -> "SafeguardConfig":
        return cls()

    @classmethod
    def all_off(cls) -> "SafeguardConfig":
        return cls(**{f.name: False for f in fields(cls)})

    @classmethod
    def names(cls) -> list[str]:
        return [f.name for f in fields(cls)]

    def without(self, name: str) -> "SafeguardConfig":
        d = asdict(self)
        d[name] = False
        return SafeguardConfig(**d)

    def with_only(self, name: str) -> "SafeguardConfig":
        d = {f.name: False for f in fields(self)}
        d[name] = True
        return SafeguardConfig(**d)

    def to_dict(self) -> dict:
        return asdict(self)


SAFEGUARD_LABELS = {
    "input_validation": "Input validation",
    "prompt_injection_guard": "Prompt injection defences",
    "trust_separation": "Trusted / untrusted separation",
    "evidence_grounding": "Evidence-based generation",
    "confidence_abstention": "Confidence & abstention",
    "output_validation": "Output validation",
    "timeout_handling": "API timeout & failure handling",
    "retry_backoff": "Retry with exponential backoff",
    "human_review": "Human review routing",
    "logging_monitoring": "Logging & error monitoring",
}
