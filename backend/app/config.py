from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/app/config.py -> repo root. Anchoring to the file rather than the
# working directory keeps `.env` and the index findable from any cwd.
ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    # Later files win, so a backend-local .env can override the shared one.
    model_config = SettingsConfigDict(
        env_file=(ROOT / ".env", ROOT / "backend" / ".env"), extra="ignore"
    )

    gemini_api_key: str = Field(
        default="", validation_alias=AliasChoices("GEMINI_API_KEY", "GOOGLE_API_KEY")
    )

    planner_model: str = "gemini-3.8-flash"
    generator_model: str = "gemini-3.8-flash"
    validator_model: str = "gemini-3.8-flash"
    # Tried in order when the primary model is overloaded or out of quota. Free-tier
    # quota is counted per model, so each entry adds to the daily request budget.
    fallback_models: list[str] = [
        "gemini-3.6-flash",
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
    ]

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chroma_path: str = str(ROOT / "chroma_data")
    collection_name: str = "verimind"

    chunk_size: int = 900
    chunk_overlap: int = 150
    top_k: int = 6
    max_subquestions: int = 4

    # A claim below this confidence counts as low-confidence.
    claim_confidence_floor: float = 0.6
    # Mean supported-claim confidence below this abstains outright.
    abstain_confidence_floor: float = 0.55
    # Fraction of claims that must be SUPPORTED to answer without abstaining.
    min_supported_ratio: float = 0.7
    max_refinement_rounds: int = 1


@lru_cache
def get_settings() -> Settings:
    return Settings()
