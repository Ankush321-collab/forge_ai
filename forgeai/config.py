"""Configuration models and YAML/.env loaders for ForgeAI."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator

from forgeai.resources import resolve_config_path


class RetrievalConfig(BaseModel):
    """Default retrieval and chunking parameters."""

    chunk_size: int = Field(default=700, ge=100, le=4000)
    chunk_overlap: int = Field(default=100, ge=0, le=1000)
    top_k: int = Field(default=4, ge=1, le=20)
    min_evidence_score: float = Field(default=0.25, ge=0.0, le=1.0)
    citation_required: bool = True
    use_embeddings: bool = True
    lexical_weight: float = Field(default=0.4, ge=0.0, le=1.0)
    vector_weight: float = Field(default=0.6, ge=0.0, le=1.0)

    @field_validator("chunk_overlap")
    @classmethod
    def _overlap_lt_chunk(cls, v: int, info: Any) -> int:
        chunk_size = info.data.get("chunk_size", 700)
        if v >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return v


class BudgetConfig(BaseModel):
    """Execution budget and early-stop thresholds."""

    max_tokens: int = Field(default=250_000, ge=1000)
    max_latency_seconds: float = Field(default=600.0, gt=0.0)
    stage_timeout_seconds: float = Field(default=180.0, gt=0.0)
    min_score_improvement: float = Field(default=0.02, ge=0.0, le=1.0)
    max_llm_calls: int = Field(default=250, ge=1)


class ForgeAIConfig(BaseModel):
    """Top-level ForgeAI configuration."""

    provider: Literal["gemini", "ollama", "mock"] = "gemini"
    model: str = "gemini-3.5-flash"
    judge_model: str = "gemini-3.1-flash-lite"
    embedding_model: str = "gemini-embedding-001"
    ollama_base_url: str = "http://localhost:11434"
    gemini_api_key: str | None = None
    gemini_api_key_backup: str | None = None
    gemini_api_key_backup2: str | None = None

    max_questions: int = Field(default=5, ge=0, le=5)
    max_iterations: int = Field(default=3, ge=0, le=3)
    output_dir: Path = Path("./runs")

    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)


def load_config(
    config_path: Path | None = None,
    budget_config_path: Path | None = None,
    env_file: Path | None = None,
) -> ForgeAIConfig:
    """Load configuration from YAML, budget override, and environment variables."""
    if env_file and env_file.exists():
        load_dotenv(env_file, override=False)
    else:
        load_dotenv(override=False)

    raw: dict[str, Any] = {}
    if config_path is not None:
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        chosen_cfg = config_path
    else:
        chosen_cfg = resolve_config_path("default.yaml")
    loaded = yaml.safe_load(chosen_cfg.read_text(encoding="utf-8")) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Config file must be a YAML mapping: {chosen_cfg}")
    raw.update(loaded)

    if budget_config_path is not None:
        if not budget_config_path.exists():
            raise FileNotFoundError(f"Budget config not found: {budget_config_path}")
        b_loaded = yaml.safe_load(budget_config_path.read_text(encoding="utf-8")) or {}
        if not isinstance(b_loaded, dict):
            raise ValueError(f"Budget config must be a YAML mapping: {budget_config_path}")
        budget_section = dict(raw.get("budget") or {})
        budget_section.update(b_loaded)
        raw["budget"] = budget_section

    # Apply FORGEAI_* env overrides only when no explicit --config file was requested
    # (API keys are always loaded from environment / .env).
    if config_path is None:
        for key in ("provider", "model", "judge_model", "embedding_model", "ollama_base_url"):
            env_name = "OLLAMA_BASE_URL" if key == "ollama_base_url" else f"FORGEAI_{key.upper()}"
            val = os.getenv(env_name)
            if val:
                raw[key] = val

    for key, env_name in (
        ("gemini_api_key", "GEMINI_API_KEY"),
        ("gemini_api_key_backup", "GEMINI_API_KEY_BACKUP"),
        ("gemini_api_key_backup2", "GEMINI_API_KEY_BACKUP2"),
    ):
        val = os.getenv(env_name)
        if val:
            raw[key] = val

    return ForgeAIConfig.model_validate(raw)
