"""Stable package resource resolution independent of launch directory."""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path


def resolve_prompt_path(filename: str) -> Path:
    """Resolve a prompt markdown path from package resources or workspace prompts/."""
    pkg_candidate = Path(str(files("forgeai").joinpath("resources", "prompts", filename)))
    if pkg_candidate.is_file():
        return pkg_candidate
    cwd_candidate = Path("prompts") / filename
    if cwd_candidate.is_file():
        return cwd_candidate
    raise FileNotFoundError(
        f"Required prompt resource '{filename}' not found in package resources or ./prompts/"
    )


def load_prompt_resource(filename: str) -> str:
    """Load prompt template text, raising explicitly if missing."""
    return resolve_prompt_path(filename).read_text(encoding="utf-8")


def resolve_config_path(filename: str) -> Path:
    """Resolve a named YAML config from ./configs/ or packaged resources/configs/."""
    cwd_candidate = Path("configs") / filename
    if cwd_candidate.is_file():
        return cwd_candidate
    pkg_candidate = Path(str(files("forgeai").joinpath("resources", "configs", filename)))
    if pkg_candidate.is_file():
        return pkg_candidate
    raise FileNotFoundError(
        f"Required config resource '{filename}' not found in ./configs/ or package resources"
    )
