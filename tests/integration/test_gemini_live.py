"""Live Gemini API smoke tests verifying generation and embeddings."""

from __future__ import annotations

import pytest

from forgeai.config import load_config
from forgeai.llm import GeminiProvider


@pytest.mark.live
def test_gemini_live_generate_and_embed() -> None:
    cfg = load_config()
    if not any((cfg.gemini_api_key, cfg.gemini_api_key_backup, cfg.gemini_api_key_backup2)):
        pytest.skip("GEMINI_API_KEY not configured")

    provider = GeminiProvider(
        api_key=cfg.gemini_api_key or cfg.gemini_api_key_backup or cfg.gemini_api_key_backup2 or "",
        backup_api_key=cfg.gemini_api_key_backup,
        backup_api_key_2=cfg.gemini_api_key_backup2,
        default_model=cfg.model,
        default_embedding_model=cfg.embedding_model,
    )
    gen = provider.generate("Reply with exactly: FORGEAI_OK", temperature=0.0, max_output_tokens=256)
    assert "FORGEAI_OK" in gen.text

    judge_gen = provider.generate(
        'Reply with JSON {"ok": true}',
        model=cfg.judge_model,
        temperature=0.0,
        json_mode=True,
        max_output_tokens=256,
    )
    assert "true" in judge_gen.text.lower()

    vecs = provider.embed(["Shore staff annual leave policy"])
    assert len(vecs) == 1
    assert len(vecs[0]) > 100
