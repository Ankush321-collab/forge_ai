"""Provider-agnostic LLM and embedding interfaces with budget tracking."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

from forgeai.config import BudgetConfig, ForgeAIConfig


class BudgetExhaustedError(RuntimeError):
    """Raised when configured token, latency, or call budget is exceeded."""


@dataclass
class LLMResponse:
    """Normalized LLM generation response."""

    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class BudgetTracker:
    """Tracks cumulative LLM calls, tokens, per-stage deadlines, and total latency."""

    budget: BudgetConfig
    start_time: float = field(default_factory=time.monotonic)
    stage_name: str = "init"
    stage_start_time: float = field(default_factory=time.monotonic)
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_llm_latency_ms: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def elapsed_seconds(self) -> float:
        return time.monotonic() - self.start_time

    @property
    def stage_elapsed_seconds(self) -> float:
        return time.monotonic() - self.stage_start_time

    def start_stage(self, stage_name: str) -> None:
        """Reset per-stage timer and verify overall run budget has not expired."""
        with self._lock:
            self.stage_name = stage_name
            self.stage_start_time = time.monotonic()
        self.check_before_call()

    def remaining_seconds(self) -> float:
        """Return remaining seconds before either run latency or stage timeout expires."""
        run_rem = self.budget.max_latency_seconds - self.elapsed_seconds
        stage_rem = self.budget.stage_timeout_seconds - self.stage_elapsed_seconds
        return min(run_rem, stage_rem)

    def effective_timeout(self, requested_timeout: float) -> float:
        """Clamp HTTP request timeout to remaining run/stage deadline; raise if exhausted."""
        self.check_before_call()
        rem = self.remaining_seconds()
        if rem <= 0.0:
            raise BudgetExhaustedError(f"Time deadline exhausted during stage '{self.stage_name}'")
        return max(0.05, min(requested_timeout, rem))

    def sleep_with_deadline(self, seconds: float) -> None:
        """Sleep up to `seconds`, aborting immediately if run or stage budget expires."""
        self.check_before_call()
        rem = self.remaining_seconds()
        if rem <= 0.0:
            raise BudgetExhaustedError(f"Time deadline exhausted before retry in stage '{self.stage_name}'")
        if seconds > rem:
            time.sleep(max(0.0, rem))
            raise BudgetExhaustedError(
                f"Time deadline exhausted during retry backoff in stage '{self.stage_name}'"
            )
        time.sleep(seconds)

    def check_before_call(self) -> None:
        with self._lock:
            if self.llm_calls >= self.budget.max_llm_calls:
                raise BudgetExhaustedError(f"LLM call limit reached ({self.budget.max_llm_calls})")
            if self.total_tokens >= self.budget.max_tokens:
                raise BudgetExhaustedError(f"Token budget reached ({self.budget.max_tokens})")
            if self.elapsed_seconds >= self.budget.max_latency_seconds:
                raise BudgetExhaustedError(f"Latency budget reached ({self.budget.max_latency_seconds}s)")
            if self.stage_elapsed_seconds >= self.budget.stage_timeout_seconds:
                raise BudgetExhaustedError(
                    f"Stage '{self.stage_name}' timeout reached ({self.budget.stage_timeout_seconds}s)"
                )

    def record(self, resp: LLMResponse) -> None:
        with self._lock:
            self.llm_calls += 1
            self.input_tokens += resp.input_tokens
            self.output_tokens += resp.output_tokens
            self.total_llm_latency_ms += resp.latency_ms

    def snapshot(self) -> dict[str, Any]:
        return {
            "llm_calls": self.llm_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "elapsed_seconds": round(self.elapsed_seconds, 2),
            "total_llm_latency_ms": round(self.total_llm_latency_ms, 1),
        }


class LLMProvider(ABC):
    """Abstract interface separating factory logic from model backends."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        model: str | None = None,
        temperature: float = 0.2,
        json_mode: bool = False,
        max_output_tokens: int = 2048,
    ) -> LLMResponse:
        """Generate text or JSON from a prompt."""

    @abstractmethod
    def embed(self, texts: list[str], *, model: str | None = None) -> list[list[float]]:
        """Generate embedding vectors for a batch of texts."""


class GeminiProvider(LLMProvider):
    """Google Gemini REST API provider with primary/backup key failover."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta"

    def __init__(
        self,
        api_key: str,
        backup_api_key: str | None = None,
        backup_api_key_2: str | None = None,
        extra_api_keys: list[str] | None = None,
        default_model: str = "gemini-3.5-flash",
        default_embedding_model: str = "gemini-embedding-001",
        timeout: float = 60.0,
        tracker: BudgetTracker | None = None,
    ) -> None:
        candidates = [api_key, backup_api_key, backup_api_key_2, *(extra_api_keys or [])]
        deduped: list[str] = []
        for k in candidates:
            if k and k.strip() and k.strip() not in deduped:
                deduped.append(k.strip())
        if not deduped:
            raise ValueError("GeminiProvider requires at least one non-empty api_key")
        self.api_keys = deduped
        self.default_model = default_model
        self.default_embedding_model = default_embedding_model
        self.timeout = timeout
        self.tracker = tracker
        self._key_lock = threading.Lock()
        self._cooldowns: dict[tuple[str, str], float] = {}

    def _ordered_keys_for_path(self, path: str) -> list[str]:
        """Return keys in strict priority (primary -> backup -> backup2), placing cooled keys last."""
        if len(self.api_keys) <= 1:
            return list(self.api_keys)
        now = time.monotonic()
        with self._key_lock:
            active = [k for k in self.api_keys if self._cooldowns.get((k, path), 0.0) <= now]
            cooled = [k for k in self.api_keys if self._cooldowns.get((k, path), 0.0) > now]
        return active + cooled

    def _mark_cooldown(self, key: str, path: str, seconds: float) -> None:
        with self._key_lock:
            self._cooldowns[(key, path)] = max(
                self._cooldowns.get((key, path), 0.0),
                time.monotonic() + seconds,
            )

    def _post_with_failover(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        last_exc: Exception | None = None
        for round_idx in range(3):
            ordered_keys = self._ordered_keys_for_path(path)
            for idx, key in enumerate(ordered_keys):
                url = f"{self.BASE_URL}/{path}"
                current_payload = dict(payload)
                req_timeout = self.tracker.effective_timeout(self.timeout) if self.tracker else self.timeout
                try:
                    with httpx.Client(timeout=req_timeout) as client:
                        resp = client.post(
                            url,
                            json=current_payload,
                            headers={
                                "Content-Type": "application/json",
                                "x-goog-api-key": key,
                            },
                        )
                    if resp.status_code == 400:
                        gen_cfg = current_payload.get("generationConfig")
                        if isinstance(gen_cfg, dict) and "thinkingConfig" in gen_cfg:
                            new_gen = dict(gen_cfg)
                            new_gen.pop("thinkingConfig", None)
                            current_payload = {**current_payload, "generationConfig": new_gen}
                            with httpx.Client(timeout=req_timeout) as client:
                                resp = client.post(
                                    url,
                                    json=current_payload,
                                    headers={
                                        "Content-Type": "application/json",
                                        "x-goog-api-key": key,
                                    },
                                )
                    if resp.status_code in (401, 403, 429, 500, 502, 503, 504):
                        last_exc = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                        body_low = resp.text.lower()
                        if resp.status_code in (401, 403) or (
                            resp.status_code == 429 and ("per day" in body_low or "free_tier_requests" in body_low)
                        ):
                            self._mark_cooldown(key, path, 600.0)
                        elif resp.status_code == 429:
                            self._mark_cooldown(key, path, 30.0)
                        else:
                            self._mark_cooldown(key, path, 10.0)
                        # Strictly fail over in priority order (primary -> backup -> backup2) before sleeping
                        if idx < len(ordered_keys) - 1:
                            continue
                        backoff = 3.0 * (round_idx + 1)
                        if self.tracker:
                            self.tracker.sleep_with_deadline(backoff)
                        else:
                            time.sleep(backoff)
                        continue
                    if resp.status_code >= 400:
                        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                    data = resp.json()
                    if isinstance(data, dict):
                        return data
                    raise ValueError("Unexpected non-dict JSON from Gemini API")
                except BudgetExhaustedError:
                    raise
                except (httpx.HTTPError, ValueError, RuntimeError) as exc:
                    last_exc = exc
                    if idx < len(ordered_keys) - 1 and not isinstance(exc, httpx.TransportError):
                        continue
                    backoff = 1.5 * (round_idx + 1) if isinstance(exc, httpx.TransportError) else 0.5
                    if self.tracker:
                        self.tracker.sleep_with_deadline(backoff)
                    else:
                        time.sleep(backoff)
        raise RuntimeError(f"Gemini API request failed across configured keys: {last_exc}")

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        model: str | None = None,
        temperature: float = 0.2,
        json_mode: bool = False,
        max_output_tokens: int = 2048,
    ) -> LLMResponse:
        if self.tracker:
            self.tracker.check_before_call()

        target_model = model or self.default_model
        gen_cfg: dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": max(max_output_tokens, 4096) if json_mode else max_output_tokens,
        }
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"
            if "3.5-flash-lite" not in target_model and "gemma" not in target_model.lower():
                gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}

        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": gen_cfg,
        }
        if system_prompt:
            payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}

        t0 = time.perf_counter()
        data = self._post_with_failover(f"models/{target_model}:generateContent", payload)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        candidates = data.get("candidates") or []
        text = ""
        if candidates:
            parts = candidates[0].get("content", {}).get("parts", [])
            answer_parts = [p for p in parts if isinstance(p, dict) and not p.get("thought")]
            chosen_parts = answer_parts or [p for p in parts if isinstance(p, dict)]
            text = "".join(p.get("text", "") for p in chosen_parts).strip()

        usage = data.get("usageMetadata") or {}
        resp = LLMResponse(
            text=text,
            model=target_model,
            input_tokens=int(usage.get("promptTokenCount", 0)),
            output_tokens=int(usage.get("candidatesTokenCount", 0)),
            latency_ms=latency_ms,
            raw=data,
        )
        if self.tracker:
            self.tracker.record(resp)
        return resp

    def embed(self, texts: list[str], *, model: str | None = None) -> list[list[float]]:
        if not texts:
            return []
        target_model = model or self.default_embedding_model
        vectors: list[list[float]] = []
        # Batch with batchEmbedContents (up to 64 per request)
        for i in range(0, len(texts), 64):
            batch = texts[i : i + 64]
            requests_payload = [
                {
                    "model": f"models/{target_model}",
                    "content": {"parts": [{"text": t}]},
                }
                for t in batch
            ]
            data = self._post_with_failover(
                f"models/{target_model}:batchEmbedContents",
                {"requests": requests_payload},
            )
            embeddings = data.get("embeddings") or []
            for item in embeddings:
                vectors.append([float(x) for x in item.get("values", [])])
        return vectors


class OllamaProvider(LLMProvider):
    """Local Ollama-compatible HTTP provider."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        default_model: str = "llama3.1",
        default_embedding_model: str = "nomic-embed-text",
        timeout: float = 60.0,
        tracker: BudgetTracker | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model
        self.default_embedding_model = default_embedding_model
        self.timeout = timeout
        self.tracker = tracker

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        model: str | None = None,
        temperature: float = 0.2,
        json_mode: bool = False,
        max_output_tokens: int = 2048,
    ) -> LLMResponse:
        if self.tracker:
            self.tracker.check_before_call()

        target_model = model or self.default_model
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_output_tokens},
        }
        if json_mode:
            payload["format"] = "json"

        t0 = time.perf_counter()
        req_timeout = self.tracker.effective_timeout(self.timeout) if self.tracker else self.timeout
        with httpx.Client(timeout=req_timeout) as client:
            resp = client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        text = str(data.get("message", {}).get("content", "")).strip()
        out = LLMResponse(
            text=text,
            model=target_model,
            input_tokens=int(data.get("prompt_eval_count", 0)),
            output_tokens=int(data.get("eval_count", 0)),
            latency_ms=latency_ms,
            raw=data,
        )
        if self.tracker:
            self.tracker.record(out)
        return out

    def embed(self, texts: list[str], *, model: str | None = None) -> list[list[float]]:
        if not texts:
            return []
        target_model = model or self.default_embedding_model
        vectors: list[list[float]] = []
        with httpx.Client(timeout=self.timeout) as client:
            for text in texts:
                resp = client.post(
                    f"{self.base_url}/api/embeddings",
                    json={"model": target_model, "prompt": text},
                )
                resp.raise_for_status()
                data = resp.json()
                vectors.append([float(x) for x in data.get("embedding", [])])
        return vectors


class MockLLMProvider(LLMProvider):
    """Deterministic offline provider for unit, contract, and adversarial tests."""

    def __init__(
        self,
        responder: Callable[[str, str | None, bool], str] | None = None,
        tracker: BudgetTracker | None = None,
    ) -> None:
        self.responder = responder
        self.tracker = tracker
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        model: str | None = None,
        temperature: float = 0.2,
        json_mode: bool = False,
        max_output_tokens: int = 2048,
    ) -> LLMResponse:
        if self.tracker:
            self.tracker.check_before_call()

        self.calls.append(
            {
                "prompt": prompt,
                "system_prompt": system_prompt,
                "model": model or "mock-llm",
                "json_mode": json_mode,
            }
        )
        if self.responder is not None:
            text = self.responder(prompt, system_prompt, json_mode)
        elif json_mode:
            text = json.dumps(
                {
                    "answer": "Mock grounded response.",
                    "citations": [],
                    "confidence": 0.5,
                    "refusal_reason": None,
                }
            )
        else:
            text = "Mock response."

        resp = LLMResponse(
            text=text,
            model=model or "mock-llm",
            input_tokens=max(1, len(prompt) // 4),
            output_tokens=max(1, len(text) // 4),
            latency_ms=1.0,
        )
        if self.tracker:
            self.tracker.record(resp)
        return resp

    def embed(self, texts: list[str], *, model: str | None = None) -> list[list[float]]:
        """Deterministic 32-dim bag-of-hash embeddings for offline similarity tests."""
        dims = 32
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * dims
            for token in text.lower().split():
                h = int(hashlib.sha256(token.encode("utf-8")).hexdigest(), 16)
                vec[h % dims] += 1.0
            norm = sum(x * x for x in vec) ** 0.5
            if norm > 0:
                vec = [x / norm for x in vec]
            vectors.append(vec)
        return vectors


def create_provider(config: ForgeAIConfig, tracker: BudgetTracker | None = None) -> LLMProvider:
    """Factory function returning the configured LLMProvider."""
    if config.provider == "mock":
        return MockLLMProvider(tracker=tracker)
    if config.provider == "ollama":
        return OllamaProvider(
            base_url=config.ollama_base_url,
            default_model=config.model,
            default_embedding_model=config.embedding_model,
            tracker=tracker,
        )
    if config.provider == "gemini":
        keys = [
            k
            for k in (config.gemini_api_key, config.gemini_api_key_backup, config.gemini_api_key_backup2)
            if k
        ]
        if not keys:
            raise ValueError("GEMINI_API_KEY (or backup key) is required when provider='gemini'")
        return GeminiProvider(
            api_key=keys[0],
            backup_api_key=keys[1] if len(keys) > 1 else None,
            backup_api_key_2=keys[2] if len(keys) > 2 else None,
            default_model=config.model,
            default_embedding_model=config.embedding_model,
            tracker=tracker,
        )
    raise ValueError(f"Unsupported provider: {config.provider}")


def generate_json_with_retry(
    provider: LLMProvider,
    prompt: str,
    *,
    system_prompt: str | None = None,
    model: str | None = None,
    temperature: float = 0.1,
    max_output_tokens: int = 2048,
    retries: int = 1,
) -> Any:
    """Call provider.generate in JSON mode and retry once with repair guidance if invalid."""
    from forgeai.json_utils import parse_json_payload

    resp = provider.generate(
        prompt,
        system_prompt=system_prompt,
        model=model,
        temperature=temperature,
        json_mode=True,
        max_output_tokens=max_output_tokens,
    )
    last_err: Exception | None = None
    try:
        return parse_json_payload(resp.text)
    except Exception as exc:
        last_err = exc

    raw_text = resp.text
    for _ in range(retries):
        repair_prompt = (
            f"Your previous output could not be parsed as valid JSON ({last_err}).\n"
            f"Previous snippet:\n{raw_text[:700]}\n\n"
            "Return ONLY valid, complete JSON matching the requested schema with no extra text."
        )
        retry_resp = provider.generate(
            repair_prompt,
            system_prompt=system_prompt,
            model=model,
            temperature=0.0,
            json_mode=True,
            max_output_tokens=max_output_tokens,
        )
        raw_text = retry_resp.text
        try:
            return parse_json_payload(raw_text)
        except Exception as exc:
            last_err = exc

    raise ValueError(f"JSON parsing failed after {retries} repair retry(s): {last_err}")
