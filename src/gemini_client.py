"""Gemini client: temperature 0, every request and response logged verbatim.

Temperature 0 makes sampling greedy but does not make a hosted model
bit-reproducible, and preview model names can change. Every call is therefore
logged in full to logs/llm/ with the model string and the response text, and any
figure derived from it has to be reported with the model string and run date.
This is weaker than the local open-weights guarantee, and the difference is a
property of the vendor rather than of the harness.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path

from keys import get_key

ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT / "logs" / "llm"


class GeminiClient:
    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        temperature: float = 0.0,
        max_output_tokens: int = 4096,
        thinking_budget: int | None = None,
        log_tag: str = "gemini",
        request_timeout_s: float = 300.0,
        use_cache: bool = True,
        log_dir: Path | None = None,
    ):
        from google import genai

        key = api_key or get_key("GEMINI_API_KEY")
        # A per-request timeout is required. The SDK does not default to one, and a
        # single hung connection blocks its worker thread indefinitely with no error:
        # one pro job sat for 25 hours having burned 79 CPU-seconds, and a scale run
        # stopped at 599/600 for 88 minutes. Neither raised.
        from google.genai import types as _types

        self.request_timeout_s = request_timeout_s
        self.client = genai.Client(
            api_key=key,
            http_options=_types.HttpOptions(timeout=int(request_timeout_s * 1000)),
        )
        self.model = model
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.thinking_budget = thinking_budget
        self.log_path = (log_dir or LOG_DIR) / f"{log_tag}__{model.replace('/', '_')}.jsonl"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.n_calls = 0
        self.n_preloaded = 0
        self.n_errors = 0
        self.total_seconds = 0.0
        # use_cache=False issues a fresh call for every request, including repeats of an
        # identical prompt within a run. The repeat-sampling measurement needs it:
        # cached replies would be identical by construction and measure nothing.
        self.use_cache = use_cache
        self._cache: dict[str, dict] = {}
        # API calls are I/O bound, so the ask stage issues them from a thread pool; the
        # log file and the counters are shared, hence the locks.
        self._log_lock = threading.Lock()
        self._state_lock = threading.Lock()
        if use_cache:
            self._preload_cache()

    def _preload_cache(self) -> None:
        """Re-use successful responses already logged for this (tag, model).

        Every call is logged verbatim, so an interrupted run resumes without paying for
        the same prompts again. Only ok=True records are reused; failures are retried.
        """
        if not self.log_path.exists():
            return
        n = 0
        for line in self.log_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("ok") and rec.get("prompt_sha"):
                self._cache[rec["prompt_sha"]] = dict(
                    ok=True, text=rec.get("text", ""), error=None,
                    seconds=rec.get("seconds", 0.0), prompt_sha=rec["prompt_sha"],
                    from_log=True,
                )
                n += 1
        self.n_preloaded = n

    def params(self) -> dict:
        """Everything sent besides model and contents."""
        kw = dict(temperature=self.temperature, max_output_tokens=self.max_output_tokens)
        if self.thinking_budget is not None:
            kw["thinking_budget"] = self.thinking_budget
        return kw

    def _config(self):
        from google.genai import types

        kw = dict(
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
        )
        if self.thinking_budget is not None:
            kw["thinking_config"] = types.ThinkingConfig(
                thinking_budget=self.thinking_budget
            )
        return types.GenerateContentConfig(**kw)

    def generate(self, prompt: str, retries: int = 4) -> dict:
        """Returns {text, ok, error, seconds, prompt_sha}.

        Identical prompts are served from an in-process cache, so repeated instances cost
        one call.
        """
        sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
        if self.use_cache:
            with self._state_lock:
                hit = self._cache.get(sha)
            if hit is not None:
                return hit

        last_err = None
        for attempt in range(retries):
            t0 = time.perf_counter()
            try:
                resp = self.client.models.generate_content(
                    model=self.model, contents=prompt, config=self._config()
                )
                dt = time.perf_counter() - t0
                with self._state_lock:
                    self.n_calls += 1
                    self.total_seconds += dt
                text = resp.text or ""
                out = dict(ok=True, text=text, error=None, seconds=round(dt, 3),
                           prompt_sha=sha, attempt=attempt,
                           model_returned=getattr(resp, "model_version", None))
                # finish_reason separates truncation from other parse failures. Truncation
                # already inverted one finding (frontier recall 0.697 -> 0.906 once parse errors
                # fell from 25.3% to 0.3%), so an accuracy drop that tracks truncation must be
                # visible as such rather than read as a capability limit.
                try:
                    cand = resp.candidates[0]
                    fr = getattr(cand, "finish_reason", None)
                    out["finish_reason"] = getattr(fr, "name", None) or str(fr)
                    out["truncated"] = out["finish_reason"] == "MAX_TOKENS"
                except Exception:  # noqa: BLE001
                    out["finish_reason"] = None
                    out["truncated"] = None
                # usage, when the SDK exposes it
                try:
                    um = resp.usage_metadata
                    out["usage"] = dict(
                        prompt_tokens=um.prompt_token_count,
                        output_tokens=um.candidates_token_count,
                        thoughts_tokens=getattr(um, "thoughts_token_count", None),
                    )
                except Exception:  # noqa: BLE001
                    pass
                self._log(prompt, out)
                if self.use_cache:
                    with self._state_lock:
                        self._cache[sha] = out
                return out
            except Exception as e:  # noqa: BLE001
                last_err = f"{type(e).__name__}: {e}"
                with self._state_lock:
                    self.total_seconds += time.perf_counter() - t0
                msg = str(e).lower()
                transient = any(
                    s in msg for s in
                    ("429", "resource_exhausted", "503", "unavailable",
                     "500", "internal", "deadline", "timeout")
                )
                if attempt < retries - 1 and transient:
                    time.sleep(min(2 ** attempt * 3, 30))
                    continue
                break
        with self._state_lock:
            self.n_errors += 1
        out = dict(ok=False, text="", error=last_err, seconds=0.0, prompt_sha=sha)
        self._log(prompt, out)
        return out

    def _log(self, prompt: str, out: dict) -> None:
        rec = dict(
            model=self.model,
            temperature=self.temperature,
            thinking_budget=self.thinking_budget,
            prompt=prompt,
            **out,
        )
        with self._log_lock:
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def stats(self) -> dict:
        return dict(
            model=self.model,
            temperature=self.temperature,
            thinking_budget=self.thinking_budget,
            calls=self.n_calls,
            errors=self.n_errors,
            cached_prompts=len(self._cache),
            preloaded_from_log=self.n_preloaded,
            total_seconds=round(self.total_seconds, 2),
            log=str(self.log_path.name),
        )
