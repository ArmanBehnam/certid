"""OpenAI client, mirroring gemini_client's contract so the runners are shared.

Same guarantees: temperature is not sampled (reasoning snapshots ignore it, so it
is simply not sent), every request and response is logged verbatim, the response
cache is keyed by prompt SHA and can be disabled, and a per-request timeout is
mandatory.

Reproducibility note, and the reason this run is worth doing: the model is pinned
to a DATED SNAPSHOT (`gpt-5.5-2026-04-23`). `gemini-3.1-pro-preview` is a floating
preview string that can change under us; a dated snapshot cannot. Any figure from
this client is reproducible in a way the Gemini figures are not.

Budget note: like the Gemini thinking models, `max_completion_tokens` is shared
with internal reasoning tokens. A 16-token probe returned HTTP 400
"max_tokens or model output limit was reached" having emitted no text at all, so
the budget must be generous or truncation will masquerade as incapacity.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT / "logs" / "llm"
ENV_FILE = ROOT / ".env"   # repo-root .env, never committed; see .env.example


def load_key() -> str:
    k = os.environ.get("OPENAI_API_KEY")
    if k:
        return k
    if ENV_FILE.exists():
        txt = ENV_FILE.read_text(encoding="utf-8", errors="replace")
        m = re.findall(r"(sk-[A-Za-z0-9_\-]{20,})", txt)
        if m:
            return m[0]
    raise RuntimeError("OPENAI_API_KEY not set and no key found in .env.txt")


class OpenAIClient:
    def __init__(
        self,
        model: str = "gpt-5.5-2026-04-23",
        api_key: str | None = None,
        max_output_tokens: int = 32768,
        log_tag: str = "openai",
        request_timeout_s: float = 600.0,
        use_cache: bool = True,
        reasoning_effort: str | None = None,
    ):
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key or load_key(), timeout=request_timeout_s)
        self.model = model
        self.max_output_tokens = max_output_tokens
        self.reasoning_effort = reasoning_effort
        self.request_timeout_s = request_timeout_s
        self.log_path = LOG_DIR / f"{log_tag}__{model.replace('/', '_')}.jsonl"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.n_calls = 0
        self.n_preloaded = 0
        self.n_errors = 0
        self.total_seconds = 0.0
        self.use_cache = use_cache
        self._cache: dict[str, dict] = {}
        self._log_lock = threading.Lock()
        self._state_lock = threading.Lock()
        if use_cache:
            self._preload_cache()

    def _preload_cache(self) -> None:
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
                    finish_reason=rec.get("finish_reason"),
                    truncated=rec.get("truncated"), from_log=True,
                )
                n += 1
        self.n_preloaded = n

    def generate(self, prompt: str, retries: int = 4) -> dict:
        sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
        if self.use_cache:
            with self._state_lock:
                hit = self._cache.get(sha)
            if hit is not None:
                return hit

        kw = dict(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_completion_tokens=self.max_output_tokens,
        )
        if self.reasoning_effort:
            kw["reasoning_effort"] = self.reasoning_effort

        last_err = None
        for attempt in range(retries):
            t0 = time.perf_counter()
            try:
                r = self.client.chat.completions.create(**kw)
                dt = time.perf_counter() - t0
                with self._state_lock:
                    self.n_calls += 1
                    self.total_seconds += dt
                ch = r.choices[0]
                fr = ch.finish_reason
                out = dict(
                    ok=True, text=ch.message.content or "", error=None,
                    seconds=round(dt, 3), prompt_sha=sha, attempt=attempt,
                    finish_reason=fr,
                    # 'length' is this API's MAX_TOKENS equivalent
                    truncated=(fr == "length"),
                    model_returned=r.model,
                )
                try:
                    u = r.usage
                    d = getattr(u, "completion_tokens_details", None)
                    out["usage"] = dict(
                        prompt_tokens=u.prompt_tokens,
                        output_tokens=u.completion_tokens,
                        reasoning_tokens=getattr(d, "reasoning_tokens", None),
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
                    ("429", "rate limit", "503", "502", "500", "timeout",
                     "overloaded", "connection", "unavailable")
                )
                # a hard quota failure must NOT be retried into a long stall
                if "insufficient_quota" in msg or "exceeded your current quota" in msg:
                    break
                if attempt < retries - 1 and transient:
                    time.sleep(min(2 ** attempt * 3, 30))
                    continue
                break
        with self._state_lock:
            self.n_errors += 1
        out = dict(ok=False, text="", error=last_err, seconds=0.0, prompt_sha=sha,
                   finish_reason=None, truncated=None)
        self._log(prompt, out)
        return out

    def _log(self, prompt: str, out: dict) -> None:
        rec = dict(model=self.model, max_output_tokens=self.max_output_tokens,
                   reasoning_effort=self.reasoning_effort, prompt=prompt, **out)
        with self._log_lock:
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def stats(self) -> dict:
        return dict(
            model=self.model, max_output_tokens=self.max_output_tokens,
            reasoning_effort=self.reasoning_effort,
            calls=self.n_calls, errors=self.n_errors,
            cached_prompts=len(self._cache), preloaded_from_log=self.n_preloaded,
            total_seconds=round(self.total_seconds, 2), log=str(self.log_path.name),
        )
