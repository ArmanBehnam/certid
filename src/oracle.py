"""The identification oracle.

`Oracle.is_identifiable(G, X, Y)` asks BOTH ananke and y0 whether P(Y | do(X)) is
identifiable in the ADMG G.

  * They agree   -> return the answer.
  * They disagree -> dump a full diagnostic (both graph encodings, both answers,
                     both tracebacks) to logs/ and raise OracleDisagreement.

Per the brief: on disagreement we stop. We do not pick a winner.

Counters. Three different numbers get reported and they are not interchangeable:
  queries        - calls to is_identifiable(), including cache hits
  cache_hits     - queries answered from the memo table
  backend_calls  - actual invocations of a package (= 2 * cache misses)
Phase 2 additionally counts subsets resolved by upward closure, which never reach
this class at all.
"""

from __future__ import annotations

import json
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from graphs import ADMG, to_ananke, to_y0

ROOT = Path(__file__).resolve().parent.parent


class OracleDisagreement(RuntimeError):
    """ananke and y0 returned different verdicts for the same query."""


class OracleBackendError(RuntimeError):
    """A backend raised. We do not silently treat this as 'not identifiable'."""


# --------------------------------------------------------------------- backends


def _ananke_identifiable(g: ADMG, x: Sequence[str], y: Sequence[str]) -> bool:
    from ananke.identification import OneLineID

    return bool(OneLineID(graph=to_ananke(g), treatments=list(x), outcomes=list(y)).id())


def _y0_estimand(g: ADMG, x: Sequence[str], y: Sequence[str]):
    from y0.algorithm.identify import identify_outcomes
    from y0.dsl import Variable

    return identify_outcomes(
        to_y0(g),
        treatments={Variable(v) for v in x},
        outcomes={Variable(v) for v in y},
    )


def _y0_identifiable(g: ADMG, x: Sequence[str], y: Sequence[str]) -> bool:
    return _y0_estimand(g, x, y) is not None


# ----------------------------------------------------------------------- oracle


@dataclass
class Oracle:
    log_path: Path | None = None
    log_every_call: bool = False
    _memo: dict = field(default_factory=dict, repr=False)
    queries: int = 0
    cache_hits: int = 0
    backend_calls: int = 0
    disagreements: int = 0
    backend_errors: int = 0
    seconds: float = 0.0

    def __post_init__(self) -> None:
        if self.log_path is not None:
            self.log_path = Path(self.log_path)
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

    # -- internals ---------------------------------------------------------

    def _log(self, record: dict) -> None:
        if self.log_path is None:
            return
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")

    def _dump_disagreement(self, g, x, y, ananke_val, y0_val) -> Path:
        path = ROOT / "logs" / f"disagreement_{self.disagreements:04d}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "graph_canonical": g.to_dict(),
            "graph_str": str(g),
            "treatments": list(x),
            "outcomes": list(y),
            "ananke_says_identifiable": ananke_val,
            "y0_says_identifiable": y0_val,
            "ananke_encoding": {
                "vertices": list(g.vertices),
                "di_edges": [list(e) for e in g.directed],
                "bi_edges": [list(e) for e in g.bidirected],
            },
            "y0_encoding": {
                "directed": [list(e) for e in g.directed],
                "undirected": [list(e) for e in g.bidirected],
            },
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    # -- public ------------------------------------------------------------

    def is_identifiable(self, g: ADMG, x: Iterable[str], y: Iterable[str]) -> bool:
        x = tuple(sorted(set(x)))
        y = tuple(sorted(set(y)))
        if set(x) & set(y):
            raise ValueError(f"treatments and outcomes overlap: {set(x) & set(y)}")
        key = (g.key(), x, y)
        self.queries += 1
        if key in self._memo:
            self.cache_hits += 1
            return self._memo[key]

        t0 = time.perf_counter()
        results, errors = {}, {}
        for name, fn in (("ananke", _ananke_identifiable), ("y0", _y0_identifiable)):
            try:
                results[name] = fn(g, x, y)
            except Exception as e:  # noqa: BLE001
                errors[name] = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
        self.backend_calls += 2
        self.seconds += time.perf_counter() - t0

        if errors:
            self.backend_errors += 1
            path = ROOT / "logs" / f"backend_error_{self.backend_errors:04d}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(
                    {"graph": g.to_dict(), "treatments": list(x), "outcomes": list(y),
                     "results": results, "errors": errors},
                    indent=2,
                ),
                encoding="utf-8",
            )
            raise OracleBackendError(
                f"backend(s) {sorted(errors)} raised on {g}; diagnostic at {path}"
            )

        if results["ananke"] != results["y0"]:
            self.disagreements += 1
            path = self._dump_disagreement(g, x, y, results["ananke"], results["y0"])
            raise OracleDisagreement(
                f"ananke={results['ananke']} y0={results['y0']} for "
                f"P({list(y)}|do({list(x)})) in {g}; diagnostic at {path}"
            )

        val = results["ananke"]
        self._memo[key] = val
        if self.log_every_call:
            self._log({"graph": g.to_dict(), "x": list(x), "y": list(y), "identifiable": val})
        return val

    def get_hedge(self, g: ADMG, x: Iterable[str], y: Iterable[str]):
        """Failure witness from y0 (ananke exposes none).

        y0 raises Unidentifiable(districts, districts_without_treatment) at ID line 5;
        its own docstring says a hedge is always recoverable from that pair of
        c-components. Returns None when the effect is identifiable.
        """
        from y0.algorithm.identify import Unidentifiable, identify
        from y0.algorithm.identify.utils import Identification
        from y0.dsl import P, Variable

        x = tuple(sorted(set(x)))
        y = tuple(sorted(set(y)))
        outcomes = [Variable(v) for v in y]
        treatments = [Variable(v) for v in x]
        try:
            identify(
                Identification.from_expression(
                    graph=to_y0(g),
                    query=P[tuple(treatments)](tuple(outcomes)),
                )
            )
            return None
        except Unidentifiable as e:
            return {"witness": [str(a) for a in e.args]}

    def estimand(self, g: ADMG, x: Iterable[str], y: Iterable[str]):
        """y0's symbolic estimand, or None if unidentifiable."""
        return _y0_estimand(g, tuple(sorted(set(x))), tuple(sorted(set(y))))

    def stats(self) -> dict:
        return {
            "queries": self.queries,
            "cache_hits": self.cache_hits,
            "cache_misses": self.queries - self.cache_hits,
            "backend_calls": self.backend_calls,
            "disagreements": self.disagreements,
            "backend_errors": self.backend_errors,
            "backend_seconds": round(self.seconds, 3),
        }


DEFAULT = Oracle()


def is_identifiable(g: ADMG, x: Iterable[str], y: Iterable[str]) -> bool:
    return DEFAULT.is_identifiable(g, x, y)


def get_hedge(g: ADMG, x: Iterable[str], y: Iterable[str]):
    return DEFAULT.get_hedge(g, x, y)
