"""Exact discrete SCM over an ADMG, for numerically checking published estimands.

Why this exists.  Verifying that a package agrees with a paper's *verdict* is a
weak check: it passes whenever both say "identifiable".  The strong check is
whether the paper's published estimand actually computes P(y | do(x)).  So:

  1. build a random discrete SCM whose induced graph is the ADMG we transcribed
     (one latent variable per bidirected edge, feeding both endpoints),
  2. compute the observational joint P(V) and the true interventional
     distribution P(y | do(x)) exactly, by enumeration -- no sampling,
  3. evaluate the paper's estimand against P(V) and compare to the truth.

This doubles as a check on our *transcription*: if we read an edge off a figure
incorrectly, the published formula will not reproduce the true interventional
distribution on the graph we built, and the case fails loudly.

Everything is exact rational-ish arithmetic in float64 over full enumeration, so
there is no Monte Carlo error to reason about; tolerances are pure floating point.
"""

from __future__ import annotations

import itertools
import random
from typing import Iterable, Sequence

from graphs import ADMG


class DiscreteSCM:
    """Random discrete SCM inducing a given ADMG.

    Each bidirected edge u <-> v becomes a latent U_uv that is a parent of both
    u and v -- exactly the semantics of a bidirected arc in a semi-Markovian model.
    """

    def __init__(self, g: ADMG, rng: random.Random, card: int = 2, floor: float = 0.12):
        self.g = g
        self.card = card
        self.obs = list(g.vertices)
        self.latents = [f"U__{u}__{v}" for u, v in g.bidirected]
        self.latent_parents: dict[str, list[str]] = {v: [] for v in self.obs}
        for (u, v), lat in zip(g.bidirected, self.latents):
            self.latent_parents[u].append(lat)
            self.latent_parents[v].append(lat)

        self.parents: dict[str, list[str]] = {
            v: list(g.parents(v)) + self.latent_parents[v] for v in self.obs
        }

        def rand_row() -> list[float]:
            w = [floor + (1.0 - card * floor) * rng.random() for _ in range(card)]
            s = sum(w)
            return [x / s for x in w]

        # CPT for every observed variable, and a marginal for every latent
        self.cpt: dict[str, dict[tuple, list[float]]] = {}
        for v in self.obs:
            self.cpt[v] = {
                cfg: rand_row()
                for cfg in itertools.product(range(card), repeat=len(self.parents[v]))
            }
        self.latent_p: dict[str, list[float]] = {u: rand_row() for u in self.latents}

    # ------------------------------------------------------------------ core

    def _enumerate(self, do: dict[str, int] | None = None) -> dict[tuple, float]:
        """Exact joint over observed variables, marginalising the latents.

        `do` fixes variables, severing them from their parents (both directed and
        latent) -- the standard mutilation semantics.
        """
        do = do or {}
        out: dict[tuple, float] = {}
        for lat_cfg in itertools.product(range(self.card), repeat=len(self.latents)):
            lat = dict(zip(self.latents, lat_cfg))
            p_lat = 1.0
            for u, val in lat.items():
                p_lat *= self.latent_p[u][val]
            if p_lat == 0.0:
                continue
            for obs_cfg in itertools.product(range(self.card), repeat=len(self.obs)):
                assign = dict(zip(self.obs, obs_cfg))
                if any(assign[k] != val for k, val in do.items()):
                    continue
                p = p_lat
                for v in self.obs:
                    if v in do:
                        continue  # intervened: no factor, parents severed
                    cfg = tuple(
                        (assign[pa] if pa in self.obs else lat[pa])
                        for pa in self.parents[v]
                    )
                    p *= self.cpt[v][cfg][assign[v]]
                    if p == 0.0:
                        break
                if p:
                    out[obs_cfg] = out.get(obs_cfg, 0.0) + p
        return out

    def observational(self) -> "Dist":
        return Dist(self.obs, self.card, self._enumerate())

    def interventional(self, do: dict[str, int]) -> "Dist":
        raw = self._enumerate(do=do)
        total = sum(raw.values())
        return Dist(self.obs, self.card, {k: v / total for k, v in raw.items()})


class Dist:
    """A joint distribution over named discrete variables, with query helpers."""

    def __init__(self, names: Sequence[str], card: int, table: dict[tuple, float]):
        self.names = list(names)
        self.card = card
        self.idx = {n: i for i, n in enumerate(self.names)}
        self.table = table

    def p(self, target: dict[str, int], given: dict[str, int] | None = None) -> float:
        """P(target | given).  Both are partial assignments by variable name."""
        given = given or {}
        num = den = 0.0
        for cfg, pr in self.table.items():
            if any(cfg[self.idx[k]] != v for k, v in given.items()):
                continue
            den += pr
            if all(cfg[self.idx[k]] == v for k, v in target.items()):
                num += pr
        if den == 0.0:
            raise ZeroDivisionError(f"conditioning event has probability 0: {given}")
        return num / den

    def support(self, names: Iterable[str]):
        names = list(names)
        return [
            dict(zip(names, vals))
            for vals in itertools.product(range(self.card), repeat=len(names))
        ]

    def as_dict(self, names: Sequence[str]) -> dict[tuple, float]:
        """Marginal joint over `names`, as an ordered-tuple keyed table."""
        out: dict[tuple, float] = {}
        for cfg, pr in self.table.items():
            key = tuple(cfg[self.idx[n]] for n in names)
            out[key] = out.get(key, 0.0) + pr
        return out


def max_abs_diff(a: dict[tuple, float], b: dict[tuple, float]) -> float:
    keys = set(a) | set(b)
    return max(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in keys)


# --------------------------------------------------------------- array bridge


class ArraySCM:
    """DiscreteSCM exposed as dense numpy arrays, which is what the estimand
    evaluators consume.

    `observational()` returns the full joint over the observed variables, indexed
    in `order` = list(g.vertices). `interventional(do, outcomes)` returns the
    exact mutilation ground truth marginalised to `outcomes`.

    Both are computed by full enumeration, so there is no sampling error and the
    only tolerance is floating point.
    """

    def __init__(self, g: ADMG, seed: int, n_levels: int = 2):
        import numpy as np

        self._np = np
        self.g = g
        self.card = n_levels
        self.order = list(g.vertices)
        self.scm = DiscreteSCM(g, random.Random(seed), card=n_levels)

    def observational(self):
        np = self._np
        table = self.scm._enumerate()
        arr = np.zeros((self.card,) * len(self.order))
        for cfg, p in table.items():
            arr[tuple(cfg)] += p
        total = arr.sum()
        if total <= 0:
            raise ValueError("degenerate observational distribution")
        return arr / total

    def interventional(self, do: dict[str, int], outcomes: Sequence[str]):
        np = self._np
        table = self.scm._enumerate(do=dict(do))
        total = sum(table.values())
        if total <= 0:
            raise ValueError("degenerate interventional distribution")
        idx = [self.order.index(v) for v in outcomes]
        arr = np.zeros((self.card,) * len(outcomes))
        for cfg, p in table.items():
            arr[tuple(cfg[i] for i in idx)] += p / total
        return arr


def make_scm(g: ADMG, seed: int, n_levels: int = 2) -> ArraySCM:
    return ArraySCM(g, seed=seed, n_levels=n_levels)
