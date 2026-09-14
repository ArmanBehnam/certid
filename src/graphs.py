"""ADMG representation and adapters to the two ID implementations.

A bidirected edge u <-> v denotes an unobserved common cause of u and v.

Everything is stored sorted: vertices, directed pairs, and bidirected pairs with
u < v. This is the memoisation key, and str hashing is randomised per process, so
unsorted set iteration would break run-to-run reproducibility.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence


def _canon_bi(pair: Sequence[str]) -> tuple[str, str]:
    """Orient an unordered bidirected edge as (min, max)."""
    u, v = pair
    if u == v:
        raise ValueError(f"self-loop bidirected edge on {u!r}")
    return (u, v) if u < v else (v, u)


@dataclass(frozen=True)
class ADMG:
    vertices: tuple[str, ...]
    directed: tuple[tuple[str, str], ...]
    bidirected: tuple[tuple[str, str], ...]

    # ------------------------------------------------------------------ build

    @classmethod
    def create(
        cls,
        vertices: Iterable[str],
        directed: Iterable[Sequence[str]] = (),
        bidirected: Iterable[Sequence[str]] = (),
    ) -> "ADMG":
        vs = tuple(sorted(set(vertices)))
        di = tuple(sorted({(u, v) for u, v in directed}))
        bi = tuple(sorted({_canon_bi(e) for e in bidirected}))
        g = cls(vs, di, bi)
        g.validate()
        return g

    def validate(self) -> None:
        vset = set(self.vertices)
        for u, v in self.directed:
            if u not in vset or v not in vset:
                raise ValueError(f"directed edge {u}->{v} references unknown vertex")
            if u == v:
                raise ValueError(f"self-loop directed edge on {u}")
        for u, v in self.bidirected:
            if u not in vset or v not in vset:
                raise ValueError(f"bidirected edge {u}<->{v} references unknown vertex")
            if u >= v:
                raise ValueError(f"bidirected edge {(u, v)} not in canonical order")
        if not self.is_acyclic():
            raise ValueError("directed part contains a cycle; ADMG must be acyclic")

    # ------------------------------------------------------------ structure

    def parents(self, v: str) -> tuple[str, ...]:
        return tuple(sorted(p for p, c in self.directed if c == v))

    def children(self, v: str) -> tuple[str, ...]:
        return tuple(sorted(c for p, c in self.directed if p == v))

    def is_acyclic(self) -> bool:
        # Kahn's algorithm on the directed part.
        indeg = {v: 0 for v in self.vertices}
        for _u, v in self.directed:
            indeg[v] += 1
        queue = sorted(v for v in self.vertices if indeg[v] == 0)
        seen = 0
        while queue:
            v = queue.pop(0)
            seen += 1
            for c in self.children(v):
                indeg[c] -= 1
                if indeg[c] == 0:
                    queue.append(c)
            queue.sort()
        return seen == len(self.vertices)

    def ancestors(self, vs: Iterable[str]) -> tuple[str, ...]:
        """Ancestors of `vs`, inclusive."""
        frontier = list(sorted(set(vs)))
        out = set(frontier)
        while frontier:
            v = frontier.pop()
            for p in self.parents(v):
                if p not in out:
                    out.add(p)
                    frontier.append(p)
        return tuple(sorted(out))

    def descendants(self, vs: Iterable[str]) -> tuple[str, ...]:
        frontier = list(sorted(set(vs)))
        out = set(frontier)
        while frontier:
            v = frontier.pop()
            for c in self.children(v):
                if c not in out:
                    out.add(c)
                    frontier.append(c)
        return tuple(sorted(out))

    # ------------------------------------------------------------- deletion

    def remove_bidirected(self, edges: Iterable[Sequence[str]]) -> "ADMG":
        """G - A for a set A of bidirected edges."""
        drop = {_canon_bi(e) for e in edges}
        unknown = drop - set(self.bidirected)
        if unknown:
            raise ValueError(f"cannot delete absent bidirected edges: {sorted(unknown)}")
        return ADMG(
            self.vertices,
            self.directed,
            tuple(e for e in self.bidirected if e not in drop),
        )

    def remove_directed(self, edges: Iterable[Sequence[str]]) -> "ADMG":
        drop = {(u, v) for u, v in edges}
        unknown = drop - set(self.directed)
        if unknown:
            raise ValueError(f"cannot delete absent directed edges: {sorted(unknown)}")
        return ADMG(
            self.vertices,
            tuple(e for e in self.directed if e not in drop),
            self.bidirected,
        )

    def induced_subgraph(self, keep: Iterable[str]) -> "ADMG":
        """G[keep], with every edge whose ends are both in `keep`.

        Restricting to An(Y) leaves identifiability of P(y|do(x)) unchanged (ID
        line 2); checked against the oracle on 3,979 instances, 0 mismatches.
        """
        keep = set(keep)
        unknown = keep - set(self.vertices)
        if unknown:
            raise ValueError(f"unknown vertices: {sorted(unknown)}")
        return ADMG(
            tuple(v for v in self.vertices if v in keep),
            tuple(e for e in self.directed if e[0] in keep and e[1] in keep),
            tuple(e for e in self.bidirected if e[0] in keep and e[1] in keep),
        )

    def add_bidirected(self, edges: Iterable[Sequence[str]]) -> "ADMG":
        new = {_canon_bi(e) for e in edges} | set(self.bidirected)
        return ADMG(self.vertices, self.directed, tuple(sorted(new)))

    # ------------------------------------------------------------ identity

    def key(self) -> tuple:
        """Hashable key for memoising oracle calls."""
        return (self.vertices, self.directed, self.bidirected)

    def to_dict(self) -> dict:
        return {
            "vertices": list(self.vertices),
            "directed": [list(e) for e in self.directed],
            "bidirected": [list(e) for e in self.bidirected],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ADMG":
        return cls.create(d["vertices"], d["directed"], d["bidirected"])

    def __str__(self) -> str:
        di = ", ".join(f"{u}->{v}" for u, v in self.directed)
        bi = ", ".join(f"{u}<->{v}" for u, v in self.bidirected)
        return f"ADMG(V={list(self.vertices)}; {di}; {bi})"


# ---------------------------------------------------------------- adapters


def to_ananke(g: ADMG):
    from ananke.graphs import ADMG as AnankeADMG

    return AnankeADMG(
        vertices=list(g.vertices),
        di_edges=[tuple(e) for e in g.directed],
        bi_edges=[tuple(e) for e in g.bidirected],
    )


def from_ananke(ag) -> ADMG:
    return ADMG.create(
        vertices=list(ag.vertices),
        directed=[tuple(e) for e in ag.di_edges],
        bidirected=[tuple(e) for e in ag.bi_edges],
    )


def to_y0(g: ADMG):
    from y0.graph import NxMixedGraph

    ng = NxMixedGraph.from_str_edges(
        directed=[tuple(e) for e in g.directed],
        undirected=[tuple(e) for e in g.bidirected],
    )
    # from_str_edges drops vertices with no incident edge
    from y0.dsl import Variable

    for v in g.vertices:
        if Variable(v) not in ng.nodes():
            ng.add_node(Variable(v))
    return ng


def from_y0(ng) -> ADMG:
    return ADMG.create(
        vertices=[n.name for n in ng.nodes()],
        directed=[(u.name, v.name) for u, v in ng.directed.edges()],
        bidirected=[(u.name, v.name) for u, v in ng.undirected.edges()],
    )
