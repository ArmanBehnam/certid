# Instance file format

All files are JSON Lines: one JSON object per line, UTF-8, no trailing commas.
The same files also sit under `results/`, where the code reads them.
`SHA256SUMS` in this directory shows the two copies are byte-identical.

## Graph encoding (shared by every file)

`graph` is an acyclic directed mixed graph (ADMG):

```
{"vertices":   ["A","B","C"],
 "directed":   [["A","B"], ["B","C"]],      # A -> B, B -> C
 "bidirected": [["A","C"]]}                 # A <-> C : an unobserved common cause
```

Vertices are sorted. Directed edges are `[parent, child]`. Bidirected edges are
unordered and stored with the lexicographically smaller name first. The directed
part is acyclic. `src/graphs.py` is the reference implementation of this form and
of the adapters to both identification libraries.

Every file names a query `P(y | do(x))` through the fields `x` and `y`. Both are
single vertices. `x` is always an ancestor of `y`.

## 06_idbench_instances.jsonl (600 records)

The main identifiability pool. 480 `random` instances over a grid of vertex count
and bidirected density, and 120 `published` instances obtained by latent
projection of five Bayesian networks from the bnlearn repository (asia, child,
insurance, alarm, hepar2). Balanced: 300 identifiable, 300 not.

| field | meaning |
|---|---|
| `family` | `random` or `published` |
| `identifiable` | the certified label: does `P(y \| do(x))` identify from `P(V)` under `graph`. Decided by both identification implementations, which agreed on every record |
| `n_vertices`, `n_directed`, `n_bidirected` | sizes |
| `bidirected_density`, `cell_n`, `cell_p_bi` | the generating grid cell (random family) |
| `network` | source network (published family) |
| `instance_id` | stable id |

Eight `(graph, x, y)` triples occur more than once in this file (580 distinct out
of 600). This is a property of the sampler and is recorded here rather than
corrected, because every reported number was computed over the 600 records.

## 08_scale_instances.jsonl (600 records)

The scale grid: 100 instances at each nominal size in {10, 15, 20, 30, 40, 50},
50 identifiable and 50 not per size. Edges per vertex are held constant across
sizes (`p_dir = 3.1/(n-1)`, `p_bi = 2.0/(n-1)`). The graph is presented whole;
`n_relevant` is the size of `An(y)`, the part of the graph that bears on the
query, and `n_bidirected_relevant` counts bidirected edges inside it.

## 07_repair_instances.jsonl (300 records)

The 300 non-identifiable records of the main pool, each with its frontier.

| field | meaning |
|---|---|
| `frontier` | list of frontier elements; each element is a list of bidirected edges whose deletion makes the query identifiable and which is minimal under set inclusion |
| `frontier_sizes` | sizes of the elements |
| `n_frontier` | number of elements |
| `frontier_method` | `exhaustive_pruned` (exact, used when `n_bidirected <= 15`) or `randomised_greedy_80` (an estimate; measured recall is in `results/02_greedy_recall.json`) |
| `frontier_exact` | true iff the method was exhaustive |
| `oracle_calls` | identification calls spent computing it |

## 03_instances.jsonl (200 records) and 05_novel_instances.jsonl (144 records)

Semi-synthetic instances with certified per-edge labels, used for the edge task.
Built from a published network (`03`) or a hand-written domain (`05`) by marking
a root-closed subset of vertices unobserved, projecting, and then injecting
spurious bidirected edges matched to the real ones on structural features.

| field | meaning |
|---|---|
| `network` | source network or domain |
| `latent` | the vertices marked unobserved |
| `projected_graph` | the latent projection before spurious edges were added |
| `real_edges` | bidirected edges that follow from the projection; assuming one away contradicts the reference model |
| `spurious_edges` | injected bidirected edges; no common cause exists in the reference model |
| `graph` | `projected_graph` plus `spurious_edges`, restricted to `An(y)` (`restricted_to`) |
| `gating_label` | `repairable` if the query identifies once every spurious edge is removed, else `unrepairable` |
| `correct_action` | `accept` or `abstain`, implied by `gating_label` |
| `gold`, `gold_size` | greedy minimisation started from the spurious set; a frontier element containing no real edge |
| `frontier`, `n_frontier`, ... | as in 07 |
| `n_frontier_gold_consistent` | frontier elements that contain no real edge |
| `n_frontier_deletes_real` | frontier elements that delete at least one real edge |
| `k`, `n_real`, `n_spurious` | counts of bidirected edges in `graph` |

The identification decision behind every `identifiable`, `gating_label` and
`frontier` value is a theorem about the graph, produced by the ID algorithm as
implemented in two independent libraries. No label in these files was assigned
by a person.
