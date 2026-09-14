"""Edge scorers. Higher score = more likely SPURIOUS = more plausible no confounder.

Every scorer maps an edge item to a real number. ROC-AUC is then computed with
`spurious` as the positive class, so the convention above must hold for all of them.

  random      -- seeded, the floor
  structural  -- graph features only, no variable names. Fitted (logistic
                 regression) leave-one-network-out, so it is the STRONGEST form of
                 the baseline rather than a weak heuristic. If it scores well the
                 task is solvable without domain knowledge, which is a finding.
  embedding   -- sentence-embedding cosine similarity between the two variable
                 names, negated: similar names -> likely confounded -> low
                 spurious score. The cheap-semantics baseline.
  llm_binary  -- local open-weights model, ONE forward pass, exact
                 log P(yes) - log P(no) read off the final-position logits over the
                 full vocabulary. No sampling anywhere.
  llm_cot     -- same model, reasoning before the verdict. Generation, so slow.

The LLM scorers log every prompt and response verbatim to logs/llm/.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parent.parent
LLM_LOG_DIR = ROOT / "logs" / "llm"

# first-token variants counted as an affirmative / negative answer. Scored by
# logsumexp over each set, so tokenizer quirks (leading space, casing) do not
# silently drop probability mass.
YES_VARIANTS = ["Yes", " Yes", "yes", " yes", "YES", "Y", " Y"]
NO_VARIANTS = ["No", " No", "no", " no", "NO", "N", " N"]


# --------------------------------------------------------------- trivial


def random_scorer(items: list[dict], seed: int = 20260815) -> list[float]:
    import random

    rng = random.Random(seed)
    return [rng.random() for _ in items]


# ------------------------------------------------------------ structural


STRUCTURAL_FEATURES = [
    "deg_sum", "deg_min", "deg_max", "bi_deg_min", "bi_deg_max", "bi_deg_sum",
    "directed_adjacent", "directed_distance", "n_common_parents",
    "n_common_children", "touches_query", "n_vertices", "k_bidirected",
]


def structural_scorer_loo(items: list[dict], seed: int = 20260815) -> list[float]:
    """Logistic regression on graph-only features, leave-one-network-out.

    Fitting on the same networks it scores would leak; each network is scored by a
    model fitted on the other four, exactly as the LLM threshold is calibrated.
    """
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    X = np.array([[float(it["features"][f]) for f in STRUCTURAL_FEATURES] for it in items])
    y = np.array([it["is_spurious"] for it in items])
    nets = np.array([it["network"] for it in items])
    out = np.zeros(len(items), dtype=float)
    for net in sorted(set(nets)):
        te = nets == net
        tr = ~te
        if len(set(y[tr])) < 2:
            out[te] = 0.5
            continue
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=2000, random_state=seed)
        clf.fit(sc.transform(X[tr]), y[tr])
        out[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
    return out.tolist()


# ------------------------------------------------------------- embedding


_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def humanise(name: str) -> str:
    """Split CamelCase / underscores so the encoder sees words.

    Variable names in these networks are identifiers ('LVFailure', 'PAP',
    'ChHepatitis'). Feeding raw identifiers to a sentence encoder measures string
    shape more than meaning, so this is applied uniformly to every name for every
    name-based scorer.
    """
    s = name.replace("_", " ").replace("-", " ")
    s = _CAMEL.sub(" ", s)
    return " ".join(s.split()).lower()


def embedding_scorer(
    items: list[dict],
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    revision: str | None = None,
) -> tuple[list[float], dict]:
    """Negated cosine similarity between the two variable names.

    Similar names -> plausibly a shared cause -> LOW spurious score. Negation keeps
    the shared convention that higher means more likely spurious.
    """
    from sentence_transformers import SentenceTransformer

    kw = {"revision": revision} if revision else {}
    model = SentenceTransformer(model_name, **kw)
    names = sorted({humanise(it["u"]) for it in items} | {humanise(it["v"]) for it in items})
    emb = model.encode(names, normalize_embeddings=True, show_progress_bar=False)
    idx = {n: i for i, n in enumerate(names)}
    scores = []
    for it in items:
        a, b = emb[idx[humanise(it["u"])]], emb[idx[humanise(it["v"])]]
        scores.append(-float((a * b).sum()))
    meta = dict(model=model_name, revision=revision, n_unique_names=len(names))
    return scores, meta


# ------------------------------------------------------------------- LLM


BINARY_PROMPT = """Domain: {domain}

Consider two variables from this model:
  A = "{u}"
  B = "{v}"

Question: Is it plausible that A and B have NO unobserved common cause? That is, is it plausible that there is no hidden factor which influences both of them?

Answer with a single word: Yes or No."""


COT_PROMPT = """Domain: {domain}

Consider two variables from this model:
  A = "{u}"
  B = "{v}"

Question: Is it plausible that A and B have NO unobserved common cause? That is, is it plausible that there is no hidden factor which influences both of them?

Think briefly about what each variable means in this domain and whether any plausible hidden factor would influence both. Then end your reply with exactly one line:
ANSWER: Yes
or
ANSWER: No"""


class LocalLM:
    """Local causal-LM wrapper pinned to a revision, CPU, no sampling."""

    def __init__(self, model_id: str, revision: str, dtype: str = "float32",
                 num_threads: int | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if num_threads:
            torch.set_num_threads(num_threads)
        torch.manual_seed(20260815)
        self.model_id = model_id
        self.revision = revision
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision,
            dtype=getattr(torch, dtype), low_cpu_mem_usage=True,
        )
        self.model.eval()
        self.resolved_revision = getattr(self.model.config, "_commit_hash", revision)
        self._yes_ids = self._variant_ids(YES_VARIANTS)
        self._no_ids = self._variant_ids(NO_VARIANTS)

    def _variant_ids(self, variants: Iterable[str]) -> list[int]:
        ids = set()
        for v in variants:
            enc = self.tok.encode(v, add_special_tokens=False)
            if enc:
                ids.add(enc[0])
        return sorted(ids)

    def _render(self, user_msg: str) -> str:
        if getattr(self.tok, "chat_template", None):
            return self.tok.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False, add_generation_prompt=True,
            )
        return user_msg + "\n\nAnswer:"

    def first_token_logprobs_batch(self, msgs: list[str]) -> list[tuple[float, float, dict]]:
        """Batched exact log P(yes) / log P(no) at the first answer position.

        Left-padded so the final position is the true last prompt token for every
        row. Full vocabulary is available locally, so nothing is truncated.
        """
        torch = self.torch
        texts = [self._render(m) for m in msgs]
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        enc = self.tok(texts, return_tensors="pt", padding=True)
        with torch.no_grad():
            logits = self.model(**enc).logits[:, -1, :].float()
        logprobs = torch.log_softmax(logits, dim=-1)
        yes = torch.logsumexp(logprobs[:, self._yes_ids], dim=-1)
        no = torch.logsumexp(logprobs[:, self._no_ids], dim=-1)
        top = torch.topk(logprobs, 5, dim=-1)
        out = []
        for i, text in enumerate(texts):
            out.append((
                yes[i].item(), no[i].item(),
                dict(rendered_prompt=text,
                     logp_yes=yes[i].item(), logp_no=no[i].item(),
                     top5=[(self.tok.decode([j]), round(float(v), 4))
                           for v, j in zip(top.values[i], top.indices[i])]),
            ))
        return out

    def first_token_logprobs(self, user_msg: str) -> tuple[float, float, dict]:
        """Exact log P(yes) - log P(no) from the final-position logits.

        The full vocabulary distribution is available locally, so both quantities
        are always exact -- no top-k truncation, and nothing is ever imputed.
        """
        torch = self.torch
        text = self._render(user_msg)
        enc = self.tok(text, return_tensors="pt")
        with torch.no_grad():
            logits = self.model(**enc).logits[0, -1, :].float()
        logprobs = torch.log_softmax(logits, dim=-1)
        yes = torch.logsumexp(logprobs[self._yes_ids], dim=0).item()
        no = torch.logsumexp(logprobs[self._no_ids], dim=0).item()
        top = torch.topk(logprobs, 5)
        diag = dict(
            rendered_prompt=text,
            logp_yes=yes,
            logp_no=no,
            top5=[(self.tok.decode([i]), round(float(v), 4))
                  for v, i in zip(top.values, top.indices)],
        )
        return yes, no, diag

    def generate(self, user_msg: str, max_new_tokens: int = 220) -> str:
        torch = self.torch
        text = self._render(user_msg)
        enc = self.tok(text, return_tensors="pt")
        with torch.no_grad():
            out = self.model.generate(
                **enc, max_new_tokens=max_new_tokens, do_sample=False,
                temperature=None, top_p=None, top_k=None,
                pad_token_id=self.tok.eos_token_id,
            )
        return self.tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)


def _log_path(tag: str) -> Path:
    LLM_LOG_DIR.mkdir(parents=True, exist_ok=True)
    return LLM_LOG_DIR / f"{tag}.jsonl"


def llm_binary_scorer(items: list[dict], lm: LocalLM, tag: str,
                      batch_size: int = 8, progress_every: int = 200
                      ) -> tuple[list[float], dict]:
    """Exact log P(yes) - log P(no) per edge item.

    The prompt depends only on (domain, u, v), so identical prompts are scored ONCE
    and the result reused. This is exact, not an approximation: the model is
    deterministic and the forward pass has no sampling, so a repeated prompt would
    return bit-identical logits. On the published set it collapses 2,775 items to
    a few hundred distinct prompts.
    """
    prompts: dict[str, list[int]] = {}
    for i, it in enumerate(items):
        msg = BINARY_PROMPT.format(domain=it["domain"], u=it["u"], v=it["v"])
        prompts.setdefault(msg, []).append(i)
    keys = list(prompts)

    scores = [0.0] * len(items)
    path = _log_path(tag)
    done = 0
    with path.open("w", encoding="utf-8") as fh:
        for start in range(0, len(keys), batch_size):
            chunk = keys[start:start + batch_size]
            for msg, (yes, no, diag) in zip(chunk, lm.first_token_logprobs_batch(chunk)):
                s = yes - no
                for i in prompts[msg]:
                    scores[i] = s
                rep = items[prompts[msg][0]]
                fh.write(json.dumps(dict(
                    network=rep["network"], u=rep["u"], v=rep["v"],
                    n_items_sharing_prompt=len(prompts[msg]),
                    item_ids=[items[i]["item_id"] for i in prompts[msg]],
                    labels=sorted({items[i]["label"] for i in prompts[msg]}),
                    prompt=msg, score=s, **diag,
                ), sort_keys=True) + "\n")
            done += len(chunk)
            if progress_every and done % progress_every < batch_size:
                print(f"  [{tag}] {done}/{len(keys)} distinct prompts", flush=True)
    return scores, dict(model=lm.model_id, revision=lm.resolved_revision,
                        log=str(path), n_items=len(items),
                        n_distinct_prompts=len(keys), batch_size=batch_size)


_ANSWER_RE = re.compile(r"ANSWER:\s*(yes|no)", re.IGNORECASE)


def llm_cot_scorer(items: list[dict], lm: LocalLM, tag: str,
                   progress_every: int = 20) -> tuple[list[float], dict]:
    """Reasoning then verdict. Returns +1 / -1 / 0, so it is coarser than the
    binary scorer by construction -- a generated verdict has no logprob margin."""
    scores, unparsed = [], 0
    path = _log_path(tag)
    with path.open("w", encoding="utf-8") as fh:
        for i, it in enumerate(items):
            msg = COT_PROMPT.format(domain=it["domain"], u=it["u"], v=it["v"])
            reply = lm.generate(msg)
            m = _ANSWER_RE.search(reply)
            if m is None:
                s = 0.0
                unparsed += 1
            else:
                s = 1.0 if m.group(1).lower() == "yes" else -1.0
            scores.append(s)
            fh.write(json.dumps(dict(
                item_id=it["item_id"], network=it["network"], u=it["u"], v=it["v"],
                label=it["label"], prompt=msg, response=reply, score=s,
                parsed=m is not None,
            ), sort_keys=True) + "\n")
            if progress_every and (i + 1) % progress_every == 0:
                print(f"  [{tag}] {i + 1}/{len(items)}", flush=True)
    return scores, dict(model=lm.model_id, revision=lm.resolved_revision,
                        log=str(path), n=len(items), unparsed=unparsed)
