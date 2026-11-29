"""Helper summaries (step 2b).

When the parser cannot see inside a call (for example a compiled or installed
package), a summary describes what the call does in AIR terms. Summaries are
normally drafted once by an LLM and then committed, so every later run reads
the same file and results are deterministic. Use `keyhole summarize` to draft guard summaries.
Guard terms are {arg: name}, {arg_field: [name, attribute]}, and scalar
constants (also {const: value}). Predicates use AIR eq/member/and/or or booleans.

File: .keyhole/summaries/<dotted.call.name>.yaml

    call: storage.load_doc
    args: [db, doc_id]            # positional parameter names
    status: assumed               # or: reviewed
    evidence: "SELECT * FROM documents WHERE id = :doc_id"   # quoted source, optional
    returns:
      kind: read
      resource: Document
      selector: {eq: [{field: id}, {arg: doc_id}]}
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import sys

import yaml

from .guard_summaries import source_for, validate_guard


@dataclass
class Summary:
    call: str
    args: list
    status: str
    kind: str
    resource: str
    selector: object
    evidence: str | None = None

    @property
    def reviewed(self) -> bool:
        return self.status == "reviewed"


class Summaries(dict):
    """Keep effect summaries in the original mapping and guard contracts separately."""

    def __init__(self):
        super().__init__()
        self.guards = {}
        self.rejections = {}
        self.candidates = None


def load_summaries(repo: Path) -> Summaries:
    out = Summaries()
    d = Path(repo) / ".keyhole" / "summaries"
    if not d.is_dir():
        return out
    for f in sorted(d.glob("*.yaml")):
        data = yaml.safe_load(f.read_text()) or {}
        if data.get("kind") == "refuted":
            continue
        if data.get("kind") == "guard":
            call = data.get("call")
            try:
                if not isinstance(call, str):
                    raise ValueError("missing call name")
                if call in out.guards or call in out.rejections:
                    raise ValueError("duplicate guard summary")
                source = data.get("source")
                if not isinstance(source, dict):
                    raise ValueError("missing source")
                helper = source_for(repo, source.get("file"), call)
                out.guards[call] = validate_guard(data, helper)
            except (ValueError, SyntaxError, RecursionError) as exc:
                print(f"{f}: rejected: {exc}", file=sys.stderr)
                if isinstance(call, str):
                    out.guards.pop(call, None)
                    out.rejections[call] = str(exc)
            continue
        ret = data.get("returns") or {}
        s = Summary(call=data["call"], args=list(data.get("args") or []),
                    status=str(data.get("status", "assumed")),
                    kind=ret.get("kind", "read"), resource=ret["resource"],
                    selector=ret.get("selector", True), evidence=data.get("evidence"))
        out[s.call] = s
    return out


def instantiate(pred, bind, bind_field=None):
    """Replace {"arg": name} terms in a summary predicate using bind(name) -> term|None."""
    if pred is True or pred is False:
        return pred
    (k, v), = pred.items()
    if k in ("and", "or"):
        parts = [instantiate(p, bind, bind_field) for p in v]
        return None if any(p is None for p in parts) else {k: parts}
    if k == "eq":
        terms = [_term(t, bind, bind_field) for t in v]
        return None if any(t is None for t in terms) else {"eq": terms}
    if k == "member":
        terms = [_term(t, bind, bind_field) for t in v[1:]]
        return None if any(t is None for t in terms) else {"member": [v[0], *terms]}
    return None


def _term(t, bind, bind_field):
    if bind_field and isinstance(t, dict) and "arg_field" in t:
        return bind_field(*t["arg_field"])
    if isinstance(t, dict) and "arg" in t:
        return bind(t["arg"])
    return t
