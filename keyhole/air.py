"""Authorization Intermediate Representation (AIR): Python side.

Terms and predicates are plain JSON-compatible dicts, in exactly the shape the
Lean core (core/Main.lean) parses:

    TERM := {"param": NAME} | {"principal": ATTR} | {"field": NAME} | {"const": VALUE}
    PRED := True | False | {"eq": [TERM, TERM]} | {"member": [REL, TERM, TERM]}
          | {"and": [PRED, ...]} | {"or": [PRED, ...]}
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

AIR_VERSION = 1

Term = dict
Pred = Any  # bool | dict

# Verb vocabulary. Open by design: the Lean core checks each (resource, kind) generically
# (rows-touched ⊆ rows-allowed), so a new verb here + in the core's parseKind is a sound
# extension. `execute` is the first non-CRUD verb (e.g. running a private flow).
KINDS = ("read", "update", "delete", "create", "execute")
PARAM_SOURCES = ("path", "query", "body", "header", "cookie", "config")
# A `config` param names a server-configuration value (a field of a settings object).
# The wire form has its own Lean constructor and can be pinned by a deployment world. A policy
# may allow rows keyed by it (`config_keyed`) under a recorded operator assumption.
CONFIG_PREFIX = "config:"
PARAM_TYPES = ("uuid", "int", "str", "bool", "other")
PRINCIPAL_VIA = ("dependency", "middleware", "external", "none")
OPAQUE_REASONS = ("source_unavailable", "dynamic_call", "unsupported_pattern", "raw_sql")


def param(name: str) -> Term:
    return {"param": name}


def config_param(qualified: str) -> Term:
    return {"param": CONFIG_PREFIX + qualified}


def config(qualified: str) -> Term:
    return {"config": qualified}


def config_name(t: Any) -> str | None:
    if isinstance(t, dict) and len(t) == 1:
        if isinstance(t.get("config"), str):
            return t["config"]
        name = t.get("param")
        if isinstance(name, str) and name.startswith(CONFIG_PREFIX):
            return name[len(CONFIG_PREFIX):]
    return None


def is_config_term(t) -> bool:
    return config_name(t) is not None


def to_lean_term(term):
    name = config_name(term)
    return config(name) if name is not None else term


def to_lean_pred(pred):
    if isinstance(pred, list):
        return [to_lean_pred(p) for p in pred]
    if isinstance(pred, dict):
        if is_config_term(pred):
            return to_lean_term(pred)
        return {k: to_lean_pred(v) for k, v in pred.items()}
    return pred


def config_flags_in_pred(pred) -> dict[str, set[str]]:
    flags = {}
    todo = [pred]
    while todo:
        node = todo.pop()
        name = config_name(node)
        if name is not None:
            flags.setdefault(name, set())
        elif isinstance(node, dict):
            if "eq" in node:
                a, b = node["eq"]
                for term, other in ((a, b), (b, a)):
                    name = config_name(term)
                    if name is not None and other.get("const") in ("true", "false"):
                        flags.setdefault(name, set()).add(other["const"])
            todo.extend(node.values())
        elif isinstance(node, (list, tuple)):
            todo.extend(node)
    return flags


def config_atoms(pred) -> list:
    """Every `eq(field F, config:K)` atom (either orientation) anywhere in pred."""
    out, todo = [], [pred]
    while todo:
        node = todo.pop()
        if isinstance(node, dict):
            if "eq" in node:
                a, b = node["eq"]
                if is_config_term(b) and isinstance(a, dict) and "field" in a:
                    out.append(eq({"field": a["field"]}, config_param(config_name(b))))
                elif is_config_term(a) and isinstance(b, dict) and "field" in b:
                    out.append(eq({"field": b["field"]}, config_param(config_name(a))))
            else:
                todo.extend(node.values())
        elif isinstance(node, (list, tuple)):
            todo.extend(node)
    return out


def principal(attr: str) -> Term:
    return {"principal": attr}


def fld(name: str) -> Term:
    return {"field": name}


def const(value: Any) -> Term:
    if value is None:
        return {"const": None}
    if isinstance(value, bool):
        value = "true" if value else "false"
    return {"const": str(value)}


def eq(a: Term, b: Term) -> Pred:
    return {"eq": [a, b]}


def member(rel: str, subj: Term, obj: Term) -> Pred:
    return {"member": [rel, subj, obj]}


def and_(*ps: Pred) -> Pred:
    ps = [p for p in ps if p is not True]
    if any(p is False for p in ps):
        return False
    if not ps:
        return True
    return ps[0] if len(ps) == 1 else {"and": list(ps)}


def or_(*ps: Pred) -> Pred:
    ps = [p for p in ps if p is not False]
    if any(p is True for p in ps):
        return True
    if not ps:
        return False
    return ps[0] if len(ps) == 1 else {"or": list(ps)}


def show_term(t: Term) -> str:
    (k, v), = t.items()
    if k == "config":
        return CONFIG_PREFIX + v
    if k == "param":
        return v if v.startswith(CONFIG_PREFIX) else f"param.{v}"
    if k == "principal":
        return f"principal.{v}"
    if k == "field":
        return f"row.{v}"
    return repr(v)


def show_pred(p: Pred) -> str:
    if p is True or p is False:
        return str(p).lower()
    (k, v), = p.items()
    if k == "eq":
        return f"{show_term(v[0])} == {show_term(v[1])}"
    if k == "member":
        return f"{v[0]}({show_term(v[1])}, {show_term(v[2])})"
    joiner = " and " if k == "and" else " or "
    return "(" + joiner.join(show_pred(x) for x in v) + ")"


@dataclass
class Param:
    name: str
    source: str = "path"
    type: str = "str"
    attacker_controlled: bool = True

    def to_json(self) -> dict:
        return {"from": self.source, "type": self.type,
                "attacker_controlled": self.attacker_controlled}


@dataclass
class Fact:
    when: Pred
    then: Pred

    def to_json(self):
        return {"when": self.when, "then": self.then}


@dataclass
class Effect:
    kind: str
    resource: str
    selector: Pred
    guards: list = field(default_factory=list)
    line: int = 0
    assumed_from: str | None = None   # summary name if this effect came from an LLM summary
    helper_site: tuple | None = field(default=None, compare=False)

    uses_assumed_guard: bool = False

    facts: list[Fact] = field(default_factory=list)

    dep_chain: tuple[str, ...] = ()

    def to_json(self) -> dict:
        d = {"kind": self.kind, "resource": self.resource,
             "selector": self.selector, "guards": self.guards, "line": self.line}
        if self.dep_chain:
            d["dep_chain"] = list(self.dep_chain)
        if self.facts:
            d["facts"] = [f.to_json() for f in self.facts]
        if self.uses_assumed_guard:
            d["uses_assumed_guard"] = True
        if self.assumed_from:
            d["assumed_from"] = self.assumed_from
        return d


@dataclass
class Opaque:
    call: str
    reason: str
    line: int = 0
    # Opacity has two independent consequences for a verdict:
    #   may_block        - an unmodeled guard/denial might exist here, so a Lean
    #                      counterexample that passes this point is only a lead
    #                      (blocks VIOLATION).
    #   may_have_effects - an unmodeled read/write might exist here, so the modeled
    #                      effects may be incomplete (blocks SAFE / no_effects).
    may_block: bool = True
    may_have_effects: bool = True
    # What an assumption would have to name to make this opaque go away: the callee's
    # resolved symbol, or `function :: callee text` for a call site with no identity.
    target: str | None = None
    origin: str | None = None     # file:line where the unmodeled call is written
    # Symbols of the helper calls (innermost first) through which this opaque reached the
    # endpoint.  An assumption on any of them accounts for it as well.
    via: tuple = ()
    helper_site: tuple | None = field(default=None, compare=False)

    dep_chain: tuple[str, ...] = ()

    def to_json(self) -> dict:
        data = {"call": self.call, "reason": self.reason, "line": self.line,
                "may_block": self.may_block, "may_have_effects": self.may_have_effects}
        if self.dep_chain:
            data["dep_chain"] = list(self.dep_chain)
        if self.target:
            data["target"] = self.target
        if self.origin:
            data["origin"] = self.origin
        if self.via:
            data["via"] = list(self.via)
        return data


@dataclass
class UnmodeledCheck:
    expression: str
    line: int = 0
    origin: str | None = field(default=None, compare=False)
    helper_site: tuple | None = field(default=None, compare=False)

    oracle_target: str | None = None

    dep_chain: tuple[str, ...] = ()

    def to_json(self) -> dict:
        return {"expression": self.expression, "line": self.line,
                **({"dep_chain": list(self.dep_chain)} if self.dep_chain else {})}


@dataclass
class AuthBoundary:
    provider: str
    chain: tuple[str, ...]
    status: str
    reasons: list[str] = field(default_factory=list)
    param_closure: list[str] = field(default_factory=list)
    config_conditions: list[tuple[str, str]] = field(default_factory=list)
    side_effects: list[str] = field(default_factory=list)
    routes: list[str] = field(default_factory=list)
    internal_effects: int = 0
    internal_opaques: int = 0

    def to_json(self):
        from dataclasses import asdict
        return asdict(self)


@dataclass
class Endpoint:
    method: str
    path: str
    file: str
    line: int
    principal_binding: str | None = None
    principal_via: str = "none"
    params: dict = field(default_factory=dict)
    effects: list = field(default_factory=list)
    opaque: list = field(default_factory=list)
    unmodeled_checks: list = field(default_factory=list)
    # Assumption provenance: id -> human-readable reason for EVERY unproven claim this
    # endpoint's model rests on (a suppressed call, a declared guard, an unreviewed
    # summary, an identity fact, ...).  It is a set and only ever grows; a verdict may be
    # clean green only if it is empty.
    assumptions: dict = field(default_factory=dict)
    helper_sites: set = field(default_factory=set, compare=False)

    uses_assumed_guard: bool = False

    world_pruned: list[tuple[str, str, str]] = field(default_factory=list)
    auth_boundaries: tuple[str, ...] = ()
    boundary_records: dict = field(default_factory=dict, repr=False)
    auth_blockers: set[str] = field(default_factory=set)

    @property
    def key(self) -> str:
        return f"{self.method} {self.path}"

    def to_json(self) -> dict:
        return {
            "air_version": AIR_VERSION,
            "endpoint": self.key,
            "source": f"{self.file}:{self.line}",
            "principal": {"binding": self.principal_binding, "via": self.principal_via},
            "params": {k: p.to_json() for k, p in self.params.items()},
            "effects": [e.to_json() for e in self.effects],
            "opaque": [o.to_json() for o in self.opaque],
            "unmodeled_checks": [c.to_json() for c in self.unmodeled_checks],
            "assumptions": [{"id": key, "reason": self.assumptions[key]}
                            for key in sorted(self.assumptions)],
        }
