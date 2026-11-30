"""Policy file (keyhole.policy.yaml) loading.

Example:

    principal:
      id: current_user.id
      bypass: current_user.is_superuser     # optional: superusers may access everything
    relations:
      member: {table: folder_members, subject: user_id, object: folder_id}
    resources:
      Document:
        confirmed: true                      # a developer reviewed these rules
        read:   owner(owner_id) or visibility == 'public'
        update: owner(owner_id)
        delete: owner(owner_id)
        create: owner(owner_id)

Rule expressions:
    owner(FIELD)            row.FIELD == principal.<id attr>
    member(FIELD)           the caller is in relation `member` with row.FIELD
    member(REL, FIELD)      the caller is in named relation REL with row.FIELD
    member(REL, "obj")      the caller is in named relation REL with a constant object
    principal.ATTR          the principal attribute equals true
    FIELD == 'const'        row.FIELD equals a constant
    FIELD == principal.X    row.FIELD equals a principal attribute
    true | false, and, or, parentheses
A missing kind means deny.

Config-keyed rows (principal-independent):

      User:
        read: owner(id)
        config_keyed: [read]   # a read whose selector pins a column to a server
                               # configuration value (e.g. username == the
                               # configured SUPERUSER) is allowed for anyone

`config_keyed` extends the kind's allow-predicate with `row.F == config:K` for every
config atom the adapter extracted for that resource and kind.  It rests on the recorded
assumption that configuration values are operator-controlled, so such a proof is never
clean SAFE.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from . import air

_TOKEN = re.compile(r"\s*(\(|\)|,|==|'[^']*'|\"[^\"]*\"|[A-Za-z_][A-Za-z0-9_.]*|\d+)")


class PolicyError(ValueError):
    pass


@dataclass
class Policy:
    rules: dict = field(default_factory=dict)        # (resource, kind) -> pred
    confirmed: dict = field(default_factory=dict)    # resource -> bool
    id_attr: str = "id"
    principal_dependencies: set[str] = field(default_factory=set)
    principal_types: set[str] = field(default_factory=set)
    superuser_dependencies: set[str] = field(default_factory=set)
    superuser_types: set[str] = field(default_factory=set)
    helper_guards: dict[str, air.Pred] = field(default_factory=dict)
    ignored_calls: set[str] = field(default_factory=set)
    # resource -> kinds whose rows may be selected by a server-configuration key
    config_keyed: dict[str, set[str]] = field(default_factory=dict)
    metadata: dict[str, str] = field(default_factory=dict)

    auth_boundary: str = "report"
    orm_session_only: bool = False

    def to_json(self) -> list:
        return [{"resource": r, "kind": k, "allow": p} for (r, k), p in self.rules.items()]

    def allows_config_keyed(self, resource: str, kind: str) -> bool:
        return kind in self.config_keyed.get(resource, ())

    def is_confirmed(self, resource: str) -> bool:
        return "generated_by" not in self.metadata and self.confirmed.get(resource, False)

    def rule(self, resource: str, kind: str):
        return self.rules.get((resource, kind), False)


class _Parser:
    def __init__(self, text: str, id_attr: str):
        self.toks = _tokenize(text)
        self.i = 0
        self.id_attr = id_attr

    def peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else None

    def take(self, expected=None):
        tok = self.peek()
        if tok is None or (expected and tok != expected):
            raise PolicyError(f"expected {expected or 'token'}, got {tok!r}")
        self.i += 1
        return tok

    def parse(self):
        p = self.disj()
        if self.peek() is not None:
            raise PolicyError(f"unexpected {self.peek()!r}")
        return p

    def disj(self):
        parts = [self.conj()]
        while self.peek() == "or":
            self.take()
            parts.append(self.conj())
        return air.or_(*parts)

    def conj(self):
        parts = [self.atom()]
        while self.peek() == "and":
            self.take()
            parts.append(self.atom())
        return air.and_(*parts)

    def atom(self):
        tok = self.take()
        if tok == "(":
            p = self.disj()
            self.take(")")
            return p
        if tok == "true":
            return True
        if tok == "false":
            return False
        if tok in ("owner", "member", "is_null") and self.peek() == "(":
            self.take("(")
            f = self.take()
            relation = "member"
            if tok == "member" and self.peek() == ",":
                self.take(",")
                relation, f = f, self.take()
                if not relation.isidentifier() or not (f.isidentifier() or f[0] in "'\""):
                    raise PolicyError("member expects a relation name and a field name or quoted object")
            self.take(")")
            if tok == "is_null":
                return air.eq(air.fld(f), air.const(None))
            if tok == "owner":
                return air.eq(air.fld(f), air.principal(self.id_attr))
            obj = air.const(f[1:-1]) if f[0] in "'\"" else air.fld(f)
            return air.member(relation, air.principal(self.id_attr), obj)
        lhs = self.term(tok, side="lhs")
        if tok.startswith("principal.") and self.peek() != "==" and tok[10:].isidentifier():
            return air.eq(lhs, air.const(True))
        self.take("==")
        rhs = self.term(self.take(), side="rhs")
        return air.eq(lhs, rhs)

    def term(self, tok: str, side: str):
        if tok[0] in "'\"":
            return air.const(tok[1:-1])
        if tok.isdigit():
            return air.const(tok)
        if tok.startswith("principal."):
            return air.principal(tok.split(".", 1)[1])
        return air.fld(tok)


def _tokenize(text: str) -> list:
    out, pos = [], 0
    text = text.strip()
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m:
            raise PolicyError(f"cannot parse policy near: {text[pos:]!r}")
        out.append(m.group(1))
        pos = m.end()
    return out


def parse_rule(text, id_attr: str = "id"):
    if isinstance(text, bool):
        return text
    return _Parser(str(text), id_attr).parse()


def load_policy(path: str | Path) -> Policy:
    return parse_policy(yaml.safe_load(Path(path).read_text()) or {})


def parse_policy(data: dict) -> Policy:
    pr = data.get("principal", {}) or {}
    id_attr = str(pr.get("id", "current_user.id")).split(".")[-1]
    bypass = pr.get("bypass")
    bypass_pred = air.eq(air.principal(str(bypass).split(".")[-1]), air.const("true")) if bypass else None
    boundary_mode = (pr.get("boundary") or {}).get("mode", "report")
    if boundary_mode not in {"off", "report", "isolate"}:
        raise PolicyError("principal.boundary.mode must be off, report or isolate")
    pol = Policy(
        id_attr=id_attr,
        auth_boundary=boundary_mode,
        principal_dependencies={str(x) for x in (pr.get("dependencies") or [])},
        principal_types={str(x) for x in (pr.get("types") or [])},
        superuser_dependencies={str(x) for x in (pr.get("superuser_dependencies") or [])},
        superuser_types={str(x) for x in (pr.get("superuser_types") or [])},
        metadata={
            key: str(data[key])
            for key in ("generated_by", "status", "generated_at", "source_revision")
            if data.get(key) is not None
        },
    )
    for name, rule in (data.get("helpers") or {}).items():
        pol.helper_guards[str(name)] = parse_rule(rule, id_attr)
    adapter_config = data.get("adapter") or {}
    pol.orm_session_only = adapter_config.get("orm_session_only") is True
    pol.ignored_calls = {str(x) for x in (adapter_config.get("ignore_calls") or [])}
    for res, rules in (data.get("resources") or {}).items():
        pol.confirmed[res] = bool(rules.get("confirmed", False))
        keyed = rules.get("config_keyed")
        if keyed is not None:
            kinds = [keyed] if isinstance(keyed, str) else keyed
            if not isinstance(kinds, list) or any(k not in air.KINDS for k in kinds):
                raise PolicyError(f"{res}.config_keyed must list kinds from {air.KINDS}")
            if kinds:
                pol.config_keyed[res] = set(kinds)
        for kind in air.KINDS:
            if kind not in rules:
                continue
            pred = parse_rule(rules[kind], id_attr)
            if bypass_pred is not None:
                pred = air.or_(pred, bypass_pred)
            pol.rules[(res, kind)] = pred
    return pol
