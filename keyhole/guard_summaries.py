"""Source-backed contracts for guard calls.

Predicates are AIR booleans, eq, member, and, or. Terms are {arg: name},
{arg_field: [name, attribute]}, or scalar constants (also {const: value}).
Row and principal terms can only arise by binding a helper argument at a call.
"""
from __future__ import annotations

import ast
import hashlib
import tokenize
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from . import air


def identifier(value):
    return isinstance(value, str) and value.isidentifier()


@dataclass
class HelperSource:
    file: str
    text: str
    args: list[str]

    @property
    def sha256(self):
        return hashlib.sha256(self.text.encode()).hexdigest()


def source_for(repo, file, call):
    """Resolve a unique definition in its claimed module. Never import app code."""
    from .adapters.fastapi_sqla import _module_name

    if not isinstance(file, str) or Path(file).is_absolute():
        raise ValueError("invalid source file")
    path = (repo / file).resolve()
    if not path.is_relative_to(repo.resolve()) or path.suffix != ".py":
        raise ValueError("invalid source file")
    module = _module_name(repo.resolve(), path)
    if not isinstance(call, str) or not call.startswith(module + "."):
        raise ValueError("source module does not match call")
    try:
        with tokenize.open(path) as stream:
            source = stream.read()
    except OSError as exc:
        raise ValueError("stale summary: no source") from exc
    names = call[len(module) + 1:].split(".")
    nodes = ast.parse(source).body
    if len(names) == 2:
        classes = [n for n in nodes if isinstance(n, ast.ClassDef) and n.name == names[0]]
        nodes = classes[0].body if len(classes) == 1 else []
    functions = [n for n in nodes if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and n.name == names[-1]]
    if len(names) > 2 or len(functions) != 1:
        raise ValueError("stale summary: no unique source")
    fn, = functions
    first = min([fn.lineno, *(d.lineno for d in fn.decorator_list)])
    text = "".join(source.splitlines(keepends=True)[first - 1:fn.end_lineno])
    params = [*fn.args.posonlyargs, *fn.args.args]
    if len(names) == 2 and not any(isinstance(d, ast.Name) and d.id == "staticmethod"
                                   for d in fn.decorator_list):
        params = params[1:]
    return HelperSource(file, text, [p.arg for p in [*params, *fn.args.kwonlyargs]])


def _term(term, args):
    if isinstance(term, dict) and len(term) == 1:
        kind, value = next(iter(term.items()))
        if kind == "arg" and identifier(value) and value in args:
            return term
        if (kind == "arg_field" and isinstance(value, list) and len(value) == 2
                and all(identifier(v) for v in value) and value[0] in args):
            return term
        if kind != "const":
            raise ValueError("unknown term or unbound argument")
        term = value
    if term is None or type(term) in (str, bool, int):
        return air.const(term)
    raise ValueError("invalid constant or guard term")


def _predicate(pred, args):
    if type(pred) is bool:
        return pred
    if not isinstance(pred, dict) or len(pred) != 1:
        raise ValueError("expected an AIR predicate")
    op, xs = next(iter(pred.items()))
    if not isinstance(xs, list):
        raise ValueError("expected a list of operands")
    if op in ("and", "or"):
        combine = air.and_ if op == "and" else air.or_
        return combine(*(_predicate(p, args) for p in xs))
    if op == "eq" and len(xs) == 2:
        a, b = (_term(t, args) for t in xs)
        return True if a == b else air.eq(a, b)
    if op == "member" and len(xs) == 3 and identifier(xs[0]):
        return air.member(xs[0], _term(xs[1], args), _term(xs[2], args))
    raise ValueError("invalid predicate operator, arity or relation name")


def when_atoms(pred):
    error = "G5: when-precondition may only reference verified server configuration flags"
    if not isinstance(pred, dict) or len(pred) != 1:
        raise ValueError(error)
    if "and" in pred and isinstance(pred["and"], list) and pred["and"]:
        for part in pred["and"]:
            yield from when_atoms(part)
        return
    pair = pred.get("eq")
    if isinstance(pair, list) and len(pair) == 2:
        for term, const in (pair, pair[::-1]):
            if (isinstance(term, dict) and set(term) == {"config"} and isinstance(term["config"], str)
                    and isinstance(const, dict) and set(const) == {"const"} and const["const"] in ("true", "false")):
                yield term["config"], const["const"]
                return
    raise ValueError(error)


@dataclass
class GuardSummary:
    call: str
    mode: str
    status: str
    guard: object
    source: HelperSource
    certificate: dict | None = None
    when: dict | bool | None = None


def validate_guard(data, source):
    if not isinstance(data, dict):
        raise ValueError("expected a guard summary mapping")
    if data.get("kind") != "guard" or data.get("mode") not in ("bool", "raises"):
        raise ValueError("invalid guard kind or mode")
    if data.get("status") not in ("assumed", "reviewed", "verified"):
        raise ValueError("invalid guard status")
    if data.get("source") != {"file": source.file, "sha256": source.sha256}:
        raise ValueError("stale summary: source fingerprint mismatch")
    if data.get("args") != source.args:
        raise ValueError("unbindable summary: args must match helper signature")
    author = data.get("drafted_by")
    if not isinstance(author, dict) or not all(isinstance(author.get(k), str) and author[k].strip()
                                               for k in ("backend", "model", "at")):
        raise ValueError("invalid drafted_by metadata")
    try:
        datetime.fromisoformat(author["at"].replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("invalid drafted_by timestamp") from exc
    spans = data.get("evidence_spans", [])
    if not isinstance(spans, list) or any(
            not isinstance(pair, list) or len(pair) != 2 or any(type(n) is not int for n in pair)
            or not 1 <= pair[0] <= pair[1] for pair in spans):
        raise ValueError("invalid evidence spans")
    if "verification" in data and not isinstance(data["verification"], dict):
        raise ValueError("invalid verification metadata")
    evidence = data.get("evidence")
    lines = {" ".join(line.split()) for line in source.text.splitlines()}
    if evidence is None and data.get("evidence_spans"):
        evidence = []
    if not isinstance(evidence, list) or not (evidence or data.get("evidence_spans")) or any(
        not isinstance(line, str) or not line.strip() or " ".join(line.split()) not in lines
        for line in evidence
    ):
        raise ValueError("missing evidence or evidence line absent from helper")
    guard = _predicate(data.get("guard"), source.args)
    if guard is True:
        raise ValueError("vacuous guard")
    when = data.get("when")
    if when is not None:
        list(when_atoms(when))
    return GuardSummary(data["call"], data["mode"], data["status"], guard, source, dict(data), when)
