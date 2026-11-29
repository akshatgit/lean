"""Probe method receivers in a disposable Pyright source mirror."""
from dataclasses import dataclass
import ast
from collections import defaultdict
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import tokenize

from .purity import (BUILTIN_VALUE_TYPES, EXT_INSTANCE_TYPES, EXT_VALUE_CLASSES, LOGGER_TYPES,
                     MAPPING_TYPES, NEUTRAL, REQUEST_TYPES, dotted)


@dataclass(frozen=True)
class TypeMember:
    kind: str
    qualname: str
    defined_at: str | None = None


@dataclass(frozen=True)
class TypeFact:
    module: str
    line: int
    col: int
    end_col: int
    members: tuple[TypeMember, ...]
    optional: bool = False


FORBIDDEN = {"Any", "Unknown", "object", "Never", "NoReturn", "Callable", "TypeVar", "type", "Type"}
DB_NAMES = {"db", "session", "async_session", "conn", "connection", "engine", "cursor", "tx", "txn"}
VALUES = EXT_VALUE_CLASSES | {"re.Pattern", "re.Match"}
KNOWN_CLASSES = (VALUES | LOGGER_TYPES | EXT_INSTANCE_TYPES | MAPPING_TYPES |
                 {q for q in NEUTRAL["qualified"] if q.rsplit(".", 1)[-1][:1].isupper()})
CANONICAL = {"fastapi.Request": "starlette.requests.Request", "fastapi.WebSocket": "starlette.websockets.WebSocket",
             "typing.Mapping": "collections.abc.Mapping", "typing.MutableMapping": "collections.abc.MutableMapping"}


def _alternatives(expr):
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr):
        yield from _alternatives(expr.left)
        yield from _alternatives(expr.right)
        return
    if isinstance(expr, ast.Subscript):
        base = dotted(expr.value)
        args = expr.slice.elts if isinstance(expr.slice, ast.Tuple) else [expr.slice]
        if base in {"Optional", "typing.Optional", "Union", "typing.Union"}:
            for arg in args:
                yield from _alternatives(arg)
            if base.endswith("Optional"):
                yield None
            return
        if base in {"Literal", "typing.Literal"}:
            values = [ast.literal_eval(arg) for arg in args]
            if len(values) != len(args) or len({type(v) for v in values}) != 1:
                raise ValueError
            if values[0] is None:
                yield None
            elif type(values[0]) in (int, str, bytes, bool):
                yield type(values[0]).__name__
            else:
                raise ValueError
            return
        expr = expr.value
    if isinstance(expr, ast.Constant) and expr.value is None:
        yield None
    elif dotted(expr):
        yield dotted(expr)
    else:
        raise ValueError


def resolve_member(purity, module, name):
    leaf = name.rsplit(".", 1)[-1]
    if leaf in FORBIDDEN:
        return None
    imports = {**purity.type_imports.get(module, {}), **purity.index.imports.get(module, {})}
    head, dot, rest = name.partition(".")
    known = KNOWN_CLASSES | purity.stub_classes
    if module in purity.star_modules and head not in imports:
        return None
    if head in imports:
        q = imports[head] + dot + rest
        if purity.module_bind_count.get((module, head), 0) > 1:
            return None
        q = purity.index.resolve_qualified(q)
        if "." not in q and f"{q}.{leaf}" in known:
            q = f"{q}.{leaf}"
    elif "." in name:
        q = name
    elif f"{module}.{name}" in purity.class_defs:
        q = f"{module}.{name}"
    else:
        repo = purity.fact_class_names.get(name, ())
        if repo:
            if len(repo) != 1 or name in BUILTIN_VALUE_TYPES or any(
                    k.rsplit(".", 1)[-1] == name for k in known):
                return None
            q, = repo
        elif name in BUILTIN_VALUE_TYPES:
            return TypeMember("builtin", name)
        else:
            candidates = {q for q in known | set(imports.values()) if q.rsplit(".", 1)[-1] == name}
            candidates = {CANONICAL.get(q, q) for q in candidates}
            if len(candidates) != 1:
                return None
            q, = candidates
    if q.startswith(("sqlalchemy.", "sqlmodel.")):
        return None
    if q in purity.class_defs:
        if not purity._unique(q) or purity._may_be_model_instance(q):
            return None
        return TypeMember("inst", q, str(purity.index.modules[purity.class_defs[q][0]][0]))
    if not dot and purity.fact_class_names.get(leaf):
        return None
    if q.split(".")[0] in purity.repo_tops:
        return None
    if q in MAPPING_TYPES:
        return TypeMember("mapping", q)
    if q in REQUEST_TYPES and any(purity.subclasses.get(t) for t in REQUEST_TYPES):
        return None
    if q in REQUEST_TYPES:
        return TypeMember("request", q)
    if q in VALUES:
        return TypeMember("val", q)
    if q.startswith("builtins.") and leaf in BUILTIN_VALUE_TYPES:
        return TypeMember("builtin", leaf)
    if q in known or head in imports or q in imports.values():
        return TypeMember("extinst", q)
    return None


def parse_fact(purity, module, line, col, end_col, revealed):
    try:
        alternatives = list(_alternatives(ast.parse(revealed, mode="eval").body))
    except (SyntaxError, ValueError):
        return None
    members = []
    for name in alternatives:
        if name is None:
            continue
        key = (module, name)
        if key not in purity.fact_identities:
            purity.fact_identities[key] = resolve_member(purity, module, name)
        members.append(purity.fact_identities[key])
    if members and all(members):
        return TypeFact(module, line, col, end_col, tuple(dict.fromkeys(members)), None in alternatives)
    return None


def suppressed_lines(purity, module):
    path, tree = purity.index.modules[module]
    with tokenize.open(path) as stream:
        lines = {i for i, s in enumerate(stream, 1) if re.search(r"#\s*type:\s*ignore\b", s)}
    imports = purity.index.imports.get(module, {})
    aliases = {a.asname or a.name for stmt in ast.walk(tree) if isinstance(stmt, ast.ImportFrom)
               and stmt.module in {"typing", "typing_extensions"} for a in stmt.names if a.name == "cast"}
    for call in ast.walk(tree):
        if isinstance(call, ast.Call):
            head, dot, rest = (dotted(call.func) or "").partition(".")
            if (imports.get(head, head) + dot + rest).split(".")[-1] == "cast" or head in aliases:
                lines.update(range(call.lineno, call.end_lineno + 1))
    # Mark the entire binding, including multiline assignments and annotations.
    for stmt in ast.walk(tree):
        if isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.arg)) and any(
                i in lines for i in range(stmt.lineno, stmt.end_lineno + 1)):
            lines.update(range(stmt.lineno, stmt.end_lineno + 1))
    return lines


def inferred_type(purity, ctx, expr, fact):
    if isinstance(fact, str):
        fact = parse_fact(purity, ctx.module, expr.lineno, expr.col_offset, expr.end_col_offset, fact)
    if not isinstance(fact, TypeFact) or (fact.module, fact.line, fact.col, fact.end_col) != (
            ctx.module, expr.lineno, expr.col_offset, expr.end_col_offset) or not fact.members:
        return None
    if ctx.module not in purity.suppressed_lines:
        purity.suppressed_lines[ctx.module] = suppressed_lines(purity, ctx.module)
    blocked = purity.suppressed_lines[ctx.module]
    if expr.lineno in blocked:
        return None
    pending = [n.id for n in ast.walk(expr) if isinstance(n, ast.Name)] if blocked else []
    if pending and ctx.fn is not None:
        args = ctx.fn.args
        if any(arg and arg.arg in pending and arg.lineno in blocked for arg in
               [*args.args, *args.posonlyargs, *args.kwonlyargs, args.vararg, args.kwarg]):
            return None
    seen = set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        for _, payload in ctx.bindings.get(name, ()):
            for value in payload if isinstance(payload, tuple) else (payload,):
                if isinstance(value, ast.AST):
                    if getattr(value, "lineno", None) in blocked:
                        return None
                    pending.extend(n.id for n in ast.walk(value) if isinstance(n, ast.Name))
    converted = []
    for member in fact.members:
        q = member.qualname
        if q.startswith(("sqlalchemy.", "sqlmodel.")) or q.rsplit(".", 1)[-1] in FORBIDDEN:
            return None
        if isinstance(expr, ast.Name) and member.kind != "request" and (
                expr.id.lower() in DB_NAMES or expr.id in purity._db_like_names(ctx)):
            return None
        if member.kind == "inst" and (q not in purity.class_defs or purity._may_be_model_instance(q)):
            return None
        if member.kind != "inst" and q.split(".")[0] in purity.repo_tops:
            return None
        allowed = {"builtin": BUILTIN_VALUE_TYPES, "val": VALUES, "request": REQUEST_TYPES,
                   "mapping": MAPPING_TYPES}
        if member.kind in allowed and q not in allowed[member.kind]:
            return None
        kind = {"builtin": "val", "request": "extinst"}.get(member.kind, member.kind)
        if kind not in {"val", "mapping", "extinst", "inst"}:
            return None
        converted.append(("logger",) if q in LOGGER_TYPES else (kind, q))
    if len(converted) > 1 and any(t[0] == "inst" for t in converted):
        return None
    ctx.type_deps.add("type:pyright")
    purity._note({"type:pyright"})
    return converted[0] if len(converted) == 1 else ("union", tuple(converted))


def _reachable_modules(index):
    from .fastapi_sqla import FastAPISQLAlchemyAdapter
    pending = [ref.module for ref in index.functions.values() if ref.node.decorator_list and
               any(FastAPISQLAlchemyAdapter._routes(ref.node, {}, index, ref.module))]
    reachable = set()
    while pending:
        module = pending.pop()
        if module in reachable:
            continue
        reachable.add(module)
        for target in index.imports.get(module, {}).values():
            while target and target not in reachable:
                if target in index.modules:
                    pending.append(target)
                target = target.rpartition(".")[0]
    return reachable or set(index.modules)


def probe(index, endpoints, executable, python=None):
    reachable = _reachable_modules(index)
    locations, includes, roots = {}, [], set()
    with tempfile.TemporaryDirectory(prefix="keyhole-types-") as tmp:
        base = Path(tmp)
        for module, (path, tree) in index.modules.items():
            rel = path.relative_to(index.repo)
            dest = base / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if "." in module or path.name == "__init__.py":
                roots.add(str(dest.parents[len(module.split(".")) - int(path.name != "__init__.py")]))
            if module not in reachable:
                dest.symlink_to(path.resolve())
                continue
            edits = defaultdict(dict)
            for call in ast.walk(tree):
                if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute):
                    continue
                value = call.func.value
                if isinstance(value, (ast.Constant, ast.Dict, ast.List, ast.Set, ast.Tuple)):
                    continue
                if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and (
                        value.func.id in BUILTIN_VALUE_TYPES or value.func.id == "super"):
                    continue
                if value.lineno == value.end_lineno:
                    edits[value.lineno][value.col_offset, value.end_col_offset] = value
            if not edits:
                dest.symlink_to(path.resolve())
                continue
            includes.append(str(rel))
            with tokenize.open(path) as stream:
                encoding = stream.encoding
                lines = stream.readlines()
            original = lines.copy()
            for line, spans in edits.items():
                raw = lines[line-1].encode()
                pos = 0
                out = bytearray()
                for (start, end), value in sorted(spans.items(), key=lambda item: (item[0][0], -item[0][1])):
                    if start < pos:
                        continue
                    out.extend(raw[pos:start] + b"reveal_type(")
                    col = len(out.decode().encode("utf-16-le")) // 2
                    locations[str(dest), line-1, col] = (module, line, start, end)
                    out.extend(raw[start:end] + b")")
                    pos = end
                lines[line-1] = (out + raw[pos:]).decode()
            while True:
                try:
                    ast.parse("".join(lines))
                    break
                except SyntaxError as exc:
                    if exc.lineno not in edits:
                        lines = original
                        break
                    for key in [key for key in locations if key[:2] == (str(dest), exc.lineno - 1)]:
                        del locations[key]
                    del edits[exc.lineno]
                    lines[exc.lineno - 1] = original[exc.lineno - 1]
            if lines == original:
                includes.pop()
                dest.symlink_to(path.resolve())
                continue
            dest.write_text("".join(lines), encoding=encoding)
        if not includes:
            return {}
        config = base / "pyrightconfig.json"
        config.write_text(json.dumps(dict(include=includes, extraPaths=sorted(roots),
                                         typeCheckingMode="basic", reportMissingImports="none")))
        resolved = shutil.which(executable)
        if resolved is None and executable == "basedpyright":
            resolved = shutil.which("pyright")
        if resolved is None:
            raise FileNotFoundError(f"Pyright executable not found: {executable}")
        command = [str(Path(resolved).absolute()), "--project", str(config), "--outputjson"]
        if python:
            command.extend(["--pythonpath", str(Path(python).absolute())])
        proc = subprocess.run(command,
                              cwd=tmp, stdout=subprocess.PIPE, text=True, timeout=600)
        if proc.returncode not in (0, 1):
            raise RuntimeError(f"Pyright exited with status {proc.returncode}")
        result = {}
        for diag in json.loads(proc.stdout)["generalDiagnostics"]:
            match = re.fullmatch(r'Type of ".+" is "(.+)"', diag["message"])
            if diag["severity"].lower() != "information" or not match:
                continue
            start = diag["range"]["start"]
            span = locations.get((diag["file"], start["line"], start["character"]))
            if span:
                fact = parse_fact(index.purity, *span, match[1])
                if fact:
                    result[span[:3]] = fact
        return result
