"""Collect labelled declarations without importing the target or serializing source bodies."""
from __future__ import annotations

import ast
import json
import os
import re
from pathlib import Path

import yaml

FUNCTION = (ast.FunctionDef, ast.AsyncFunctionDef)
MODEL_BASES = {"Base", "BaseModel", "SQLModel", "DeclarativeBase", "Model"}
ENUM_BASES = {"Enum", "IntEnum", "StrEnum", "Flag", "IntFlag"}
METHODS = {"get", "post", "put", "patch", "delete", "head", "options", "trace"}
SKIP = {"node_modules", "venv", "dist", "build", "__pycache__", "site-packages"}
DOC_EXT = {"", ".md", ".rst", ".mdx", ".txt"}
LIMITS = {"prose": 32000, "models": 35000, "auth": 6000, "endpoints": 22000, "tests": 8000}


def name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def literal(node):
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else ""


def annotation(node):
    if isinstance(node, ast.Subscript):
        return f"{name(node.value)}[{annotation(node.slice)}]"
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return f"{annotation(node.left)} | {annotation(node.right)}"
    if isinstance(node, ast.Tuple):
        return ", ".join(map(annotation, node.elts))
    if literal(node) and literal(node).isidentifier():
        return literal(node)
    return name(node) or "?"


def schema_fields(cls, enum):
    for stmt in cls.body:
        if isinstance(stmt, ast.AnnAssign):
            field, value, typ = name(stmt.target), stmt.value, annotation(stmt.annotation)
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            field, value, typ = name(stmt.targets[0]), stmt.value, ""
        else:
            continue
        if not field or field.startswith("_"):
            continue
        if enum:
            if isinstance(value, ast.Constant) and isinstance(value.value, (str, int)):
                yield stmt.lineno, field, f"{cls.name}.{field} = {value.value!r}"
            else:
                yield stmt.lineno, field, f"{cls.name}.{field}"
            continue
        details = []
        if isinstance(value, ast.Call):
            ctor = name(value.func)
            if ctor in {"Column", "mapped_column"} and value.args and not typ:
                arg = value.args[0]
                typ = name(arg.func if isinstance(arg, ast.Call) else arg)
            if ctor in {"Relationship", "relationship"}:
                details.append("relationship " + (literal(value.args[0]) if value.args else typ))
            if ctor in {"Column", "Field", "mapped_column"}:
                refs = [kw.value for kw in value.keywords if kw.arg == "foreign_key"]
                refs.extend(arg.args[0] for arg in value.args if isinstance(arg, ast.Call)
                            and name(arg.func) == "ForeignKey" and arg.args)
                details.extend("foreign_key " + literal(ref) for ref in refs if literal(ref))
        if typ or details:
            yield stmt.lineno, field, f"{cls.name}.{field}: {typ or '?'}" + "".join(
                f" ({item})" for item in details)


def openapi_strings(document):
    """Only operation summaries/descriptions and the API description are prose."""
    if not isinstance(document, dict):
        return
    info = document.get("info")
    if isinstance(info, dict) and isinstance(info.get("description"), str):
        yield "info.description", info["description"]
    paths = document.get("paths")
    if isinstance(paths, dict):
        for path, operations in paths.items():
            if not isinstance(operations, dict):
                continue
            for method, op in operations.items():
                if method in METHODS and isinstance(op, dict):
                    for key in ("summary", "description"):
                        if isinstance(op.get(key), str):
                            yield f"{method} {path} {key}", op[key]


def collect(repo, with_tests=False):
    root = Path(repo).resolve()
    if not root.is_dir():
        raise ValueError("repository must be a directory")
    bundle = {kind: [] for kind in LIMITS}
    sizes = dict.fromkeys(LIMITS, 0)
    classes = []
    access_prose = []
    access_size = 0

    def add(kind, location, text):
        entry = f"{location} | {text}"
        if sizes[kind] + len(entry) <= LIMITS[kind]:
            bundle[kind].append(entry)
            sizes[kind] += len(entry)

    for directory, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in SKIP)
        for filename in sorted(files):
            file = Path(directory) / filename
            rel = file.relative_to(root)
            suffix = file.suffix.lower()
            stem = file.stem.lower()
            if (file.is_symlink() or not file.is_file() or file.stat().st_size > 2_000_000
                    or re.search(r"(?:cve-\d{4}-|advisori|changelog|release.notes)", str(rel), re.I)):
                continue
            if suffix in DOC_EXT and (stem.startswith(("readme", "security", "contributing"))
                                      or "docs" in rel.parts[:-1] or stem in {"api", "api-reference"}):
                fence = None
                for i, line in enumerate(file.read_text(errors="replace")[:12000].splitlines(), 1):
                    match = re.match(r"^\s*(`{3,}|~{3,})", line)
                    if match:
                        if not fence:
                            fence = match[1]
                        elif match[1].startswith(fence):
                            fence = None
                    elif (not fence and line.strip() and not line.startswith(("    ", "\t"))
                          and not re.search(r"\b(?:CVE-\d{4}-|GHSA-)", line, re.I)):
                        location, content = f"{rel}:{i}", line.strip()[:600]
                        if access_size < LIMITS["prose"] and re.search(
                                r"\b(owner|ownership|permissions?|authorized|access control|private|superuser)\b",
                                content, re.I):
                            access_prose.append((location, content))
                            access_size += len(location) + len(content)
                        else:
                            add("prose", location, content)
                continue
            if stem in {"openapi", "swagger"} and suffix in {".yaml", ".yml", ".json"}:
                for label, content in openapi_strings(yaml.safe_load(file.read_text())):
                    add("prose", f"{rel} {label}", content[:600])
                continue
            if suffix != ".py":
                continue
            testing = ("tests" in rel.parts or "test" in rel.parts or stem.startswith("test_")
                       or stem.endswith("_test") or stem == "conftest")
            if testing and not with_tests:
                continue
            try:
                module = ast.parse(file.read_bytes(), filename=str(rel))
            except (ValueError, SyntaxError):
                continue
            for node in module.body:
                members = node.body if isinstance(node, ast.ClassDef) else [node]
                for fn in members:
                    if not isinstance(fn, FUNCTION):
                        continue
                    doc = (ast.get_docstring(fn) or "")[:500]
                    if testing:
                        if fn.name.startswith("test_"):
                            add("tests", f"{rel}:{fn.lineno}", f"{fn.name} {doc}".rstrip())
                        continue
                    for dec in fn.decorator_list:
                        if not isinstance(dec, ast.Call) or not isinstance(dec.func, ast.Attribute):
                            continue
                        method = dec.func.attr
                        path = (dec.args[0] if dec.args else
                                next((kw.value for kw in dec.keywords if kw.arg == "path"), None))
                        if method in METHODS and literal(path).startswith("/"):
                            add("endpoints", f"{rel}:{fn.lineno}",
                                f"{method.upper()} {literal(path)} {fn.name} {doc}".rstrip())
                if isinstance(node, ast.ClassDef) and not testing:
                    node.body = [item for item in node.body if isinstance(item, (ast.Assign, ast.AnnAssign))]
                    classes.append((rel, node))
    original_prose = bundle["prose"]
    bundle["prose"] = []
    sizes["prose"] = 0
    for location, content in access_prose:
        add("prose", location, content)
    for entry in original_prose:
        label, _, content = entry.partition(" | ")
        add("prose", label, content)
    bases = set(MODEL_BASES)
    while True:
        children = {cls.name for _, cls in classes if any(name(b) in bases for b in cls.bases)}
        if children <= bases:
            break
        bases.update(children)
    def is_table(cls):
        return (any(kw.arg == "table" and isinstance(kw.value, ast.Constant) and kw.value.value is True
                    for kw in cls.keywords) or
                any(isinstance(item, ast.Assign) and any(name(t) == "__tablename__" for t in item.targets)
                    for item in cls.body))

    table_bases = {name(base) for _, cls in classes if is_table(cls) for base in cls.bases}
    classes.sort(key=lambda item: (not is_table(item[1]), item[1].name not in table_bases))
    for rel, cls in classes:
        enum = any(name(b) in ENUM_BASES for b in cls.bases)
        if not enum and not any(name(b) in bases for b in cls.bases):
            continue
        add("auth" if enum else "models", f"{rel}:{cls.lineno}", cls.name)
        for line, field, description in schema_fields(cls, enum):
            add("auth" if enum else "models", f"{rel}:{line}", description)
            if not enum and re.search("role|permission|is_superuser|is_admin", field, re.I):
                add("auth", f"{rel}:{line}", f"{cls.name}.{field}")
    return bundle


def serialize(bundle):
    return json.dumps(bundle, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
