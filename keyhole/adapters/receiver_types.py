"""Probe opaque builtin-like receivers in a disposable Pyright source mirror."""
import ast
from collections import defaultdict
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import tokenize

PURE = {
    "dict": {"get", "keys", "items", "values", "copy"},
    "list": {"copy"}, "set": {"copy"}, "tuple": set(),
    "str": {"strip", "lower", "upper", "replace", "split", "startswith", "endswith", "encode"},
    "bytes": {"strip", "lower", "upper", "replace", "split", "startswith", "endswith", "decode"},
    "int": {"bit_length"}, "float": {"is_integer"},
}
MUTATORS = {"append", "extend", "pop", "setdefault", "update", "add", "discard"}
METHODS = set.union(*PURE.values()) | MUTATORS


def private_literal(ctx, expr):
    """A fresh display with no intervening references that could publish it."""
    if isinstance(expr, (ast.List, ast.Dict, ast.Set)):
        return True
    if not isinstance(expr, ast.Name) or ctx.fn is None:
        return False
    items = ctx.bindings.get(expr.id, ())
    if len(items) != 1 or items[0][0] != "assign":
        return False
    value = items[0][1][0]
    if not isinstance(value, (ast.List, ast.Dict, ast.Set)) or value.lineno >= expr.lineno:
        return False
    nodes = list(ast.walk(ctx.fn))
    if any(isinstance(n, (ast.Global, ast.Nonlocal)) and expr.id in n.names for n in nodes):
        return False
    # A chained assignment can publish the very same literal into a mapped field.
    private_store = any(isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value is value
                        and ((isinstance(n, ast.Assign) and len(n.targets) == 1
                              and isinstance(n.targets[0], ast.Name) and n.targets[0].id == expr.id)
                             or (isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)
                                 and n.target.id == expr.id)) for n in nodes)
    if not private_store:
        return False
    # Calling another modeled builtin method on this same fresh object does not publish it.
    uses = {id(n.func.value) for n in nodes if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute) and n.func.attr in METHODS}
    return all(id(n) in uses for n in nodes if isinstance(n, ast.Name)
               and n.id == expr.id and isinstance(n.ctx, ast.Load))


def probe(index, endpoints, executable, python=None):
    wanted = defaultdict(set)
    for ep in endpoints:
        for opaque in ep.opaque:
            if opaque.may_have_effects and opaque.origin:
                path, _, line = opaque.origin.rpartition(":")
                method = opaque.call.split("(")[0].rsplit(".", 1)[-1]
                if method in METHODS:
                    wanted[path].add((int(line), method))
    locations, includes, roots = {}, [], set()
    with tempfile.TemporaryDirectory(prefix="keyhole-types-") as tmp:
        base = Path(tmp)
        for module, (path, tree) in index.modules.items():
            rel = path.relative_to(index.repo)
            dest = base / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if "." in module or path.name == "__init__.py":
                roots.add(str(dest.parents[len(module.split(".")) - int(path.name != "__init__.py")]))
            edits = defaultdict(dict)
            if str(rel) in wanted:
                for call in ast.walk(tree):
                    if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute):
                        continue
                    value = call.func.value
                    if (call.lineno, call.func.attr) in wanted[str(rel)] and isinstance(value, (ast.Name, ast.Attribute)) and value.lineno == value.end_lineno:
                        edits[value.lineno][value.col_offset, value.end_col_offset] = value
            if not edits:
                dest.symlink_to(path.resolve())
                continue
            includes.append(str(rel))
            with tokenize.open(path) as stream:
                lines = stream.readlines()
            for line, spans in edits.items():
                raw = lines[line-1].encode()
                pos = 0
                out = bytearray()
                for (start, end), value in sorted(spans.items()):
                    if start < pos:
                        continue
                    out.extend(raw[pos:start] + b"reveal_type(")
                    col = len(out.decode().encode("utf-16-le")) // 2
                    locations[str(dest), line-1, col] = (module, line, start)
                    out.extend(raw[start:end] + b")")
                    pos = end
                lines[line-1] = (out + raw[pos:]).decode()
            dest.write_text("".join(lines))
        if not includes:
            return {}
        config = base / "pyrightconfig.json"
        config.write_text(json.dumps(dict(include=includes, extraPaths=sorted(roots),
                                         typeCheckingMode="basic", reportMissingImports="none")))
        resolved = shutil.which(executable)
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
            match = re.fullmatch(r'Type of ".+" is "(\w+)(?:\[.*\])?"', diag["message"])
            if diag["severity"] != "information" or not match or match[1] not in PURE:
                continue
            start = diag["range"]["start"]
            key = locations.get((diag["file"], start["line"], start["character"]))
            if key:
                # The outer type must be a single builtin, including for nested generics.
                typ = diag["message"].rsplit(' is "', 1)[1][:-1]
                try:
                    expr = ast.parse(typ, mode="eval").body
                except SyntaxError:
                    continue
                outer = expr.value if isinstance(expr, ast.Subscript) else expr
                if isinstance(outer, ast.Name) and outer.id == match[1]:
                    result[key] = match[1]
        return result
