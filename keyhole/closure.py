"""Derive narrowly scoped external call contracts from source, without importing it."""
from __future__ import annotations

import ast
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile

import yaml

DB_MODULES = set("sqlalchemy sqlmodel psycopg psycopg2 asyncpg sqlite3 aiosqlite pymysql MySQLdb aiomysql pymongo motor redis aioredis databases tortoise peewee django duckdb clickhouse_driver cassandra neo4j".split())
NET_MODULES = set("socket http httpx requests urllib3 aiohttp grpc websockets".split())
DYNAMIC = {"eval", "exec", "compile", "__import__", "importlib.import_module", "builtins.eval",
           "builtins.exec", "builtins.compile", "builtins.__import__"}
FUNCTION = (ast.FunctionDef, ast.AsyncFunctionDef)
RULES = ["L1", "L2", "L3", "L4", "L5", "L6"]


class Refused(Exception):
    """The closure contains an edge the verifier cannot approve."""


@dataclass
class Derivation:
    symbol: str
    status: str
    kind: str = "function"
    effect: str = "none"
    callbacks: list[str] = field(default_factory=list)
    parameters: list[str] = field(default_factory=list)
    closure_sha256: str = ""


@lru_cache
def _environment(executable):
    # Normal startup can execute arbitrary sitecustomize and .pth imports.
    # Ask only the interpreter's isolated stdlib for its installation layout.
    script = """
import json, os, site, sys, sysconfig
from pathlib import Path
venv = Path(sys.executable).absolute().parent.parent
config = venv / 'pyvenv.cfg'
system = not config.is_file() or any(
    line.lower().replace(' ', '') == 'include-system-site-packages=true'
    for line in config.read_text().splitlines())
sites = []
if config.is_file():
    scheme = 'nt' if os.name == 'nt' else 'posix_prefix'
    paths = sysconfig.get_paths(scheme, vars={'base': str(venv), 'platbase': str(venv)})
    sites.extend([paths['purelib'], paths['platlib']])
if system:
    if not os.environ.get('PYTHONNOUSERSITE'):
        sites.append(site.getusersitepackages())
    sites.extend(site.getsitepackages())
print(json.dumps([sys.path, sites, list(sys.builtin_module_names), list(sys.version_info[:2])]))
"""
    raw = subprocess.check_output([executable, "-I", "-S", "-c", script], text=True)
    standard, sites, builtins, version = json.loads(raw)
    paths = ["", *os.environ.get("PYTHONPATH", "").split(os.pathsep), *standard]
    for directory in dict.fromkeys(sites):
        root = Path(directory)
        paths.append(directory)
        for pth in sorted(root.glob("*.pth")):
            for line in pth.read_text(errors="replace").splitlines():
                if line and not line.startswith(("#", "import ", "import\t")):
                    paths.append(str(root / line))
    return list(dict.fromkeys(paths)), builtins, version, standard


def _dotted(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute) and (base := _dotted(node.value)):
        return f"{base}.{node.attr}"
    return ""


def _imports(stmt, package):
    if isinstance(stmt, ast.Import):
        for alias in stmt.names:
            top = alias.name.split(".")[0]
            yield alias.asname or top, alias.name if alias.asname else top
    elif isinstance(stmt, ast.ImportFrom):
        prefix = stmt.module or ""
        if stmt.level:
            parts = package.split(".")
            prefix = ".".join(filter(None, [*parts[:len(parts) - stmt.level + 1], prefix]))
        for alias in stmt.names:
            yield alias.asname or alias.name, f"{prefix}.{alias.name}"


def _bindings(body, package):
    """Conditional definitions and rebinding cannot establish a unique runtime identity."""
    names = defaultdict(list)

    def visit(node, direct):
        if isinstance(node, (*FUNCTION, ast.ClassDef)):
            names[node.name].append(node if direct else None)
        elif isinstance(node, (ast.ImportFrom, ast.Import)):
            for name, target in _imports(node, package):
                names[name].append(target if direct else None)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            names[node.id].append(None)
        else:
            if isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
                names[node.name].append(None)
            if isinstance(node, ast.MatchMapping) and node.rest:
                names[node.rest].append(None)
            for child in ast.iter_child_nodes(node):
                visit(child, False)
    for stmt in body:
        visit(stmt, True)
    return names


class SourceClosure:
    def __init__(self, python_exe=None, repo_packages=()):
        if not python_exe or str(python_exe) == sys.executable:
            paths, builtins, version = sys.path, sys.builtin_module_names, sys.version_info[:2]
            standard = [sysconfig.get_path("stdlib"), sysconfig.get_path("platstdlib"), sysconfig.get_config_var("DESTSHARED")]
        else:
            paths, builtins, version, standard = _environment(str(python_exe))
        self.paths = [Path(p) for p in paths]
        self.version = ".".join(map(str, version))
        self.builtins = set(builtins)
        self.standard_paths = {Path(p).resolve() for p in standard if p}
        self.standard_modules = {}
        self.repo = set(repo_packages)
        self.modules = {}
        from .adapters.purity import EXT_FREE_EXACT, EXT_FREE_MODULES
        self.pure_calls = EXT_FREE_EXACT
        self.pure_modules = tuple(p for p in EXT_FREE_MODULES if p.split(".")[0] in sys.stdlib_module_names)

    def standard_module(self, module):
        """A library on an earlier search path can shadow a stdlib module."""
        top = module.split(".")[0]
        if top in self.builtins:
            return True
        if top not in self.standard_modules:
            self.standard_modules[top] = False
            for root in self.paths:
                if ((root / top / "__init__.py").exists() or (root / (top + ".py")).exists()
                        or any((root / (top + suffix)).is_file() or any(root.glob(top + ".*" + suffix))
                               for suffix in (".so", ".pyd"))):
                    self.standard_modules[top] = root.resolve() in self.standard_paths
                    break
        return self.standard_modules[top]

    def module(self, name):
        if name in self.modules:
            return self.modules[name]
        if name in self.builtins:
            raise Refused("compiled_extension")
        # Resolve each package component in import order. Never fall through a
        # regular package into a shadowed installation on a later path.
        roots = self.paths
        parts = name.split(".")
        for i, part in enumerate(parts):
            namespaces = []
            for root in roots:
                stem = root / part
                if any(stem.glob("__init__*.so")) or any(stem.glob("__init__*.pyd")):
                    raise Refused("compiled_extension")
                if (stem / "__init__.py").is_file():
                    path = stem / "__init__.py"
                    roots = [stem]
                    break
                if any(root.glob(part + ".*.pyd")) or any(root.glob(part + ".*.so")) or any(
                        (root / (part + ext)).exists() for ext in (".so", ".pyd")):
                    raise Refused("compiled_extension")
                path = stem.with_suffix(".py")
                if path.is_file():
                    if i + 1 < len(parts):
                        return None
                    break
                if stem.is_dir():
                    namespaces.append(stem)
            else:
                if namespaces and i + 1 < len(parts):
                    roots = namespaces
                    continue
                return None
        tree = ast.parse(path.read_bytes())
        package = name if path.name == "__init__.py" else name.rpartition(".")[0]
        result = tree, package, _bindings(tree.body, package)
        self.modules[name] = result
        return result

    def locate(self, symbol, seen):
        if symbol in seen or not all(p.isidentifier() for p in symbol.split(".")):
            raise Refused("unresolved")
        seen = seen | {symbol}
        parts = symbol.split(".")
        for i in range(len(parts), 0, -1):
            module = ".".join(parts[:i])
            source = self.module(module)
            if source is None:
                continue
            if i == len(parts):
                break
            names = source[2]
            owner = None
            for j, part in enumerate(parts[i:], i):
                entries = names.get(part, [])
                if not entries and owner is not None and len(owner.bases) == 1:
                    # Only a uniquely resolved single base can supply an inherited method.
                    base = owner.bases[0]
                    name = _dotted(base.value if isinstance(base, ast.Subscript) else base)
                    head, dot, rest = name.partition(".")
                    binding = source[2].get(head, [])
                    if len(binding) == 1 and "*" not in source[2]:
                        if isinstance(binding[0], str):
                            name = binding[0] + dot + rest
                        elif isinstance(binding[0], ast.ClassDef):
                            name = f"{module}.{name}"
                        else:
                            raise Refused("unresolved")
                        return self.locate(".".join([name, *parts[j:]]), seen)
                if len(entries) != 1 or "*" in names:
                    raise Refused("unresolved")
                node = entries[0]
                if isinstance(node, str):
                    return self.locate(".".join([node, *parts[j+1:]]), seen)
                if isinstance(node, ast.ClassDef):
                    if node.decorator_list or node.keywords:
                        raise Refused("unresolved")
                    owner = node
                    names = _bindings(node.body, source[1])
                elif not isinstance(node, FUNCTION) or j != len(parts)-1:
                    raise Refused("unresolved")
            return module, owner, node
        raise Refused("unresolved")

    def file_closure(self, module, checked):
        """Use whole-file evidence only for an entirely source-resolved import graph."""
        if module in checked:
            return
        if module.split(".")[0] in DB_MODULES | NET_MODULES | self.repo:
            raise Refused("boundary")
        if (module + ".").startswith(self.pure_modules) and self.standard_module(module):
            return
        source = self.module(module)
        if source is None:
            raise Refused("unresolved")
        tree, package, _ = source
        checked[module] = ast.dump(tree)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for _, target in _imports(node, package):
                    if isinstance(node, ast.ImportFrom):
                        target = target.rpartition(".")[0]
                    self.file_closure(target, checked)

    def initializer(self, module, checked, visited):
        """An import inside a function can execute the imported module's top level."""
        if module in visited:
            return
        visited.add(module)
        if module.split(".")[0] in DB_MODULES | self.repo:
            raise Refused("db_or_repository")
        if (module + ".").startswith(self.pure_modules) and self.standard_module(module):
            return
        source = self.module(module)
        if source is None:
            raise Refused("unresolved")
        parent = module.rpartition(".")[0]
        if parent:
            self.initializer(parent, checked, visited)
        tree, package, _ = source
        checked[module] = ast.dump(tree)
        for stmt in tree.body:
            if isinstance(stmt, FUNCTION):
                if stmt.decorator_list or any(isinstance(n, ast.Call) for n in ast.walk(stmt.args)):
                    raise Refused("unresolved")
                if stmt.returns and any(isinstance(n, ast.Call) for n in ast.walk(stmt.returns)):
                    raise Refused("unresolved")
            elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
                for alias in stmt.names:
                    if isinstance(stmt, ast.Import):
                        target = alias.name
                    else:
                        target = next(q for name, q in _imports(stmt, package)
                                      if name == (alias.asname or alias.name)).rpartition(".")[0]
                    if target != "__future__":
                        self.initializer(target, checked, visited)
            elif isinstance(stmt, ast.Assign) and all(isinstance(t, ast.Name) for t in stmt.targets):
                ast.literal_eval(stmt.value)
            elif not (isinstance(stmt, ast.Pass) or isinstance(stmt, ast.Expr)
                      and isinstance(stmt.value, ast.Constant)):
                raise Refused("unresolved")

    def methods(self, symbol):
        _, _, node = self.locate(symbol, set())
        if not isinstance(node, ast.ClassDef) or node.bases:
            raise Refused("unresolved")
        return sorted({n.name for n in node.body if isinstance(n, FUNCTION)})

    def derive(self, symbol):
        result = Derivation(symbol, "unresolved")
        checked = {}
        try:
            module, _, _ = self.locate(symbol, set())
            try:
                self.file_closure(module, checked)
            except Refused:
                checked.clear()
            callbacks, params, kind = self.trace(symbol, set(), checked, result)
            result.callbacks = sorted(callbacks)
            result.parameters = params
            result.kind = kind
            result.closure_sha256 = hashlib.sha256(json.dumps(sorted(checked.items())).encode()).hexdigest()
            result.status = "derived"
        except Refused as exc:
            result.status = str(exc)
        except (OSError, SyntaxError, UnicodeError, RecursionError, ValueError):
            result.status = "unresolved"
        return result

    def trace(self, symbol, active, checked, result):
        if symbol in active:
            raise Refused("unresolved")
        self.boundary(symbol, result)
        module, owner, fn = self.locate(symbol, set())
        self.boundary(module, result)
        kind = "method" if owner else "function"
        if isinstance(fn, ast.ClassDef):
            # A constructor row covers construction only. Inherited and custom
            # allocation/initialization need their own proofs.
            members = _bindings(fn.body, self.modules[module][1])
            if fn.bases or {"__new__", "__del__", "__setattr__"}.intersection(members):
                raise Refused("unresolved")
            checked[symbol] = ast.dump(fn)
            entries = members.get("__init__", [])
            if not entries:
                return set(), [], "class"
            if len(entries) != 1 or not isinstance(entries[0], FUNCTION):
                raise Refused("unresolved")
            fn = entries[0]
            kind = "class"
        if fn.decorator_list or fn.args.vararg or fn.args.kwarg:
            raise Refused("unresolved")
        checked[symbol + ":" + module] = ast.dump(fn)
        params = [arg.arg for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs)]
        positional = [arg.arg for arg in (*fn.args.posonlyargs, *fn.args.args)]
        if owner:
            if not positional:
                raise Refused("unresolved")
            params.pop(0)
            positional.pop(0)
        defaults = dict(zip(reversed(positional), reversed(fn.args.defaults)))
        defaults.update((a.arg, v) for a, v in zip(fn.args.kwonlyargs, fn.args.kw_defaults) if v is not None)
        callbacks = set()
        _, package, globals_ = self.modules[module]
        locals_ = _bindings(fn.body, package)
        if "*" in globals_ or "*" in locals_:
            raise Refused("unresolved")

        aliases = {}
        for stmt in fn.body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                if isinstance(stmt.value, ast.Name) and len(locals_[stmt.targets[0].id]) == 1:
                    source = aliases.get(stmt.value.id, stmt.value.id)
                    if source in params and source not in locals_:
                        aliases[stmt.targets[0].id] = source

        def identity(name):
            head, dot, tail = name.partition(".")
            entries = locals_.get(head, globals_.get(head, []))
            if head in params:
                return ""
            if not entries:
                return head if not dot else ""
            if len(entries) == 1:
                target = entries[0]
                if isinstance(target, str):
                    return target + dot + tail
                if isinstance(target, (*FUNCTION, ast.ClassDef)) and head not in locals_:
                    return module + "." + name
            return ""

        for stmt in fn.body:
            for node in ast.walk(stmt):
                if isinstance(node, (*FUNCTION, ast.Lambda, ast.ClassDef, ast.Global, ast.Nonlocal,
                                     ast.With, ast.AsyncWith)):
                    raise Refused("unresolved")
                if isinstance(node, (ast.ImportFrom, ast.Import)):
                    for _, q in _imports(node, package):
                        self.boundary(q, result)
                        source_module = q if isinstance(node, ast.Import) else q.rpartition(".")[0]
                        if q.split(".")[0] not in NET_MODULES:
                            if source_module == "importlib" or source_module == "os":
                                continue
                            # Local imports run module initializers on first use.
                            self.initializer(source_module, checked, set())
                if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Delete)):
                    targets = node.targets if isinstance(node, (ast.Assign, ast.Delete)) else [node.target]
                    for target in targets:
                        if isinstance(target, ast.Name):
                            continue
                        if (kind == "class" and isinstance(target, ast.Attribute)
                                and isinstance(target.value, ast.Name) and target.value.id == (*fn.args.posonlyargs, *fn.args.args)[0].arg
                                and not target.attr.startswith("__") and target.attr not in members):
                            continue
                        raise Refused("unresolved")
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                    q = identity(node.id)
                    if q:
                        self.boundary(q, result)
                if not isinstance(node, ast.Call):
                    continue
                name = _dotted(node.func)
                if isinstance(node.func, ast.Call) and identity(_dotted(node.func.func)) in {"builtins.getattr", "getattr"}:
                    raise Refused("dynamic_escape")
                parameter = aliases.get(name, name)
                if parameter in params and parameter not in locals_:
                    callbacks.add(parameter)
                    continue
                q = identity(name)
                self.boundary(q, result)
                if q in {"getattr", "builtins.getattr"} and len(node.args) >= 2 and not isinstance(node.args[1], ast.Constant):
                    raise Refused("dynamic_escape")
                head = q.split(".")[0]
                if head == "os" and (q.startswith(("os.exec", "os.spawn", "os.posix_spawn"))
                                     or q in {"os.system", "os.popen"}):
                    raise Refused("dynamic_escape")
                if (head in NET_MODULES and q.count(".") == 1 or head == "os" and
                        (q.count(".") == 1 or q.startswith("os.path.") and q.count(".") == 2)):
                    # Forwarded handles and callbacks must never bypass the call-site guard.
                    if not all(isinstance(a, ast.Constant) or (
                            isinstance(a, ast.Name) and a.id in params and a.id not in locals_
                            and (a.id not in defaults or isinstance(defaults[a.id], ast.Constant)))
                            for a in [*node.args, *(kw.value for kw in node.keywords)]):
                        raise Refused("unresolved")
                    continue
                if q in {"str", "len", "bool", "int", "float", "bytes", "abs", "range"}:
                    continue
                if (head in sys.stdlib_module_names and self.standard_module(head)
                        and (q in self.pure_calls or q.startswith(self.pure_modules))
                        and q.count(".") == 1 and not q.split(".")[-1].startswith("_")
                        and q not in {"asyncio.to_thread", "asyncio.run", "io.open", "re.sub", "re.subn"}
                        and not node.keywords and all(isinstance(a, ast.Constant) for a in node.args)):
                    continue
                if (isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Constant)
                        and isinstance(node.func.value.value, (bytes, str))
                        and node.func.attr in {"strip", "split", "partition", "lower", "upper", "replace"}
                        and not node.keywords and all(isinstance(a, ast.Constant) for a in node.args)):
                    continue
                if "." not in q:
                    raise Refused("unresolved")
                inner, slots, _ = self.trace(q, active | {symbol}, checked, result)
                if inner:
                    actual = dict(zip(slots, node.args))
                    actual.update((kw.arg, kw.value) for kw in node.keywords)
                    for cb in inner:
                        arg = actual.get(cb)
                        if not isinstance(arg, ast.Name):
                            raise Refused("unresolved")
                        parameter = aliases.get(arg.id, arg.id)
                        if parameter in params and parameter not in locals_:
                            callbacks.add(parameter)
                        elif identity(arg.id) not in {"str", "bool", "int", "float", "bytes"}:
                            raise Refused("unresolved")
        return callbacks, positional, kind

    def boundary(self, q, result):
        head = q.split(".")[0]
        if head in DB_MODULES | self.repo:
            raise Refused("db_or_repository")
        if q in DYNAMIC or head == "subprocess":
            raise Refused("dynamic_escape")
        if head in NET_MODULES or head == "os":
            result.effect = "orm_only"


def derive_symbol(symbol, python_exe=None, repo_packages=()):
    return SourceClosure(python_exe, repo_packages).derive(symbol)


def _row(result):
    return {"symbol": result.symbol, "kind": result.kind, "effect": result.effect,
            "callbacks": result.callbacks, "parameters": result.parameters}


def _digest(results):
    if len(results) == 1:
        return results[0].closure_sha256
    pairs = sorted((r.symbol, r.closure_sha256) for r in results)
    return hashlib.sha256(json.dumps(pairs).encode()).hexdigest()


def write_rows(verifier, symbols, out):
    groups = defaultdict(list)
    results = []
    for symbol in sorted(set(symbols)):
        result = verifier.derive(symbol)
        results.append(result)
        if result.status == "derived":
            groups[symbol.split(".")[0]].append(result)
    for dist, rows in groups.items():
        data = {"schema": 1, "dist": dist, "verified": {"python_version": verifier.version,
                "closure_sha256": _digest(rows), "rules": RULES}, "provenance": "derived",
                "symbols": [_row(r) for r in rows]}
        out.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", dir=out, delete=False, encoding="utf-8") as stream:
            yaml.safe_dump(data, stream, sort_keys=False)
        Path(stream.name).replace(out / f"{dist}.yaml")
    return results


def load_rows(repo, repo_packages, python_exe=None):
    verifier = SourceClosure(python_exe, repo_packages)
    found = defaultdict(list)
    for directory in (Path(__file__).parent / "adapters" / "neutral.d", repo / ".keyhole" / "neutral.d"):
        for path in sorted(directory.glob("*.yaml")):
            data = yaml.safe_load(path.read_text())
            if not isinstance(data, dict) or data.get("schema") != 1:
                continue
            provenance = data.get("provenance")
            rows = data.get("symbols")
            if provenance not in {"derived", "reviewed", "drafted"} or not isinstance(rows, list) or not rows:
                continue
            entries = []
            proofs = []
            for row in rows:
                if not isinstance(row, dict):
                    break
                symbol = row.get("symbol")
                kind = row.get("kind")
                if (not isinstance(symbol, str) or not all(p.isidentifier() for p in symbol.split("."))
                        or symbol.split(".")[0] in DB_MODULES | set(repo_packages)
                        or kind not in {"function", "class", "method"}
                        or row.get("effect") not in {"none", "orm_only"}):
                    break
                callbacks = row.get("callbacks", [])
                params = row.get("parameters", [])
                methods = row.get("methods", [])
                if not all(isinstance(v, list) and all(isinstance(s, str) for s in v)
                           for v in (callbacks, params, methods)) or (methods and kind != "class"):
                    break
                if provenance == "derived" and "*" in methods:
                    try:
                        methods = verifier.methods(symbol)
                    except (Refused, OSError, SyntaxError, ValueError):
                        break
                targets = [(symbol, kind), *((symbol + "." + m, "method") for m in methods)]
                for target, target_kind in targets:
                    slots = params
                    if provenance == "derived":
                        proof = verifier.derive(target)
                        if (proof.status != "derived" or proof.kind != target_kind
                                or proof.effect != row["effect"] or sorted(callbacks) != proof.callbacks
                                or ("parameters" in row and params != proof.parameters)):
                            break
                        slots = proof.parameters
                        proofs.append(proof)
                    entries.append((target, dict(row, symbol=target, kind=target_kind, parameters=slots,
                                                 provenance=provenance)))
                else:
                    continue
                break
            else:
                if provenance == "derived":
                    verified = data.get("verified", {})
                    if not isinstance(verified, dict) or verified.get("python_version") != verifier.version or (
                            verified.get("closure_sha256") != _digest(proofs)):
                        continue
                for target, row in entries:
                    found[target].append(row)
    # Conflicting declarations cannot weaken a more restrictive contract.
    return {target: rows[0] for target, rows in found.items() if all(r == rows[0] for r in rows)}
