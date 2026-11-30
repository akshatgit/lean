"""FastAPI + SQLAlchemy adapter (steps 2a and 2b).

Static, deterministic extraction with Python's `ast`. Supported patterns:

  routes      @app.get / @router.get(...) with APIRouter(prefix=...)
  principal   arg = Depends(get_current_user)  (any dependency whose name mentions user/auth)
  params      path params, simple-typed query params, Pydantic body fields (body.x)
  reads       db.get(Model, x); db.query(Model).filter(...).first(); db.execute(select(Model).where(...))
  writes      row.attr = v (update), db.delete(row), Model(...) + db.add (create),
              query(...).filter(...).delete() / .update(...)
  guards      `if COND: raise ...`  ->  guard = not COND (for !=, or, and, not, `is None`)
  helpers     calls the parser cannot see into: a committed summary (step 2b), else Opaque

Anything outside these patterns becomes Opaque, so the endpoint is UNKNOWN, never SAFE.
"""
from __future__ import annotations

import ast
import copy
import inspect
import re
from dataclasses import dataclass, field
from pathlib import Path

from .. import air
from .purity import Purity
from .registry import Registry
from . import provenance as prov
from ..summaries import Summaries, instantiate
from ..guard_summaries import source_for

HTTP_METHODS = {"get", "post", "put", "patch", "delete"}
QUERY_PASSTHROUGH = {"first", "one", "one_or_none", "scalar_one_or_none", "scalar_one",
                     "all", "scalars", "scalar", "unique", "limit", "offset", "order_by",
                     "options", "distinct", "fetchall", "fetchone", "mappings"}
# Statement modifiers that neither change which table is read/written nor widen the set
# of selected rows.  Ignoring them (and any predicate they carry, e.g. `having`) can only
# widen the modeled selector.
# (`returning` is deliberately absent: it makes an UPDATE/DELETE also read the rows.)
STATEMENT_MODIFIERS = {"join", "outerjoin", "execution_options", "with_for_update", "group_by",
                       "having", "values", "params", "prefix_with", "with_hint",
                       "populate_existing", "yield_per"}
# Classmethods that build a NEW instance of a mapped model from other data.
MODEL_FACTORIES = {"model_validate", "model_validate_json", "from_orm", "parse_obj",
                   "model_construct", "construct"}
# Maximum acyclic helper/dependency depth. Active calls cut recursion independently.
MAX_HELPER_DEPTH = 12
# Extra helper depth allowed only below a principal dependency (the authentication chain
# endpoint -> Depends(get_current_user) -> service -> credential lookup is deep by
# design).  Recorded on the endpoint (`depth:principal-chain`) whenever it is used.
# Off by default: on langflow (step 1e) +2 multiplied effects 4x and +4 11x without
# establishing any identity (the chain fails on other grounds, see unknowns-step1e.md).
PRINCIPAL_CHAIN_EXTRA_DEPTH = 0
RESULT_METHODS = {"first", "one", "one_or_none", "scalar_one_or_none", "scalar_one", "all",
                  "scalars", "scalar", "fetchall", "fetchone", "mappings"}
# site-packages/dist-packages: an environment checked out inside the repository is
# third-party code, not the application.  Treating it as "repository source" would let
# the adapter resolve application calls into unrelated installed packages.
SKIP_DIRS = {".keyhole", ".git", ".venv", "venv", "node_modules", "__pycache__", ".lake",
             "site-packages", "dist-packages"}
TEST_FILES = {"conftest.py"}
CREDENTIAL_FIELDS = {"api_key", "token", "access_token"}
TYPE_MAP = {"int": "int", "str": "str", "bool": "bool", "UUID": "uuid", "uuid": "uuid"}
IGNORED_CALLS = {
    "str", "int", "bool", "len", "max", "min", "getattr", "setattr", "hasattr",
    "isinstance", "dict", "list", "set", "tuple", "frozenset", "sorted", "any", "all",
    "next", "callable", "print", "super", "UUID", "Path", "BytesIO", "StringIO",
    "Response", "JSONResponse", "StreamingResponse", "HTMLResponse", "RedirectResponse",
    "FileResponse", "PlainTextResponse", "HTTPException",
}
IGNORED_METHODS = {
    "model_validate", "model_dump", "model_dump_json", "dict", "json",
    "commit", "flush", "refresh", "rollback", "close",
}
CONTAINER_METHODS = {
    "get", "append", "extend", "add", "update", "pop", "setdefault", "items", "keys", "values",
}
CONTAINER_TYPES = {"dict", "list", "set", "tuple", "Mapping", "MutableMapping", "Sequence"}
LOG_METHODS = {
    "debug", "info", "warning", "error", "exception", "critical", "adebug", "ainfo", "awarning",
    "aerror", "aexception", "log",
}
KNOWN_NON_DB_CALLS = {
    "asyncio.Queue", "asyncio.get_running_loop", "asyncio.create_task",
    "time.monotonic", "time.time", "datetime.datetime.now", "datetime.now",
    "json.loads", "json.dumps", "os.getenv", "os.environ.get",
}
KNOWN_NON_DB_TYPED_METHODS = {
    "asyncio.AbstractEventLoop": {"is_closed", "create_task", "create_future"},
    "asyncio.Task": {"done", "cancelled", "exception", "cancel"},
    "asyncio.Queue": {"put", "put_nowait", "get", "get_nowait", "qsize", "task_done", "empty"},
}


def _dotted(node) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value)
        return f"{base}.{node.attr}" if base else None
    return None


def _annotation_dotted(node) -> str | None:
    if isinstance(node, ast.Subscript):
        return _dotted(node.value)
    direct = _dotted(node)
    if direct:
        return direct
    if node is not None:
        for sub in ast.walk(node):
            direct = _dotted(sub)
            if direct and direct not in {"None", "typing"}:
                return direct
    return None


def _python_files(repo: Path, include_tests: bool = False):
    for p in sorted(repo.rglob("*.py")):
        if not any(part in SKIP_DIRS for part in p.parts):
            if not include_tests:
                rel = p.relative_to(repo)
                if "tests" in rel.parts or p.name in TEST_FILES or p.name.startswith("test_") or p.name.endswith("_test.py"):
                    continue
            yield p


def _module_name(repo: Path, path: Path) -> str:
    if not path.is_absolute():
        repo, path = repo.absolute(), path.absolute()
    # A regular package can contain namespace subpackages without __init__.py.
    # Preserve the intervening directories so absolute and relative imports agree.
    root = None
    for directory in path.parents:
        if (directory / "__init__.py").is_file():
            root = directory.parent
        if directory == repo:
            break
    if root is None:
        return path.stem
    # A scan may start inside an importable package. Keep its regular parents.
    while root != root.parent and (root / "__init__.py").is_file():
        root = root.parent
    relative = path.relative_to(root).with_suffix("")
    return ".".join(relative.parts[:-1] if path.name == "__init__.py" else relative.parts)


@dataclass
class _FunctionRef:
    module: str
    node: ast.FunctionDef | ast.AsyncFunctionDef
    file: str
    owner_class: str | None = None


class _RepoIndex:
    """Cross-file aliases, imports, and functions used by the adapter."""

    def __init__(self, repo: Path, parsed: list[tuple[Path, ast.AST]], models: set[str], policy=None,
                 assumptions=None, python_exe=None, world=None, auth_boundary="report"):
        self.world = world or {}
        self.auth_boundary = auth_boundary
        self.auth_boundaries = {}
        self.boundary_cache = {}
        if auth_boundary not in {"off", "report", "isolate"}:
            raise ValueError(f"unknown auth boundary mode {auth_boundary!r}")
        self.python_exe = python_exe
        self.repo = repo
        self.models = models
        self.modules: dict[str, tuple[Path, ast.AST]] = {}
        self.imports: dict[str, dict[str, str]] = {}
        self.aliases: dict[str, ast.AST] = {}
        self.functions: dict[str, _FunctionRef] = {}
        self.methods_by_name: dict[str, list[_FunctionRef]] = {}
        self.classes: set[str] = set()
        self.guard_sources = {}
        self.guard_proofs = {}
        self.summary_cache: dict[tuple, _HelperAnalysis] = {}
        self.depth_truncated_summary_cache: dict[tuple, _HelperAnalysis] = {}
        self.cycle_truncated_summary_cache: dict[tuple, _HelperAnalysis] = {}
        self.pure_cycles: dict[ast.AST, str | None] = {}
        self.function_syntax = {}
        self.config_guard_helpers = {}
        self.query_candidates: dict[ast.AST, bool] = {}
        self.dep_cache: dict[tuple, _DepAnalysis] = {}
        self.depth_truncated_dep_cache: dict[tuple, _DepAnalysis] = {}
        self.cycle_truncated_dep_cache: dict[tuple, _DepAnalysis] = {}
        self.relevance_cache: dict[str, bool] = {}
        self.global_types: dict[tuple[str, str], str] = {}
        self.policy = policy
        self.router_auth: set[str] = set()
        for path, tree in parsed:
            module = _module_name(repo, path)
            self.modules[module] = (path, tree)
            self.imports[module] = self._imports(module, path, tree)
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    self.functions[f"{module}.{node.name}"] = _FunctionRef(
                        module, node, str(path.relative_to(repo))
                    )
                elif isinstance(node, ast.ClassDef):
                    self.classes.add(node.name)
                    for item in node.body:
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            ref = _FunctionRef(module, item, str(path.relative_to(repo)), node.name)
                            self.functions[f"{module}.{node.name}.{item.name}"] = ref
                            self.methods_by_name.setdefault(item.name, []).append(ref)
                elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                    value = node.value
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    for target in targets:
                        if isinstance(target, ast.Name) and value is not None:
                            self.aliases[f"{module}.{target.id}"] = value
                    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                        dotted = _annotation_dotted(node.annotation)
                        if dotted:
                            self.global_types[(module, node.target.id)] = dotted
        self._index_router_auth(parsed)
        # Effect-freedom oracle (see purity.py): the only authority allowed to say a
        # call cannot touch the database.
        self.assumptions = assumptions
        self.purity = Purity(self, models, policy, assumptions)
        self.registry = Registry(self)

    @staticmethod
    def dependency_names(node) -> set[str]:
        names = set()
        if node is None:
            return names
        for sub in ast.walk(node):
            if (isinstance(sub, ast.Call)
                    and (_dotted(sub.func) or "").split(".")[-1] in {"Depends", "Security"}
                    and sub.args):
                name = _dotted(sub.args[0])
                if name:
                    names.add(name.split(".")[-1])
        return names

    def is_principal_dependency(self, name: str) -> bool:
        return (
            bool(self.policy and name in self.policy.principal_dependencies)
            or bool(self.policy and name in self.policy.superuser_dependencies)
            or any(token in name.lower() for token in ("user", "auth", "principal"))
        )

    def has_principal_dependency(self, node) -> bool:
        return any(self.is_principal_dependency(name) for name in self.dependency_names(node))

    def _index_router_auth(self, parsed):
        includes = []
        for path, tree in parsed:
            module = _module_name(self.repo, path)
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                    kind = (_dotted(node.value.func) or "").split(".")[-1]
                    if kind not in {"APIRouter", "FastAPI"}:
                        continue
                    authenticated = any(
                        kw.arg == "dependencies" and self.has_principal_dependency(kw.value)
                        for kw in node.value.keywords
                    )
                    if authenticated:
                        for target in node.targets:
                            if isinstance(target, ast.Name):
                                self.router_auth.add(f"{module}.{target.id}")
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and node.func.attr == "include_router" and node.args):
                    owner = _dotted(node.func.value)
                    child = _dotted(node.args[0])
                    if not owner or not child:
                        continue
                    explicit = any(
                        kw.arg == "dependencies" and self.has_principal_dependency(kw.value)
                        for kw in node.keywords
                    )
                    includes.append((
                        self.resolve_name(module, owner), self.resolve_name(module, child), explicit,
                    ))
        changed = True
        while changed:
            changed = False
            for parent, child, explicit in includes:
                if (explicit or parent in self.router_auth) and child not in self.router_auth:
                    self.router_auth.add(child)
                    changed = True

    def route_has_router_auth(self, module: str, owner: str, decorator: ast.Call) -> bool:
        if self.resolve_name(module, owner) in self.router_auth:
            return True
        return any(
            kw.arg == "dependencies" and self.has_principal_dependency(kw.value)
            for kw in decorator.keywords
        )

    @staticmethod
    def _imports(module: str, path: Path, tree: ast.AST) -> dict[str, str]:
        out = {}
        package = module if path.name == "__init__.py" else module.rpartition(".")[0]
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    bound = alias.asname or alias.name.split(".")[0]
                    out[bound] = alias.name if alias.asname else bound
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    base = package.split(".") if package else []
                    trim = max(0, node.level - 1)
                    if trim:
                        base = base[:-trim]
                    prefix = ".".join([*base, *([node.module] if node.module else [])])
                else:
                    prefix = node.module or ""
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    out[alias.asname or alias.name] = ".".join(x for x in (prefix, alias.name) if x)
        return out

    def resolve_name(self, module: str, name: str, seen: set[tuple[str, str]] | None = None) -> str:
        seen = seen or set()
        key = (module, name)
        if key in seen:
            return name
        seen.add(key)
        first, dot, rest = name.partition(".")
        imported = self.imports.get(module, {}).get(first)
        if imported:
            target = imported + (dot + rest if dot else "")
        else:
            target = f"{module}.{name}" if module else name
        # Follow package re-exports such as `from .core import CurrentActiveUser`.
        parent, _, leaf = target.rpartition(".")
        reexport = self.imports.get(parent, {}).get(leaf)
        if reexport and reexport != target:
            return self.resolve_qualified(reexport, seen)
        return target

    def resolve_qualified(self, qualified: str, seen=None) -> str:
        parent, _, leaf = qualified.rpartition(".")
        if not parent:
            return qualified
        return self.resolve_name(parent, leaf, seen)

    def annotation_dependency(self, module: str, node: ast.AST | None, seen=None) -> str | None:
        if node is None:
            return None
        seen = seen or set()
        for sub in ast.walk(node):
            if (isinstance(sub, ast.Call)
                    and (_dotted(sub.func) or "").split(".")[-1] in {"Depends", "Security"}
                    and sub.args):
                return (_dotted(sub.args[0]) or "?").split(".")[-1]
        for sub in ast.walk(node):
            dotted = _dotted(sub)
            if not dotted:
                continue
            qualified = self.resolve_name(module, dotted)
            if qualified in seen:
                continue
            alias = self.aliases.get(qualified)
            if alias is not None:
                dep = self.annotation_dependency(module=qualified.rpartition(".")[0], node=alias,
                                                 seen=seen | {qualified})
                if dep:
                    return dep
        return None

    def annotation_dependency_module(self, module: str, node: ast.AST | None, seen=None) -> str | None:
        """Module in which the `Depends(f)` target of an `Annotated[...]` alias is named.
        The alias may live in another module than the endpoint that uses it, and `f`
        must be resolved against the alias's imports, not the endpoint's."""
        if node is None:
            return None
        seen = seen or set()
        for sub in ast.walk(node):
            if (isinstance(sub, ast.Call)
                    and (_dotted(sub.func) or "").split(".")[-1] in {"Depends", "Security"}
                    and sub.args):
                return module
        for sub in ast.walk(node):
            dotted = _dotted(sub)
            if not dotted:
                continue
            qualified = self.resolve_name(module, dotted)
            if qualified in seen:
                continue
            alias = self.aliases.get(qualified)
            if alias is not None:
                found = self.annotation_dependency_module(
                    qualified.rpartition(".")[0], alias, seen | {qualified})
                if found:
                    return found
        return None

    def pure_cycle(self, ref):
        """Find a recursive edge even when the purity proof bypasses inlining.

        Purity proves freedom from database effects coinductively. Such a cycle
        can still block a later operation. Cache reachability of that edge, never
        an effect summary computed by cutting the cycle.
        """
        def callees(module, fn, owner):
            ctx = self.purity.ctx_for(module, fn, owner)
            pending = list(fn.body)
            while pending:
                node = pending.pop()
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                    continue
                if isinstance(node, ast.Call):
                    yield from self.purity.dispatch_targets(ctx, node) or ()
                pending.extend(ast.iter_child_nodes(node))

        if ref.node not in self.pure_cycles:
            stack = [(ref.node, callees(ref.module, ref.node, ref.owner_class))]
            active = {ref.node}
            while stack:
                fn, calls = stack[-1]
                target = next(calls, None)
                if target is None:
                    self.pure_cycles[fn] = None
                    active.remove(fn)
                    stack.pop()
                    continue
                module, node, owner = target
                if node in active:
                    cycle = ".".join(filter(None, (module, owner, node.name)))
                elif node in self.pure_cycles:
                    cycle = self.pure_cycles[node]
                else:
                    active.add(node)
                    stack.append((node, callees(*target)))
                    continue
                if cycle:
                    self.pure_cycles.update(dict.fromkeys(active, cycle))
                    break
        return self.pure_cycles[ref.node]

    def may_return_query(self, ref):
        """Can a returned value originate in a statement constructor?

        The full analysis probes this before classifying an ordinary helper call.
        Follow all return expressions, local assignments, and possible forwarding
        calls without path restrictions. Only a lack of possible sources rules
        out a builder, so even cyclic forwarding needs no depth-limited summary.
        """
        pending = [(ref.module, ref.node, ref.owner_class)]
        visited = set()
        while pending:
            module, fn, owner = pending.pop()
            if fn in visited:
                continue
            visited.add(fn)
            if fn in self.query_candidates:
                if self.query_candidates[fn]:
                    break
                continue
            if not falls_only_by_return(fn):
                continue
            assignments = {}
            values = []
            for node in ast.walk(fn):
                if isinstance(node, ast.Return):
                    values.append(node.value)
                elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    for target in targets:
                        if isinstance(target, ast.Name):
                            assignments.setdefault(target.id, []).append(node.value)
            ctx = self.purity.ctx_for(module, fn, owner)
            names = set()
            while values:
                expr = values.pop()
                if isinstance(expr, ast.Await):
                    expr = expr.value
                if isinstance(expr, ast.Name) and expr.id not in names:
                    names.add(expr.id)
                    values.extend(assignments.get(expr.id, ()))
                if isinstance(expr, ast.Call):
                    f = expr.func
                    if ((isinstance(f, ast.Name) and f.id in {"select", "update", "delete"})
                            or (isinstance(f, ast.Attribute) and f.attr == "query")):
                        self.query_candidates[ref.node] = True
                        return True
                    if isinstance(f, ast.Attribute):
                        values.append(f.value)  # a method can refine an existing statement
                    pending.extend(self.purity.dispatch_targets(ctx, expr) or ())
        else:
            # Exhausted the reachable graph without finding a query constructor.
            self.query_candidates.update(dict.fromkeys(visited, False))
            return False
        self.query_candidates[ref.node] = True
        return True

    def annotation_type(self, module: str, node: ast.AST | None, seen=None) -> str | None:
        if node is None:
            return None
        seen = seen or set()
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and sub.id in self.classes:
                return sub.id
            dotted = _dotted(sub)
            if not dotted:
                continue
            qualified = self.resolve_name(module, dotted)
            if qualified in seen:
                continue
            alias = self.aliases.get(qualified)
            if alias is not None:
                found = self.annotation_type(
                    qualified.rpartition(".")[0], alias, seen | {qualified}
                )
                if found:
                    return found
        return None

    def resolve_function(self, module: str, dotted: str | None, var_types=None,
                         owner_class: str | None = None) -> _FunctionRef | None:
        if not dotted:
            return None
        qualified = self.resolve_name(module, dotted)
        direct = self.functions.get(qualified)
        if direct is not None:
            return direct
        base, dot, method = dotted.rpartition(".")
        if not dot:
            return None
        if base == "self" and owner_class:
            direct = self.functions.get(f"{module}.{owner_class}.{method}")
            if direct is not None:
                return direct
        type_name = (var_types or {}).get(base)
        if type_name:
            matches = [ref for ref in self.methods_by_name.get(method, []) if ref.owner_class == type_name]
            if len(matches) == 1:
                return matches[0]
        matches = self.methods_by_name.get(method, [])
        return matches[0] if len(matches) == 1 else None

    def direct_db_call(self, call, db_names):
        name = _dotted(call.func) or ""
        receiver = name.partition(".")[0]
        method = name.rpartition(".")[2]
        model_arg = any((_dotted(arg) or "").partition(".")[0] in self.models for arg in call.args)
        if method in {"select", "delete", "update"} and model_arg:
            return True
        if receiver in db_names | {"db", "session"} and method in {
                "get", "exec", "execute", "scalars", "scalar", "add", "add_all", "delete"}:
            return True
        if isinstance(call.func, ast.Attribute) and method not in {"isinstance", "issubclass"}:
            return model_arg or any((_dotted(kw.value) or "").partition(".")[0] in self.models
                                    for kw in call.keywords)
        return False

    def function_may_touch_db(self, ref: _FunctionRef, seen=None) -> bool:
        qualified = ".".join(x for x in (ref.module, ref.owner_class, ref.node.name) if x)
        if qualified in self.relevance_cache:
            return self.relevance_cache[qualified]
        seen = set(seen or ())
        if qualified in seen:
            return False
        seen.add(qualified)
        args = [*ref.node.args.posonlyargs, *ref.node.args.args, *ref.node.args.kwonlyargs]
        db_names = {
            arg.arg for arg in args
            if arg.arg in {"db", "session"}
            or "session" in ((_dotted(arg.annotation) or "").lower())
        }
        for call in (node for node in ast.walk(ref.node) if isinstance(node, ast.Call)):
            name = _dotted(call.func) or ""
            if self.direct_db_call(call, db_names):
                self.relevance_cache[qualified] = True
                return True
            child = self.resolve_function(ref.module, name, owner_class=ref.owner_class)
            if child is not None and self.function_may_touch_db(child, seen):
                self.relevance_cache[qualified] = True
                return True
            call_names = {n.id for n in ast.walk(call) if isinstance(n, ast.Name)}
            if call_names & db_names:
                self.relevance_cache[qualified] = True
                return True
        self.relevance_cache[qualified] = False
        return False


class _KeyPredicate(dict):
    """A summary about a request key is applicable only to effects selecting that key."""

    def __init__(self, pred, keys):
        super().__init__(pred)
        self.keys = keys


def _scope_keys(pred, selector):
    if isinstance(pred, _KeyPredicate):
        def selects(p, key):
            if not isinstance(p, dict):
                return False
            if "or" in p:
                return all(selects(x, key) for x in p["or"])
            if "and" in p:
                return any(selects(x, key) for x in p["and"])
            return any(t == key for t in p.get("eq", [])) and any("field" in t for t in p.get("eq", []))
        return dict(pred) if all(selects(selector, key) for key in pred.keys) else True
    if isinstance(pred, _AssumedPredicate):
        inner = _scope_keys(pred.predicate, selector)
        return _AssumedPredicate(inner, pred.symbol) if isinstance(inner, dict) else inner
    if isinstance(pred, dict):
        for op, combine in (("or", air.or_), ("and", air.and_)):
            if op in pred:
                return combine(*(_scope_keys(x, selector) for x in pred[op]))
    return pred


class _AssumedPredicate(dict):
    """Preserve attribution through boolean composition and row-state joins."""

    def __init__(self, pred, symbol):
        super().__init__(pred)
        self.symbol = symbol
        self.predicate = pred

    def __repr__(self):
        # Internal summary cache and merge keys include the proof provenance.
        return f"{self.symbol}({dict.__repr__(self)})"


def _assumed_predicate(pred):
    if isinstance(pred, _AssumedPredicate):
        return pred.symbol
    if isinstance(pred, dict):
        for child in pred.get("and", pred.get("or", ())):
            symbol = _assumed_predicate(child)
            if symbol:
                return symbol
    return None


class _FieldTerm(dict):
    """An AIR `{"field": name}` term that remembers which local row variable it was read
    from.  AIR itself has a single implicit row per effect, so a field term is only
    meaningful for the effect on THAT row.  `row` is:
        a variable name - the field was read off that tracked row (`doc.owner_id`)
        None            - a column of the query being built (`Doc.owner_id` in a filter)
        "?"             - a field with no row we can name (must never constrain a row)
    Serialises and compares like the plain dict; two provenance-carrying terms are equal
    only if they name the same row."""

    def __init__(self, name: str, row: str | None = None):
        super().__init__(field=name)
        self.row = row

    def __eq__(self, other):
        if not dict.__eq__(self, other):
            return False
        return not isinstance(other, _FieldTerm) or other.row == self.row

    def __ne__(self, other):
        return not self.__eq__(other)

    __hash__ = None

    def __deepcopy__(self, memo):
        return _FieldTerm(self["field"], self.row)


def _field_rows(pred) -> set:
    """Provenance of every field term inside a predicate ("?" when unknown)."""
    out = set()
    todo = [pred]
    while todo:
        node = todo.pop()
        if isinstance(node, dict):
            if "field" in node:
                row = getattr(node, "row", "?")
                out.add("?" if row is None else row)
            else:
                todo.extend(node.values())
        elif isinstance(node, (list, tuple)):
            todo.extend(node)
    return out


@dataclass
class _QueryState:
    model: str
    conds: list = field(default_factory=list)
    terminal: str | None = None
    executed: bool = False
    effect_emitted: bool = False
    sqlmodel_entity_select: bool = False
    # Key origin (provenance.key_of) of each top-level equality conjunct of the filter.
    key_origins: list = field(default_factory=list)
    variants: list = field(default_factory=list)  # (selector conjuncts, path guards)


@dataclass
class _HelperAnalysis:
    effects: list
    opaque: list
    unmodeled_checks: list
    returned_row: dict | None
    row_guards: dict[str, list] = field(default_factory=dict)
    assumptions: dict = field(default_factory=dict)
    # The statement a statement-builder helper returns (built, not executed), if every
    # return path returns one for the same model.
    returned_query: object = None
    returned_models: frozenset[str] = frozenset()
    uses_assumed_guard: bool = False
    # Origin (provenance module) of the value every non-None return path hands back.
    returned_origin: object = None
    visited_functions: frozenset[str] = frozenset()
    hit_depth_limit: bool = False
    hit_cycle: bool = False
    cycle_cut_targets: frozenset[str] = frozenset()
    required_depth: int = 0
    facts: list = field(default_factory=list)
    row_facts: dict = field(default_factory=dict)
    resource_facts: dict = field(default_factory=dict)
    world_pruned: tuple = ()
    boundary_records: dict = field(default_factory=dict)
    auth_blockers: frozenset = frozenset()


@dataclass(frozen=True)
class _DepAnalysis:
    effects: tuple
    opaque: tuple
    unmodeled_checks: tuple
    assumptions: dict
    uses_assumed_guard: bool
    returned_row: dict | None
    returned_origin: object
    principal_effect_ids: frozenset
    principal_dep_effect_ids: frozenset
    has_principal: bool
    optional: bool
    forwarded_verified: bool
    roles: tuple
    forwards_principal: bool
    header_only: bool
    lookup_identity: bool
    depth_extended: bool
    visited_functions: frozenset[str]
    hit_depth_limit: bool = False
    hit_cycle: bool = False
    cycle_cut_targets: frozenset[str] = frozenset()
    required_depth: int = 0
    world_pruned: tuple = ()
    boundary_records: dict = field(default_factory=dict)
    auth_blockers: frozenset = frozenset()


def _origin_effect_ids(origin):
    if origin and origin[0] in ("caller", "callers"):
        yield from origin[1]
    elif origin and origin[0] == "paths":
        for value, _ in origin[1]:
            yield from _origin_effect_ids(value)
    elif origin and origin[0] == "struct":
        for _, value in origin[2]:
            yield from _origin_effect_ids(value)


def _effect_key(effect, site):
    return (effect.dep_chain, effect.kind, effect.resource, effect.origin, effect.assumed_from, site,
            effect.uses_assumed_guard, repr(effect.facts), repr(effect.selector), tuple(map(repr, effect.guards)),
            repr(getattr(effect, "_key_origin", None)), getattr(effect, "_credential_lookup_fn", None),
            getattr(effect, "_cred_compare_scan", False))


def _opaque_key(o, site):
    return o.call, o.reason, o.may_block, o.may_have_effects, o.target, o.origin, site, o.dep_chain


def _check_key(check, site, file):
    return check.expression, check.origin or f"{file}:{check.line}", check.oracle_target, site, check.dep_chain


def _returned_ids(row, origin):
    ids = set(_origin_effect_ids(origin))
    if row and row.get("effect_id") is not None:
        ids.add(row["effect_id"])
    return ids


def _unique(records, key, protected=()):
    # An independently guardable read must have its own representative, even
    # when its current proof obligation matches an unreferenced sibling.
    seen = set()
    for record in records:
        if getattr(record, "_analysis_id", None) not in protected:
            identity = key(record)
            if identity in seen:
                continue
            seen.add(identity)
        yield record


@dataclass
class _AnalysisState:
    global_guards: list
    write_path_guards: list
    rows: dict
    creates: dict
    queries: dict
    query_results: dict
    values: dict
    var_types: dict
    updated: set
    unresolved_values: dict
    run_models: dict[str, frozenset[str]]
    principal_rebound: bool
    global_assumed_from: str | None = None
    origins: dict = field(default_factory=dict)
    facts: list = field(default_factory=list)
    resource_facts: dict = field(default_factory=dict)
    config_pins: frozenset = frozenset()
    config_aliases: dict = field(default_factory=dict)
    truthy_principal_fields: frozenset = frozenset()
    db_vars: frozenset = frozenset()
    server_secret_verified: bool = False


def falls_only_by_return(fn) -> bool:
    """False if the function can end by falling off its last statement (returning None
    instead of a statement).  Conservative: the last statement must be a return/raise."""
    body = fn.body
    return bool(body) and isinstance(body[-1], (ast.Return, ast.Raise))


def find_models(trees) -> set:
    """ORM classes: anything declaring __tablename__ or SQLModel(table=True)."""
    models = set()
    for tree in trees:
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            has_table = any(isinstance(s, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "__tablename__" for t in s.targets)
                for s in node.body)
            sqlmodel = any(kw.arg == "table" for kw in node.keywords)
            if has_table or sqlmodel:
                models.add(node.name)
    return models


class FastAPISQLAlchemyAdapter:
    name = "fastapi+sqlalchemy"

    def detect(self, repo: Path) -> float:
        for p in _python_files(repo):
            if re.search(r"^\s*(from|import)\s+fastapi", p.read_text(errors="ignore"), re.M):
                return 1.0
        return 0.0

    def extract(self, repo: Path, summaries: dict, *, include_tests: bool = False, policy=None,
                assumptions=None, bindings=None, pyright=None, pyright_python=None, certs=None, world: dict[str, str] | None = None,
                auth_boundary: str = "report") -> list:
        parsed = []
        for p in _python_files(repo, include_tests=include_tests):
            parsed.append((p, ast.parse(p.read_bytes(), filename=str(p))))
        models = find_models(t for _, t in parsed)
        index = _RepoIndex(repo, parsed, models, policy, assumptions, pyright_python, world, auth_boundary)
        if bindings:
            from .registry import load_bindings
            index.registry.bindings = load_bindings(index, bindings)
        if world or bindings and index.registry.bindings.config_values:
            from ..checker import resolve_world
            cfg = index._config_index = prov.ConfigIndex(index)
            names = set(cfg._flag_sources.values())
            for cls in cfg.settings:
                for base in cfg.purity._hierarchy(cls) or ():
                    for stmt in cfg.purity.class_defs[base][1].body:
                        targets = (stmt.targets if isinstance(stmt, ast.Assign) else
                                   [stmt.target] if isinstance(stmt, ast.AnnAssign) else [])
                        names.update(f"{cls}.{t.id}" for t in targets if isinstance(t, ast.Name)
                                     and cfg.declared_field(cls, t.id))
            defaults = index.registry.bindings.config_values if bindings else {}
            index.world = {**resolve_world(defaults, names), **resolve_world(world, names)}
        if pyright:
            from .receiver_types import probe
            index.purity.receiver_types = probe(index, [], pyright, pyright_python)
        from ..certs import admit
        admit(index, certs if certs is not None else repo / ".keyhole" / "certs",
              getattr(index.registry, "db_stack_symbols", ()))
        return self._extract_routes(repo, parsed, models, summaries, policy, index)

    def _extract_routes(self, repo, parsed, models, summaries, policy, index):
        self.last_index = index   # for `keyhole review` / `keyhole worklist`
        endpoints = []
        for path, tree in parsed:
            module = _module_name(repo, path)
            prefixes = self._router_prefixes(tree)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for method, route, router_auth in self._routes(node, prefixes, index, module):
                        rel = str(path.relative_to(repo))
                        fa = _FunctionAnalyzer(
                            node, models, summaries, rel, method, route,
                            index=index, module=module, policy=policy,
                        )
                        endpoint = fa.run()
                        if router_auth and endpoint.principal_via == "none":
                            endpoint.principal_via = "router"
                        endpoints.append(endpoint)
        return endpoints

    @staticmethod
    def _router_prefixes(tree) -> dict:
        out = {}
        for node in ast.walk(tree):
            if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                    and _dotted(node.value.func) in ("APIRouter", "fastapi.APIRouter")):
                prefix = next((kw.value.value for kw in node.value.keywords
                               if kw.arg == "prefix" and isinstance(kw.value, ast.Constant)), "")
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        out[t.id] = prefix
        return out

    @staticmethod
    def _routes(fn, prefixes, index, module):
        for dec in fn.decorator_list:
            if not (isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute)
                    and dec.args and isinstance(dec.args[0], ast.Constant)
                    and isinstance(dec.args[0].value, str)):
                continue
            attr = dec.func.attr
            if attr not in HTTP_METHODS and attr not in ("websocket", "api_route"):
                continue
            owner = _dotted(dec.func.value) or ""
            path = prefixes.get(owner, "") + dec.args[0].value
            auth = index.route_has_router_auth(module, owner, dec)
            if attr in HTTP_METHODS:
                yield attr.upper(), path, auth
            elif attr == "websocket":
                yield "WEBSOCKET", path, auth
            elif attr == "api_route":
                methods = []
                for kw in dec.keywords:
                    if kw.arg == "methods" and isinstance(kw.value, (ast.List, ast.Tuple)):
                        methods = [m.value.upper() for m in kw.value.elts
                                   if isinstance(m, ast.Constant) and isinstance(m.value, str)]
                for method in (methods or ["GET"]):
                    yield method, path, auth


def _dnf_terms(pred, limit):
    """Count disjuncts without constructing the expanded predicate."""
    if isinstance(pred, bool):
        return int(pred)
    if "and" in pred:
        count = 1
        for child in pred["and"]:
            count *= _dnf_terms(child, limit)
            if count > limit:
                break
        return count
    if "or" in pred:
        return sum(_dnf_terms(child, limit) for child in pred["or"])
    return 1


_RETURNED = "<returned>"   # transient binding of a `return helper(...)` result


class _Unsupported(Exception):
    pass


class _FunctionSyntax:
    """Immutable syntax reused when a function is analyzed under different caller roles."""

    def __init__(self, fn):
        nodes = list(ast.walk(fn))
        self.awaited = frozenset(id(n.value) for n in nodes if isinstance(n, ast.Await))
        nested = (n for n in nodes if n is not fn and isinstance(
            n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)))
        self.nested = frozenset(id(n) for scope in nested for n in ast.walk(scope))
        self.untrackable = frozenset(
            name for stmt in fn.body for scope in ast.walk(stmt)
            if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
            for n in ast.walk(scope) if isinstance(n, (ast.Nonlocal, ast.Global)) for name in n.names)
        self.written_fields = {n.attr for n in nodes if isinstance(n, ast.Attribute)
                               and isinstance(n.ctx, (ast.Store, ast.Del))}
        self.has_walrus = any(isinstance(n, ast.NamedExpr) for n in nodes)
        self.has_yield = any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in nodes)


class _FunctionAnalyzer:
    def __init__(self, fn, models, summaries, file, method, route, *, index=None,
                 module="", policy=None, depth=0, call_stack=None, helper_mode=False,
                 analyze_dependencies=True):
        self.fn, self.models, self.summaries = fn, models, summaries
        self.ep = air.Endpoint(method=method, path=route, file=file, line=fn.lineno)
        self.index = index
        self.module = module
        self.policy = policy
        self.hit_depth_limit = False
        self.hit_cycle = False
        self.cycle_cut_targets = set()
        self.visited_functions = set()
        self.depth = depth
        self.call_stack = frozenset(call_stack or ())
        self.max_checked_depth = depth
        self.helper_mode = helper_mode
        # FastAPI injects Depends(...) parameters for routes and for dependencies that are
        # themselves injected. A helper called with explicit arguments does NOT get them
        # injected, so its Depends parameters must not be re-analyzed (that would transfer
        # the dependency's guard onto a row the caller passed in -> false SAFE).
        self.analyze_dependencies = analyze_dependencies
        self.owner_class = None
        self.path_params = set(re.findall(r"{(\w+)}", route))
        self.principal = None
        self.principal_rebound = False
        self.db_vars = {"db", "session"}
        self.body_vars = set()
        self.var_types: dict[str, str] = {}
        self.config_receivers = {}
        self.pruned_nodes = set()
        self.config_aliases = {}
        self.truthy_principal_fields = frozenset()
        self.server_secret_verified = False
        self.values: dict[str, air.Term] = {}
        self.rows = {}            # var -> {"model", "selector", "guards", "line", "assumed_from"}
        self.creates = {}         # var -> {"model", "fields", "line"}
        self.queries: dict[str, _QueryState] = {}
        self.query_results: dict[str, _QueryState] = {}
        self.resource_facts = {}
        self.config_pins = frozenset()
        self.facts = []
        self.global_guards = []
        self.write_path_guards = []
        self.bound_services = {}
        self.global_assumed_from = None
        self.updated = set()
        self.unresolved_values: dict[str, tuple[str, int]] = {}
        self.conditional_depth = 0
        self._decided_exits = set()   # ids of `if`s decided by a binding whose branch exits
        # May-provenance for execution, including detached DTOs and nullable rows.
        # This never makes a value an ORM row or constrains a physical read.
        self.run_models: dict[str, frozenset[str]] = {}
        self.returned_models: set[str] = set()
        self.run_bounds = {}
        # Condition proofs are tied to individual AST use sites, never to a
        # variable spelling that could survive a rebind or a control-flow join.
        self.access_writes = {}
        self.access_loads = {}
        self.nonnull_param_uses = set()
        self.access_calls = set()
        self.returned_row = None
        self.returned_rows: list[dict | None] = []
        # Path-sensitive value origins (provenance module): name -> origin on the
        # current path, and the origin of each `return`.
        self.origins: dict = {}
        self.return_origins: list = []
        self.returned_origin = None
        # Parameters FastAPI fills from a request-credential extractor (Security scheme).
        self.secret_params: set[str] = set()
        # Analyzed below a principal dependency: may use PRINCIPAL_CHAIN_EXTRA_DEPTH.
        self.principal_chain = False
        self.depth_extended = False
        self._pending_origin = None
        # Every effect copied in from a principal dependency (authentication work, not
        # this function's own access on the caller's behalf).
        self._principal_dep_effect_ids: set[int] = set()
        self._none_returns = 0     # how many of returned_rows come from a literal `return None`
        self.credential_params = set()
        self.dependency_params: list[tuple[str, str, str]] = []  # (param, dependency, module)
        self.principal_dependencies: list[tuple[str, str, str]] = []  # declared or name-matched principals
        # Helper parameters bound, at the call site being inlined, to a model class
        # (`model=Flow`) or to one of its columns (`owner_column=Flow.user_id`).
        self.model_aliases: dict[str, str] = {}
        self.column_aliases: dict[str, tuple[str, str]] = {}
        # Statement-builder support: per `return`, the unexecuted query it returns (or
        # None) and the call nodes that built it; and, in a caller, the statements
        # obtained from builder helpers, keyed by call node.
        self.returned_queries: list = []
        self._returned_query_spines: list = []
        self.returned_query = None
        self._helper_queries: dict[int, object] = {}
        # Effects that exist only because a principal dependency fetched the caller.
        self._principal_effect_ids: set[int] = set()
        self.return_states: list[_AnalysisState] = []
        self.inside_with = False
        self._inlined_guard_calls = set()
        syntax = index.function_syntax if index is not None else {}
        if fn not in syntax:
            syntax[fn] = _FunctionSyntax(fn)
        self.syntax = syntax[fn]
        self._awaited_calls = self.syntax.awaited
        self._try_throw_collectors: list[list[_AnalysisState]] = []
        self._next_effect_id = 0
        self._merged_effect_keys = set()
        self._opaque_keys = set()
        self._merged_check_keys = set()
        # Totality ledger: ids of ast.Call / store-target nodes that were positively
        # modeled.  Every other call in the body is classified by the final sweep.
        self._visited: set[int] = set()
        # Names that ever held an UNEXECUTED query object; handing one to an otherwise
        # trusted first-order callable (or iterating it) may execute it.
        self._query_names: set[str] = set()
        # Names rebound from a nested function (nonlocal/global): never trackable.
        self._untrackable = self.syntax.untrackable

    # ---------- entry ----------
    def run(self) -> air.Endpoint:
        self._signature()
        self._analyze_body()
        self.ep.auth_boundaries = tuple(sorted(self.ep.boundary_records))
        for boundary in self.ep.boundary_records.values():
            if self.ep.key not in boundary.routes:
                boundary.routes.append(self.ep.key)
        # Include resolved body helpers even when analysis emitted no evidence.
        pending = list(self.fn.body)
        while pending:
            node = pending.pop()
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
                continue
            if isinstance(node, ast.Call) and self._strict_ref(node)[0]:
                self.ep.helper_sites.add(self._call_site(node))
            pending.extend(ast.iter_child_nodes(node))
        return self.ep

    @staticmethod
    def _call_site(call):
        return call.lineno, call.col_offset, ast.unparse(call.func)

    def _analyze_body(self):
        if self.analyze_dependencies:
            for var, dep_name, dep_module in self.principal_dependencies:
                self._analyze_dependency(var, dep_name, dep_module, as_principal=True)
            for var, dep_name, dep_module in self.dependency_params:
                self._analyze_dependency(var, dep_name, dep_module)
            if not self.helper_mode:
                self._endpoint_decorators()
                # `@router.get(..., dependencies=[Depends(f)])` runs f before the body.
                for i, dep_name in enumerate(self._route_dependencies()):
                    short = dep_name.split(".")[-1]

                    # A name that merely looks like authentication is verified like a
                    # name-matched principal parameter; anything else is a dependency.
                    looks_like_auth = bool(self.index and self.index.is_principal_dependency(short))
                    self._analyze_dependency(f"<route dependency {i}>", dep_name,
                                             as_principal=looks_like_auth)
        self.principal_rebound = self.principal in self._untrackable
        falls_through = self._block(self.fn.body)
        self.implicit_none = falls_through
        terminal_states = list(self.return_states)
        if falls_through:
            terminal_states.append(self._snapshot())
        if self.helper_mode and terminal_states and self.index and not self.syntax.has_yield:
            for state in terminal_states:
                self._export_row_facts(state)
        if terminal_states:
            self._restore(self._merge_states(terminal_states))
        self._finalize_returned_query()
        self._totality_sweep()
        if self.index is not None and (self.index.assumptions or self.index.purity.receiver_types):
            self._assume_declared(self._pctx().type_deps)
        self._finalize_returned_row()
        self._finalize_returned_origin()
        for var, r in self.rows.items():
            if not r.get("read_emitted"):
                effect = self._emit(
                    "read", r["model"], r["selector"], r["guards"], r["line"], r["assumed_from"], row=r
                )
                r["effect_id"] = getattr(effect, "_analysis_id", None)
                r["read_emitted"] = True
        self._sync_row_effects()
        self._sync_guarded_return()
        for effect in self.ep.effects:
            # Never let a guard folded into a selector attest its own object key.
            effect.selector = _scope_keys(effect.selector, None)
            effect.guards = [g for p in effect.guards if (g := _scope_keys(p, effect.selector)) is not True]
            if effect._analysis_id in self._principal_dep_effect_ids:
                effect._principal_chain = True
            scoped = []
            for fact in effect.facts:
                concl = _scope_keys(fact.then, effect.selector)
                if concl is not True:
                    scoped.append(air.Fact(fact.when, concl))
            effect.facts = scoped
            self._register_config_params([effect.selector, effect.guards, [f.to_json() for f in scoped]])
            symbol = _assumed_predicate(air.and_(effect.selector, *effect.guards, *(f.then for f in scoped)))
            if symbol:
                effect.assumed_from = "helper-guard:" + symbol
            effect.uses_assumed_guard |= bool(symbol or (effect.assumed_from or "").startswith("helper-guard:"))
        self.ep.uses_assumed_guard = any(e.uses_assumed_guard for e in self.ep.effects)
        self._deduplicate_summary()

    def _deduplicate_summary(self):
        # Compact at the end of every merge batch, after row guard updates.
        # During analysis even a suspended branch can still reference an effect.
        protected = self._principal_effect_ids | self._principal_dep_effect_ids
        protected.update(_returned_ids(self.returned_row, self.returned_origin))
        protected.update(row.get("effect_id") for row in self.rows.values())

        def site(record):
            return None if self.helper_mode else record.helper_site

        self.ep.effects = list(_unique(self.ep.effects, lambda e: _effect_key(e, site(e)), protected))
        self.ep.opaque = list(_unique(self.ep.opaque, lambda o: _opaque_key(o, site(o))))
        self.ep.unmodeled_checks = list(_unique(
            self.ep.unmodeled_checks, lambda c: _check_key(c, site(c), self.ep.file)))

    def _sync_guarded_return(self):
        """Recover a checked row on a final load/deny/return path. Earlier returns
        precede this load, so they impose no constraint on this particular read.
        Keep the merged locals untouched: the function can still return None."""
        if len(self.fn.body) < 3 or not self.returned_rows:
            return
        load, guard, ret = self.fn.body[-3:]
        if not (isinstance(load, ast.Assign) and len(load.targets) == 1
                and isinstance(load.targets[0], ast.Name)
                and isinstance(guard, ast.If) and not guard.orelse
                and len(guard.body) == 1 and isinstance(guard.body[0], ast.Raise)
                and isinstance(ret, ast.Return) and isinstance(ret.value, ast.Name)
                and ret.value.id == load.targets[0].id):
            return
        row = self.returned_rows[-1]
        if row is None or row.get("line") != load.lineno:
            return
        # Match only a fresh direct read from this assignment. A helper's read
        # may have additional uses inside the helper before its return.
        value = load.value.value if isinstance(load.value, ast.Await) else load.value
        if not (isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)
                and value.func.attr == "get" and _dotted(value.func.value) in self.db_vars):
            return
        # A call in the denial could itself receive the row before the guard
        # succeeds. Only admit the scalar comparison wrappers we can identify.
        if self.index is None:
            return
        for node in ast.walk(guard.test):
            if not isinstance(node, (ast.Name, ast.Load, ast.Attribute, ast.Constant, ast.Call,
                                     ast.Compare, ast.cmpop, ast.BoolOp, ast.boolop,
                                     ast.UnaryOp, ast.Not)):
                return
            if isinstance(node, ast.Call) and not (
                self.index.purity.identity(self._pctx(), node.func) == ("builtin", "str")
                and len(node.args) == 1 and not node.keywords
                and not (isinstance(node.args[0], ast.Name) and node.args[0].id == ret.value.id)
            ):
                return
        denial = guard.body[0]
        if denial.cause is not None:
            return
        if denial.exc is not None:
            if not (isinstance(denial.exc, ast.Call)
                    and all(isinstance(arg, ast.Constant) for arg in denial.exc.args)
                    and all(isinstance(kw.value, ast.Constant) for kw in denial.exc.keywords)
                    and self._free(denial.exc)):
                return
        for effect in self.ep.effects:
            if (effect.kind == "read" and effect.line == load.lineno
                    and effect._analysis_id == row.get("effect_id")):
                effect.guards = list(row["guards"])

    def _endpoint_decorators(self):
        """A decorator other than the route registration wraps the handler in code that
        runs on every request and that we do not read."""
        purity = self.index.purity if self.index else None
        for dec in self.fn.decorator_list:
            target = dec.func if isinstance(dec, ast.Call) else dec
            is_route = (isinstance(dec, ast.Call) and isinstance(target, ast.Attribute)
                        and target.attr in HTTP_METHODS | {"websocket", "api_route"})
            if is_route:
                continue
            probe = ast.FunctionDef(name=self.fn.name, args=self.fn.args, body=[],
                                    decorator_list=[dec], lineno=self.fn.lineno, col_offset=0)
            if purity is not None and purity._decorators_ok(self.module, probe, self.owner_class):
                continue
            self._opaque(f"@{ast.unparse(target)[:80]}", "endpoint_decorator", target.lineno)

    def _route_dependencies(self) -> list[str]:
        out = []
        for dec in self.fn.decorator_list:
            if not isinstance(dec, ast.Call):
                continue
            for kw in dec.keywords:
                if kw.arg != "dependencies":
                    continue
                for sub in ast.walk(kw.value):
                    if (isinstance(sub, ast.Call)
                            and (_dotted(sub.func) or "").split(".")[-1] in ("Depends", "Security")):
                        out.append((_dotted(sub.args[0]) if sub.args else None) or "?")
        return out

    # ---------- totality: nothing in the body may be silently skipped ----------
    def _pctx(self):
        return self.index.purity.ctx_for(self.module, self.fn, self.owner_class)

    def _dangerous_names(self) -> frozenset:
        """Names a declared-irrelevant call must not be handed: anything through which
        it could reach the database (handles, live queries, tracked/created rows)."""
        return frozenset(self.db_vars | set(self.rows) | set(self.creates)
                         | set(self.queries) | set(self.query_results))

    def _declaration(self, call):
        """(key, refusal) for the policy ignore_calls entry naming `call` (see
        Purity.declaration_for); (None, None) when there is no index or no entry."""
        if self.index is None or not (self.policy and self.policy.ignored_calls):
            return None, None
        return self.index.purity.declaration_for(self._pctx(), call, self._dangerous_names())

    def _free(self, call) -> bool:
        """True only if the purity oracle PROVES `call` cannot touch the database."""
        if self.index is None:
            return False
        ok, deps = self.index.purity.call_free_deps(
            self._pctx(), call, frozenset(self._query_names), self._dangerous_names())
        self._assume_declared(deps)
        return ok

    def _assume(self, key: str, reason: str):
        """Record that this endpoint's model rests on an unproven claim.  The set only
        grows: nothing downstream may clear or overwrite an entry."""
        self.ep.assumptions.setdefault(key, reason)

    def _assume_note(self, key: str, note: str):
        """Append a consequence drawn from an already recorded premise to its reason
        (the entry only grows)."""
        reason = self.ep.assumptions.get(key, key)
        if note not in reason:
            self.ep.assumptions[key] = f"{reason}; {note}"

    def _mark_pruned(self, nodes):
        """Account for code a decided binding guard makes unreachable (or, for the
        test itself, proves effect-free) so the totality sweep does not flag it."""
        for top in nodes:
            for node in ast.walk(top):
                self._visited.add(id(node))
                self.pruned_nodes.add(id(node))

    def _initialized_service(self, value):
        registry = self.index.registry
        if not registry.bindings:
            return None
        ctx = self._pctx()
        if isinstance(value, ast.Name):
            entries = ctx.bindings.get(value.id, ())
            if len(entries) != 1:
                return None
            if entries[0][0] == "param":
                return self.bound_services.get(value.id)
            if entries[0][0] != "assign":
                return None
            value = entries[0][1][0]
        if isinstance(value, ast.Call) and id(value) not in self.syntax.nested:
            result = registry.lookup(ctx, value)
            if result and result[2] and result[4] is not None and len(result[1]) == 1:
                return result[0], result[1][0], result[2], result[4]
        return None

    def _world_branch(self, s):
        if not self.index or not self.index.world:
            return None
        # Preserve the symbolic precondition of a pure authorization guard.
        # Its early bare return has no code to discharge, and Lean needs both
        # outcomes to report a violated deployment invariant.
        if (self.helper_mode and len(s.body) == 1 and not s.orelse
                and isinstance(s.body[0], ast.Return) and s.body[0].value is None
                and self.rows and self.fn.body[-1] is not s):
            return None
        from .world import decide
        def flag(node):
            term = self.values.get(node.id) if isinstance(node, ast.Name) else None
            return air.config_name(term or self._config_term(node))
        return decide(s.test, flag, self.index.world, self._config_index())

    def _binding_branch(self, s):
        """(value, notes) when the initialized binding of a local decides `if` test
        s.test (Registry.decide), else None.  The local must be assigned exactly once
        in this function, from a locator call whose binding-init premise holds."""
        if self.index is None or not self.index.registry.bindings:
            return None
        registry, ctx = self.index.registry, self._pctx()
        env, keys = {}, {}
        # Bindings are collected over nested scopes too; only an assignment in this
        # function's own scope binds the name the test reads.
        for name in sorted({n.id for n in ast.walk(s.test) if isinstance(n, ast.Name)}):
            binding = self._initialized_service(ast.Name(id=name))
            if binding:
                keys[name] = binding
                env[name] = ("inst", binding[1])
        if not env:
            return None
        decided = registry.decide(ctx, s.test, env)
        if decided is None:
            qualified = ".".join(filter(None, (self.module, self.owner_class, self.fn.name)))
            shape = registry.guarded_forward.get(qualified)
            if shape and shape[3] is s and isinstance(s.body[-1], ast.Raise):
                var = shape[4]
                if var in env and not registry._raise_guard_free(ctx, s, var, env[var][1]):
                    # The ordinary call sweep cannot see all implicit calls
                    # (e.g. descriptor lookup inside an otherwise pure helper).
                    self._opaque(ast.unparse(s.test), "unresolved_guard_effects", s.lineno)
            # An undecided test still evaluates property getters on the stored
            # instance. Use its observed class to follow the implicit call.
            for attr in (n for n in ast.walk(s.test) if isinstance(n, ast.Attribute)):
                receiver = _dotted(attr.value)
                if receiver not in env:
                    continue
                cls = env[receiver][1]
                kind, getter = registry.guard_member(cls, attr.attr)
                if kind == "property":
                    call = ast.copy_location(ast.Call(func=attr, args=[], keywords=[]), attr)
                    self._analyze_repo_helper(getter, "_ret", call, attr.lineno, True, propagate_guards=False)
                elif kind == "unknown":
                    self._opaque(ast.unparse(attr), "unresolved_descriptor", attr.lineno)
            return None
        from .registry import prune_note
        ref = _FunctionRef(self.module, self.fn, self.ep.file, self.owner_class)
        notes = []
        for name, (key, cls, binding, init) in keys.items():
            self._assume(*binding)
            self._assume_declared(init.deps)
            chain = " -> ".join((*init.chain, init.locator))
            self._assume(f"binding-init:{key}",
                         f"startup snapshot observed {cls} already initialized under {key!r} "
                         f"in the map {init.locator} returns from; {chain} is modeled as "
                         f"returning that instance, with registration and creation treated "
                         f"as startup effects")
            note = prune_note(ref, s, name, cls, decided)
            self._assume_note(f"binding-init:{key}", note)
            notes.append(note)
        self._assume(f"binding-branch:{self.ep.file}:{s.lineno}", "; ".join(notes))
        return decided, notes

    def _assume_entry(self, entry):
        self._assume(entry.key, entry.describe())

    def _assume_entry_key(self, key: str):
        entry = self.index.assumptions.get(key.split(":", 1)[1]) if self.index.assumptions else None
        self._assume(key, entry.describe() if entry else key)

    def _assume_declared(self, deps):
        for key in deps:
            if key.startswith("stub-drafted:"):
                self._assume(key, "Effect freedom depends on a drafted library contract")
                continue
            if key == "type:pyright":
                self._assume(key, "Receiver type inferred by Pyright")
                continue
            if key == "adapter:orm_session_only":
                self._assume(key, "DB is reached only via the ORM session")
                continue
            if key.startswith(("assume:", "reviewed:")):
                self._assume_entry_key(key)     # an entry of the assumptions file
                continue
            name = key.split(":", 1)[1]
            self._assume(key, f"call {name} is declared data-irrelevant in the policy "
                              f"(adapter.ignore_calls); a call was treated as effect-free on that basis")

    def _opaque(self, call: str, reason: str, line: int, *, effects: bool = True, block: bool = True,
                node=None, target: str | None = None, dep_chain=()):
        """Record an unmodeled operation.  `node` (the call) or `target` says what an
        assumption would have to name to cover it; `keyhole worklist` groups by that."""
        origin = f"{self.ep.file}:{getattr(node, 'lineno', line)}"
        if node is not None and self.index is not None:
            target = target or self.index.purity.call_target(self._pctx(), node)
        opaque = air.Opaque(call, reason, line, block, effects, target, origin, dep_chain=dep_chain)
        key = _opaque_key(opaque, None)
        if key not in self._opaque_keys:
            self._opaque_keys.add(key)
            self.ep.opaque.append(opaque)

    def _kill(self, name: str):
        """Forget everything tracked about a local that was rebound to something unknown."""
        if name not in {"db", "session"}:
            self.db_vars.discard(name)
        if name == self.principal:
            self.principal_rebound = True
        for table in (self.rows, self.creates, self.queries, self.query_results, self.values,
                      self.var_types, self.run_models, self.origins, self.config_aliases):
            table.pop(name, None)
        self.updated.discard(name)
        self.model_aliases.pop(name, None)
        self.column_aliases.pop(name, None)
        self._forget_fields_of(name)

    def _model_of(self, node) -> str | None:
        """The mapped model a statement-entity expression denotes: `Flow`, `Flow.id`, or
        a helper parameter bound to one of those at the call site."""
        if isinstance(node, ast.Name):
            if node.id in self.model_aliases:
                return self.model_aliases[node.id]
            if node.id in self.column_aliases:
                return self.column_aliases[node.id][0]
            return node.id if node.id in self.models and not self._is_local(node.id) else None
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            base = node.value.id
            if base in self.model_aliases:
                return self.model_aliases[base]
            return base if base in self.models and not self._is_local(base) else None
        return None

    def _is_local(self, name: str) -> bool:
        return (name in self.rows or name in self.creates or name in self.values
                or name in self.queries or name in self.query_results or name in self.ep.params)

    def _entities(self, args) -> set[str]:
        """Every mapped model mentioned anywhere in a select()/update()/delete() argument
        list, including inside `func.count(Model.id)`-style expressions."""
        found = set()
        for arg in args:
            for sub in ast.walk(arg):
                if isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name):
                    model = self._model_of(sub)
                    if model:
                        found.add(model)
                elif isinstance(sub, ast.Name):
                    model = self._model_of(sub)
                    if model:
                        found.add(model)
        return found

    def _forget_fields_of(self, row_var: str):
        """`owner = doc.owner_id` is a field of the row `doc` held at that time.  Once
        `doc` names another row the alias must not be read as a field of the new one."""
        for alias in [n for n, t in self.values.items() if getattr(t, "row", None) == row_var]:
            del self.values[alias]

    @staticmethod
    def _stored_names(node) -> set[str]:
        """Names (re)bound anywhere inside `node`, including nested statements."""
        names = set()
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, (ast.Store, ast.Del)):
                names.add(sub.id)
            elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(sub.name)
            elif isinstance(sub, ast.ExceptHandler) and sub.name:
                names.add(sub.name)
            elif isinstance(sub, (ast.MatchAs, ast.MatchStar)) and sub.name:
                names.add(sub.name)
            elif isinstance(sub, ast.MatchMapping) and sub.rest:
                names.add(sub.rest)
            elif isinstance(sub, (ast.Import, ast.ImportFrom)):
                names.update(a.asname or a.name.split(".")[0] for a in sub.names)
        return names

    _NARROWING_ONLY = {"filter", "where", "filter_by", "limit", "offset", "order_by", "options",
                       "distinct"} | STATEMENT_MODIFIERS

    def _loop_narrowed_queries(self, loop) -> set[str]:
        """Query variables a loop only ever rebinds as `q = q.<narrowing method>(...)`.
        Such a rebinding keeps the model and can only shrink the selected rows, so the
        loop-entry query still over-approximates every iteration; it need not be forgotten.
        Any other kind of rebinding inside the loop disqualifies the name."""
        def narrows(name, value):
            node = value.value if isinstance(value, ast.Await) else value
            if not isinstance(node, ast.Call):
                return False
            while isinstance(node, ast.Call):
                if not (isinstance(node.func, ast.Attribute) and node.func.attr in self._NARROWING_ONLY):
                    return False
                node = node.func.value
            return isinstance(node, ast.Name) and node.id == name

        ok, bad = set(), set()
        for sub in ast.walk(loop):
            if isinstance(sub, (ast.Assign, ast.AnnAssign)) and sub.value is not None:
                targets = sub.targets if isinstance(sub, ast.Assign) else [sub.target]
                if len(targets) == 1 and isinstance(targets[0], ast.Name):
                    name = targets[0].id
                    (ok if name in self.queries and narrows(name, sub.value) else bad).add(name)
                    continue
                bad |= self._stored_names(sub)
        simple = {id(t) for sub in ast.walk(loop) if isinstance(sub, (ast.Assign, ast.AnnAssign))
                  for t in (sub.targets if isinstance(sub, ast.Assign) else [sub.target])
                  if isinstance(t, ast.Name)}
        for sub in ast.walk(loop):  # every other way of binding a name disqualifies it
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, (ast.Store, ast.Del)) and id(sub) not in simple:
                bad.add(sub.id)
            elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                bad.add(sub.name)
        return ok - bad - self._untrackable

    def _spine(self, e):
        """The call nodes that make up a query expression `query()` understood."""
        if isinstance(e, ast.Await):
            e = e.value
        if not isinstance(e, ast.Call):
            return
        yield e
        f = e.func
        if isinstance(f, ast.Attribute):
            recv = _dotted(f.value)
            if recv in self.db_vars:
                if f.attr in ("execute", "scalars", "scalar", "exec") and e.args:
                    yield from self._spine(e.args[0])
                return
            yield from self._spine(f.value)

    def _mark_spine(self, e):
        for node in self._spine(e):
            self._visited.add(id(node))

    def _projection_calls(self, assignment, stmt):
        """Type row.field.method() in a comprehension over a freshly fetched
        list of model instances. Keep the binding inside this comprehension."""
        if not (isinstance(assignment, ast.Assign) and len(assignment.targets) == 1
                and isinstance(assignment.targets[0], ast.Name) and isinstance(stmt, ast.Return)
                and isinstance(stmt.value, ast.ListComp) and len(stmt.value.generators) == 1):
            return {}
        rows = assignment.targets[0].id
        comp = stmt.value
        gen = comp.generators[0]
        if (not isinstance(gen.target, ast.Name) or not isinstance(gen.iter, ast.Name)
                or gen.iter.id != rows or gen.is_async or gen.ifs):
            return {}
        # A closure or module-global binding could expose the list to a
        # callback during iteration even with adjacent assignment and return.
        if any(
            isinstance(n, (ast.Global, ast.Nonlocal)) and rows in n.names
            or isinstance(n, ast.Name) and n.id == rows and n is not assignment.targets[0] and n is not gen.iter
            for n in ast.walk(self.fn)
        ):
            return {}
        value = assignment.value
        if not (isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)
                and value.func.attr == "all" and not value.args and not value.keywords):
            return {}
        execute = value.func.value
        if isinstance(execute, ast.Await):
            execute = execute.value
        if not (isinstance(execute, ast.Call) and isinstance(execute.func, ast.Attribute)
                and execute.func.attr == "exec" and _dotted(execute.func.value) in self.db_vars
                and len(execute.args) == 1 and not execute.keywords and id(execute) in self._visited):
            return {}
        select = execute.args[0]
        while (isinstance(select, ast.Call) and isinstance(select.func, ast.Attribute)
               and select.func.attr in {"where", "order_by", "limit", "offset"}):
            select = select.func.value
        purity, ctx = self.index.purity, self._pctx()
        if purity.etype(ctx, execute.func.value) != ("sqlmodel_session",):
            return {}
        if not (isinstance(select, ast.Call) and len(select.args) == 1 and not select.keywords
                and purity.identity(ctx, select.func) == ("ext", "sqlmodel.select")):
            return {}
        entity = purity.identity(ctx, select.args[0])
        if not entity or entity[0] != "class" or self._model_of(select.args[0]) is None:
            return {}
        nodes = list(ast.walk(comp.elt))
        if any(isinstance(n, (*self._NESTED_SCOPES, ast.NamedExpr)) or
               isinstance(n, ast.Name) and n.id == rows for n in nodes):
            return {}
        scoped = copy.copy(ctx)
        scoped.name_types = {gen.target.id: ("inst", entity[1])}
        return {id(n): (scoped, gen.target.id) for n in nodes if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Attribute)
                and isinstance(n.func.value.value, ast.Name) and n.func.value.value.id == gen.target.id
                and purity._is_mapped_column(entity[1], n.func.value.attr)}

    def _totality_sweep(self):
        """Soundness spine.  Every call in the function body (nested functions, lambdas
        and comprehensions included) that was not positively modeled must be PROVEN
        effect-free, otherwise it becomes an effect-capable opaque.  The same holds for
        attribute/item writes that could be writes to an untracked ORM row."""
        if self.index is None:
            return
        purity, ctx = self.index.purity, self._pctx()
        tainted = frozenset(self._query_names)
        dangerous = self._dangerous_names()
        inspect_auth = self.principal_chain and self.index.auth_boundary != "off"
        from ..discharge import _protected_sink
        for i, stmt in enumerate(self.fn.body):
            projections = self._projection_calls(self.fn.body[i - 1], stmt) if i else {}
            for node in ast.walk(stmt):
                if (inspect_auth and isinstance(node, ast.Call) and id(node) not in self.pruned_nodes
                        and _protected_sink(purity, ctx, node)):
                    self._opaque(ast.unparse(node.func), "protected_sink", node.lineno, node=node)
                if id(node) in self._visited:
                    continue
                if isinstance(node, ast.Call):
                    if self._session_lifecycle(node):
                        continue
                    if id(node) in projections:
                        scoped, row_name = projections[id(node)]
                        free, deps = purity.call_free_deps(scoped, node, tainted, dangerous | {row_name})
                    else:
                        free, deps = purity.call_free_deps(ctx, node, tainted, dangerous)
                    if not free:
                        name = _dotted(node.func) or ast.unparse(node.func)[:80]
                        self._opaque(f"{name}(...)", "unvisited_call", node.lineno, node=node)
                    else:
                        self._note_pure_cycle(self._strict_ref(node)[0], node.lineno)
                    self._assume_declared(deps)
                elif (isinstance(node, (ast.Attribute, ast.Subscript))
                        and isinstance(node.ctx, (ast.Store, ast.Del))):
                    if not purity.store_free(ctx, node):
                        self._opaque(f"{ast.unparse(node)[:80]} = ...", "untracked_write",
                                     node.lineno, block=False)
                elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
                    # iterating a legacy Query object executes it
                    if any(isinstance(n, ast.Name) and n.id in tainted for n in ast.walk(node.iter)
                           ) and not isinstance(node.iter, ast.Call):
                        self._opaque(f"iterate {ast.unparse(node.iter)[:60]}", "unvisited_call",
                                     node.iter.lineno)

    def _snapshot(self) -> _AnalysisState:
        return _AnalysisState(
            list(self.global_guards), list(self.write_path_guards),
            copy.deepcopy(self.rows), copy.deepcopy(self.creates),
            copy.deepcopy(self.queries), copy.deepcopy(self.query_results), copy.deepcopy(self.values),
            dict(self.var_types), set(self.updated), dict(self.unresolved_values),
            dict(self.run_models), self.principal_rebound, self.global_assumed_from,
            dict(self.origins), list(self.facts), copy.deepcopy(self.resource_facts), self.config_pins,
            dict(self.config_aliases), self.truthy_principal_fields, frozenset(self.db_vars),
            self.server_secret_verified,
        )

    def _restore(self, state: _AnalysisState):
        self.db_vars = set(state.db_vars)
        self.run_models = dict(state.run_models)
        self.global_guards = list(state.global_guards)
        self.write_path_guards = list(state.write_path_guards)
        self.rows = copy.deepcopy(state.rows)
        self.creates = copy.deepcopy(state.creates)
        self.queries = copy.deepcopy(state.queries)
        self.query_results = copy.deepcopy(state.query_results)
        self.values = copy.deepcopy(state.values)
        self.var_types = dict(state.var_types)
        self.updated = set(state.updated)
        self.unresolved_values = dict(state.unresolved_values)
        self.principal_rebound = state.principal_rebound
        self.global_assumed_from = state.global_assumed_from
        self.origins = dict(state.origins)
        self.resource_facts = copy.deepcopy(state.resource_facts)
        self.config_aliases = dict(state.config_aliases)
        self.truthy_principal_fields = state.truthy_principal_fields
        self.server_secret_verified = state.server_secret_verified
        self.config_pins = state.config_pins
        self.facts = list(state.facts)

    @staticmethod
    def _common_lists(lists: list[list]) -> list:
        if not lists:
            return []
        common = []
        for item in lists[0]:
            if all(item in other for other in lists[1:]):
                # Either path may be taken. Prefer the conditional proof if
                # another path reached the same fact through an assumption.
                if isinstance(item, dict):
                    item = next((p for items in lists for p in items
                                 if p == item and _assumed_predicate(p)), item)
                common.append(item)
        return common

    def _merge_query_filters(self, variants):
        """Rows reachable on any branch; factor shared clauses before the union."""
        filters = [q.conds for q in variants]
        common = self._common_lists(filters)
        alternatives = []
        for clauses in filters:
            remainder = air.and_(*(p for p in clauses if p not in common))
            if remainder is True:
                return common  # one path has no further restriction
            if remainder not in alternatives:
                alternatives.append(remainder)
        union = air.or_(*alternatives)
        # Independent branch choices multiply when Lean converts the selector
        # to DNF. Widen a costly new choice and record the lost filter so any
        # counterexample depending on it remains a lead.
        if _dnf_terms(air.and_(*common, union), 256) > 256:
            note = air.UnmodeledCheck("branch query filters widened at DNF limit", self.fn.lineno)
            if note not in self.ep.unmodeled_checks:
                self.ep.unmodeled_checks.append(note)
            return common
        return [*common, union]

    def _export_row_facts(self, state):
        for name, row in state.rows.items():
            resource = row["model"]
            eid = row.get("effect_id")
            if not row["guards"] or eid is None or any(e.resource == resource and e.kind != "read" and e._analysis_id >= eid
                                  for e in self.ep.effects):
                continue
            selector = row["selector"]
            if not isinstance(selector, dict):
                continue
            pk = self.index.purity.scalar_primary_key(self._pctx(), ast.Name(id=resource, ctx=ast.Load()))
            if pk is None:
                continue
            for atom in selector.get("and", [selector]):
                if not isinstance(atom, dict) or "eq" not in atom:
                    continue
                left, right = atom["eq"]
                if left != air.fld(pk):
                    left, right = right, left
                if left != air.fld(pk) or not right.keys() <= {"principal", "param", "config", "const"}:
                    continue
                for guard in row["guards"]:
                    if _field_rows(guard) == {name}:
                        fact = air.Fact(atom, guard)
                        facts = state.resource_facts.setdefault(resource, [])
                        if fact not in facts:
                            facts.append(fact)

    def _merge_facts(self, guards, facts, conditions):
        # A branch guard follows from a configuration only if EVERY other
        # return path either establishes the same guard or contradicts that pin.
        merged = self._common_lists(facts)
        for i, pins in enumerate(conditions):
            if not pins:
                continue
            opposites = {(name, not value) for name, value in map(self._flag_equality, pins)}
            compatible = [j for j, other in enumerate(conditions)
                          if not any(self._flag_equality(p) in opposites for p in other)]
            when = air.and_(*pins)
            for guard in guards[i]:
                if (guard not in pins and not all(guard in gs for gs in guards)
                        and all(guard in guards[j] for j in compatible)):
                    fact = air.Fact(when, guard)
                    if fact not in merged:
                        merged.append(fact)
            for fact in facts[i]:
                if fact not in merged and all(fact in facts[j] for j in compatible):
                    gated = air.Fact(air.and_(when, fact.when), fact.then)
                    if gated not in merged:
                        merged.append(gated)
        return merged

    @staticmethod
    def _flag_equality(pred):
        if isinstance(pred, dict) and "eq" in pred:
            a, b = pred["eq"]
            for term, other in ((a, b), (b, a)):
                name = air.config_name(term)
                if name is not None and other.get("const") in ("true", "false"):
                    return name, other["const"] == "true"
        return None

    def _merge_row_bindings(self, bindings: list[dict], conditions=None) -> dict:
        first = copy.deepcopy(bindings[0])
        if len(bindings) == 1:
            return first
        conditions = conditions or [[] for _ in bindings]
        first["facts"] = self._merge_facts([r.get("guards", []) for r in bindings],
                                           [r.get("facts", []) for r in bindings], conditions)
        if all(row["model"] == first["model"] and row["selector"] == first["selector"]
               and repr(row.get("guards", [])) == repr(first.get("guards", []))
               and row.get("effect_id") == first.get("effect_id")
               and row.get("assumed_from") == first.get("assumed_from")
               and row.get("read_emitted", False) == first.get("read_emitted", False)
               for row in bindings[1:]):
            # Every path holds the very same binding (the branches did not touch this
            # row).  Keep it as is: re-folding `or(S, S)` at each merge would double the
            # selector for every later branch.
            return first
        touched = [air.and_(*row.get("guards", []), *pins, row["selector"])
                   for row, pins in zip(bindings, conditions)]
        if all(row["model"] == first["model"] for row in bindings):
            first["selector"] = air.or_(*touched)
            first["guards"] = []
        else:
            # A Python local rebound to different model types cannot be represented as one row.
            # Keep the first binding but remove all restrictions; effects from each branch were
            # already emitted independently.
            first["facts"] = []
            first["selector"] = True
            first["guards"] = []
        first["assumed_from"] = next(
            (row.get("assumed_from") for row in bindings if row.get("assumed_from")), None
        )
        first["effect"] = None
        if any(row.get("effect_id") != first.get("effect_id") for row in bindings):
            # The union describes the local after the join. No individual read
            # can inherit the checks performed on a replacement row.
            first["effect_id"] = None
        first["read_emitted"] = all(row.get("read_emitted", False) for row in bindings)
        return first

    def _merge_states(self, states: list[_AnalysisState], *, split_queries=False) -> _AnalysisState:
        if len(states) == 1:
            return copy.deepcopy(states[0])
        merged = copy.deepcopy(states[0])
        merged.db_vars = frozenset.intersection(*(state.db_vars for state in states))
        merged.principal_rebound = any(state.principal_rebound for state in states)
        merged.global_guards = self._common_lists([state.global_guards for state in states])
        conditions = [[p for p in state.global_guards if p not in merged.global_guards and self._flag_equality(p)]
                      for state in states]
        merged.facts = self._merge_facts([state.global_guards for state in states],
                                         [state.facts for state in states], conditions)
        merged.config_pins = frozenset.intersection(*(state.config_pins for state in states))
        merged.server_secret_verified = all(state.server_secret_verified for state in states)
        merged.resource_facts = {}
        for resource in set().union(*(state.resource_facts for state in states)):
            facts = [state.resource_facts.get(resource, []) for state in states]
            merged.resource_facts[resource] = self._merge_facts([[] for _ in states], facts, conditions)
        merged.write_path_guards = self._common_lists([state.write_path_guards for state in states])
        merged.global_assumed_from = next(
            (state.global_assumed_from for state in states if state.global_assumed_from), None
        )

        # A name survives a join only if EVERY path binds it.  If one path left it
        # unbound (never assigned there, or rebound to something unmodeled) then after
        # the join it may hold anything, and the binding of the other path must not
        # answer for it.
        def bound_everywhere(table):
            return set.intersection(*(set(getattr(state, table)) for state in states))

        merged.run_models = {}
        for state in states:
            for name, models in state.run_models.items():
                merged.run_models[name] = merged.run_models.get(name, frozenset()) | models
        merged.rows = {}
        for name in bound_everywhere("rows"):
            bindings = [state.rows[name] for state in states if name in state.rows]
            merged.rows[name] = self._merge_row_bindings(bindings, conditions)

        create_names = bound_everywhere("creates")
        merged.creates = {}
        for name in create_names:
            variants = [state.creates[name] for state in states if name in state.creates]
            item = copy.deepcopy(variants[0])
            if all(variant["model"] == item["model"] for variant in variants):
                item["fields"] = self._common_lists([variant["fields"] for variant in variants])
                merged.creates[name] = item

        query_names = bound_everywhere("queries")
        merged.queries = {}
        for name in query_names:
            variants = [state.queries[name] for state in states if name in state.queries]
            item = copy.deepcopy(variants[0])
            if all(variant.model == item.model and variant.terminal == item.terminal
                   for variant in variants):
                item.sqlmodel_entity_select = all(q.sqlmodel_entity_select for q in variants)
                item.conds = self._merge_query_filters(variants)
                item.key_origins = self._common_lists([v.key_origins for v in variants])
                item.executed = all(variant.executed for variant in variants)
                item.effect_emitted = all(variant.effect_emitted for variant in variants)
                item.variants = []
                if (split_queries and not item.executed and
                        (any(q.variants for q in variants) or any(q.conds != variants[0].conds for q in variants))):
                    arms = []
                    for state, q in zip(states, variants):
                        extra = [p for p in state.global_guards if p not in merged.global_guards]
                        for conds, guards in q.variants or [(q.conds, [])]:
                            arm = (list(conds), [*guards, *extra])
                            if not any(arm == a and repr(arm) == repr(a) for a in arms):
                                arms.append(arm)
                    if 1 < len(arms) <= 4:
                        item.variants = sorted(arms, key=lambda arm: len(arm[0]) + len(arm[1]))
                merged.queries[name] = item

        result_names = bound_everywhere("query_results")
        merged.query_results = {}
        for name in result_names:
            variants = [state.query_results[name] for state in states if name in state.query_results]
            item = copy.deepcopy(variants[0])
            if all(variant.model == item.model for variant in variants):
                item.sqlmodel_entity_select = all(q.sqlmodel_entity_select for q in variants)
                item.conds = self._merge_query_filters(variants)
                item.key_origins = self._common_lists([v.key_origins for v in variants])
                merged.query_results[name] = item

        value_names = set.intersection(*(set(state.values) for state in states)) if states else set()
        merged.config_aliases = {k: v for k, v in states[0].config_aliases.items()
                                 if all(state.config_aliases.get(k) == v for state in states)}
        merged.truthy_principal_fields = frozenset.intersection(*(s.truthy_principal_fields for s in states))
        merged.values = {
            name: copy.deepcopy(states[0].values[name])
            for name in value_names
            if all(state.values[name] == states[0].values[name] for state in states)
        }
        type_names = set.intersection(*(set(state.var_types) for state in states)) if states else set()
        merged.var_types = {
            name: states[0].var_types[name]
            for name in type_names
            if all(state.var_types[name] == states[0].var_types[name] for state in states)
        }
        merged.origins = {}
        for name in set.intersection(*(set(state.origins) for state in states)):
            choices = [state.origins[name] for state in states]
            if self.principal_chain and any(o[0] == "digest-row" for o in choices):
                choices = [o[1] if o[0] == "matched-row" else o for o in choices]
            joined = prov.join_all(choices)
            if joined is not None:
                merged.origins[name] = joined
        merged.updated = set.intersection(*(state.updated for state in states)) if states else set()
        unresolved_names = set().union(*(state.unresolved_values for state in states))
        merged.unresolved_values = {}
        for name in unresolved_names:
            for state in states:
                if name in state.unresolved_values:
                    merged.unresolved_values[name] = state.unresolved_values[name]
                    break
        return merged

    def _sync_row_effects(self):
        """Attach only guards common to every fall-through/return path to earlier row reads."""
        for row in self.rows.values():
            effect_id = row.get("effect_id")
            if effect_id is None:
                continue
            for effect in self.ep.effects:
                if getattr(effect, "_analysis_id", None) == effect_id:
                    effect.guards = list(row.get("guards", []))
                    for fact in row.get("facts", []):
                        if fact not in effect.facts:
                            effect.facts.append(fact)
                    # Branch merges fold per-path guards into row["selector"] and clear
                    # row["guards"]; the effect's selector must track that or the folded
                    # guard is silently dropped from the emitted effect.
                    if "selector" in row:
                        effect.selector = row["selector"]
                    effect.assumed_from = effect.assumed_from or row.get("assumed_from")

    def _finalize_returned_query(self):
        """A statement-builder helper: every return hands back an unexecuted statement
        for the same model and kind. Its selector covers the rows from any return.
        Only then are the builder calls accounted for (the caller receives the
        statement); otherwise they stay unvisited for the totality sweep."""
        queries = self.returned_queries
        if not queries or any(q is None for q in queries) or not falls_only_by_return(self.fn):
            return
        first = queries[0]
        if any(q.model != first.model or q.terminal != first.terminal for q in queries):
            return
        self.returned_query = _QueryState(
            first.model, self._merge_query_filters(queries), first.terminal,
            sqlmodel_entity_select=all(q.sqlmodel_entity_select for q in queries),
            key_origins=self._common_lists([q.key_origins for q in queries]))
        if len(queries) == 1:
            self.returned_query.variants = copy.deepcopy(first.variants)
        for spine in self._returned_query_spines:
            self._visited.update(spine)

    def _finalize_returned_row(self):
        # Literal `return None` paths return no row; every other path must return one.
        unknown = sum(row is None for row in self.returned_rows) - self._none_returns
        if not self.returned_rows or unknown or len(self.returned_rows) == self._none_returns:
            self.returned_row = None
            return
        rows = [row for row in self.returned_rows if row is not None]
        if rows and all(row["model"] == rows[0]["model"] for row in rows):
            paths = [state.global_guards for state, row in zip(self.return_states, self.returned_rows)
                     if row is not None]
            common = self._common_lists(paths)
            conditions = [[p for p in path if p not in common and self._flag_equality(p)] for path in paths]
            self.returned_row = self._merge_row_bindings(rows, conditions)

    # ---------- value provenance: config keys and caller rows ----------
    def _extra_depth(self) -> int:
        if PRINCIPAL_CHAIN_EXTRA_DEPTH:
            return PRINCIPAL_CHAIN_EXTRA_DEPTH
        return 6 if self.index and self.index.auth_boundary == "isolate" else 0

    def _max_depth(self) -> int:
        return MAX_HELPER_DEPTH + (self._extra_depth() if self.principal_chain else 0)

    def _depth_exhausted(self) -> bool:
        self.max_checked_depth = max(self.max_checked_depth, self.depth + 1)
        if self.depth < MAX_HELPER_DEPTH:
            return False
        if self.depth < self._max_depth():
            self.depth_extended = True
            return False
        return True

    def _cut_call(self, qualified):
        self.visited_functions.add(qualified)
        if qualified in self.call_stack:
            self.hit_cycle = True
            self.cycle_cut_targets.add(qualified)
            return True
        if self._depth_exhausted():
            self.hit_depth_limit = True
            return True
        return False

    def _note_pure_cycle(self, ref, line):
        if ref is not None and (cycle := self.index.pure_cycle(ref)):
            self.hit_cycle = True
            self.cycle_cut_targets.add(cycle)
            self._opaque(f"{cycle}(...)", "recursion_or_depth_limit", line, effects=False, target=cycle)

    def _inherit_limits(self, child):
        self.max_checked_depth = max(self.max_checked_depth, self.depth + child.required_depth)
        self.cycle_cut_targets.update(child.cycle_cut_targets)
        self.hit_cycle |= child.hit_cycle
        self.hit_depth_limit |= child.hit_depth_limit

    def _cached_analysis(self, key, complete, depth_cut, cycle_cut):
        # Extended principal budgets carry depth-specific provenance. Otherwise
        # a complete summary can serve any caller with enough remaining budget.
        extra = self._extra_depth()
        complete_key = (*key, self.depth) if extra else key
        value = complete.get(complete_key)
        if (value is not None and (extra or
                                   self.depth + value.required_depth <= MAX_HELPER_DEPTH)
                and value.visited_functions.isdisjoint(self.call_stack)):
            return value
        value = depth_cut.get((key, self.depth))
        if value is not None and value.visited_functions.isdisjoint(self.call_stack):
            return value
        return cycle_cut.get((key, self.depth, self.call_stack))

    def _cache_analysis(self, value, key, complete, depth_cut, cycle_cut):
        if value.hit_cycle:
            cycle_cut[key, self.depth, self.call_stack] = value
        elif value.hit_depth_limit:
            depth_cut[key, self.depth] = value
        else:
            complete_key = (*key, self.depth) if self._extra_depth() else key
            complete[complete_key] = value

    def _config_index(self):
        if self.index is None:
            return None
        cfg = getattr(self.index, "_config_index", None)
        if cfg is None:
            cfg = self.index._config_index = prov.ConfigIndex(self.index)
        return cfg

    def _config_excluded(self):
        inputs = (self.body_vars | self.ep.params.keys()) - self.config_receivers.keys()
        return self._untrackable | (inputs - {self._pctx().self_name})

    def _config_term(self, e):
        """`config:<SettingsClass>.<FIELD>` for a read of a declared field of a pydantic
        BaseSettings object that no code outside the class writes (provenance.ConfigIndex)."""
        if self.index is None or not isinstance(e, (ast.Name, ast.Attribute)):
            return None
        cfg = self._config_index()
        if not cfg:
            return None
        ctx = self._pctx()
        qualified = cfg.field_name(ctx, e, self._config_excluded(), self.config_receivers)
        if qualified is None:
            return None
        name = air.CONFIG_PREFIX + qualified
        self.ep.params.setdefault(name, air.Param(name, "config", "str", attacker_controlled=False))
        return air.param(name)

    def _register_config_params(self, preds):
        for qualified in air.config_flags_in_pred(preds):
            name = air.CONFIG_PREFIX + qualified
            self.ep.params.setdefault(name, air.Param(name, "config", "str", attacker_controlled=False))

    def _server_side(self, e) -> bool:
        """See provenance.server_side."""
        return prov.server_side(self._pctx(), self.fn, e, frozenset(self._untrackable))

    def _verified_jwt(self, call) -> bool:
        """jwt.decode(token, KEY, algorithms=ALGS) with a server-side key and algorithm
        list and no `options`/`verify` override: its claims were signed by the server."""
        ident = self.index.purity.identity(self._pctx(), call.func)
        if not ident or ident[0] != "ext" or ident[1] not in prov.JWT_DECODERS:
            return False
        if len(call.args) < 2 or len(call.args) > 3 or any(isinstance(a, ast.Starred) for a in call.args):
            return False
        kws = {kw.arg: kw.value for kw in call.keywords}
        if None in kws or {"options", "verify", "verify_signature"} & set(kws):
            return False
        algorithms = call.args[2] if len(call.args) == 3 else kws.get("algorithms")
        if algorithms is None:
            return False
        return self._server_side(call.args[1]) and self._server_side(algorithms)

    def _plain_struct(self, q) -> bool:
        """A repository class whose instances keep constructor keywords as fields: no
        custom __init__/__new__/__post_init__, no decorated (validator) methods, not mapped."""
        purity = self.index.purity
        hierarchy = purity._hierarchy(q)
        if hierarchy is None or self.index.purity._class_dynamic(hierarchy):
            return False
        for cls in hierarchy:
            module, node = purity.class_defs[cls]
            if node.name in self.models:
                return False
            mctx = purity.module_ctx(module)
            for dec in node.decorator_list:
                target = dec.func if isinstance(dec, ast.Call) else dec
                if purity.identity(mctx, target) not in (("ext", "dataclasses.dataclass"),):
                    return False
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if item.name in ("__init__", "__new__", "__post_init__", "__setattr__",
                                     "__getattr__", "__getattribute__", "model_post_init"):
                        return False
                    if any(purity.identity(mctx, d) not in (("builtin", "property"), ("builtin", "staticmethod"),
                                                            ("builtin", "classmethod"))
                           for d in item.decorator_list):
                        return False
        return True

    def _origin(self, e, env=None, depth=0):
        """Origin of expression e on the current path (provenance module), or None.
        With `env` (name -> origin) names resolve only through it: the evaluation of a
        one-expression helper body for its call's arguments."""
        if e is None or depth > 8 or self.index is None:
            return None
        purity, ctx = self.index.purity, self._pctx()
        if isinstance(e, ast.Await):
            return self._origin(e.value, env, depth + 1)
        if isinstance(e, ast.Constant):
            return prov.NONE if e.value is None else None
        if isinstance(e, ast.Name):
            if env is not None:
                return env.get(e.id)
            name = e.id
            if name in self._untrackable:
                return None
            if name in self.origins:
                return self.origins[name]
            if name in self.secret_params or name in self.credential_params:
                return prov.SECRET if [k for k, _ in ctx.bindings.get(name, ())] == ["param"] else None
            if name == self.principal and not self.principal_rebound:
                return ("caller", frozenset(), True)
            if self._config_term(e) is not None or (name in self.values and air.is_config_term(self.values[name])):
                return prov.CONFIG
            if (self.helper_mode and name in self.ep.params and not name.startswith(air.CONFIG_PREFIX)
                    and [k for k, _ in ctx.bindings.get(name, [])] == ["param"]):
                return ("params", frozenset({name}))
            return None
        if isinstance(e, ast.IfExp):
            return prov.join(self._origin(e.body, env, depth + 1), self._origin(e.orelse, env, depth + 1))
        if isinstance(e, ast.BoolOp) and isinstance(e.op, ast.Or):
            # `a or b` evaluates to one of its operands.
            return prov.join_all(self._origin(v, env, depth + 1) for v in e.values)
        if isinstance(e, ast.Attribute):
            if env is None and self._config_term(e) is not None:
                return prov.CONFIG
            base = self._origin(e.value, env, depth + 1)
            if base is None:
                return None
            if base[0] == "digest-row" and prov.secret_column(e.attr) and e.attr not in self.syntax.written_fields:
                return ("stored-secret", base)
            if base[0] == "matched-row" and e.attr.endswith("_id") and e.attr not in self.syntax.written_fields:
                return prov.CRED
            if base[0] == "caller":
                field_origin = self._row_field_origin(base)
                if (field_origin is None and env is None and self.principal_chain and prov.secret_column(e.attr)
                        and isinstance(e.value, ast.Name) and e.value.id in self.rows
                        and e.attr not in self.syntax.written_fields):
                    return ("stored-secret", ("digest-row", e.value.id, base[1], None))
                return field_origin
            if base[0] == "struct":
                return dict(base[2]).get(e.attr)
            if base in (prov.CRED, prov.CONFIG):
                return base
            if base in (prov.SECRET, prov.NONEMPTY_SECRET) and e.attr == "credentials":
                return base
            return None
        if isinstance(e, ast.Subscript):
            base = self._origin(e.value, env, depth + 1)
            if base is None or not isinstance(e.slice, ast.Constant):
                return None
            if base[0] == "callers" and isinstance(e.slice.value, int):
                return ("caller", base[1], False)
            if base in (prov.CRED, prov.CONFIG):
                return base
            return None
        if not isinstance(e, ast.Call) or any(isinstance(a, ast.Starred) for a in e.args) \
                or any(kw.arg is None for kw in e.keywords):
            return None
        func = e.func
        ident = purity.identity(ctx, func)
        if self.principal_chain and isinstance(func, ast.Attribute) and func.attr == "get":
            from .auth_boundary import request_credential
            if request_credential(ctx, purity, e):
                return prov.SECRET
        if self.principal_chain and ident in (("ext", "secrets.compare_digest"), ("ext", "hmac.compare_digest")):
            if len(e.args) == 2 and not e.keywords:
                origins = [self._origin(arg, env, depth + 1) for arg in e.args]
                for provided, stored in (origins, origins[::-1]):
                    if provided == prov.NONEMPTY_SECRET and stored and stored[0] == "stored-secret":
                        return ("credential-match", stored[1])
                    if provided == prov.NONEMPTY_SECRET and stored == ("nonempty-server-secret",):
                        return ("credential-match", ("server-secret",))
            return None
        if (self.principal_chain and len(e.args) == 1 and not e.keywords
                and (_dotted(func) or "").rsplit(".", 1)[-1] == "decrypt_api_key"):
            stored = self._origin(e.args[0], env, depth + 1)
            if stored and stored[0] == "stored-secret" and self._verified_decrypt(e, ctx):
                return stored
        if ident and ident[0] == "ext":
            if (self.principal_chain and ident[1] in ("os.getenv", "os.environ.get")
                    and len(e.args) == 1 and not e.keywords
                    and isinstance(e.args[0], ast.Constant) and isinstance(e.args[0].value, str)):
                return ("server-secret",)
            if ident[1] in prov.JWT_DECODERS:
                return (prov.CRED if self._verified_jwt(e) and self._origin(e.args[0], env, depth + 1)
                        in (prov.CRED, prov.SECRET, prov.NONEMPTY_SECRET) else None)
            if ident[1] in prov.HASHES and len(e.args) == 1 and not e.keywords:
                return self._preserving(self._origin(e.args[0], env, depth + 1))
            if ident[1] == "uuid.UUID" and len(e.args) == 1 and not e.keywords:
                return self._preserving(self._origin(e.args[0], env, depth + 1))
            return None
        if ident == ("builtin", "str") and len(e.args) == 1 and not e.keywords:
            return self._preserving(self._origin(e.args[0], env, depth + 1))
        if ident and ident[0] == "class" and not e.args and self._plain_struct(ident[1]):
            fields = tuple(sorted((kw.arg, o) for kw in e.keywords
                                  if (o := self._origin(kw.value, env, depth + 1)) is not None))
            return ("struct", ident[1], fields)
        if ident and ident[0] == "func" and env is None:
            return self._pure_helper_origin(ident[1], e, depth)
        if isinstance(func, ast.Attribute):
            base_ident = purity.identity(ctx, func.value)
            if (base_ident and base_ident[0] == "class" and func.attr in ("model_validate", "from_orm")
                    and len(e.args) == 1 and all(kw.arg in ("from_attributes", "strict") for kw in e.keywords)
                    and base_ident[1] not in self.models):
                # A DTO copy of a row keeps the row's identity (its id is copied).
                inner = self._origin(e.args[0], env, depth + 1)
                return inner if inner is not None and inner[0] in ("caller", "paths") else None
            receiver = self._origin(func.value, env, depth + 1)
            if receiver is None:
                return None
            if func.attr == "get" and 1 <= len(e.args) <= 2 and not e.keywords \
                    and isinstance(e.args[0], ast.Constant) \
                    and receiver in (prov.CRED, prov.CONFIG):
                if len(e.args) == 2 and not isinstance(e.args[1], ast.Constant):
                    return None
                return receiver
            if func.attr == "encode" and not e.args and not e.keywords and (
                    receiver in (prov.NONEMPTY_SECRET, ("nonempty-server-secret",))
                    or receiver[0] == "stored-secret"):
                return receiver
            if func.attr == "encode" and all(isinstance(a, ast.Constant) for a in e.args) and not e.keywords:
                return self._preserving(receiver)
            if func.attr in ("hexdigest", "digest") and not e.args and not e.keywords:
                return self._preserving(receiver)
        return None

    def _row_field_origin(self, row_origin):
        """Origin of a column of a row with origin ("caller", eids, principal): verified
        (CRED) when every read it may come from was keyed by a credential or config,
        deferred (`rowfield`) while some read's key is still a helper parameter."""
        pairs = set()
        effects = {getattr(e, "_analysis_id", None): e for e in self.ep.effects}
        for eid in row_origin[1]:
            effect = effects.get(eid)
            key = getattr(effect, "_key_origin", None) if effect is not None else None
            if key in (prov.CRED, prov.CONFIG):
                continue
            if key is None or key[0] != "params":
                return None
            pairs |= key[1]
        if not row_origin[1] and not row_origin[2]:
            return None
        return ("rowfield", frozenset(pairs)) if pairs else prov.CRED

    @staticmethod
    def _preserving(o):
        """Origin through a credential-preserving transform (hash, encode, str)."""
        if o == prov.NONEMPTY_SECRET:
            return prov.SECRET
        if o in (prov.SECRET, prov.CRED, prov.CONFIG) or (o is not None and o[0] == "params"):
            return o
        return None

    def _verified_decrypt(self, call, ctx, depth=0):
        if depth > 2:
            return False
        ref, method = self._strict_ref(call, ctx)
        purity = self.index.purity
        if ref is None and isinstance(call.func, ast.Attribute):
            receiver = self.index.registry.receiver(ctx, call.func.value)
            if receiver and receiver[2] and len(receiver[1]) == 1:
                targets = purity._method_defs(receiver[1][0], call.func.attr, exact=True)
                if targets and len(targets) == 1:
                    module, fn, owner = targets[0]
                    ref = self.index.functions.get(f"{module}.{owner}.{fn.name}")
                    method = True
        if ref is None or ref.node.decorator_list or not isinstance(ref.node, ast.FunctionDef):
            return False
        bound = self._bound_arguments(ref.node, call, method)
        if len(bound) != 1:
            return False
        name, = bound
        inner = purity.ctx_for(ref.module, ref.node, ref.owner_class)
        if prov.decrypts_argument(purity, inner, name):
            return True
        body = ref.node.body[1:] if ast.get_docstring(ref.node) else ref.node.body
        if len(body) == 1 and isinstance(body[0], ast.Return):
            expr = body[0].value
            if (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute)
                    and expr.func.attr == "decrypt_api_key" and not expr.keywords and len(expr.args) == 1
                    and isinstance(expr.args[0], ast.Name) and expr.args[0].id == name):
                return self._verified_decrypt(expr, inner, depth + 1)
        return False

    def _pure_helper_origin(self, qualified, call, depth):
        """A repository function whose body is a single `return EXPR`: the origin of EXPR
        with its parameters bound to this call's arguments."""
        ref = self.index.functions.get(qualified)
        if ref is None or ref.owner_class or ref.node.decorator_list or isinstance(ref.node, ast.AsyncFunctionDef):
            return None
        body = [stmt for stmt in ref.node.body
                if not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant))]
        if len(body) != 1 or not isinstance(body[0], ast.Return) or body[0].value is None:
            return None
        bound = self._bound_arguments(ref.node, call)
        env = {name: self._origin(actual, None, depth + 1) for name, actual in bound.items()}
        saved = (self.module, self.fn, self.owner_class)
        self.module, self.fn, self.owner_class = ref.module, ref.node, None
        try:
            return self._origin(body[0].value, env, depth + 1)
        finally:
            self.module, self.fn, self.owner_class = saved

    def _conjunct_key(self, condition, model):
        """Key origin of one top-level filter conjunct `Model.col == value`."""
        if not (isinstance(condition, ast.Compare) and len(condition.ops) == 1
                and isinstance(condition.ops[0], ast.Eq)):
            return None
        for column, value in ((condition.left, condition.comparators[0]),
                              (condition.comparators[0], condition.left)):
            if (isinstance(column, ast.Call) and self.index and len(column.args) == 1
                    and self._sql_wrapper(column) == "col"):
                column = column.args[0]
            if isinstance(column, ast.Attribute) and self._model_of(column) == model:
                return prov.key_of(self._origin(value), column.attr)
        return None

    def _resolve_key(self, key, bound):
        """A helper effect's key origin in this caller: its parameter keys resolved
        through the call's arguments."""
        if key is None or key in (prov.CRED, prov.CONFIG):
            return key
        resolved = []
        for param, column in key[1]:
            actual = bound.get(param)
            resolved.append(prov.key_of(self._origin(actual), column) if actual is not None else None)
        return prov.combine_keys(resolved)

    def _map_origin(self, origin, bound, id_map):
        """A callee's returned origin in this caller: effect ids through id_map,
        parameters through the call's arguments."""
        if origin is None:
            return None
        tag = origin[0]
        if tag == "paths":
            return ("paths", tuple((self._map_origin(o, bound, id_map), pins) for o, pins in origin[1]))
        if tag in ("none", "secret", "cred", "config"):
            return origin
        if tag == "rowfield":
            key = self._resolve_key(("params", origin[1]), bound)
            if key in (prov.CRED, prov.CONFIG):
                return prov.CRED
            return ("rowfield", key[1]) if key is not None else None
        if tag in ("caller", "callers"):
            eids = set()
            for eid in origin[1]:
                copied = id_map.get(eid)
                if copied is None or copied.kind != "read":
                    return None
                eids.add(copied._analysis_id)
            if tag == "callers":
                return ("callers", frozenset(eids))
            if origin[2]:
                # The callee returns the principal it was handed: role "principal" is
                # assigned only when the argument is this function's own principal.
                return ("caller", frozenset(eids), True)
            return ("caller", frozenset(eids), False)
        if tag == "params":
            return prov.join_all(self._origin(bound[p]) if p in bound else None for p in origin[1])
        if tag == "struct":
            fields = tuple(sorted((k, m) for k, v in origin[2]
                                  if (m := self._map_origin(v, bound, id_map)) is not None))
            return ("struct", origin[1], fields)
        return None

    def _return_origin(self, s, returned):
        value = s.value
        if value is None or (isinstance(value, ast.Constant) and value.value is None):
            return prov.NONE
        synthetic = f"{_RETURNED}:{s.lineno}:{s.col_offset}"
        if synthetic in self.origins:
            return self.origins.pop(synthetic)
        if returned is not None and returned.get("effect") is not None:
            effect = returned["effect"]
            if effect.kind == "read" and isinstance(value, (ast.Call, ast.Await)):
                # `return <direct query>.first()`: this read's row.
                return ("caller", frozenset({effect._analysis_id}), False)
        return self._origin(value)

    def _finalize_returned_origin(self):
        if self.syntax.has_yield:
            self.returned_origin = None
            return
        joined = prov.join_all(self.return_origins) if self.return_origins else None
        self.returned_origin = joined if (self.helper_mode and joined == prov.NONE) else (
            None if joined == prov.NONE else joined)
        if self.principal_chain and any(state.config_pins or o and o[0] == "paths"
                                        for state, o in zip(self.return_states, self.return_origins)):
            paths = []
            for state, origin in zip(self.return_states, self.return_origins):
                for value, pins in prov.return_paths(origin):
                    path = (value, pins | state.config_pins)
                    if path not in paths and value != prov.NONE:
                        paths.append(path)
            if paths:
                self.returned_origin = ("paths", tuple(paths))

    def _callable_dependency(self, module, dep, *, auth_inputs=False):
        """Identify the implementation invoked on a uniquely bound module instance."""
        purity = self.index.purity
        # dep is a dotted AST name, possibly the unknown-target sentinel.
        if not all(part.isidentifier() for part in dep.split(".")):
            return None
        binding = purity.identity(purity.module_ctx(module), ast.parse(dep, mode="eval").body)
        if not binding or binding[0] != "global" or not purity._unique(binding[1]):
            return None
        owner, _, leaf = binding[1].rpartition(".")
        factory, _ = purity.module_globals[owner, leaf]
        if not isinstance(factory, ast.Call):
            return None
        cls = purity.identity(purity.module_ctx(owner), factory.func)
        if not cls or cls[0] not in {"class", "ext"}:
            return None
        if cls[0] == "ext":
            return cls if cls[1] in prov.SECURITY_SCHEMES else None

        mro = purity._mro(cls[1], include_external=True)
        if not mro:
            return None
        for name in mro:
            if name in purity.class_defs:
                _, node = purity.class_defs[name]
                if node.decorator_list or node.keywords or purity._methods(name, "__new__"):
                    return None
        for name in mro:
            if name == "object":
                continue
            if name not in purity.class_defs:
                return ("ext", name) if name in prov.SECURITY_SCHEMES else None
            _, node = purity.class_defs[name]
            methods = purity._methods(name, "__call__")
            for stmt in node.body:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    if stmt.name == "__call__" and stmt not in methods:
                        return None
                elif any(
                    (isinstance(n, ast.Name) and n.id == "__call__" and not isinstance(n.ctx, ast.Load))
                    or (isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
                                       ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and n.name == "__call__")
                    or (isinstance(n, ast.alias) and (n.asname or n.name) == "__call__")
                    for n in ast.walk(stmt)
                ):
                    return None
            if methods:
                if len(methods) != 1:
                    return None
                symbol = f"{name}.__call__"
                from .auth_boundary import scheme_inputs
                if ((auth_inputs or self.principal_chain and self.index.auth_boundary != "off")
                        and prov.SECURITY_SCHEMES.intersection(mro)
                        and scheme_inputs(self, self.index.functions.get(symbol))):
                    return ("scheme", symbol)
                return ("func", symbol)
        return None

    # ---------- signature: principal, db, params ----------
    def _signature(self):
        args = self.fn.args.args + self.fn.args.kwonlyargs
        defaults = [None] * (len(self.fn.args.args) - len(self.fn.args.defaults)) + \
            list(self.fn.args.defaults) + list(self.fn.args.kw_defaults)
        for arg, default in zip(args, defaults):
            if self.index is not None and arg.annotation is not None:
                annotation_type = self.index.annotation_type(self.module, arg.annotation)
                if annotation_type:
                    self.var_types[arg.arg] = annotation_type
            annotation_name = (_annotation_dotted(arg.annotation) or "").split(".")[-1]
            if annotation_name in CONTAINER_TYPES:
                self.var_types[arg.arg] = annotation_name
            dep = self._depends_target(default) or self._depends_target(arg.annotation)
            dep_module = self.module
            if dep is None and self.index is not None:
                dep = self.index.annotation_dependency(self.module, arg.annotation)
                dep_module = self.index.annotation_dependency_module(
                    self.module, arg.annotation) or self.module
            policy_dep = self.policy and dep in self.policy.principal_dependencies
            implementation = (self._callable_dependency(dep_module, dep)
                              if dep and self.index and self.analyze_dependencies else None)
            if (implementation and implementation[0] in {"ext", "scheme"} and
                    (not implementation[1].endswith(".APIKeyQuery")
                     or arg.arg in CREDENTIAL_FIELDS
                     or self._api_key_query_is_credential(dep_module, dep))):
                # FastAPI fills it from the request's credential (header, query, cookie).
                self.secret_params.add(arg.arg)
            if dep and self.index is not None and self.index.assumptions:
                # `principal: true` in the assumptions file, bound by the dependency's
                # resolved identity: "this dependency returns the authenticated caller".
                claimed = self.index.assumptions.by_symbol.get(
                    self.index.resolve_name(dep_module, dep), {}).get("principal")
                if claimed is not None and claimed.status != "unbound":
                    policy_dep = True
                    self._assume_entry(claimed)
            policy_type = self.policy and annotation_name in self.policy.principal_types
            superuser_dep = self.policy and dep in self.policy.superuser_dependencies
            superuser_type = self.policy and annotation_name in self.policy.superuser_types
            if dep and self.index and self.ep.method == "DEPENDENCY":
                source = self._required_api_key_source(arg, default, dep_module, dep)
                if source:
                    self._opaque(f"{dep}(...)", "security_scheme", self.fn.lineno, effects=False)
                    self.credential_params.add(arg.arg)
                    self.ep.params[arg.arg] = air.Param(arg.arg, source, "str")
                    continue
            if dep is not None:
                low = dep.lower()
                # A parameter typed as a policy-protected resource (a model with rules,
                # e.g. a Flow) is the object under access, not the caller, even if the
                # dependency name happens to contain "user"/"auth". A name-only match must
                # also not overwrite an already-chosen principal (no last-wins); an
                # explicit policy declaration always wins.
                arg_type = self.var_types.get(arg.arg)
                arg_is_resource = bool(
                    arg_type and arg_type in self.models and self.policy
                    and any(res == arg_type for (res, _kind) in self.policy.rules)
                )
                user_token = ("user" in low) or ("principal" in low)
                token_match = user_token or ("auth" in low)
                # Exclude a resource-typed parameter matched only by a weak "auth" token
                # (e.g. require_flow_auth -> Flow). The authenticated-user convention
                # ("...user"/"...principal") still names the caller even when the user
                # model itself has policy rules. A name-only match never overwrites an
                # already-chosen principal (no last-wins); policy declarations always win.
                exclude_resource = arg_is_resource and not user_token
                # Follow forwarding wrappers whose own names are application-specific.
                wrapper = self.index.functions.get(self.index.resolve_name(dep_module, dep)) if self.index else None
                forwarded = False
                if wrapper and self.index.auth_boundary == "isolate" and self.principal is None:
                    args = wrapper.node.args
                    parameters = [*args.posonlyargs, *args.args]
                    defaults = [None] * (len(parameters) - len(args.defaults)) + list(args.defaults)
                    for formal, marker in zip(parameters + args.kwonlyargs, defaults + args.kw_defaults):
                        name = self._depends_target(marker) or self._depends_target(formal.annotation)
                        if name and self.index.is_principal_dependency(name):
                            tail = wrapper.node.body[-1]
                            forwarded |= isinstance(tail, ast.Return) and isinstance(tail.value, ast.Name) and tail.value.id == formal.arg
                is_security_scheme = bool(implementation and implementation[0] in {"ext", "scheme"})
                if not is_security_scheme and (policy_dep or superuser_dep or forwarded or (
                        token_match and not exclude_resource and self.principal is None)):
                    self.principal = arg.arg
                    self.ep.principal_binding = arg.arg
                    self.ep.principal_via = "dependency"
                    if superuser_dep and self.index.auth_boundary != "isolate":
                        self.global_guards.append(air.eq(air.principal("is_superuser"), air.const(True)))
                        self.global_assumed_from = f"principal dependency {dep}"
                        self._assume(f"superuser:{dep}",
                                     f"dependency {dep} is declared to admit superusers only (policy)")
                    if superuser_dep or not policy_dep or (self.policy and dep in self.policy.principal_dependencies):
                        # Trusting the returned identity does not exempt other reads
                        # or writes in the dependency from the endpoint policy.
                        self.principal_dependencies.append((arg.arg, dep, dep_module))
                elif any(k in low for k in ("db", "session")):
                    self.db_vars.add(arg.arg)
                    if implementation or (self.principal_chain and self.index.auth_boundary == "isolate"):
                        self.dependency_params.append((arg.arg, dep, dep_module))
                else:
                    # A dependency that may load and authorize a resource (the dominant
                    # FastAPI idiom, e.g. `flow: Flow = Depends(get_flow)`). Analyze its
                    # body so its row read and ownership guards are modeled, not ignored.
                    self.dependency_params.append((arg.arg, dep, dep_module))
                continue
            if policy_type or superuser_type:
                self.principal = arg.arg
                self.ep.principal_binding = arg.arg
                self.ep.principal_via = "dependency"
                if superuser_type:
                    self.global_guards.append(air.eq(air.principal("is_superuser"), air.const(True)))
                    self.global_assumed_from = f"principal type {annotation_name}"
                    self._assume(f"superuser:{annotation_name}",
                                 f"type {annotation_name} is declared to admit superusers only (policy)")
                continue
            tname = _dotted(arg.annotation) if arg.annotation is not None else None
            short = tname.split(".")[-1] if tname else None
            if arg.arg in self.path_params:
                self.ep.params[arg.arg] = air.Param(arg.arg, "path", TYPE_MAP.get(short, "other"))
            elif short in TYPE_MAP or short is None or self.helper_mode:
                self.ep.params[arg.arg] = air.Param(arg.arg, "query", TYPE_MAP.get(short, "other"))
                if self.ep.method == "DEPENDENCY" and arg.arg in CREDENTIAL_FIELDS:
                    self.credential_params.add(arg.arg)
            else:
                self.body_vars.add(arg.arg)

    def _api_key_query_is_credential(self, dep_module, dep) -> bool:
        """True when an APIKeyQuery(...) module binding declares a credential parameter name."""
        from .auth_boundary import _credential_key
        purity = self.index.purity
        target = self.index.resolve_name(dep_module, dep)
        owner, _, leaf = target.rpartition(".")
        if not owner or not purity._unique(target):
            return False
        factory, _ = purity.module_globals.get((owner, leaf), (None, None))
        if not isinstance(factory, ast.Call):
            return False
        name_expr = (factory.args[0] if factory.args else
                     next((kw.value for kw in factory.keywords if kw.arg == "name"), None))
        if isinstance(name_expr, ast.Name):
            resolved = self.index.resolve_name(owner, name_expr.id)
            r_owner, _, r_leaf = resolved.rpartition(".")
            if r_owner and purity._unique(resolved):
                val, _ = purity.module_globals.get((r_owner, r_leaf), (None, None))
                if val is not None:
                    name_expr = val
        return _credential_key(name_expr)

    def _required_api_key_source(self, arg, default, dep_module, dep):
        """Recognize the required FastAPI credential extractor by binding identity."""
        purity = self.index.purity
        ctx = purity.module_ctx(dep_module)
        target = self.index.resolve_name(dep_module, dep)
        module, _, leaf = target.rpartition(".")
        factory = self.index.aliases.get(target)
        marker = default if default is not None else arg.annotation
        if (isinstance(marker, ast.Subscript) and isinstance(marker.slice, ast.Tuple)
                and len(marker.slice.elts) == 2 and purity.identity(ctx, marker.value) in {
                    ("ext", "typing.Annotated"), ("ext", "typing_extensions.Annotated")}):
            marker = marker.slice.elts[1]
        if (isinstance(marker, ast.Call) and len(marker.args) == 1
                and not marker.keywords and isinstance(marker.args[0], ast.Name)
                and purity.identity(ctx, marker.func) in {("ext", "fastapi.Depends"), ("ext", "fastapi.Security")}
                and purity.identity(ctx, marker.args[0]) == ("global", target)
                and purity.module_bind_count.get((module, leaf)) == 1
                and isinstance(factory, ast.Call) and not factory.args
                and all(kw.arg in {"name", "scheme_name", "description"} for kw in factory.keywords)
                and [kind for kind, _ in self._pctx().bindings.get(arg.arg, [])] == ["param"]
                and arg.arg not in self._untrackable):
            constructor = purity.identity(purity.module_ctx(module), factory.func)
            if constructor == ("ext", "fastapi.security.APIKeyHeader"):
                return "header"
            if constructor == ("ext", "fastapi.security.APIKeyQuery") and arg.arg in CREDENTIAL_FIELDS:
                return "query"
        return None

    @staticmethod
    def _depends_target(node):
        if node is None:
            return None
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call) and (_dotted(sub.func) or "").split(".")[-1] in ("Depends", "Security"):
                # `Depends()` with no argument injects the annotated class: still code
                # that runs before the handler, so it is a dependency we cannot name.
                return (_dotted(sub.args[0]) if sub.args else None) or "?"
        return None

    # ---------- terms and predicates ----------
    def term(self, e, query_model=None):
        if isinstance(e, ast.Constant) and e.value is not None:
            return air.const(e.value)
        if isinstance(e, ast.Name) and e.id in self.ep.params:
            if (self.index and id(e) not in self.nonnull_param_uses
                    and any(kind != "param" for kind, _ in self._pctx().bindings.get(e.id, ()))):
                return None  # A rebound local no longer denotes the request or helper argument.
            return air.param(e.id)
        if isinstance(e, ast.Name) and e.id in self.column_aliases:
            model, attr = self.column_aliases[e.id]
            if query_model is None:
                return _FieldTerm(attr, "?")      # outside a query it names no row
            return _FieldTerm(attr, None) if model == query_model else None
        if isinstance(e, ast.Name) and e.id in self.values:
            value = self.values[e.id]
            if query_model is not None and "field" in value:
                return None  # a field of some other row is not a column of this query
            return value
        if isinstance(e, ast.Attribute) and isinstance(e.value, ast.Name):
            base = e.value.id
            if base == self.principal and not self.principal_rebound:
                return air.principal(e.attr)
            if base in self.body_vars:
                name = f"{base}.{e.attr}"
                self.ep.params.setdefault(name, air.Param(name, "body", "other"))
                return air.param(name)
            if base in self.model_aliases and base not in self.rows and base not in self.creates:
                model = self.model_aliases[base]
                if query_model is None:
                    return _FieldTerm(e.attr, "?")
                return _FieldTerm(e.attr, None) if model == query_model else None
            if base in self.models:
                if query_model is not None and base != query_model:
                    return None
                # `Model.col` is a column of the query being built; outside a query
                # (an `if` test) it names no row at all.
                return _FieldTerm(e.attr, None if query_model is not None else "?")
            if query_model and self.index:
                purity = self.index.purity
                identity = purity.identity(self._pctx(), e.value)
                if identity and identity[0] == "class" and purity.bases.get(identity[1]) == [
                        ("builtin", "str"), ("ext", "enum.Enum")]:
                    _, enum = purity.class_defs[identity[1]]
                    # Restrict to plain enums whose names and serialized values
                    # coincide. Custom constructors and aliases change that mapping.
                    if (not enum.decorator_list and not enum.keywords and all(
                            isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                            and isinstance(stmt.targets[0], ast.Name)
                            and not stmt.targets[0].id.startswith("_")
                            and isinstance(stmt.value, ast.Constant)
                            and stmt.value.value == stmt.targets[0].id for stmt in enum.body)
                            and any(stmt.targets[0].id == e.attr for stmt in enum.body)):
                        return air.const(e.attr)
            if base in self.rows or base in self.creates:
                if query_model is not None:
                    # Selector/field context: `other_row.x` is a value we cannot express,
                    # NOT field x of the row being selected.
                    return None
                return _FieldTerm(e.attr, base)
        if isinstance(e, (ast.Name, ast.Attribute)):
            config = self._config_term(e)
            if config is not None:
                return config
        if isinstance(e, ast.Call) and self._sql_wrapper(e) == "col" and len(e.args) == 1:
            return self.term(e.args[0], query_model=query_model)
        # AIR has no conversion operator. A conversion can change an identifier
        # (e.g. int("007")), even when the callee really is the named builtin.
        if (self.index and isinstance(e, ast.Call) and len(e.args) == 1 and not e.keywords
                and isinstance(e.args[0], ast.Constant) and type(e.args[0].value) in (str, int, bool)):
            identity = self.index.purity.identity(self._pctx(), e.func)
            literal = e.args[0].value
            if identity == ("builtin", "str"):
                return air.const(str(literal))
            if identity == ("builtin", "int"):
                try:
                    return air.const(int(literal))
                except ValueError:
                    return None
        return None

    def _comparison_operand(self, expr, ctx):
        if (self.index and isinstance(expr, ast.Call) and len(expr.args) == 1 and not expr.keywords
                and self.index.purity.identity(ctx, expr.func) == ("builtin", "str")):
            return expr.args[0]
        return expr

    def _sql_wrapper(self, call):
        if not self.index or call.keywords or any(isinstance(arg, ast.Starred) for arg in call.args):
            return None
        identity = self.index.purity.identity(self._pctx(), call.func)
        if identity and identity[0] == "ext" and identity[1] in {
                "sqlmodel.col", "sqlalchemy.and_", "sqlmodel.and_", "sqlalchemy.or_", "sqlmodel.or_"}:
            return identity[1].rsplit(".", 1)[1]
        return None

    def _sql_column(self, column, model):
        purity, ctx = self.index.purity, self._pctx()
        if (isinstance(column, ast.Call) and len(column.args) == 1 and not column.keywords
                and purity.identity(ctx, column.func) == ("ext", "sqlmodel.col")):
            column = column.args[0]
        if (not isinstance(column, ast.Attribute) or self._model_of(column) != model
                or purity.etype(ctx, column) != ("sqlexpr",)):
            raise _Unsupported("unresolved or different table column")
        return air.fld(column.attr)

    def cond(self, e, query_model=None):
        """Predicate for a filter/where clause."""
        self._mark_unresolved_uses(e, "row selector")
        self._mark_unresolved_calls(e, "row selector")
        if (query_model and self.index and isinstance(e, ast.Call) and isinstance(e.func, ast.Attribute)
                and e.func.attr == "is_" and len(e.args) == 1 and not e.keywords
                and isinstance(e.args[0], ast.Constant) and e.args[0].value is None):
            return air.eq(self._sql_column(e.func.value, query_model), air.const(None))
        if (query_model and self.index and isinstance(e, ast.Call) and isinstance(e.func, ast.Attribute)
                and e.func.attr == "in_" and len(e.args) == 1 and not e.keywords
                and isinstance(e.args[0], (ast.Tuple, ast.List))):
            column = self._sql_column(e.func.value, query_model)
            # IN is a disjunction. Even one unknown member precludes narrowing
            # to the remaining members. Bound expansion to keep DNF manageable.
            items = e.args[0].elts
            if len(items) <= 8 and all(isinstance(item, ast.Constant)
                                       and type(item.value) in (str, int, bool) for item in items):
                return air.or_(*(air.eq(column, air.const(item.value)) for item in items))
        if (query_model and self.index and isinstance(e, ast.Compare)
                and len(e.ops) == 1 and isinstance(e.ops[0], ast.NotEq)
                and isinstance(e.comparators[0], ast.Constant)):
            # AIR has no disequality. Within a SQL disjunction this branch
            # still has its other conjuncts, e.g. (a == X & b != Y) | c IN S.
            self._sql_column(e.left, query_model)
            self.ep.unmodeled_checks.append(air.UnmodeledCheck(
                f"query filter dropped: {ast.unparse(e)[:120]}", e.lineno))
            return True
        if isinstance(e, ast.Compare) and len(e.ops) == 1 and isinstance(e.ops[0], ast.Eq):
            if (query_model and self.index and isinstance(e.comparators[0], ast.Constant)
                    and e.comparators[0].value is None):
                return air.eq(self._sql_column(e.left, query_model), air.const(None))
            left, right = e.left, e.comparators[0]
            if query_model is None and self.index:
                left, right = (self._comparison_operand(x, self._pctx()) for x in (left, right))
            a = self.term(left, query_model=query_model)
            b = self.term(right, query_model=query_model)
            if query_model:
                for operand, term, column in ((left, a, b), (right, b, a)):
                    if term is None and column and isinstance(operand, ast.Name) and operand.id in self.config_aliases:
                        bypass, _, other = self.config_aliases[operand.id]
                        if other is not None:
                            return air.or_(bypass, air.eq(column, other))
            if a is None or b is None:
                raise _Unsupported("filter term")
            return True if query_model and a == b else air.eq(a, b)
        if isinstance(e, ast.BoolOp):
            # Python's and/or truth-test operands and return a single operand.
            # They do not construct SQL AND/OR expressions inside where().
            if query_model is not None:
                raise _Unsupported("Python short-circuit expression in SQL filter")
            parts = [self.cond(v, query_model=query_model) for v in e.values]
            return air.and_(*parts) if isinstance(e.op, ast.And) else air.or_(*parts)
        if isinstance(e, ast.BinOp) and isinstance(e.op, (ast.BitAnd, ast.BitOr)):
            left = self.cond(e.left, query_model=query_model)
            right = self.cond(e.right, query_model=query_model)
            return air.and_(left, right) if isinstance(e.op, ast.BitAnd) else air.or_(left, right)
        if isinstance(e, ast.Call) and e.args:
            wrapper = self._sql_wrapper(e)
            if wrapper in {"and_", "or_"}:
                combine = air.and_ if wrapper == "and_" else air.or_
                return combine(*[self.cond(a, query_model=query_model) for a in e.args])
        raise _Unsupported("filter clause")

    def _boolean_config_condition(self, e, truth):
        if isinstance(e, ast.Name) and e.id in self.config_aliases:
            positive, negative, other = self.config_aliases[e.id]
            if other is None:
                return positive if truth else negative
            if truth:
                return negative
            if other["principal"] in self.truthy_principal_fields:
                return positive
        if (isinstance(e, ast.Compare) and len(e.ops) == 1 and isinstance(e.left, ast.Name)
                and e.left.id in self.config_aliases and isinstance(e.ops[0], (ast.Is, ast.IsNot))
                and isinstance(e.comparators[0], ast.Constant) and e.comparators[0].value is None):
            positive, negative, other = self.config_aliases[e.left.id]
            if other is not None:
                if truth == isinstance(e.ops[0], ast.IsNot):
                    return negative
                if other["principal"] in self.truthy_principal_fields:
                    return positive
                return air.or_(positive, air.eq(other, air.const(None)))
        operand = e
        if isinstance(e, ast.Compare) and len(e.ops) == 1:
            operand, literal = e.left, e.comparators[0]
            if isinstance(operand, ast.Constant):
                operand, literal = literal, operand
            if (not isinstance(literal, ast.Constant) or type(literal.value) is not bool
                    or not isinstance(e.ops[0], (ast.Is, ast.IsNot, ast.Eq, ast.NotEq))):
                return None
            truth = literal.value == (truth != isinstance(e.ops[0], (ast.IsNot, ast.NotEq)))
        if isinstance(operand, (ast.Name, ast.Attribute)):
            term = self.term(operand)
            name = air.config_name(term)
            if name is not None:
                if self._config_index().boolean(name):
                    return air.eq(term, air.const(truth))
                raise _Unsupported("non-boolean configuration condition")
        return None

    def neg(self, e):
        """Predicate that holds when `if e: raise` does NOT raise."""
        flag = self._boolean_config_condition(e, False)
        if flag is not None:
            return flag
        if isinstance(e, ast.Compare) and len(e.ops) == 1:
            op, rhs = e.ops[0], e.comparators[0]
            if isinstance(op, ast.IsNot) and isinstance(rhs, ast.Constant) and rhs.value is None:
                return self._null_guard(e.left)
            if isinstance(op, ast.NotEq):
                a, b = (self.term(self._comparison_operand(x, self._pctx()) if self.index else x)
                        for x in (e.left, rhs))
                if a is None or b is None:
                    raise _Unsupported("guard term")
                return air.eq(a, b)
            if isinstance(op, ast.Is) and isinstance(rhs, ast.Constant) and rhs.value is None:
                subject = e.left.value if isinstance(e.left, ast.Await) else e.left
                if isinstance(subject, ast.Name) and subject.id in self.rows:
                    return True
                if (isinstance(subject, ast.Call) and isinstance(subject.func, ast.Attribute)
                        and subject.func.attr == "get" and _dotted(subject.func.value) in self.db_vars
                        and subject.args and self._model_of(subject.args[0])):
                    return True  # a successful row lookup entails existence
                raise _Unsupported("non-null value guard")
            raise _Unsupported("guard comparison")
        if isinstance(e, ast.BoolOp):
            parts = [self.neg(v) for v in e.values]
            parts = [True if isinstance(p, air.Fact) else p for p in parts]
            return air.and_(*parts) if isinstance(e.op, ast.Or) else air.or_(*parts)
        if isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.Not):
            return self.pos(e.operand)
        if isinstance(e, ast.Attribute):
            t = self.term(e)
            if t is None:
                raise _Unsupported("guard attribute")
            return air.eq(t, air.const("false"))
        raise _Unsupported("guard")

    def _null_guard(self, expr):
        if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name) and expr.value.id in self.rows:
            return air.eq(self.term(expr), air.const(None))
        raise _Unsupported("null guard on untracked value")

    def pos(self, e):
        """Predicate that holds when `e` is truthy."""
        flag = self._boolean_config_condition(e, True)
        if flag is not None:
            return flag
        if (isinstance(e, ast.Compare) and len(e.ops) == 1 and isinstance(e.ops[0], ast.Is)
                and isinstance(e.comparators[0], ast.Constant) and e.comparators[0].value is None):
            return self._null_guard(e.left)
        if isinstance(e, ast.Compare) and len(e.ops) == 1 and isinstance(e.ops[0], ast.Eq):
            return self.cond(e)
        if isinstance(e, ast.BoolOp):
            parts = [self.pos(v) for v in e.values]
            parts = [True if isinstance(p, air.Fact) else p for p in parts]
            return air.and_(*parts) if isinstance(e.op, ast.And) else air.or_(*parts)
        if isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.Not):
            return self.neg(e.operand)
        if isinstance(e, ast.Name) and e.id in self.rows:
            return True
        if isinstance(e, ast.Attribute):
            t = self.term(e)
            if t is None:
                raise _Unsupported("guard attribute")
            return air.eq(t, air.const("true"))
        if isinstance(e, (ast.Call, ast.Await)):
            guard = self._synth_call_guard(e)
            if guard is None:
                guard = self._summary_guard(e, "bool")
            if guard is not None:
                return guard
        raise _Unsupported("guard")

    def _guard_target(self, call, ctx=None, enclosing=()):
        """Resolve an undecorated module function with known call and await conventions."""
        awaited = isinstance(call, ast.Await)
        if awaited:
            call = call.value
        if (not isinstance(call, ast.Call)
                or any(isinstance(arg, ast.Starred) for arg in call.args)
                or any(kw.arg is None for kw in call.keywords)):
            return None
        # Explicit helper entries retain their existing use-site guard semantics.
        if self._helper_key(call, ctx) is not None:
            return None
        ref, method = self._strict_ref(call, ctx)
        if ref is None or ref.owner_class is not None or method:
            return None
        fn = ref.node
        purity = self.index.purity
        if (fn.decorator_list or not purity._decorators_ok(ref.module, fn, ref.owner_class)
                or awaited != isinstance(fn, ast.AsyncFunctionDef)
                or fn.args.vararg or fn.args.kwarg
                or len(call.args) > len(fn.args.posonlyargs) + len(fn.args.args)):
            return None
        qualified = f"{ref.module}.{fn.name}"
        self.visited_functions.add(qualified)
        if qualified in self.call_stack or qualified in enclosing:
            self.hit_cycle = True
            self.cycle_cut_targets.add(qualified)
            return None
        self.max_checked_depth = max(self.max_checked_depth, self.depth + len(enclosing) + 1)
        if self.depth + len(enclosing) >= MAX_HELPER_DEPTH:
            self.hit_depth_limit = True
            return None
        return ref

    def _summary_guard(self, expr, mode):
        summaries = self.summaries
        if (not isinstance(summaries, Summaries) or self.index is None
                or (self.inside_with and mode == "raises")
                or not (summaries.guards or summaries.rejections or summaries.candidates is not None)):
            return None
        awaited = isinstance(expr, ast.Await)
        call = expr.value if awaited else expr
        if not isinstance(call, ast.Call) or self._helper_key(call) is not None:
            return None
        ref, bound_method = self._strict_ref(call)
        if ref:
            fn = ref.node
            symbol = ".".join(x for x in (ref.module, ref.owner_class, fn.name) if x)
        else:
            symbol = self.index.purity.call_symbol(self._pctx(), call)
            if symbol is None and (mode == "bool" or any(o.line == call.lineno for o in self.ep.opaque)):
                symbol = ast.unparse(call.func)
        if summaries.candidates is not None and symbol:
            note = air.UnmodeledCheck(ast.unparse(expr)[:120], call.lineno, oracle_target=symbol)
            if note not in self.ep.unmodeled_checks:
                self.ep.unmodeled_checks.append(note)
            summaries.candidates.setdefault(symbol, ref)
        if ref is None:
            if symbol in summaries.rejections:
                self.ep.unmodeled_checks.append(air.UnmodeledCheck(
                    f"{symbol}: {summaries.rejections[symbol]}", call.lineno))
            return None
        summary = summaries.guards.get(symbol)
        reason = summaries.rejections.get(symbol)
        if summary is not None and summary.mode == mode:
            if symbol not in self.index.guard_sources:
                try:
                    current = source_for(self.index.repo, ref.file, symbol)
                except (ValueError, SyntaxError):
                    current = None
                self.index.guard_sources[symbol] = current
            if self.index.guard_sources[symbol] != summary.source:
                reason = "stale summary"
            elif (awaited != isinstance(fn, ast.AsyncFunctionDef)
                  or not self.index.purity._decorators_ok(ref.module, fn, ref.owner_class)
                  or any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in ast.walk(fn))):
                reason = "unbindable summary: unsupported call convention"
            elif summary.status == "verified" or (summary.certificate or {}).get("verification"):
                # Never trust a serialized status. Delegates and overrides can change
                # while the primary helper's fingerprint stays the same.
                from ..guard_verify import verify_helper_guard
                if symbol not in self.index.guard_proofs:
                    self.index.guard_proofs[symbol] = verify_helper_guard(
                        self.index.repo, self.index, ref, summary.certificate or {})
                proof = self.index.guard_proofs[symbol]
                if proof.status == "REFUTED" or (summary.status == "verified" and proof.status != "VERIFIED"):
                    reason = "refuted summary: " + ", ".join(proof.objections)
            if not reason and summary.when is not None:
                from ..guard_verify import checked_when
                try:
                    checked_when(self.index, summary.when)
                except ValueError as exc:
                    reason = str(exc)
            if not reason:
                pred = self._bind_guard(summary, fn, call, bound_method)
                if pred is not None:
                    key = f"summary:{symbol}"
                    if summary.status == "verified":
                        return air.Fact(summary.when, pred) if summary.when is not None else pred
                    from ..guard_verify import _atoms
                    has_relation = any("member" in atom for atom in _atoms(pred))
                    if summary.status == "reviewed" and not has_relation:
                        key = "reviewed:" + key
                    else:
                        pred = _AssumedPredicate(pred, symbol)
                        proof = self.index.guard_proofs.get(symbol)
                        if proof:
                            for premise, reason in proof.premises.items():
                                self._assume(premise, reason)
                    self._assume(key, f"{summary.status} guard summary for {symbol}")
                    return air.Fact(summary.when, pred) if summary.when is not None else pred
                reason = "unbindable summary"
        if reason:
            note = air.UnmodeledCheck(f"{symbol}: {reason}", call.lineno)
            if note not in self.ep.unmodeled_checks:
                self.ep.unmodeled_checks.append(note)
        return None

    def _bind_guard(self, summary, fn, call, bound_method):
        args = fn.args
        if (args.vararg or args.kwarg or any(isinstance(a, ast.Starred) for a in call.args)
                or any(k.arg is None for k in call.keywords)):
            return None
        positional = [*args.posonlyargs, *args.args]
        param = inspect.Parameter
        params = []
        for i, arg in enumerate(positional):
            kind = param.POSITIONAL_ONLY if i < len(args.posonlyargs) else param.POSITIONAL_OR_KEYWORD
            default = None if i >= len(positional) - len(args.defaults) else param.empty
            params.append(param(arg.arg, kind, default=default))
        if bound_method:
            params = params[1:]
        for arg, default in zip(args.kwonlyargs, args.kw_defaults):
            params.append(param(arg.arg, param.KEYWORD_ONLY, default=None if default else param.empty))
        if [p.name for p in params] != summary.source.args:
            return None
        keywords = {k.arg: k.value for k in call.keywords}
        if len(keywords) != len(call.keywords):
            return None
        try:
            inspect.Signature(params).bind(*call.args, **keywords)
        except (TypeError, ValueError):
            return None
        bound = self._bound_arguments(fn, call, bound_method)
        for arg, default in [*zip(reversed(positional), reversed(args.defaults)),
                             *zip(args.kwonlyargs, args.kw_defaults)]:
            if isinstance(default, ast.Constant):
                bound.setdefault(arg.arg, default)

        for actual in bound.values():
            base = actual.value if isinstance(actual, ast.Attribute) else actual
            if isinstance(base, ast.Name):
                origin = self.origins.get(base.id)
                if base.id in self.creates or (origin and origin[0] == "struct"):
                    return None

        def bind_field(name, attr):
            actual = bound.get(name)
            if isinstance(actual, ast.Name):
                origin = self.origins.get(actual.id)
                if prov.is_caller(origin) and origin[2] and not origin[1]:
                    return air.principal(attr)
            formal = ast.Attribute(value=ast.Name(id=name), attr=attr)
            return self.term(self._guard_operand(formal, bound))

        pred = instantiate(summary.guard, lambda n: self.term(self._guard_operand(ast.Name(id=n), bound)),
                           bind_field)

        if pred is None:
            return None
        return self.verify_call_site_guard(pred)

    def verify_call_site_guard(self, pred):
        """G3/G4/G7. Row terms retain their receiver until _attach_guard."""
        from ..guard_verify import _atoms
        keys = []
        for atom in _atoms(pred):
            if "member" in atom:
                _, subj, obj = atom["member"]
                if "principal" not in subj:
                    return None
                if "param" in obj or "principal" in obj:
                    keys.append(obj)
            elif any("param" in t for t in atom["eq"]):
                if not any("principal" in t for t in atom["eq"]):
                    return None
                keys.extend(t for t in atom["eq"] if "param" in t)
        sources = _field_rows(pred)
        if len(sources) > 1 or not sources.issubset(self.rows):
            return None
        return _KeyPredicate(pred, keys) if keys else pred

    def _synth_call_guard(self, call, ctx=None, outer_bound=None, enclosing=()):
        """Compile the truthy path of a module-level boolean helper."""
        ref = self._guard_target(call, ctx, enclosing)
        if ref is None:
            return None
        fn = ref.node
        call = call.value if isinstance(call, ast.Await) else call
        body = fn.body[1:] if ast.get_docstring(fn) is not None else fn.body
        if not body or not isinstance(body[-1], ast.Return) or body[-1].value is None:
            return None
        # A generator's body need not run. A walrus can invalidate the bindings
        # used by a later operand, even when its own predicate would widen.
        if any(isinstance(n, (ast.Yield, ast.YieldFrom, ast.NamedExpr))
               for stmt in body for n in ast.walk(stmt)):
            return None
        expr = body[-1].value
        ctx = self.index.purity.ctx_for(ref.module, fn, ref.owner_class)
        bound = self._bound_arguments(fn, call)
        if outer_bound is not None:
            bound = {name: self._guard_operand(actual, outer_bound) for name, actual in bound.items()}
        prefix = list(body[:-1])
        while prefix and isinstance(prefix[0], ast.Assign):
            stmt = prefix.pop(0)
            if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
                return None
            value = stmt.value
            if (isinstance(value, ast.Call) and self.index.purity.identity(ctx, value.func) == ("builtin", "getattr")
                    and len(value.args) == 3 and not value.keywords and isinstance(value.args[1], ast.Constant)
                    and isinstance(value.args[1].value, str) and isinstance(value.args[2], ast.Constant)
                    and value.args[2].value is None):
                value = ast.Attribute(value=value.args[0], attr=value.args[1].value, ctx=ast.Load())
            bound[stmt.targets[0].id] = self._guard_operand(value, bound)
        for stmt in reversed(prefix):
            if (not isinstance(stmt, ast.If) or stmt.orelse or len(stmt.body) != 1
                    or not isinstance(stmt.body[0], ast.Return)):
                return None
            value = stmt.body[0].value
            if not isinstance(value, ast.Constant) or type(value.value) is not bool:
                return None
            if value.value:
                expr = ast.BoolOp(op=ast.Or(), values=[stmt.test, expr])
            # After an early False return the tail must hold. Drop the
            # negative condition, equivalently conjoining the tail with True.
        guard = self._compile_bool(expr, bound, ctx)
        return None if guard is True else guard

    def _synth_void_guard(self, call):
        """Every normal exit from this shape goes through the tested bare return."""
        if self.inside_with:
            return None
        ref = self._guard_target(call)
        if ref is None:
            return None
        fn = ref.node
        body = fn.body[1:] if ast.get_docstring(fn) is not None else fn.body
        if len(body) < 2 or not isinstance(body[-1], ast.Raise):
            return None
        first = body[0]
        if (not isinstance(first, ast.If) or first.orelse or len(first.body) != 1
                or not isinstance(first.body[0], ast.Return) or first.body[0].value is not None):
            return None
        if any(isinstance(n, (ast.Yield, ast.YieldFrom, ast.NamedExpr))
               for stmt in body for n in ast.walk(stmt)):
            return None
        forbidden = (ast.Return, ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith,
                    ast.Try, ast.Match, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        if any(isinstance(n, forbidden) or type(n).__name__ == "TryStar"
               for stmt in body[1:] for n in ast.walk(stmt)):
            return None
        call = call.value if isinstance(call, ast.Await) else call
        bound = self._bound_arguments(fn, call)
        ctx = self.index.purity.ctx_for(ref.module, fn, None)
        test = first.test
        inner = test.value if isinstance(test, ast.Await) else test
        if isinstance(inner, ast.Call) and self.index.purity.dispatch_targets(ctx, inner):
            return self._synth_call_guard(test, ctx, bound, (f"{ref.module}.{fn.name}",))
        pred = self._compile_bool(test, bound, ctx)
        return None if pred is True else pred

    def _guard_operand(self, expr, bound):
        """Substitute only helper formals, once, without capturing caller names."""
        if isinstance(expr, ast.Constant):
            return expr
        if isinstance(expr, ast.Name):
            actual = bound.get(expr.id)
        elif isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name):
            base = bound.get(expr.value.id)
            if not isinstance(base, ast.Name):
                return None
            actual = ast.Attribute(value=base, attr=expr.attr, ctx=ast.Load())
        else:
            return None
        base = actual.value if isinstance(actual, ast.Attribute) else actual
        if isinstance(base, ast.Name):
            if base.id in self.ep.params and any(
                    kind != "param" for kind, _ in self._pctx().bindings.get(base.id, [])):
                return None
            if isinstance(actual, ast.Attribute) and base.id in self.body_vars:
                # term() interns body parameters. Synthesis only reads existing AIR.
                if f"{base.id}.{actual.attr}" not in self.ep.params:
                    return None
        if isinstance(actual, (ast.Name, ast.Constant)) or (
                isinstance(actual, ast.Attribute) and isinstance(base, ast.Name)):
            return actual
        return None

    def _compile_bool(self, e, bound, ctx):
        if isinstance(e, ast.BoolOp):
            combine = air.and_ if isinstance(e.op, ast.And) else air.or_
            return combine(*(self._compile_bool(v, bound, ctx) for v in e.values))
        if isinstance(e, ast.Constant) and type(e.value) is bool:
            return e.value
        if isinstance(e, ast.Compare) and len(e.ops) == 1:
            left, right = (self._guard_operand(self._comparison_operand(x, ctx), bound)
                           for x in (e.left, e.comparators[0]))
            if isinstance(e.ops[0], ast.Is) and isinstance(right, ast.Constant) and right.value is None:
                try:
                    return self._null_guard(left)
                except _Unsupported:
                    return True
            if isinstance(e.ops[0], ast.Eq):
                a, b = self.term(left), self.term(right)
                if a is not None and b is not None:
                    return air.eq(a, b)
            return True
        if isinstance(e, (ast.Name, ast.Attribute)):
            actual = self._guard_operand(e, bound)
            if isinstance(actual, ast.Attribute):
                try:
                    return self.pos(actual)
                except _Unsupported:
                    pass
            return True
        if isinstance(e, ast.Await):
            e = e.value
        if not isinstance(e, ast.Call):
            return True
        if isinstance(e.func, ast.Name) and e.func.id == "getattr":
            if (self.index.purity.identity(ctx, e.func) == ("builtin", "getattr")
                    and not e.keywords and len(e.args) in (2, 3)
                    and (len(e.args) == 2 or isinstance(e.args[2], ast.Constant) and not e.args[2].value)
                    and isinstance(e.args[1], ast.Constant) and isinstance(e.args[1].value, str)):
                base = self._guard_operand(e.args[0], bound)
                if isinstance(base, ast.Name) and base.id == self.principal and not self.principal_rebound:
                    return air.eq(air.principal(e.args[1].value), air.const(True))
            return True
        if not isinstance(e.func, (ast.Name, ast.Attribute)):
            return True
        relation = e.func.id if isinstance(e.func, ast.Name) else e.func.attr
        keywords = {kw.arg: kw.value for kw in e.keywords}
        if not e.args and keywords.keys() == {"user_id", "resource"}:
            operands = [keywords["user_id"], keywords["resource"]]
        elif len(e.args) == 2 and not keywords:
            operands = e.args
        else:
            return True
        a, b = (self.term(self._guard_operand(arg, bound)) for arg in operands)
        return air.member(relation, a, b) if a is not None and b is not None else True

    # ---------- queries ----------
    def _sqlmodel_entity_select(self, call):
        if not self.index or len(call.args) != 1 or call.keywords:
            return False
        purity, ctx = self.index.purity, self._pctx()
        if purity.identity(ctx, call.func) != ("ext", "sqlmodel.select"):
            return False
        entity = purity.identity(ctx, call.args[0])
        return bool(entity and entity[0] == "class" and purity.is_model_class(entity[1]))

    def query(self, e):
        """Return a conservatively accumulated query, including named statements."""
        if isinstance(e, ast.Await):
            return self.query(e.value)
        if isinstance(e, ast.Name):
            state = self.queries.get(e.id) or self.query_results.get(e.id)
            if state:
                return _QueryState(
                    state.model, list(state.conds), state.terminal,
                    state.executed, state.effect_emitted, state.sqlmodel_entity_select,
                    list(state.key_origins), copy.deepcopy(state.variants),
                )
            return None
        if not isinstance(e, ast.Call):
            return None
        f = e.func
        dotted = _dotted(f)
        if isinstance(f, ast.Name) and f.id in ("select", "delete", "update") and e.args:
            # The statement touches every mapped model its arguments mention, whether
            # directly (`select(Flow)`, `select(Flow.id)`), inside an expression
            # (`select(func.count(Flow.id))`) or through a helper parameter bound to a
            # model at the call site (`select(model)`).  A query state describes exactly
            # one model: with several (`select(A, B)`) it stays unrecognised, and with
            # none (`select(func.count())`) it waits for `.select_from(Model)`.
            entities = self._entities(e.args)
            if len(entities) > 1:
                return None
            if f.id != "select" and self._model_of(e.args[0]) is None:
                return None   # update()/delete() must name their table directly
            terminal = f.id if f.id in ("delete", "update") else None
            whole_entity = self._sqlmodel_entity_select(e)
            return _QueryState(next(iter(entities)) if entities else None, terminal=terminal,
                               sqlmodel_entity_select=whole_entity)
        if not isinstance(f, ast.Attribute):
            return self._helper_query(e)
        recv = _dotted(f.value)
        if f.attr == "query" and recv in self.db_vars and e.args:
            if len(self._entities(e.args)) != 1:
                return None
            model = self._model_of(e.args[0])
            return _QueryState(model) if model else None
        if f.attr == "get" and recv in self.db_vars and len(e.args) >= 2:
            model = self._model_of(e.args[0]) if isinstance(e.args[0], ast.Name) else None
            if model is None:
                return None
            state = _QueryState(model, executed=True)
            self._mark_unresolved_uses(e.args[1], "row selector")
            term = self.term(e.args[1], query_model=model)
            key = self.index.purity.scalar_primary_key(self._pctx(), e.args[0]) if self.index else None
            if key:
                state.key_origins.append(prov.key_of(self._origin(e.args[1]), key))
            if key and term is not None:
                state.conds.append(air.eq(air.fld(key), term))
            else:
                self.ep.unmodeled_checks.append(air.UnmodeledCheck(
                    f"primary key selector unresolved: {model}", e.lineno))
            return state
        if f.attr in ("execute", "scalars", "scalar", "exec") and recv in self.db_vars and e.args:
            state = self.query(e.args[0])
            if state is None or state.model is None:
                return None   # a statement whose table we do not know is not modeled
            state.executed = True
            return state

        state = self.query(f.value)
        if state is None:
            return self._helper_query(e)   # `repo.build_statement(...)`
        if f.attr == "select_from":
            # `select(func.count()).select_from(Model)`: names the table of a statement
            # that had none.  Anything else (a second table, a subquery) is not modeled.
            target = self._model_of(e.args[0]) if len(e.args) == 1 else None
            if state.model is not None or target is None or state.conds:
                return None
            state.model = target
            return state
        if state.model is None:
            return None       # no table yet: nothing below can be interpreted
        previous = len(state.conds)
        if f.attr in ("filter", "where"):
            # A filter added on one path constrains that path only.  The analysis is
            # path-sensitive and a join covers the rows selected on any path
            # (`_merge_states`), so it is applied here whatever the nesting.
            pending = list(reversed(e.args))
            while pending:
                condition = pending.pop()
                # SQL AND implies each conjunct. Dropping an unsupported conjunct
                # widens the selector; applying the same rule to OR would narrow it.
                if isinstance(condition, ast.BinOp) and isinstance(condition.op, ast.BitAnd):
                    pending.extend((condition.right, condition.left))
                    continue
                if isinstance(condition, ast.Call) and condition.args and self._sql_wrapper(condition) == "and_":
                    pending.extend(reversed(condition.args))
                    continue
                state.key_origins.append(self._conjunct_key(condition, state.model))
                try:
                    state.conds.append(self.cond(condition, query_model=state.model))
                except _Unsupported:
                    self.ep.unmodeled_checks.append(
                        air.UnmodeledCheck(f"query filter dropped: {ast.unparse(condition)[:120]}", e.lineno)
                    )
        elif f.attr == "filter_by":
            for kw in e.keywords:
                term = self.term(kw.value, query_model=state.model)
                if kw.arg:
                    state.key_origins.append(prov.key_of(self._origin(kw.value), kw.arg))
                if kw.arg and term is not None:
                    state.conds.append(air.eq(air.fld(kw.arg), term))
        elif f.attr in ("delete", "update"):
            state.terminal = f.attr
            state.executed = True
        elif f.attr in QUERY_PASSTHROUGH:
            if f.attr in RESULT_METHODS:
                state.executed = True
        elif f.attr in STATEMENT_MODIFIERS:
            pass
        else:
            return None
        for clauses, _ in state.variants:
            clauses.extend(state.conds[previous:])
        return state

    @staticmethod
    def _req(t):
        if t is None:
            raise _Unsupported("term")
        return t

    # ---------- statements ----------
    def _block(self, stmts, *, conditional=False) -> bool:
        """Analyze until control exits. Return whether the block can fall through."""
        if conditional:
            self.conditional_depth += 1
        enclosing_bounds, self.run_bounds = self.run_bounds, {}
        try:
            for i, s in enumerate(stmts):
                if isinstance(s, ast.If):
                    self._access_helper_use(stmts, i)
                if isinstance(s, ast.If) and i and i + 2 < len(stmts):
                    self._nullified_run(stmts[i - 1], s, stmts[i + 1], stmts[i + 2])
                if self._try_throw_collectors:
                    self._try_throw_collectors[-1].append(self._snapshot())
                try:
                    falls_through = self._stmt(s)
                except _Unsupported:
                    self.ep.unmodeled_checks.append(
                        air.UnmodeledCheck(ast.unparse(s)[:120], s.lineno)
                    )
                    falls_through = True
                if self._try_throw_collectors:
                    self._try_throw_collectors[-1].append(self._snapshot())
                if not falls_through:
                    if id(s) in self._decided_exits:
                        # Unreachable under the binding-init premise that decided `s`.
                        self._mark_pruned(stmts[i + 1:])
                    return False
            return True
        finally:
            self.run_bounds = enclosing_bounds
            if conditional:
                self.conditional_depth -= 1

    def _condition_pred(self, test, truthy: bool):
        try:
            return self.pos(test) if truthy else self.neg(test)
        except _Unsupported:
            return None

    def _conjuncts(self, test, truthy: bool):
        """Split `test` (assumed to evaluate to `truthy`) into facts that ALL hold:
        `A and B` true -> A, B;  `A or B` false -> not A, not B;  `not X` flips."""
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            yield from self._conjuncts(test.operand, not truthy)
        elif isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And if truthy else ast.Or):
            for value in test.values:
                yield from self._conjuncts(value, truthy)
        else:
            yield test, truthy

    def _credential_branch(self, expr, truth):
        if not truth:
            return
        origin = self._origin(expr)
        if isinstance(expr, ast.Name) and origin in (prov.SECRET, prov.CRED):
            self.origins[expr.id] = prov.NONEMPTY_SECRET
        if isinstance(expr, ast.Name) and origin == ("server-secret",):
            self.origins[expr.id] = ("nonempty-server-secret",)
        if origin and origin[0] == "credential-match":
            row = origin[1]
            if row == ("server-secret",):
                self.server_secret_verified = True
                qualified = ".".join(filter(None, (self.module, self.owner_class, self.fn.name)))
                self._assume(f"principal-cred-compare:{qualified}",
                             f"{qualified} matched the non-empty credential to a server secret")
                return
            current = self.origins.get(row[1])
            if current == row or (row[3] is None and current == ("caller", row[2], False)):
                self.origins[row[1]] = ("matched-row", row)
                for effect in self.ep.effects:
                    if effect._analysis_id in row[2]:
                        effect._cred_compare_scan = True
                qualified = ".".join(filter(None, (self.module, self.owner_class, self.fn.name)))
                self._assume(f"principal-cred-compare:{qualified}",
                             f"{qualified} matched the non-empty credential to this row's stored secret")

    def _add_path_guard(self, test, truthy: bool, line: int):
        """Record what `test == truthy` proves on this path.

        AIR guards have one implicit row, so a fact may only be attached to a row when
        every field it mentions was read off that very row.  The condition is split into
        independent conjuncts first; a conjunct that mixes fields of several rows (or
        mentions a field with no nameable row) is attached to NOTHING.  Dropping a guard
        only widens the modeled access; attaching it to the wrong row would let Lean
        prove an access that was never checked."""
        for part, polarity in self._conjuncts(test, truthy):
            if polarity and isinstance(part, ast.Attribute):
                term = self.term(part)
                if term and "principal" in term:
                    self.truthy_principal_fields |= {term["principal"]}
            subject = part if polarity and isinstance(part, ast.Name) else None
            if (isinstance(part, ast.Compare) and len(part.ops) == 1
                    and isinstance(part.ops[0], ast.IsNot if polarity else ast.Is)
                    and isinstance(part.comparators[0], ast.Constant) and part.comparators[0].value is None):
                subject = part.left
            if isinstance(subject, ast.Name) and subject.id in self.config_aliases:
                other = self.config_aliases[subject.id][2]
                if other is not None:
                    self.values[subject.id] = other
            if self.principal_chain:
                try:
                    flag = self._boolean_config_condition(part, polarity)
                except _Unsupported:
                    flag = None
                pin = self._flag_equality(flag)
                if pin:
                    self.config_pins |= {pin}
                self._credential_branch(part, polarity)
            pred = self._condition_pred(part, polarity)
            if pred is None or pred is True:
                continue
            self._attach_guard(pred, line, part)

    def _attach_guard(self, pred, line, test=None):
        if isinstance(pred, air.Fact):
            sources = _field_rows(pred.then)
            if not sources:
                self.facts.append(pred)
            elif len(sources) == 1 and sources.issubset(self.rows):
                self.rows[next(iter(sources))].setdefault("facts", []).append(pred)
            return
        sources = _field_rows(pred)
        if not sources:
            self.global_guards.append(pred)
            self.write_path_guards.append(pred)
        elif len(sources) == 1 and next(iter(sources)) in self.rows:
            row = self.rows[next(iter(sources))]
            if pred not in row["guards"]:
                row["guards"].append(pred)
            if test is None and row.get("effect") is not None and pred not in row["effect"].guards:
                row["effect"].guards.append(pred)
        else:
            reason = (f"cross-row guard dropped: {ast.unparse(test)[:100]}" if test is not None
                      else "cross-row guard dropped (void helper)")
            self.ep.unmodeled_checks.append(air.UnmodeledCheck(reason, line))

    def _analyze_if(self, s: ast.If) -> bool:
        base = self._snapshot()
        unresolved = self._unresolved_names(s.test)
        direct_denial = bool(not s.orelse and s.body and isinstance(s.body[-1], ast.Raise))
        if unresolved and not direct_denial:
            self._mark_unresolved_uses(s.test, "control flow")
        if not direct_denial:
            self._mark_unresolved_calls(s.test, "control flow")
        true_pred = self._condition_pred(s.test, True)
        false_pred = self._condition_pred(s.test, False)
        # For a bare `if X: raise`, only the fall-through (false) branch survives, so
        # a not-found check like `if doc is None: raise` is fully modeled as soon as
        # its false predicate is known; the raised branch's predicate is irrelevant and
        # must not be logged as a dropped check (which would spuriously demote findings).
        missing = (false_pred is None) if direct_denial else (true_pred is None or false_pred is None)
        if missing:
            self.ep.unmodeled_checks.append(
                air.UnmodeledCheck(ast.unparse(s.test)[:120], s.lineno)
            )

        self._restore(base)
        self._add_path_guard(s.test, True, s.lineno)
        true_falls = self._block(s.body, conditional=True)
        true_state = self._snapshot() if true_falls else None

        self._restore(base)
        self._add_path_guard(s.test, False, s.lineno)
        false_falls = self._block(s.orelse, conditional=True) if s.orelse else True
        false_state = self._snapshot() if false_falls else None

        fallthrough = [state for state in (true_state, false_state) if state is not None]
        if not fallthrough:
            self._restore(base)
            return False
        self._restore(self._merge_states(fallthrough, split_queries=True))
        return True

    _NESTED_SCOPES = (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp,
                      ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)

    def _model_calls_in(self, exprs, line):
        """Model every not-yet-modeled call that is evaluated as part of these expressions.

        The statement handlers only model a call when it IS the statement, the assigned
        value or the returned value.  A call sitting anywhere else (an `if` test, an
        operand of `and`/`or`, a subscripted or unpacked result, a dict/list display, an
        argument nested in an expression, a `with` item, a loop iterable) still runs, at
        this point, under exactly the guards established so far.  Its result is not
        bound to anything: only its effects and opaques are recorded, with the current
        path guards.  Emitting it even if short-circuiting would skip it over-approximates.

        The first iterable of a comprehension is evaluated in the enclosing scope.
        Its query can use the current bindings. Calls under the iteration variable
        and in nested functions are left to the totality sweep."""
        todo = [e for e in exprs if e is not None]
        calls = []
        while todo:
            node = todo.pop(0)
            if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                source = node.generators[0].iter
                if isinstance(source, ast.Await):
                    source = source.value
                if (isinstance(source, ast.Call) and id(source) not in self._visited
                        and any(isinstance(n.func, ast.Attribute) and _dotted(n.func.value) in self.db_vars
                                and n.func.attr in {"exec", "execute", "scalars"} for n in self._spine(source))):
                    query = self.query(source)
                    if query and query.executed:
                        self._record_executed_query(source, query, source.lineno)
                continue
            if isinstance(node, self._NESTED_SCOPES):
                continue
            if isinstance(node, ast.Call):
                calls.append(node)
            todo.extend(ast.iter_child_nodes(node))
        for call in calls:  # outermost first: a modeled chain marks its own inner calls
            if id(call) not in self._visited:
                self._expr_effects(call, getattr(call, "lineno", line))

    def _stmt(self, s):
        """Analyze one statement, then model the calls its own expressions contain that
        the statement handler did not consume (see `_model_calls_in`)."""
        falls_through = self._stmt_inner(s)
        if isinstance(s, ast.Expr) and isinstance(s.value, (ast.Call, ast.Await)):
            return falls_through  # bare calls account for their operands before attaching a guard
        if isinstance(s, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Expr, ast.Return,
                          ast.Raise, ast.Assert, ast.Delete)):
            own = [getattr(s, "value", None), getattr(s, "exc", None), getattr(s, "cause", None),
                   getattr(s, "test", None), getattr(s, "msg", None)]
            if isinstance(s, (ast.Assign, ast.Delete)):
                own.extend(s.targets)            # `cache[await key(session)] = ...`
            elif isinstance(s, (ast.AnnAssign, ast.AugAssign)):
                own.append(s.target)
            self._model_calls_in(own, s.lineno)
        return falls_through

    def _guarded_with_body(self, body):
        """A branch may dominate a use inside the body even when __exit__ can
        suppress the denial and resume outside. Join all throw points at exit."""
        throw_points = []
        self._try_throw_collectors.append(throw_points)
        try:
            falls = self._block(body)
        finally:
            self._try_throw_collectors.pop()
        if self._try_throw_collectors:
            self._try_throw_collectors[-1].extend(throw_points)
        exits = throw_points + ([self._snapshot()] if falls else [])
        if exits:
            self._restore(self._merge_states(exits))
        return bool(exits)

    def _stmt_inner(self, s):
        # A walrus anywhere in this statement rebinds its target to an unmodeled value.
        if self.syntax.has_walrus:
            for sub in ast.walk(s):
                if isinstance(sub, ast.NamedExpr) and isinstance(sub.target, ast.Name):
                    self._kill(sub.target.id)
        if isinstance(s, ast.If):
            decided = self._world_branch(s)
            if decided:
                if self.principal_chain:
                    # Keep return-path conditions for the independent auth-strength check.
                    self.config_pins |= {(k, v == "true") for k, v in decided[1]
                                         if self._config_index().boolean(k)}
                for flag, value in decided[1]:
                    site = f"{self.ep.file}:{s.lineno}"
                    self._assume(f"config-world:{flag}={value}",
                                 f"deployment pins {flag} to {value} (pruned unreachable branch at {site})")
                    self.ep.world_pruned.append((flag, value, site))
            else:
                decided = self._binding_branch(s)
            if decided is not None:
                # The test is in Registry.decide's effect-free fragment and its value is
                # fixed by the binding-init premise (recorded with the pruning): only
                # the branch it selects can run.
                taken, pruned = (s.body, s.orelse) if decided[0] else (s.orelse, s.body)
                self._mark_pruned([s.test, *pruned])
                falls = self._block(taken) if taken else True
                if not falls:
                    self._decided_exits.add(id(s))
                return falls
            self._model_calls_in([s.test], s.lineno)   # evaluated before either branch
            return self._analyze_if(s)
        if isinstance(s, (ast.With, ast.AsyncWith, ast.For, ast.AsyncFor, ast.While)):
            if isinstance(s, (ast.For, ast.AsyncFor)):
                self._model_calls_in([s.iter], s.lineno)   # evaluated once, before the loop
            if isinstance(s, (ast.For, ast.AsyncFor, ast.While)):
                # The body is analyzed once, from the loop-entry state.  Anything the
                # loop rebinds may hold a later iteration's value on entry, so forget it
                # first (the loop target included).
                narrowed = self._loop_narrowed_queries(s)
                for name in self._stored_names(s):
                    if name not in narrowed:
                        self._kill(name)
                if isinstance(s, ast.While):
                    # re-evaluated on every iteration: only after the loop-assigned
                    # names have been forgotten
                    self._model_calls_in([s.test], s.lineno)
                base = self._snapshot()
                self._restore(base)
                if self.principal_chain and isinstance(s, (ast.For, ast.AsyncFor)) and isinstance(s.target, ast.Name):
                    collection = self._origin(s.iter)
                    query = self.query_results.get(s.iter.id) if isinstance(s.iter, ast.Name) else None
                    if collection and collection[0] == "callers" and query and query.sqlmodel_entity_select:
                        self.origins[s.target.id] = ("digest-row", s.target.id, collection[1], s.lineno)
                self._block(s.body, conditional=True)
                body = self._snapshot()
                # Zero iterations is always possible; only facts common with the entry survive.
                self._restore(self._merge_states([base, body]))
            else:
                for item in s.items:
                    if item.optional_vars is not None:
                        for name in self._stored_names(item.optional_vars):
                            self._kill(name)
                    if (self.index and self.index.purity.session_provider(self._pctx(), item.context_expr)):
                        self._visited.add(id(item.context_expr))
                        if isinstance(item.optional_vars, ast.Name):
                            self.db_vars.add(item.optional_vars.id)
                    self._model_calls_in([item.context_expr], s.lineno)
                # Stdlib non-suppressing context managers cannot swallow exceptions.
                non_suppressing = bool(
                    self.index and s.items and all(
                        isinstance(item.context_expr, ast.Call)
                        and self.index.purity.identity(self._pctx(), item.context_expr.func) in {
                            ("ext", "warnings.catch_warnings"), ("ext", "contextlib.nullcontext"),
                        }
                        for item in s.items
                    )
                )
                if non_suppressing:
                    return self._block(s.body)
                # __exit__ may suppress a denial and continue after this block.
                enclosing_with, self.inside_with = self.inside_with, True
                try:
                    if self.helper_mode or isinstance(self.summaries, Summaries) and (
                            self.summaries.guards or self.summaries.candidates is not None):
                        return self._guarded_with_body(s.body)
                    return self._block(s.body)
                finally:
                    self.inside_with = enclosing_with
            return True
        if isinstance(s, ast.Try):
            for handler in s.handlers:
                if handler.name:
                    self._kill(handler.name)
            start = self._snapshot()
            throw_points: list[_AnalysisState] = []
            self._try_throw_collectors.append(throw_points)
            self._restore(start)
            try_falls = self._block(s.body)
            self._try_throw_collectors.pop()
            normal = self._snapshot() if try_falls else None
            if normal is not None and s.orelse:
                self._restore(normal)
                normal = self._snapshot() if self._block(s.orelse) else None

            handler_states = []
            if s.handlers and throw_points:
                # Unknown exception hierarchies are treated as catchable. This deliberately
                # loses guards rather than inventing an uncaught path exit.
                handler_entry = self._merge_states(throw_points)
                for handler in s.handlers:
                    self._restore(handler_entry)
                    if self._block(handler.body, conditional=True):
                        handler_states.append(self._snapshot())

            fallthrough = ([normal] if normal is not None else []) + handler_states
            if s.finalbody:
                final_inputs = fallthrough or throw_points or [start]
                final_states = []
                for state in final_inputs:
                    self._restore(state)
                    if self._block(s.finalbody):
                        final_states.append(self._snapshot())
                fallthrough = final_states
            if not fallthrough:
                self._restore(start)
                return False
            self._restore(self._merge_states(fallthrough))
            return True
        if isinstance(s, ast.Raise):
            if self._try_throw_collectors:
                self._try_throw_collectors[-1].append(self._snapshot())
            return False
        if isinstance(s, ast.Assign) and len(s.targets) == 1:
            self._assign(s.targets[0], s.value, s.lineno)
            return True
        if isinstance(s, ast.AnnAssign) and s.value is not None:
            self._assign(s.target, s.value, s.lineno)
            return True
        if isinstance(s, ast.Expr) and isinstance(s.value, (ast.Call, ast.Await)):
            call = s.value.value if isinstance(s.value, ast.Await) else s.value
            if isinstance(call, ast.Call):
                self._call(call, s.lineno)
            self._model_calls_in([s.value], s.lineno)
            guard = self._synth_void_guard(s.value)
            if guard is None and id(call) not in self._inlined_guard_calls:
                guard = self._summary_guard(s.value, "raises")
            if guard is not None:
                self._attach_guard(guard, s.lineno)
            return True
        if isinstance(s, ast.Return):
            returned = None
            if s.value is not None:
                self._mark_unresolved_uses(s.value, "returned_response")
                self._mark_unresolved_calls(s.value, "returned response")
                value = s.value.value if isinstance(s.value, ast.Await) else s.value
                source = value
                if (isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)
                        and value.func.attr == "model_validate" and len(value.args) == 1):
                    # Possible origin only. Validation may transform the row.
                    source = value.args[0]
                if isinstance(source, ast.Name):
                    self.returned_models.update(self.run_models.get(source.id, ()))
                if isinstance(value, ast.Name) and value.id in self.rows:
                    returned = copy.deepcopy(self.rows[value.id])
                built = self.query(value) if isinstance(value, (ast.Call, ast.Name)) else None
                if built and built.executed and isinstance(value, ast.Call):
                    effect = self._record_executed_query(value, built, s.lineno)
                    # SQLModel exec(select(Entity)).first() returns the mapped entity.
                    # A column projection or SQLAlchemy execute(...).first() does not.
                    if effect and self._is_credential_lookup(value, effect):
                        effect._credential_lookup_fn = id(self.fn)
                        returned = self._query_row(built, effect, s.lineno)
                    elif (effect or built.variants) and built.terminal is None and (
                            built.sqlmodel_entity_select and self._direct_exec_first(value)
                            or isinstance(value.func, ast.Attribute) and value.func.attr == "get"
                            and _dotted(value.func.value) in self.db_vars):
                        returned = self._query_row(built, effect, s.lineno)
                elif built is None and isinstance(value, ast.Call) and _dotted(value.func) not in self.models:
                    # `return helper(...)`: the helper's returned row is this function's,
                    # exactly as for `row = helper(...); return row`.
                    name = f"{_RETURNED}:{s.lineno}:{s.col_offset}"
                    self._helper(name, value, s.lineno)
                    if name in self.rows:
                        returned = copy.deepcopy(self.rows[name])
                elif built is None:
                    self._expr_effects(s.value, s.lineno)
                if built is not None and not built.executed and built.model is not None:
                    self.returned_queries.append(built)
                    self._returned_query_spines.append([id(n) for n in self._spine(value)])
                else:
                    self.returned_queries.append(None)
            else:
                self.returned_queries.append(None)
            if s.value is None or (isinstance(s.value, ast.Constant) and s.value.value is None):
                # `return None` hands back no row at all, so it cannot contradict the
                # binding of the rows other paths return (see _finalize_returned_row).
                self._none_returns += 1
            self.return_origins.append(self._return_origin(s, returned))
            self.returned_rows.append(returned)
            self.return_states.append(self._snapshot())
            return False
        if (isinstance(s, ast.AugAssign) and isinstance(s.target, ast.Attribute)
                and isinstance(s.target.value, ast.Name) and s.target.value.id in self.rows):
            self._assign_attribute(s.target, s.value, s.lineno)
            self._model_calls_in([s.value], s.lineno)
            return True
        # Any other statement (multi-target/augmented assignment, del, nested def,
        # match, import, ...) is not modeled.  Its calls are classified by the totality
        # sweep; here we only make sure no stale binding survives it.
        for name in self._stored_names(s):
            self._kill(name)
        return True

    def _guard(self, test):
        refs = {n.id for n in ast.walk(test) if isinstance(n, ast.Name) and n.id in self.rows}
        g = self.neg(test)
        if refs:
            for v in refs:
                self.rows[v]["guards"].append(g)
                if self.rows[v].get("effect") is not None:
                    self.rows[v]["effect"].guards.append(g)
        else:
            self.global_guards.append(g)

    def _assign(self, target, value, line):
        if isinstance(value, ast.Await):
            value = value.value
        if isinstance(target, ast.Name):
            name = target.id
            tables = (self.rows, self.creates, self.queries, self.query_results, self.values)
            before = [table.get(name) for table in tables]
            if name not in {"db", "session"}:
                self.db_vars.discard(name)
            self.var_types.pop(name, None)
            alias_model, alias_column = self.model_aliases.get(name), self.column_aliases.get(name)
            origins = self.run_models.get(value.id) if isinstance(value, ast.Name) else None
            self.config_aliases.pop(name, None)
            prior_origin = self._origin(value)       # evaluated before the name is rebound
            if (self.principal_chain and isinstance(value, ast.Constant) and value.value is True):
                matched = [o[1] for o in self.origins.values() if o and o[0] == "matched-row"]
                if len(matched) == 1:
                    prior_origin = ("credential-match", matched[0])
            self.origins.pop(name, None)
            self._pending_origin = None
            models = self._assign_name(target, value, line) or origins or frozenset()
            if name not in self.origins:
                new_origin = self._pending_origin or prior_origin
                if new_origin is not None:
                    self.origins[name] = new_origin
            self._pending_origin = None
            row = self.rows.get(name)
            if row is not None and row is not before[0]:
                models = models | {row["model"]}
            if models:
                self.run_models[name] = models
            else:
                self.run_models.pop(name, None)
            if name == self.principal:
                self.principal_rebound = True
            # the parameter no longer holds the model/column it was called with
            if alias_model is not None:
                self.model_aliases.pop(name, None)
            if alias_column is not None:
                self.column_aliases.pop(name, None)
            # A binding the assignment did not replace is stale: the name now holds
            # something else.  Never let the old row/query/value answer for it.
            for table, old in zip(tables, before):
                if old is not None and table.get(name) is old:
                    table.pop(name)
            if self.rows.get(name) is not before[0] or self.creates.get(name) is not before[1]:
                self.updated.discard(name)
                self._forget_fields_of(name)
            if name in self.queries:
                self._query_names.add(name)
            if name in self._untrackable:
                self._kill(name)
            return
        if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name):
            self._assign_attribute(target, value, line)
            return
        # Tuple/list unpacking, starred or subscript targets: the names are rebound to
        # values we do not model.  The right-hand side is left to the totality sweep,
        # which records an effect-capable opaque unless it is proven effect-free.
        for stored in self._stored_names(target):
            self._kill(stored)

    def _assign_name(self, target, value, line):
        if self.index and self.index.purity.session_provider(self._pctx(), value, wrapper=False):
            self.db_vars.add(target.id)
            self._visited.add(id(value))
            return
        if isinstance(value, (ast.Dict, ast.List, ast.Set, ast.Tuple)):
            self.var_types[target.id] = type(value).__name__.lower()
            self.unresolved_values.pop(target.id, None)
            return
        q = self.query(value) if isinstance(value, (ast.Call, ast.Name)) else None
        if q:
            self._mark_spine(value)
            if not q.executed:
                self.queries[target.id] = q
                return
            selector = air.and_(*q.conds)
            effect = None
            if q.variants and not q.effect_emitted:
                self._record_executed_query(value, q, line)
                q.effect_emitted = True
            if not q.effect_emitted:
                effect = self._emit(
                    q.terminal or "read", q.model, selector,
                    list(self.global_guards), line,
                )
                effect._key_origin = prov.combine_keys(q.key_origins)
                if self._is_credential_lookup(value, effect):
                    effect._credential_lookup_fn = id(self.fn)
                q.effect_emitted = True
            checked = self.access_loads.get(id(value))
            if checked and effect and selector == air.eq(air.fld("id"), air.param(checked[0])):
                _, guard, provenance = checked
                effect.guards.append(guard)
                effect.assumed_from = provenance
            else:
                checked = None
            if q.terminal is None and effect is not None:
                # The row (or result list) this read fetched.  Whether it is the
                # caller's is decided from the read's key origin where it is consumed.
                eid = frozenset({effect._analysis_id})
                if self._returns_row(value):
                    self._pending_origin = ("caller", eid, False)
                elif isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) \
                        and value.func.attr == "all":
                    self._pending_origin = ("callers", eid)
            if q.terminal is None and self._returns_row(value):
                self.rows[target.id] = self._query_row(q, effect, line)
                if checked:
                    self.rows[target.id]["guards"].append(guard)
                    self.rows[target.id]["assumed_from"] = provenance
            elif q.terminal is None:
                self.query_results[target.id] = q
            return
        if isinstance(value, ast.Call) and _dotted(value.func) in self.models:
            for kw in value.keywords:
                self._mark_unresolved_uses(kw.value, "database_mutation")
                self._mark_unresolved_calls(kw.value, "database mutation")
            fields = [air.eq(air.fld(kw.arg), t) for kw in value.keywords
                      if kw.arg and (t := self.term(kw.value, query_model=_dotted(value.func))) is not None]
            self.creates[target.id] = {"model": _dotted(value.func), "fields": fields, "line": line}
            return
        factory_model = self._new_instance_model(value)
        if factory_model:
            # `x = Model.model_validate(data, update={...})`: a new, not yet persisted
            # instance.  Fields are known only where `update=` pins them; the call
            # itself is left to be classified for effects like any other call.
            fields = {}
            for kw in value.keywords:
                if kw.arg == "update" and isinstance(kw.value, ast.Dict):
                    for key, item in zip(kw.value.keys, kw.value.values):
                        if not isinstance(key, ast.Constant):
                            # A computed key or **mapping can replace any earlier field.
                            fields.clear()
                        elif isinstance(key.value, str):
                            fields[key.value] = self.term(item, query_model=factory_model)
            self.creates[target.id] = {
                "model": factory_model, "line": line,
                "fields": [air.eq(air.fld(key), term) for key, term in fields.items() if term is not None],
            }
            return
        if isinstance(value, ast.Call):
            constructor = (_dotted(value.func) or "").split(".")[-1]
            if constructor in CONTAINER_TYPES:
                # A container wrapper such as `list(await session.exec(select(X)))`
                # still performs the inner query; extract its effects before binding
                # the variable as an opaque container.
                for inner in [*value.args, *(kw.value for kw in value.keywords)]:
                    if isinstance(inner, (ast.Call, ast.Await)):
                        self._expr_effects(inner, line)
                self.var_types[target.id] = constructor
                self.unresolved_values.pop(target.id, None)
                return
            if self.index is not None and constructor in self.index.classes:
                self.var_types[target.id] = constructor
        if isinstance(value, (ast.BoolOp, ast.IfExp)):
            nullable = isinstance(value, ast.IfExp)
            test = value.test if nullable else value
            positive = self._condition_pred(test, True)
            if positive and not _field_rows(positive) and air.config_flags_in_pred(positive):
                negative = self._condition_pred(test, False)
                if negative is None or not _field_rows(negative):
                    if not nullable:
                        self.config_aliases[target.id] = (positive, negative, None)
                    elif isinstance(value.body, ast.Constant) and value.body.value is None:
                        other = self.term(value.orelse)
                        if other and "principal" in other:
                            self.config_aliases[target.id] = (positive, negative, other)
        value_term = self.term(value)
        if value_term is not None:
            self.values[target.id] = value_term
            return
        if isinstance(value, ast.Call):
            before = (self._next_effect_id, len(self.ep.opaque), len(self.rows))
            returned_models = self._helper(target.id, value, line)
            after = (self._next_effect_id, len(self.ep.opaque), len(self.rows))
            if (before == after and not self._ignored_call(_dotted(value.func))
                    and not self._known_value_call(value)):
                self.unresolved_values[target.id] = (
                    f"{_dotted(value.func) or ast.unparse(value.func)}(...)", line
                )
            return returned_models
        return

    def _assign_attribute(self, target, value, line):
        var = target.value.id
        if var in self.creates:
            self._visited.add(id(target))
            t = self.term(value, query_model=self.creates[var]["model"])
            # The last assignment wins: an earlier value for this field no longer holds.
            self.creates[var]["fields"] = [
                known for known in self.creates[var]["fields"]
                if not (isinstance(known, dict) and "eq" in known
                        and known["eq"][0].get("field") == target.attr)]
            if t is not None:
                self.creates[var]["fields"].append(air.eq(air.fld(target.attr), t))
        elif var in self.rows:
            self._visited.add(id(target))
            if var not in self.updated:
                self._mark_unresolved_uses(value, "database mutation")
                self._mark_unresolved_calls(value, "database mutation")
                r = self.rows[var]
                self.updated.add(var)
                guards = list(r["guards"])
                assumed = r["assumed_from"]
                if id(target) in self.access_writes:
                    guard, key = self.access_writes[id(target)]
                    if guard not in guards:
                        guards.append(guard)
                    assumed = key or assumed
                effect = self._emit("update", r["model"], r["selector"], guards, line, assumed, row=r)
                effect._written_field = target.attr

    def _new_instance_model(self, value) -> str | None:
        """Model name if `value` is `Model.<factory>(source, ...)` and the result is
        certainly a NEW instance.  Pydantic returns the very object it is given when that
        object already is an instance of the class, so the source must be provably
        something else (a schema object or plain data), not possibly a loaded row."""
        if not (isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)
                and value.func.attr in MODEL_FACTORIES and isinstance(value.func.value, ast.Name)
                and self.index is not None):
            return None
        model = self._model_of(value.func.value)
        if model is None or value.func.value.id in self.model_aliases:
            return None
        if value.func.attr in ("model_validate", "from_orm", "parse_obj"):
            if not value.args or len(value.args) != 1:
                return None
            purity = self.index.purity
            source = purity.etype(self._pctx(), value.args[0])
            if source is None:
                return None
            if source[0] == "inst" and purity._may_be_model_instance(source[1]):
                return None
            if source[0] not in ("inst", "val"):
                return None
        return model

    def _static_model(self, node) -> str | None:
        """Model name if `node` is a variable whose declared/constructed type is exactly
        one mapped model (no mapped subclass it could be instead)."""
        if not isinstance(node, ast.Name) or self.index is None:
            return None
        purity = self.index.purity
        typ = purity.etype(self._pctx(), node)
        if typ is None or typ[0] != "inst" or typ[1] not in purity.class_defs:
            return None
        name = purity.class_defs[typ[1]][1].name
        if name not in self.models or not purity.is_model_class(typ[1]):
            return None
        if any(purity.is_model_class(sub) for sub in purity._descendants(typ[1])):
            return None
        return name

    def _query_row(self, query, effect, line):
        selector = (air.or_(*(air.and_(*clauses, *guards) for clauses, guards in query.variants))
                    if query.variants else air.and_(*query.conds))
        return {"model": query.model, "selector": selector,
                "guards": list(self.global_guards), "line": line, "assumed_from": None,
                "read_emitted": True, "effect": effect,
                "effect_id": getattr(effect, "_analysis_id", None)}

    def _direct_exec_first(self, call):
        if call.args or call.keywords or not isinstance(call.func, ast.Attribute) or call.func.attr != "first":
            return False
        receiver = call.func.value
        execute = receiver.value if isinstance(receiver, ast.Await) else receiver
        return (isinstance(execute, ast.Call) and isinstance(execute.func, ast.Attribute)
                and execute.func.attr == "exec" and _dotted(execute.func.value) in self.db_vars)

    @staticmethod
    def _returns_row(value):
        if not isinstance(value, ast.Call):
            return False
        # The terminal method decides; the receiver may be an awaited result, as in
        # `(await session.exec(stmt)).first()`, which has no dotted name.
        func = value.func
        name = func.attr if isinstance(func, ast.Attribute) else (_dotted(func) or "")
        return name in {"get", "first", "one", "one_or_none", "scalar", "scalar_one", "scalar_one_or_none"}

    def _ignored_call(self, name: str | None) -> bool:
        if not name:
            return False
        short = name.split(".")[-1]
        if short in IGNORED_CALLS or short in IGNORED_METHODS:
            return True
        base = name.rsplit(".", 1)[0] if "." in name else ""
        root = base.split(".", 1)[0]
        if short in LOG_METHODS and (root in {"logger", "log"} or root.endswith("logger")):
            return True
        if short in CONTAINER_METHODS and self.var_types.get(root) in CONTAINER_TYPES:
            return True
        # Policy `adapter.ignore_calls` is NOT consulted here by name: declarations are
        # call-level (binding + refusal, see _declaration) and handled where the call is.
        return False

    def _unresolved_names(self, node) -> set[str]:
        return {
            sub.id for sub in ast.walk(node)
            if isinstance(sub, ast.Name) and sub.id in self.unresolved_values
        }

    def _mark_unresolved_uses(self, node, use: str):
        for name in self._unresolved_names(node):
            call, line = self.unresolved_values[name]
            # Value-only: the producing call was classified for effects where it ran.
            self._opaque(call, f"unresolved_result_in_{use.replace(' ', '_')}", line, effects=False)

    def _known_value_call(self, call: ast.Call) -> bool:
        name = _dotted(call.func)
        if name in KNOWN_NON_DB_CALLS:
            return True
        if name and "." in name:
            receiver, method = name.rsplit(".", 1)
            receiver_type = self.var_types.get(receiver)
            if receiver_type is None and self.index is not None:
                receiver_type = self.index.global_types.get((self.module, receiver))
            if method in KNOWN_NON_DB_TYPED_METHODS.get(receiver_type or "", set()):
                return True
        if self._sql_wrapper(call):
            return True
        if self._ignored_call(name) or name in self.models:
            return True
        declared, refused = self._declaration(call)
        if declared and not refused:
            self._assume(f"ignore:{declared}", f"call {declared} is declared data-irrelevant in the "
                                               f"policy (adapter.ignore_calls); it was not analyzed")
            return True
        constructor = (name or "").split(".")[-1]
        if self.index is not None and constructor in self.index.classes:
            init_refs = [
                ref for ref in self.index.methods_by_name.get("__init__", [])
                if ref.owner_class == constructor
            ]
            if not init_refs or all(not self.index.function_may_touch_db(ref) for ref in init_refs):
                return True
        if name and name in self.summaries:
            return True
        if self._helper_key(call):
            return True
        if self.query(call) is not None:
            return True
        ref = self.index.resolve_function(
            self.module, name, self.var_types, self.owner_class
        ) if self.index else None
        if ref is not None:
            # Source was available and the repository relevance pass followed its callees.
            # DB-touching functions are modeled by _helper; non-DB functions are proven
            # non-relevant for object effects by the same pass.
            return True
        return False

    def _mark_unresolved_calls(self, node, use: str):
        for call in (sub for sub in ast.walk(node) if isinstance(sub, ast.Call)):
            if self._known_value_call(call):
                continue
            name = _dotted(call.func) or ast.unparse(call.func)
            display = f"{name}(...)"
            # Value-only: this records that the RESULT is unknown where it steers control
            # flow / a selector / the response.  Whether the call itself can touch data
            # is decided separately (it stays unvisited for the totality sweep).
            self._opaque(display, f"unresolved_result_in_{use.replace(' ', '_')}", call.lineno,
                         effects=False)

    def _helper_key(self, call, ctx=None) -> str | None:
        """The policy `helpers:` entry naming THIS call, bound by spelling or resolved
        identity (never a bare leaf that resolves to unrelated repository code)."""
        if not (self.policy and self.policy.helper_guards):
            return None
        if self.index is None:
            name = _dotted(call.func)
            return name if name in self.policy.helper_guards else None
        return self.index.purity.binding_key(self._pctx() if ctx is None else ctx, call, self.policy.helper_guards)

    def _gated_assignment(self, stmts, i, negative):
        """The next use executed only after a successful check, and any id cleared."""
        check = stmts[i]
        use = check.body[0]
        clear = None
        if negative:
            if check.orelse or len(check.body) != 1 or i + 1 >= len(stmts):
                return None, None
            denial = check.body[0]
            use = stmts[i + 1]
            if not isinstance(denial, (ast.Raise, ast.Return)):
                # A nullable id only carries the fact after an explicit non-null
                # check eliminates the alternative on which it was cleared.
                if not (isinstance(denial, ast.Assign) and len(denial.targets) == 1
                        and isinstance(denial.targets[0], ast.Name)
                        and isinstance(denial.value, ast.Constant) and denial.value.value is None):
                    return None, None
                clear = denial.targets[0]
                if not (isinstance(use, ast.If) and self._none_test(use.test, clear.id, ast.Is)
                        and not use.orelse and len(use.body) == 1
                        and isinstance(use.body[0], (ast.Raise, ast.Return)) and i + 2 < len(stmts)):
                    return None, None
                use = stmts[i + 2]

        if not (isinstance(use, ast.Assign) and len(use.targets) == 1):
            return None, None
        return use, clear

    def _access_helper_use(self, stmts, i):
        """Bind a truthy helper result to an adjacent use that it dominates."""
        check = stmts[i]
        test = check.test
        negative = isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not)
        call = test.operand if negative else test
        if self.index is None or not isinstance(call, ast.Call):
            return
        ref, method = self._strict_ref(call)
        if ref and (isinstance(ref.node, ast.AsyncFunctionDef)
                    or any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in ast.walk(ref.node))):
            # Truth-testing a coroutine or generator does not execute its body.
            # Keep uncertain effects opaque (including wrappers and nested defs)
            # and analyze argument expressions in the usual pre-branch pass.
            self._visited.add(id(call))
            self._opaque(ast.unparse(call.func), "deferred_helper_in_condition", check.lineno, node=call)
            return
        if (self.helper_mode or not self.policy or any(isinstance(arg, ast.Starred) for arg in call.args)
                or any(kw.arg is None for kw in call.keywords)):
            return
        use, clear = self._gated_assignment(stmts, i, negative)
        if use is None:
            return
        target = use.targets[0]
        # A finally suite can be analyzed several times with different bindings.
        self.access_calls.discard(id(call))
        self.access_writes.pop(id(target), None)
        self.access_loads.pop(id(use.value), None)
        if self.principal_rebound or not self.principal:
            return
        actuals = [*call.args, *(kw.value for kw in call.keywords)]
        principal = air.principal(self.policy.id_attr)
        principal_args = [arg for arg in actuals
                          if _dotted(arg) in {self.principal, f"{self.principal}.{self.policy.id_attr}"}]
        if len(principal_args) != 1:
            return
        if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name):
            row = target.value.id
            if row not in self.rows or clear is not None or not isinstance(use.value, (ast.Name, ast.Constant)):
                return
            if ref:
                # A freshly fetched instance: no intervening code could have
                # overwritten its owner before the helper tested it.
                load = stmts[i - 1] if i else None
                if not (isinstance(load, ast.Assign) and len(load.targets) == 1
                        and _dotted(load.targets[0]) == row and isinstance(load.value, ast.Call)
                        and isinstance(load.value.func, ast.Attribute) and load.value.func.attr == "get"
                        and _dotted(load.value.func.value) in self.db_vars
                        and self.rows[row]["line"] == load.lineno):
                    return
                entity = load.value.args[0] if load.value.args else None
                model = self.index.purity.identity(self._pctx(), entity)
                if not model or model[0] != "class":
                    return
                pred = self._returned_owner(ref, method, call, row, principal_args[0], model[1])
                if pred is not None:
                    self.access_writes[id(target)] = (pred, None)
                return
        elif not (isinstance(target, ast.Name) and isinstance(use.value, ast.Call)):
            return

        # An untyped helpers: entry has no formal argument positions. Only
        # accept one principal id and one object, plus an optional DB handle.
        if ref:
            return
        identity = self.index.purity.identity(self._pctx(), call.func)
        key = self._helper_key(call)
        if not identity or identity[0] != "ext" or key is None:
            return
        provenance = f"helper-guard:{key}"
        objects = [arg for arg in actuals if arg is not principal_args[0]
                   and not (isinstance(arg, ast.Name) and arg.id in self.db_vars)]
        if len(objects) != 1 or not isinstance(objects[0], ast.Name):
            return
        obj = objects[0].id
        pred = self.policy.helper_guards[key]
        if isinstance(target, ast.Attribute):
            if obj != row:
                return
            self.access_writes[id(target)] = (pred, provenance)
        else:
            member = pred.get("member") if isinstance(pred, dict) else None
            if (not member or member[1:] != [principal, air.fld("id")] or obj not in self.ep.params
                    or (clear is not None and obj != clear.id)):
                return
            # term(Name) names the original endpoint input. Do not identify
            # a later value with it. The one admitted store is eliminated above.
            expected = ["param", "assign"] if clear is not None else ["param"]
            if [kind for kind, _ in self._pctx().bindings.get(obj, [])] != expected:
                return
            if clear is not None:
                self.nonnull_param_uses.update(id(n) for n in ast.walk(use.value)
                                               if isinstance(n, ast.Name) and n.id == obj)
            self.access_loads[id(use.value)] = (obj, air.member(member[0], principal, air.param(obj)), provenance)
        self.access_calls.add(id(call))
        self._assume(provenance, f"policy models {key} solely as an access check whose truthy "
                                 "result authorizes the supplied principal and object")

    def _returned_owner(self, ref, method, call, row, principal_arg, model):
        """Inline just the truth value of a synchronous single-return equality.
        Normal repo-helper analysis independently accounts for the call's effects."""
        fn = ref.node
        if (method or not isinstance(fn, ast.FunctionDef) or fn.decorator_list or len(fn.body) != 1
                or fn.args.kwarg or fn.args.vararg or not isinstance(fn.body[0], ast.Return)
                or any(arg is not principal_arg and not isinstance(arg, (ast.Name, ast.Constant))
                       for arg in [*call.args, *(kw.value for kw in call.keywords)])):
            return None
        expr = fn.body[0].value
        if not (isinstance(expr, ast.Compare) and len(expr.ops) == 1 and isinstance(expr.ops[0], ast.Eq)):
            return None
        bound = self._bound_arguments(fn, call)
        a, b = expr.left, expr.comparators[0]
        for field, actor in ((a, b), (b, a)):
            if not (isinstance(field, ast.Attribute) and isinstance(field.value, ast.Name)
                    and _dotted(bound.get(field.value.id)) == row):
                continue
            if isinstance(actor, ast.Attribute) and actor.attr == self.policy.id_attr:
                actual = bound.get(actor.value.id) if isinstance(actor.value, ast.Name) else None
                matches = actual is principal_arg and isinstance(actual, ast.Name)
            else:
                actual = bound.get(actor.id) if isinstance(actor, ast.Name) else None
                matches = actual is principal_arg and isinstance(actual, ast.Attribute)
            if not matches:
                continue
            purity = self.index.purity
            if (purity._is_mapped_column(model, field.attr)
                    and purity._field_type(model, field.attr) in {("val", "int"), ("val", "str")}):
                return air.eq(air.fld(field.attr), air.principal(self.policy.id_attr))
        return None

    def _trusted_helper(self, name: str | None, call) -> bool:
        if not self.policy or not name:
            return False
        key = self._helper_key(call)
        if key is None or self._strict_ref(call)[0] is not None:
            return False
        self._assume(f"helper-guard:{key}",
                     f"helper {key} is declared in the policy to enforce a guard (not verified against its body)")
        refs = {n.id for n in ast.walk(call) if isinstance(n, ast.Name) and n.id in self.rows}
        if not refs:
            # User-declared trust (policy `helpers:`), unchanged: with no row argument the
            # declared guard is assumed for every later effect.  Results that rely on it
            # are always labelled SAFE (assumed), never SAFE.
            self.global_guards.append(self.policy.helper_guards[key])
            self.global_assumed_from = key
            return True
        guard = self.policy.helper_guards[key]
        for ref in refs:
            row = self.rows[ref]
            row["guards"].append(guard)
            row["assumed_from"] = key
            if row.get("effect") is not None:
                row["effect"].guards.append(guard)
                row["effect"].assumed_from = key
        return True

    @staticmethod
    def _bound_arguments(fn, call, skip_first: bool = False) -> dict[str, ast.AST]:
        positional = [*fn.args.posonlyargs, *fn.args.args]
        if skip_first:
            positional = positional[1:]  # bound method: self/cls is not a call argument
        params = [*positional, *fn.args.kwonlyargs]
        bound = {param.arg: value for param, value in zip(params, call.args)
                 if not isinstance(value, ast.Starred)}
        bound.update({kw.arg: kw.value for kw in call.keywords if kw.arg})
        return bound

    def _substitute_pred(self, pred, bound, *, unknown=True):
        """Instantiate helper parameters; unresolved terms widen the predicate."""
        if isinstance(pred, _AssumedPredicate):
            part = self._substitute_pred(pred.predicate, bound, unknown=unknown)
            return _AssumedPredicate(part, pred.symbol) if isinstance(part, dict) else part
        if isinstance(pred, _KeyPredicate):
            keys = [self.term(bound.get(k["param"])) if "param" in k else k for k in pred.keys]
            part = self._substitute_pred(dict(pred), bound, unknown=unknown)
            return _KeyPredicate(part, keys) if isinstance(part, dict) and all(keys) else unknown
        if pred is True or pred is False:
            return pred
        (kind, value), = pred.items()
        if kind in ("and", "or"):
            parts = [self._substitute_pred(part, bound, unknown=unknown) for part in value]
            if None in parts:
                return None
            return air.and_(*parts) if kind == "and" else air.or_(*parts)

        def term(item):
            if air.is_config_term(item):
                return item       # server configuration: the same value in every caller
            if isinstance(item, dict) and "param" in item:
                actual = bound.get(item["param"])
                actual_term = self.term(actual) if actual is not None else None
                if actual_term is not None and "field" in actual_term:
                    # A field of one of the CALLER's rows is not a field of the row this
                    # predicate is about: widen rather than conflate the two rows.
                    return None
                return actual_term
            return item

        if kind == "eq":
            left, right = (term(item) for item in value)
            return air.eq(left, right) if left is not None and right is not None else unknown
        if kind == "member":
            subject, obj = term(value[1]), term(value[2])
            return air.member(value[0], subject, obj) if subject is not None and obj is not None else unknown
        return unknown

    def _analyze_repo_helper(self, ref, var, call, line, skip_first=False, *, propagate_guards=True):
        qualified = ".".join(x for x in (ref.module, ref.owner_class, ref.node.name) if x)
        if self._cut_call(qualified):
            self._opaque(f"{qualified}(...)", "recursion_or_depth_limit", line, target=qualified)
            return frozenset()
        analysis, bound = self._helper_analysis(ref, call, skip_first)
        self._apply_helper_analysis(analysis, bound, var, line,
                                    self.index.purity.call_target(self._pctx(), call), call, ref.file,
                                    propagate_guards=propagate_guards)
        if analysis.returned_query is not None:
            # The helper hands back a statement that nothing here tracks: whoever
            # executes it does so outside the model.
            self._opaque(f"{qualified}(...)", "returned_statement_untracked", line)
        return analysis.returned_models

    def _helper_query(self, call):
        """If `call` is a statement-builder helper (an identified, undecorated repository
        function every return path of which returns an unexecuted statement for one
        model), inline it once and return that statement, instantiated with the call's
        arguments.  Otherwise None, with no side effect: the call is then classified by
        the normal paths."""
        if id(call) in self._helper_queries:
            state = self._helper_queries[id(call)]
            return copy.deepcopy(state)
        ref, bound_method = self._strict_ref(call)
        if ref is None or not self.index.purity._decorators_ok(ref.module, ref.node, ref.owner_class):
            return None
        if not self.index.may_return_query(ref):
            return None
        qualified = ".".join(x for x in (ref.module, ref.owner_class, ref.node.name) if x)
        if self._cut_call(qualified):
            return None
        analysis, bound = self._helper_analysis(ref, call, bound_method)
        if analysis.returned_query is None:
            return None
        line = getattr(call, "lineno", self.fn.lineno)
        self._apply_helper_analysis(analysis, bound, "_ret", line,
                                    self.index.purity.call_target(self._pctx(), call), call, ref.file)
        state = copy.deepcopy(analysis.returned_query)
        # A condition whose helper-parameter terms cannot be expressed here widens to True.
        conds = [self._substitute_pred(c, bound) for c in state.conds]
        state.conds = [c for c in conds if c is not True]
        state.variants = [([self._substitute_pred(c, bound) for c in clauses],
                           [self._substitute_pred(g, bound) for g in guards])
                          for clauses, guards in state.variants]
        state.key_origins = [self._resolve_key(k, bound) for k in state.key_origins]
        state.executed = False
        state.effect_emitted = False
        self._helper_queries[id(call)] = state
        return copy.deepcopy(state)

    def _helper_analysis(self, ref, call, skip_first: bool = False):
        """(analysis, bound): the helper's summary for this call's argument roles.  Pure
        with respect to this analyzer's endpoint; see `_apply_helper_analysis`."""
        qualified = ".".join(x for x in (ref.module, ref.owner_class, ref.node.name) if x)
        bound = self._bound_arguments(ref.node, call, skip_first)
        if any(isinstance(a, ast.Starred) for a in call.args) or any(k.arg is None for k in call.keywords):
            # *args/**kwargs at the call site: positional binding is unknown, so helper
            # parameters must not be instantiated from (possibly shifted) arguments.
            bound = {}
        roles = []
        for name, actual in bound.items():
            role = "value"
            if isinstance(actual, ast.Name) and actual.id in self.db_vars:
                role = "db"
            elif isinstance(actual, ast.Name) and actual.id == self.principal and not self.principal_rebound:
                role = "principal"
            elif isinstance(actual, ast.Name) and actual.id in self.rows:
                prefix = ("cred-row" if self.principal_chain
                          and self._row_field_origin(self._origin(actual)) == prov.CRED else "row")
                role = f"{prefix}:{self.rows[actual.id]['model']}"
            elif isinstance(actual, ast.Name) and self._model_of(actual):
                # the helper is parametric in the model: `fetch(session, Flow, ...)`
                role = (f"column:{self.column_aliases[actual.id][0]}.{self.column_aliases[actual.id][1]}"
                        if actual.id in self.column_aliases else f"model:{self._model_of(actual)}")
            elif (isinstance(actual, ast.Attribute) and isinstance(actual.value, ast.Name)
                    and self._model_of(actual) and actual.value.id not in self.rows
                    and actual.value.id not in self.creates):
                role = f"column:{self._model_of(actual)}.{actual.attr}"   # `owner_column=Flow.user_id`
            elif self.principal_chain and self._origin(actual) == prov.CRED:
                role = "verified-credential"
            elif self.principal_chain and self._origin(actual) in (prov.SECRET, prov.NONEMPTY_SECRET):
                role = "nonempty-credential" if self._origin(actual) == prov.NONEMPTY_SECRET else "credential"
            roles.append((name, role))
        # The child's analysis is a function of the argument roles and, for row
        # arguments, of the state each row is seeded with (model, selector, guards).
        seeds = tuple(sorted(
            (name, repr((self.rows[bound[name].id]["model"], self.rows[bound[name].id]["selector"],
                         self.rows[bound[name].id]["guards"], self.rows[bound[name].id].get("facts"),
                         self.rows[bound[name].id].get("assumed_from"),
                         self.rows[bound[name].id]["line"])))
            for name, role in roles if role.startswith(("row:", "cred-row:"))))
        # A complete shallow summary may still exceed a deeper caller's remaining budget.
        services = {name: binding for name, actual in bound.items()
                    if (binding := self._initialized_service(actual))}
        cfg = self._config_index()
        receivers = {name: typ for name, actual in bound.items()
                     if (typ := cfg.receiver(self._pctx(), actual, self._config_excluded(), self.config_receivers))}
        cache_key = (qualified, tuple(sorted(receivers.items())), tuple(sorted(roles)), skip_first, seeds, self.principal_chain,
                     tuple(sorted(services.items())))
        caches = (self.index.summary_cache, self.index.depth_truncated_summary_cache,
                  self.index.cycle_truncated_summary_cache)
        analysis = self._cached_analysis(cache_key, *caches)

        if analysis is None:
            child = _FunctionAnalyzer(
                ref.node, self.models, self.summaries, ref.file, "HELPER", qualified,
                index=self.index, module=ref.module, policy=self.policy,
                depth=self.depth + 1, call_stack=self.call_stack | {qualified}, helper_mode=True,
                analyze_dependencies=False,
            )
            child.principal_chain = self.principal_chain
            child.bound_services = services
            child.config_receivers = receivers
            child.owner_class = ref.owner_class
            if ref.owner_class:
                child.db_vars.update({"self.session", "self.db"})
            child._signature()
            seeded_guards = {}
            for name, role in roles:
                if role == "db":
                    child.db_vars.add(name)
                    child.ep.params.pop(name, None)
                elif role in ("credential", "nonempty-credential"):
                    child.origins[name] = prov.NONEMPTY_SECRET if role == "nonempty-credential" else prov.SECRET
                elif role == "verified-credential":
                    child.origins[name] = prov.CRED
                elif role == "principal":
                    child.principal = name
                    child.ep.principal_binding = name
                    child.ep.principal_via = "external"
                    child.ep.params.pop(name, None)
                elif role.startswith("model:"):
                    child.model_aliases[name] = role.split(":", 1)[1]
                    child.ep.params.pop(name, None)
                elif role.startswith("column:"):
                    model, _, attr = role.split(":", 1)[1].partition(".")
                    child.column_aliases[name] = (model, attr)
                    child.ep.params.pop(name, None)
                elif role.startswith(("row:", "cred-row:")):
                    actual = bound[name]
                    source = self.rows[actual.id]
                    child.rows[name] = copy.deepcopy(source)
                    child.rows[name]["facts"] = []
                    child.rows[name]["effect"] = None
                    child.rows[name]["effect_id"] = None
                    child.rows[name]["read_emitted"] = True
                    if role.startswith("cred-row:"):
                        child.origins[name] = prov.CRED
                    child.ep.params.pop(name, None)
                    seeded_guards[name] = copy.deepcopy(source.get("guards", []))
            child._analyze_body()
            row_guards = {}
            # A postcondition on a replacement row cannot constrain a caller argument.
            if seeded_guards:
                for name in self._stored_names(ref.node):
                    seeded_guards.pop(name, None)
            for name, original in seeded_guards.items():
                if name not in child.rows:
                    continue
                added = [guard for guard in child.rows[name].get("guards", []) if guard not in original]
                if added:
                    row_guards[name] = added
            analysis = _HelperAnalysis(
                child.ep.effects, child.ep.opaque, child.ep.unmodeled_checks, child.returned_row,
                row_guards, dict(child.ep.assumptions),
                child.returned_query, frozenset(child.returned_models), child.ep.uses_assumed_guard,
                child.returned_origin, frozenset(child.visited_functions), child.hit_depth_limit,
                child.hit_cycle, frozenset(child.cycle_cut_targets), child.max_checked_depth - self.depth,
            )
            analysis.resource_facts = child.resource_facts if not child.syntax.has_yield else {}
            analysis.world_pruned = tuple(child.ep.world_pruned)
            analysis.boundary_records = child.ep.boundary_records
            analysis.auth_blockers = frozenset(child.ep.auth_blockers)
            analysis.facts = child.facts
            analysis.row_facts = {n: child.rows[n]["facts"] for n in seeded_guards
                                  if n in child.rows and child.rows[n].get("facts")}
            if child.depth_extended:
                analysis.assumptions.setdefault(
                    "depth:principal-chain",
                    f"helpers below a principal dependency analyzed beyond depth {MAX_HELPER_DEPTH} "
                    f"(up to {MAX_HELPER_DEPTH + PRINCIPAL_CHAIN_EXTRA_DEPTH})")
            self._cache_analysis(analysis, cache_key, *caches)
        self._inherit_limits(analysis)
        self.visited_functions.update(analysis.visited_functions)
        return analysis, bound

    def _site_read_scope(self, call):
        """Conditional fact for reads inside this call. Caller parameters name the
        authorized object independently of the rows the callee actually selects."""
        if self.depth or self.policy is None or self.principal_rebound:
            return None
        entry = self._claim(call, "read_scope")
        if entry is None or entry.fingerprint["sha256"] != entry.target_sha256:
            return None
        claim = entry.claim
        obj = claim["object_param"]
        if claim["principal"] != self.principal or obj not in self.ep.params:
            return None
        ctx = self._pctx()
        for name in (obj, self.principal):
            if [kind for kind, _ in ctx.bindings.get(name, [])] != ["param"]:
                return None
        return entry

    def _append_summary_effect(self, effect, referenced):
        effect._analysis_id = self._next_effect_id
        self._next_effect_id += 1
        if not referenced:
            # Only compare with other unreferenced copies. A later row guard
            # may strengthen any referenced read independently.
            key = _effect_key(effect, effect.helper_site)
            if key in self._merged_effect_keys:
                return
            self._merged_effect_keys.add(key)
        self.ep.effects.append(effect)

    def _merge_summary_notes(self, opaques, checks, line, symbol, site, source_file, prefix=()):
        for opaque in opaques:
            key = (*_opaque_key(opaque, site)[:-1], prefix + opaque.dep_chain)
            if key not in self._opaque_keys:
                self._opaque_keys.add(key)
                self.ep.opaque.append(air.Opaque(
                    opaque.call, opaque.reason, line, opaque.may_block, opaque.may_have_effects,
                    opaque.target, opaque.origin, (*opaque.via, symbol) if symbol else opaque.via, site,
                    prefix + opaque.dep_chain))
        for check in checks:
            key = (*_check_key(check, site, source_file)[:-1], prefix + check.dep_chain)
            if key not in self._merged_check_keys:
                self._merged_check_keys.add(key)
                self.ep.unmodeled_checks.append(air.UnmodeledCheck(
                    check.expression, line, check.origin or f"{source_file}:{check.line}", site,
                    check.oracle_target, prefix + check.dep_chain))

    def _instantiate_facts(self, facts, bound):
        for fact in facts:
            # Dropping an unresolved conjunct would weaken the antecedent.
            when = self._substitute_pred(fact.when, bound, unknown=None)
            if when is None:
                continue
            then = self._substitute_pred(fact.then, bound)
            if then is not True:
                yield air.Fact(when, then)

    def _apply_helper_analysis(self, analysis, bound, var, line, symbol, call, source_file,
                               *, propagate_guards=False):
        site = self._call_site(call)
        self.ep.helper_sites.add(site)
        effect_by_child_id = {}
        scope = self._site_read_scope(call) if analysis.effects else None
        referenced = _returned_ids(analysis.returned_row, analysis.returned_origin)
        for effect in analysis.effects:
            child_id = getattr(effect, "_analysis_id", None)
            copied = copy.deepcopy(effect)
            copied.facts = [*self.facts, *self.resource_facts.get(copied.resource, ()),
                            *self._instantiate_facts(copied.facts, bound)]
            if copied.kind != "read":
                self.resource_facts.pop(copied.resource, None)
            copied.selector = self._substitute_pred(copied.selector, bound)
            copied.guards = [
                *self.global_guards,
                *(self._substitute_pred(g, bound) for g in copied.guards),
            ]
            key_origin = self._resolve_key(getattr(effect, "_key_origin", None), bound)
            copied._key_origin = prov.CRED if self.server_secret_verified and key_origin == prov.CONFIG else key_origin
            self._register_config_params([copied.selector, *copied.guards])
            if scope and copied.kind == "read":
                copied.guards.append(air.member(scope.claim["relation"], air.principal(self.policy.id_attr),
                                                air.param(scope.claim["object_param"])))
                self._assume_entry(scope)
                copied.assumed_from = copied.assumed_from or scope.key
            copied.assumed_from = copied.assumed_from or self.global_assumed_from
            copied.line = line
            copied.helper_site = site
            self._append_summary_effect(copied, child_id in referenced)
            if child_id is not None:
                effect_by_child_id[child_id] = copied
        self._merge_summary_notes(analysis.opaque, analysis.unmodeled_checks, line, symbol, site, source_file)
        self.ep.uses_assumed_guard |= analysis.uses_assumed_guard
        self.ep.world_pruned.extend(site for site in analysis.world_pruned if site not in self.ep.world_pruned)
        self.ep.boundary_records.update(analysis.boundary_records)
        self.ep.auth_blockers.update(analysis.auth_blockers)
        for key, reason in analysis.assumptions.items():
            self._assume(key, reason)  # whatever the helper's model assumed, the caller assumes

        if propagate_guards:
            for resource, facts in analysis.resource_facts.items():
                active = self.resource_facts.setdefault(resource, [])
                for fact in self._instantiate_facts(facts, bound):
                    if fact not in active:
                        active.append(fact)
            self.facts.extend(air.Fact(f.when, self._substitute_pred(f.then, bound)) for f in analysis.facts)
            for name, facts in analysis.row_facts.items():
                actual = bound.get(name)
                if isinstance(actual, ast.Name) and actual.id in self.rows:
                    self.rows[actual.id].setdefault("facts", []).extend(
                        air.Fact(f.when, self._substitute_pred(f.then, bound)) for f in facts)

        for param_name, guards in (analysis.row_guards.items() if propagate_guards else ()):
            actual = bound.get(param_name)
            if not isinstance(actual, ast.Name) or actual.id not in self.rows:
                continue
            row = self.rows[actual.id]
            for guard in guards:
                instantiated = self._substitute_pred(guard, bound)
                if instantiated is not True:
                    row["guards"].append(instantiated)
                    self._inlined_guard_calls.add(id(call))

        if var != "_ret":
            mapped = self._map_origin(analysis.returned_origin, bound, effect_by_child_id)
            if mapped is not None:
                self.origins[var] = mapped
        if analysis.returned_row is not None and var != "_ret":
            row = copy.deepcopy(analysis.returned_row)
            row["facts"] = [air.Fact(f.when, self._substitute_pred(f.then, bound)) for f in row.get("facts", [])]
            row["selector"] = self._substitute_pred(row["selector"], bound)
            row["guards"] = [
                *self.global_guards,
                *(self._substitute_pred(g, bound) for g in row["guards"]),
            ]
            row["assumed_from"] = row.get("assumed_from") or self.global_assumed_from
            row["line"] = line
            row["read_emitted"] = True
            row["effect"] = effect_by_child_id.get(row.get("effect_id"))
            row["effect_id"] = getattr(row["effect"], "_analysis_id", None)
            if scope and row["effect"] is not None and row["effect"].kind == "read":
                # The site's read scope already constrains that read; keep it when the
                # row's guards are synced back onto its effect.
                row["guards"].append(air.member(scope.claim["relation"], air.principal(self.policy.id_attr),
                                                air.param(scope.claim["object_param"])))
            self.rows[var] = row

    def _dependency_declaration(self, dep_name, qualified, ref) -> str | None:
        """The ignore_calls entry that may suppress dependency `dep_name`, or None.

        Same rules as a call (Purity.declaration_for): bound by spelling or resolved
        identity, a bare leaf only when the dependency's source is unreadable (2b);
        refuted when its visible body reads or writes the database (2c); refused when
        FastAPI hands it a database handle, i.e. it declares a db/session parameter
        (2a) -- then it is analyzed like any other dependency."""
        names = self.policy.ignored_calls if self.policy else set()
        if not names:
            return None
        leaf = dep_name.split(".")[-1]
        if dep_name in names:
            key = dep_name
        elif qualified in names:
            key = qualified
        elif leaf in names and ref is None:
            key = leaf
        else:
            return None
        if ref is None:
            return key  # unreadable: the declaration is the only knowledge we have
        if self.index.function_may_touch_db(ref):
            return None
        args = [*ref.node.args.posonlyargs, *ref.node.args.args, *ref.node.args.kwonlyargs]
        defaults = [None] * (len(ref.node.args.posonlyargs) + len(ref.node.args.args)
                             - len(ref.node.args.defaults)) + list(ref.node.args.defaults) \
            + list(ref.node.args.kw_defaults)
        for arg, default in zip(args, defaults):
            ann = (_annotation_dotted(arg.annotation) or "").lower()
            dep = (self._depends_target(default) or self._depends_target(arg.annotation)
                   or self.index.annotation_dependency(ref.module, arg.annotation) or "")
            low = dep.split(".")[-1].lower()
            if arg.arg in {"db", "session"} or "session" in ann or "db" in low or "session" in low:
                return None
        return key

    def _analyze_dependency(self, var, dep_name, dep_module=None, as_principal=False):
        """Model a `Depends(get_x)` parameter: its body's row read and the ownership
        guards it enforces, mapped onto the endpoint variable `var`. If the dependency
        loads a resource we cannot see into, mark it opaque (UNKNOWN), never silent.

        Declared principal providers are trusted for opaque authentication internals.
        Inspect their visible operations nevertheless: a provider can also fetch an
        object named by the request or write an audit record."""
        if self.index is None:
            return
        line = self.fn.lineno
        arg_type = self.var_types.get(var)
        typed_resource = bool(arg_type and arg_type in self.models)
        # Exact import resolution only: a dependency must never be matched to a
        # same-named method somewhere else in the repository.
        qualified_dep = self.index.resolve_name(dep_module or self.module, dep_name)
        ref = self.index.functions.get(qualified_dep)
        if ref is not None and ref.owner_class is not None:
            ref = None
        if ref is None:
            implementation = self._callable_dependency(dep_module or self.module, dep_name)
            if implementation and implementation[0] == "ext":
                self._opaque(f"{dep_name}(...)", "security_scheme", line, effects=False)
                return
            if implementation:
                ref = self.index.functions.get(implementation[1])
        trusted = bool(as_principal and self.policy and
                       dep_name.split(".")[-1] in self.policy.principal_dependencies)
        def unavailable(reason):
            chain = (qualified_dep,) if self.index.auth_boundary != "off" else ()
            if as_principal and chain:
                boundary = self.index.auth_boundaries.setdefault(qualified_dep, air.AuthBoundary(
                    qualified_dep, chain, "OPAQUE", [reason], internal_opaques=1))
                self.ep.boundary_records[qualified_dep] = boundary
            return chain

        declared = self._dependency_declaration(dep_name, qualified_dep, ref)
        if declared and not (as_principal and self.index.auth_boundary == "isolate"):
            self._assume(f"ignore:{declared}", f"dependency {declared} is declared data-irrelevant in the "
                                               f"policy (adapter.ignore_calls); its body was not analyzed")
            return  # explicitly declared data-irrelevant in the policy
        if ref is None:
            chain = unavailable("dependency source unavailable")
            if trusted and self.index.auth_boundary != "isolate":
                return  # the explicit principal contract covers an external provider
            # FastAPI runs this code before the handler.  If we cannot read it we
            # cannot rule out object access, whatever the parameter is typed as.
            self._opaque(f"{dep_name}(...)",
                         "principal_dependency_unverified" if as_principal
                         else "dependency_source_unavailable", line, dep_chain=chain)
            return
        qualified = ".".join(x for x in (ref.module, ref.owner_class, ref.node.name) if x)
        if not self.index.purity._decorators_ok(ref.module, ref.node, ref.owner_class):
            self._opaque(f"{qualified}(...)", "decorated_helper", line, dep_chain=unavailable("decorated helper"))
            return
        if self._cut_call(qualified):
            self._opaque(f"{qualified}(...)", "recursion_or_depth_limit", line, dep_chain=unavailable("incomplete dependency closure"))
            return
        # A dependency's own sub-dependencies run too, and they are parameters, not calls
        # in its body: the effect-freedom proof of the body says nothing about them.
        dep_args = [*ref.node.args.posonlyargs, *ref.node.args.args, *ref.node.args.kwonlyargs]
        dep_defaults = [*ref.node.args.defaults, *ref.node.args.kw_defaults]
        has_subdependencies = any(
            self._depends_target(node) is not None
            or self.index.annotation_dependency(ref.module, node) is not None
            for node in [*dep_defaults, *(a.annotation for a in dep_args)] if node is not None)
        if (not as_principal or self.index.auth_boundary == "off") and (as_principal or not typed_resource) and not has_subdependencies:
            free, deps = self.index.purity.function_free_deps(ref.module, ref.node, ref.owner_class)
            if free and not (self.principal_chain and self.index.auth_boundary != "off"):
                self._assume_declared(deps)
                self._note_pure_cycle(ref, line)
                return  # unable to touch the database (given `deps`, if any)

        dep_key = (qualified, as_principal, typed_resource, self.principal_chain, trusted)
        caches = (self.index.dep_cache, self.index.depth_truncated_dep_cache,
                  self.index.cycle_truncated_dep_cache)
        dep = self._cached_analysis(dep_key, *caches)
        if dep is None:
            dep = self._dependency_summary(ref, qualified, as_principal, trusted)
            self._cache_analysis(dep, dep_key, *caches)
        self._inherit_limits(dep)
        self.visited_functions.update(dep.visited_functions)
        if dep.depth_extended:
            self._assume("depth:principal-chain",
                         f"helpers below a principal dependency analyzed beyond depth {MAX_HELPER_DEPTH} "
                         f"(up to {MAX_HELPER_DEPTH + PRINCIPAL_CHAIN_EXTRA_DEPTH})")

        bind_row = True
        if as_principal:
            bind_row = False
            # Work the child's own principal dependency did (authenticating the caller)
            # is not access the child performs on the caller's behalf.
            own_effects = [e for e in dep.effects
                           if getattr(e, "_analysis_id", None) not in dep.principal_effect_ids
                           and getattr(e, "_analysis_id", None) not in dep.principal_dep_effect_ids]
            if not trusted and own_effects and dep.has_principal:
                # Beyond fetching its own caller it touches data on that caller's
                # behalf: this is a resource loader, not the caller.
                bind_row = True

        if as_principal and self.index.auth_boundary != "off":
            from .auth_boundary import build
            if id(dep) not in self.index.boundary_cache:
                self.index.boundary_cache[id(dep)] = build(self, ref, qualified, dep, trusted)
            boundary = self.index.boundary_cache[id(dep)]
            self.ep.boundary_records.update(dep.boundary_records)
            self.ep.boundary_records[qualified] = boundary
            self.index.auth_boundaries[qualified] = boundary
            if self.index.auth_boundary == "isolate":
                conditions_met = all(self.index.world.get(k) == v for k, v in boundary.config_conditions)
                if boundary.status in {"ISOLATED", "CONDITIONAL", "OPTIONAL"} and conditions_met:
                    self.ep.assumptions.update(dep.assumptions)
                    prefix = "auth-boundary" if trusted else "auth-boundary-inferred"
                    self._assume(f"{prefix}:{qualified}", f"authentication by {qualified} is isolated")
                    self.ep.world_pruned.extend(dep.world_pruned)
                    for flag, value in boundary.config_conditions:
                        self._assume(f"config-world:{flag}={value}", f"authentication by {qualified} requires {flag}={value}")
                        if not any((k, v) == (flag, value) for k, v, _ in dep.world_pruned):
                            self.ep.world_pruned.append((flag, value, f"{ref.file}:{ref.node.lineno}"))
                    self.ep.auth_blockers.update(dep.auth_blockers)
                    if boundary.status == "OPTIONAL":
                        self.ep.auth_blockers.add(f"auth-boundary-optional:{qualified}")
                    if self.principal == var:
                        self.facts.extend(dep.roles)
                    return
                if boundary.status == "WEAK":
                    for flag, required in boundary.config_conditions:
                        if self.index.world.get(flag) in {None, required}:
                            continue
                        key = f"auth-boundary-weak:{qualified}:{flag}={self.index.world.get(flag)}"
                        self.ep.auth_blockers.add(key)
                        self._assume(key, "deployment permits a credentialless principal")
                elif self.principal == var:
                    self.ep.auth_blockers.add(f"auth-boundary-{boundary.status.lower()}:{qualified}")

        if as_principal and bind_row and self.principal == var:
            self.principal = None
            self.ep.principal_binding = None
            self.ep.principal_via = "none"
        returned = dep.returned_row
        id_map = {}
        referenced = (_returned_ids(returned, dep.returned_origin)
                      | dep.principal_effect_ids | dep.principal_dep_effect_ids)
        for effect in dep.effects:
            child_id = getattr(effect, "_analysis_id", None)
            copied = copy.deepcopy(effect)
            copied.facts = [*self.facts, *self.resource_facts.get(copied.resource, ()), *copied.facts]
            if copied.kind != "read":
                self.resource_facts.pop(copied.resource, None)
            copied.guards = [*self.global_guards, *copied.guards]
            copied.assumed_from = copied.assumed_from or self.global_assumed_from
            copied.line = line
            copied.helper_site = None
            if self.index.auth_boundary != "off":
                copied.dep_chain = (qualified, *effect.dep_chain)
            self._append_summary_effect(copied, as_principal or child_id in referenced)
            if as_principal:
                self._principal_dep_effect_ids.add(copied._analysis_id)
            if child_id is not None:
                id_map[child_id] = copied
        # Only an explicit policy declaration supplies the trust boundary for
        # unresolved authentication internals. Keep all independently modeled
        # operations above, even those that use a request parameter inside auth.
        # A provider with other inputs may pass an attacker-chosen object to an
        # opaque call. Even an explicit principal contract cannot scope that read.
        trusted_internals = trusted and dep.header_only and self.index.auth_boundary != "isolate"
        if trusted_internals and dep.opaque:
            self._assume(f"ignore:principal-internals:{qualified}",
                         f"policy trusts opaque authentication internals of {qualified}")
        self._merge_summary_notes(() if trusted_internals else dep.opaque, dep.unmodeled_checks,
                                  line, qualified, None, ref.file,
                                  prefix=(qualified,) if self.index.auth_boundary != "off" else ())
        self.ep.uses_assumed_guard |= dep.uses_assumed_guard
        self.ep.world_pruned.extend(site for site in dep.world_pruned if site not in self.ep.world_pruned)
        self.ep.boundary_records.update(dep.boundary_records)
        self.ep.auth_blockers.update(dep.auth_blockers)
        for key, reason in dep.assumptions.items():
            self._assume(key, reason)

        id_attr = self.policy.id_attr if self.policy else "id"
        identity = air.eq(air.fld(id_attr), air.principal(id_attr))
        if as_principal and not bind_row:
            if self.principal != var:
                return
            candidates = set()
            own_read = id_map.get(returned["effect_id"]) if returned else None
            # A merged returned row keeps only one path's effect id; unless the
            # path-sensitive origin agrees that this single read is what every path
            # returns, that id says nothing about the other paths.
            single = (returned is not None and dep.returned_origin is not None
                      and dep.returned_origin[0] == "caller"
                      and dep.returned_origin[1] == frozenset({returned["effect_id"]}))
            if own_read is not None and own_read.kind == "read" and single:
                if dep.lookup_identity:
                    candidates.add(returned["effect_id"])
                    if not trusted:
                        own_read.assumed_from = f"principal dependency {dep_name} (matched by name)"
                        self._assume(f"principal-identity:{dep_name}",
                                     f"{dep_name} matched by name and assumed to return the caller")

            # A wrapper may reject the authenticated user (e.g. if inactive)
            # before forwarding it. Every successful return must forward that
            # same binding for its identity to reach the endpoint.
            if dep.forwards_principal:
                candidates.update(dep.principal_effect_ids)
            candidates.update(self._caller_return_candidates(dep, dep_name, id_map))
            for child_id in candidates:
                copied = id_map[child_id]
                self._principal_effect_ids.add(copied._analysis_id)
                if any(k.startswith("principal-cred-compare:") for k in dep.assumptions):
                    copied.uses_assumed_guard = True
                if not self.helper_mode:
                    copied.guards.append(identity)
            return

        # A resource loader has its own authentication dependency. Its caller
        # binding scopes that dependency's read even though the loader returns
        # a resource row; the resource read still needs its own ownership check.
        for child_id in dep.principal_effect_ids:
            id_map[child_id].guards.append(identity)
        if returned is not None:
            # Bind the returned row to ITS OWN read effect (via the child effect id),
            # not merely the first read of that model, or an unguarded sibling read of
            # the same model would be overwritten with the guarded selector -> false SAFE.
            copied_read = id_map.get(returned.get("effect_id"))
            row = copy.deepcopy(returned)
            row["guards"] = [*self.global_guards, *row.get("guards", [])]
            row["line"] = line
            row["read_emitted"] = True
            row["effect"] = copied_read
            row["effect_id"] = getattr(copied_read, "_analysis_id", None)
            self.rows[var] = row

    def _caller_return_candidates(self, dep, dep_name, id_map) -> set:
        """Path-sensitive caller identity of a principal dependency: every non-None,
        non-raising return path of `child` hands back either a row read by a credential-
        or configuration-keyed lookup (key never a request parameter), a DTO copy of one,
        or the principal the child was itself given.  Then those reads, and the
        child's own principal reads when it forwards its principal, fetched the caller."""
        eids = set()
        exclusions = []
        for origin, pins in prov.return_paths(dep.returned_origin):
            ids = set()
            if prov.is_caller(origin):
                ids.update(origin[1])
                if origin[2]:
                    ids.update(dep.principal_effect_ids)
            if ids and all(i in id_map and id_map[i].kind == "read" and
                           getattr(id_map[i], "_key_origin", None) in (prov.CRED, prov.CONFIG)
                           for i in ids):
                eids.update(ids)
                continue
            if not pins:
                return set()
            exclude = air.or_(*(air.eq(air.config(k), air.const(not v)) for k, v in sorted(pins)))
            if exclude not in exclusions:
                exclusions.append(exclude)
        if len({id_map[i].resource for i in eids}) > 1:
            return set()
        if exclusions and eids:
            if not self.helper_mode:
                when = air.and_(*exclusions)
                attr = self.policy.id_attr if self.policy else "id"
                identity = air.eq(air.fld(attr), air.principal(attr))
                for i in eids:
                    id_map[i].facts.append(air.Fact(when, identity))
                self._assume(f"principal-return-conditional:{dep_name}",
                             f"{dep_name} returns the caller under the verified configuration condition")
            return set()
        if eids:
            self._assume(f"principal-return:{dep_name}",
                         f"every successful return of {dep_name} hands back a row fetched by a "
                         f"credential- or configuration-keyed lookup (or the principal it was given); "
                         f"those reads are taken to fetch the caller")
        return eids

    def _dependency_summary(self, ref, qualified, as_principal, trusted):
        child = _FunctionAnalyzer(
            ref.node, self.models, self.summaries, ref.file, "DEPENDENCY", qualified,
            index=self.index, module=ref.module, policy=self.policy,
            depth=self.depth + 1, call_stack=self.call_stack | {qualified}, helper_mode=True,
        )
        child.principal_chain = self.principal_chain or as_principal
        child.owner_class = ref.owner_class
        if ref.owner_class:
            child.db_vars.update({"self.session", "self.db"})
        child._signature()
        child._analyze_body()
        returned = child.returned_row
        lookup_identity = False
        returns = [node for node in ast.walk(ref.node) if isinstance(node, ast.Return)]
        if as_principal and returned:
            read = next((e for e in child.ep.effects if e._analysis_id == returned.get("effect_id")), None)
            if read is not None and read.kind == "read":
                lookup_identity = (
                    getattr(read, "_credential_lookup_fn", None) == id(ref.node)
                    and child._returns_lookup_immediately(returned)
                    or child._assumes_returned_identity(read.selector, self.policy.id_attr if self.policy else "id",
                                                        trusted, getattr(read, "_key_origin", None)))
        from .auth_boundary import role_facts
        nested = child.ep.boundary_records
        forwarded = any(nested.get(self.index.resolve_name(mod, name)) and
                        nested[self.index.resolve_name(mod, name)].status in {"ISOLATED", "CONDITIONAL", "OPTIONAL"}
                        for var, name, mod in child.principal_dependencies if child.principal == var)
        annotation = ref.node.returns
        if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
            try:
                annotation = ast.parse(annotation.value, mode="eval").body
            except SyntaxError:
                annotation = None
        optional = child.implicit_none or child._none_returns or annotation and any(
            isinstance(n, ast.Constant) and n.value is None or isinstance(n, ast.Name) and n.id == "Optional"
            or isinstance(n, ast.Attribute) and n.attr == "Optional" for n in ast.walk(annotation))
        dep = _DepAnalysis(
            optional=bool(optional), forwarded_verified=forwarded,
            roles=tuple(role_facts(ref.node, child.principal, child)) if forwarded and not child.principal_rebound else (),
            world_pruned=tuple(child.ep.world_pruned), boundary_records=child.ep.boundary_records,
            auth_blockers=frozenset(child.ep.auth_blockers), effects=tuple(child.ep.effects), opaque=tuple(child.ep.opaque),
            unmodeled_checks=tuple(child.ep.unmodeled_checks), assumptions=dict(child.ep.assumptions),
            uses_assumed_guard=child.ep.uses_assumed_guard, returned_row=returned,
            returned_origin=child.returned_origin, principal_effect_ids=frozenset(child._principal_effect_ids),
            principal_dep_effect_ids=frozenset(child._principal_dep_effect_ids),
            has_principal=child.principal is not None,
            forwards_principal=bool(child.principal and not child.principal_rebound and returns
                                    and all(isinstance(r.value, ast.Name) and r.value.id == child.principal
                                            for r in returns)),
            header_only=(all(p.source == "header" for p in child.ep.params.values())
                         and not child.body_vars and not child.dependency_params and not child.principal_dependencies),
            depth_extended=child.depth_extended, lookup_identity=lookup_identity,
            visited_functions=frozenset(child.visited_functions), hit_cycle=child.hit_cycle,
            hit_depth_limit=child.hit_depth_limit, cycle_cut_targets=frozenset(child.cycle_cut_targets),
            required_depth=child.max_checked_depth - self.depth)
        return dep

    def _assumes_returned_identity(self, selector, id_attr, trusted, key_origin=None):
        # A credential equality identifies the principal under the provider
        # contract regardless of the request transport or database primary key.
        if any(selector == air.eq(air.fld(field), air.param(param))
               for field in CREDENTIAL_FIELDS for param in self.credential_params):
            return True
        if trusted:
            return False
        # The name-based assumption needs a known, non-request key: one derived from a
        # credential or from server configuration.  An unresolved key (selector `true`)
        # may be a request parameter the adapter could not express, and absorbing it
        # would hide exactly the IDOR this tool looks for.
        if key_origin not in (prov.CRED, prov.CONFIG):
            return False

        # Keep the pre-existing name-based assumption on the returned row,
        # except when the request selects a resource by its identifier.
        pending = [selector]
        while pending:
            node = pending.pop()
            if isinstance(node, dict):
                terms = node.get("eq", [])
                fields = {term["field"] for term in terms if "field" in term}
                params = {term["param"] for term in terms if "param" in term}
                if params and any(f == id_attr or f.endswith("_id") or f in CREDENTIAL_FIELDS for f in fields):
                    return False
                pending.extend(node.values())
            elif isinstance(node, list):
                pending.extend(node)
        return True

    def _returns_lookup_immediately(self, row):
        # A reassignment, mutation or alternate return between the lookup and
        # the principal binding breaks the identity argument.
        if len(self.returned_rows) != 1 or not isinstance(self.fn.body[-1], ast.Return):
            return False
        last = self.fn.body[-1]
        if row["line"] == last.lineno:
            return not isinstance(last.value, ast.Name)
        if len(self.fn.body) < 2 or not isinstance(last.value, ast.Name):
            return False
        prev = self.fn.body[-2]
        return (isinstance(prev, ast.Assign) and prev.lineno == row["line"] and len(prev.targets) == 1
                and isinstance(prev.targets[0], ast.Name) and prev.targets[0].id == last.value.id)

    def _is_credential_lookup(self, call, effect):
        if not self.credential_params or effect.kind != "read" or not isinstance(call, ast.Call):
            return False
        if (isinstance(call.func, ast.Attribute) and call.func.attr == "get"
                and _dotted(call.func.value) in self.db_vars and len(call.args) == 2 and not call.keywords):
            entity, key_expr = call.args
        elif self._direct_exec_first(call):
            # exec(select(Entity).where(Entity.pk == key)).first() is a single-row
            # read only when the filter targets the real scalar primary key.
            spine = list(self._spine(call))
            if len(spine) != 4:
                return False
            _, execute, where, select = spine
            if (not self._sqlmodel_entity_select(select) or execute.keywords or len(execute.args) != 1
                    or not isinstance(where.func, ast.Attribute) or where.func.attr != "where"
                    or len(where.args) != 1 or where.keywords):
                return False
            predicate = where.args[0]
            if not (isinstance(predicate, ast.Compare) and len(predicate.ops) == 1
                    and isinstance(predicate.ops[0], ast.Eq) and isinstance(predicate.left, ast.Attribute)
                    and self._model_of(predicate.left) == effect.resource):
                return False
            entity, key_expr = select.args[0], predicate.comparators[0]
        else:
            return False
        if not isinstance(key_expr, ast.Name) or key_expr.id not in self.credential_params:
            return False
        key = self.index.purity.scalar_primary_key(self._pctx(), entity)
        return (key in CREDENTIAL_FIELDS and effect.selector ==
                air.eq(air.fld(key), air.param(key_expr.id)))

    # ---------- assumptions file: claims about one call ----------
    def _claim(self, call, kind):
        if self.index is None or not self.index.assumptions:
            return None
        return self.index.purity.assumption_for(self._pctx(), call, kind, self._dangerous_names())

    def _claim_bindings(self, entry, call):
        """formal -> actual argument for the claim's target, or None when the call's
        arguments cannot be matched to formals with certainty."""
        if any(isinstance(a, ast.Starred) for a in call.args) or any(k.arg is None for k in call.keywords):
            return None
        ref, bound_method = self._strict_ref(call)
        if ref is not None:
            return self._bound_arguments(ref.node, call, bound_method)
        bound = {kw.arg: kw.value for kw in call.keywords}
        if call.args:
            if entry.params is None or len(call.args) > len(entry.params):
                return None    # positional arguments of a callee whose formals we do not know
            bound.update(dict(zip(entry.params, call.args)))
        return bound

    def _claim_pred(self, pred, bound, *, resource=None, row=None):
        """Instantiate a claim predicate at this call.  None = some term cannot be bound
        here, in which case the claim does not apply at all (fail closed)."""
        if pred is True or pred is False:
            return pred
        (kind, value), = pred.items()
        if kind in ("and", "or"):
            parts = [self._claim_pred(part, bound, resource=resource, row=row) for part in value]
            if any(part is None for part in parts):
                return None
            return air.and_(*parts) if kind == "and" else air.or_(*parts)
        terms = []
        for term in value:          # eq
            (tkind, tvalue), = term.items()
            if tkind == "field":
                terms.append(_FieldTerm(tvalue, row) if row else air.fld(tvalue))
            elif tkind == "const":
                terms.append(air.const(tvalue))
            elif tkind == "param":
                actual = bound.get(tvalue)
                t = self.term(actual, query_model=resource) if actual is not None else None
                if t is None or "field" in t:
                    return None     # not expressible, or a field of some other row
                terms.append(t)
            else:                   # param_attr: [formal, attribute] -- principal only
                formal, attr = tvalue
                actual = bound.get(formal)
                if not (isinstance(actual, ast.Name) and actual.id == self.principal and not self.principal_rebound):
                    return None     # the helper was not given the caller
                terms.append(air.principal(attr))
        return air.eq(*terms)

    def _apply_effects_claim(self, call, display_name, line) -> bool:
        """`effects:` claim: the listed effects are an exhaustive upper bound of what the
        call touches.  True when the call is thereby fully accounted for."""
        entry = self._claim(call, "effects")
        if entry is None:
            return False
        purity = self.index.purity
        if entry.claim == []:
            # "touches no mapped table": never at a call site that hands it the means to
            # (session, live query, tracked row, model class, callable), never when the
            # in-repo body visibly does.
            if purity.irrelevance_refusal(self._pctx(), call, entry.id, self._dangerous_names()):
                return False
            self._assume_entry(entry)
            return True
        bound = self._claim_bindings(entry, call)
        effects = []
        for item in entry.claim:
            if item["resource"] not in self.models:
                return False        # names a table this scan does not know
            selector = self._claim_pred(item.get("selector", True), bound or {},
                                        resource=item["resource"])
            if selector is None:
                return False        # unbindable: the call stays unmodeled (opaque)
            effects.append((item["kind"], item["resource"], selector))
        for kind, resource, selector in effects:
            self._emit(kind, resource, selector, list(self.global_guards), line)
        self._assume_entry(entry)
        return True

    def _apply_ensures_claim(self, call):
        """`ensures:` claim: on every normal return, GUARD holds for the row passed as
        ON.  Attached to that row only, and only if every formal the guard mentions is
        bound here -- in particular `param_attr` needs the endpoint's principal."""
        entry = self._claim(call, "ensures")
        if entry is None:
            return
        bound = self._claim_bindings(entry, call)
        if bound is None:
            return
        actual = bound.get(entry.claim["row"]["param"])
        row = None
        if isinstance(actual, ast.Name) and actual.id in self.rows:
            row = actual.id
        elif actual is not None:
            source = self.term(actual)       # `flow.user_id`: a field of the tracked row `flow`
            if isinstance(source, _FieldTerm) and source.row in self.rows:
                row = source.row
        if row is None:
            return
        guard = self._claim_pred(entry.claim["guard"], bound, row=row)
        if guard is None or guard is True:
            return
        self.rows[row]["guards"].append(guard)
        self._assume_entry(entry)

    def _strict_ref(self, call, ctx=None):
        """The single repository definition `call` dispatches to, identified by import
        resolution or receiver type (never by method name alone).  None when the callee
        is unidentified or has overriding definitions."""
        if self.index is None:
            return None, False
        purity = self.index.purity
        ctx = self._pctx() if ctx is None else ctx
        targets = purity.dispatch_targets(ctx, call)
        if not targets or len(targets) != 1:
            return None, False
        module, node, owner = targets[0]
        path = self.index.modules[module][0]
        ref = _FunctionRef(module, node, str(path.relative_to(self.index.repo)), owner)
        decorators = {_dotted(d) for d in node.decorator_list}
        bound_method = bool(owner) and "staticmethod" not in decorators and (
            "classmethod" in decorators or not purity.receiver_is_class_object(ctx, call))
        return ref, bound_method

    def _session_lifecycle(self, call) -> bool:
        f = call.func
        return (isinstance(f, ast.Attribute) and _dotted(f.value) in self.db_vars
                and f.attr in {"commit", "flush", "refresh", "rollback", "close", "begin",
                               "begin_nested"})

    @staticmethod
    def _none_test(test, name, op):
        return (isinstance(test, ast.Compare) and len(test.ops) == 1
                and isinstance(test.ops[0], op) and _dotted(test.left) == name
                and isinstance(test.comparators[0], ast.Constant)
                and test.comparators[0].value is None)

    def _nullified_run(self, load, check, denial, stmt):
        """A surviving row satisfies the mismatch check at an adjacent runner.
        Restrict the proof to this call node: no intervening rebind, mutation,
        helper, alternative lookup or DTO conversion can inherit the equality."""
        if self.helper_mode or check.orelse or len(check.body) != 1:
            return
        clear = check.body[0]
        if not (isinstance(clear, ast.Assign) and len(clear.targets) == 1
                and isinstance(clear.targets[0], ast.Name)
                and isinstance(clear.value, ast.Constant) and clear.value.value is None):
            return
        name = clear.targets[0].id
        row = self.rows.get(name)
        if (row is None or row["line"] != load.lineno or not isinstance(load, ast.Assign)
                or name == self.principal or self.principal_rebound):
            return
        value = load.value.value if isinstance(load.value, ast.Await) else load.value
        if not (isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)
                and value.func.attr == "get" and _dotted(value.func.value) in self.db_vars):
            return
        test = check.test
        if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And) and len(test.values) == 2:
            exists, test = test.values
            if not self._none_test(exists, name, ast.IsNot):
                return
        if not (isinstance(test, ast.Compare) and len(test.ops) == 1
                and isinstance(test.ops[0], ast.NotEq) and isinstance(test.left, ast.Attribute)
                and _dotted(test.left.value) == name):
            return
        caller = test.comparators[0]
        if not (isinstance(caller, ast.Attribute) and isinstance(caller.value, ast.Name)
                and caller.value.id == self.principal):
            return
        if not (isinstance(denial, ast.If) and not denial.orelse
                and self._none_test(denial.test, name, ast.Is) and len(denial.body) == 1
                and isinstance(denial.body[0], (ast.Return, ast.Raise))):
            return
        if not isinstance(stmt, (ast.Expr, ast.Return, ast.Assign, ast.AnnAssign)):
            return
        call = stmt.value.value if isinstance(stmt.value, ast.Await) else stmt.value
        if (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                and all(isinstance(arg, (ast.Name, ast.Constant))
                        for arg in [*call.args, *(kw.value for kw in call.keywords)])):
            guard = air.eq(air.fld(test.left.attr), air.principal(caller.attr))
            self.run_bounds[id(call), name] = (row["model"], row["selector"], guard)

    def _run_effect(self, call, line):
        """Named run/execute conventions on an argument with a known load origin.
        Keep analyzing the runner itself for other effects and opacity."""
        verb, _, subject = (_dotted(call.func) or "").split(".")[-1].partition("_")
        if verb not in {"run", "execute"}:
            return
        for arg in [*call.args[:1], *(kw.value for kw in call.keywords)]:
            if not isinstance(arg, ast.Name):
                continue
            for model in sorted(self.run_models.get(arg.id, ())):
                if subject and subject.split("_")[0].lower() != model.lower():
                    continue
                bound = self.run_bounds.get((id(call), arg.id))
                row = self.rows.get(arg.id)
                selector = row["selector"] if row and row["model"] == model else True
                guards = []
                if bound and bound[0] == model:
                    selector, guards = bound[1], [bound[2]]
                self._emit("execute", model, selector, guards, line, row=row if row and row["model"] == model and not bound else None)

    def _callback_call(self, call, line):
        if self.index is None or not call.args:
            return False
        purity, ctx = self.index.purity, self._pctx()
        ident = purity.identity(ctx, call.func)
        mode = None
        if ident in {("ext", "asyncio.to_thread"), ("ext", "functools.partial")}:
            mode = "callback"
        elif ident == ("ext", "asyncio.create_task"):
            mode = "awaitable"
        elif isinstance(call.func, ast.Attribute):
            recv = purity.etype(ctx, call.func.value)
            mode = {("loop", "run_in_executor"): "executor_callback",
                    ("loop", "run_until_complete"): "awaitable",
                    ("loop", "create_task"): "awaitable",
                    ("executor", "submit"): "callback"}.get(
                        (recv[1], call.func.attr)) if recv and recv[0] == "scheduler" else None
        if mode is None:
            return False
        if mode == "awaitable":
            # The ordinary expression walk analyzes the coroutine-producing
            # call. An unrelated awaitable or a custom dispatcher stays opaque.
            arg = call.args[0]
            if isinstance(arg, ast.Name):
                items = ctx.bindings.get(arg.id, [])
                if len(items) == 1 and items[0][0] == "assign":
                    arg = items[0][1][0]
            if not isinstance(arg, ast.Call) or not purity._kw_guard(ctx, call):
                return False
            ref, _ = self._strict_ref(arg)
            return ref is not None and isinstance(ref.node, ast.AsyncFunctionDef)
        pos = int(mode == "executor_callback")
        if len(call.args) <= pos:
            return False
        if pos and not (isinstance(call.args[0], ast.Constant) and call.args[0].value is None):
            if purity.etype(ctx, call.args[0]) != ("scheduler", "executor"):
                return False
        callback = ast.copy_location(ast.Call(func=call.args[pos], args=call.args[pos + 1:],
                                              keywords=call.keywords), call)
        ref, method = self._strict_ref(callback)
        if ref is None or not purity._decorators_ok(ref.module, ref.node, ref.owner_class):
            return False
        # partial construction conservatively includes eventual invocation.
        # Scheduled callbacks never establish caller continuation guards.
        self._analyze_repo_helper(ref, "_ret", callback, line, method, propagate_guards=False)
        return True

    def _registry_call(self, call, line, var="_ret"):
        if self.index is None or not (self.index.registry.maps or self.index.registry.bindings):
            return False
        registry, purity, ctx = self.index.registry, self.index.purity, self._pctx()
        result = registry.lookup(ctx, call)
        dispatch = False
        if result is None and isinstance(call.func, ast.Attribute):
            result = registry.receiver(ctx, call.func.value)
            dispatch = True
        if result is None:
            return False
        key, classes, binding, simple, init = result
        if not (binding and init):
            init = None
        if not dispatch and not simple and init is None:
            return False  # preserve initialization effects in a complex locator body
        targets = {}
        for cls in classes:
            if simple:
                ok, deps = purity._scoped(lambda: purity.class_ctor_free(cls))
                if not ok or not registry._ordinary_construction(cls):
                    return False
                self._assume_declared(deps)
            if dispatch:
                defs = purity._method_defs(cls, call.func.attr, exact=bool(binding))
                if not defs:
                    return False
                for module, node, owner in defs:
                    if node.decorator_list:
                        return False
                    q = f"{module}.{owner}.{node.name}"
                    targets[q] = self.index.functions[q]
        label = f"registry:{key} -> {{{', '.join(classes)}}}"
        if binding:
            if dispatch and not simple and isinstance(call.func.value, ast.Call):
                if init is None:
                    self._expr_effects(call.func.value, line)
                else:
                    # Only the locator chain is discharged; its arguments still run.
                    receiver = call.func.value
                    for value in [*receiver.args, *(kw.value for kw in receiver.keywords)]:
                        if isinstance(value, (ast.Call, ast.Await)):
                            self._expr_effects(value, line)
            self._assume(*binding)
            if init is not None:
                # binding-init: startup stored this instance in the map the locator
                # returns from, so at request time the chain below is a map lookup.
                # Its factory registration, lazy creation and service initialization
                # are startup effects and are deliberately not attributed to this
                # request.  The `binding:` premise above keeps the verdict assumed.
                self._assume_declared(init.deps)
                chain = " -> ".join((*init.chain, init.locator))
                self._assume(f"binding-init:{key}",
                             f"startup snapshot observed {classes[0]} already initialized under "
                             f"{key!r} in the map {init.locator} returns from; {chain} is modeled "
                             f"as returning that instance, with registration and creation "
                             f"treated as startup effects")
                for note in init.pruned:
                    self._assume_note(f"binding-init:{key}", note)
        else:
            self._assume(label, "Static service registry bindings: " + label)
        for ref in targets.values():
            # Alternatives all contribute effects. No candidate-specific return
            # binding or successful authorization check holds across the union;
            # a single dispatch target's returned row is that call's result.
            self._analyze_repo_helper(ref, var if len(targets) == 1 else "_ret", call, line, True,
                                      propagate_guards=False)
        return True

    def _config_guard_helper(self, ref):
        """A void helper may enforce a deployment-dependent guard without touching the database."""
        cache = self.index.config_guard_helpers
        if ref.node not in cache:
            cfg = self._config_index()
            ctx = self.index.purity.ctx_for(ref.module, ref.node, ref.owner_class)
            nodes = list(ast.walk(ref.node)) if cfg.settings or cfg.module_flags else []
            cache[ref.node] = (any(isinstance(n, ast.Raise) for n in nodes)
                               and any(isinstance(n, (ast.Name, ast.Attribute)) and cfg.field_name(ctx, n, ())
                                       for n in nodes))
        return cache[ref.node]

    def _helper(self, var, call, line, *, statement=False):
        """Classify one call that is not a recognised query.  Every exit either models
        the call, proves it effect-free, or records an effect-capable opaque."""
        self._visited.add(id(call))
        if self.principal_chain:
            from .auth_boundary import request_credential
            if request_credential(self._pctx(), self.index.purity, call):
                return
        name = _dotted(call.func)
        self._run_effect(call, line)
        display_name = name or ast.unparse(call.func)[:80]
        for value in [*call.args, *(kw.value for kw in call.keywords)]:
            if isinstance(value, (ast.Call, ast.Await)):
                self._expr_effects(value, line)
        if self._registry_call(call, line, var) or self._callback_call(call, line):
            return
        declared, refused = self._declaration(call)
        if declared and not refused:
            self._assume(f"ignore:{declared}", f"call {declared} is declared data-irrelevant in the "
                                               f"policy (adapter.ignore_calls); it was not analyzed")
            return  # explicit, user-declared: data-irrelevant, and recorded as an assumption
        if self._apply_effects_claim(call, display_name, line):
            return
        self._apply_ensures_claim(call)   # a guard fact only; the call is still classified
        # A refused declaration (handed a db handle/row/query/callable, or refuted by the
        # callee's visible body) contributes nothing: classify the call as undeclared.
        if self._session_lifecycle(call):
            return  # transaction control on the session itself: no row is selected
        # Bare statements retain the legacy normal-return contract. Evaluating
        # a boolean expression, including a nested one, grants nothing by itself.
        if statement and self._trusted_helper(name, call):
            return
        if id(call) in self.access_calls:
            return
        if name in self.summaries:
            s = self.summaries[name]
            bound = {}
            for i, a in enumerate(call.args):
                if i < len(s.args):
                    bound[s.args[i]] = a
            for kw in call.keywords:
                bound[kw.arg] = kw.value
            sel = instantiate(
                s.selector,
                lambda n: self.term(bound[n], query_model=s.resource) if n in bound else None)
            if sel is None:
                self._opaque(f"{name}(...)", "unsupported_pattern", line)
                return
            label = None if s.reviewed else name
            if not s.reviewed:
                self._assume(f"summary:{name}",
                             f"helper {name} is modeled by a committed summary that has not been reviewed")
            if s.kind == "read":
                self.rows[var] = {"model": s.resource, "selector": sel,
                                  "guards": list(self.global_guards), "line": line,
                                  "assumed_from": label, "read_emitted": False,
                                  "effect": None, "effect_id": None}
            else:
                self._emit(s.kind, s.resource, sel, list(self.global_guards), line, label)
            return
        contains_query = any(
            isinstance(node, ast.Call)
            and ((_dotted(node.func) or "").split(".")[-1] in {"select", "query", "where", "filter"})
            for node in ast.walk(call)
        )
        query_names = {
            node.id for node in ast.walk(call)
            if isinstance(node, ast.Name) and node.id in (self.queries | self.query_results)
        }
        free = self._free(call)
        if (contains_query or query_names) and not free:
            self._opaque(f"{display_name}(...)", "dynamic_query_helper", line, node=call)
            return
        ref, bound_method = self._strict_ref(call)
        row_arg = any(
            isinstance(n, ast.Name) and n.id in self.rows
            for value in [*call.args, *(kw.value for kw in call.keywords)]
            for n in ast.walk(value)
        )
        inspect_auth = self.principal_chain and self.index.auth_boundary != "off"
        if ref is not None and (inspect_auth or row_arg or not free or statement and self._config_guard_helper(ref)):
            if not self.index.purity._decorators_ok(ref.module, ref.node, ref.owner_class):
                # A wrapper we cannot read may add effects, swallow the helper's
                # denials, or not run the body at all: do not model the body as if it
                # were what the call does.
                self._opaque(f"{display_name}(...)", "decorated_helper", line, node=call)
                return
            # Inline the identified helper.  The child analyzer is total itself, so
            # whatever it could not model comes back as opaque.
            # A nested expression may short-circuit, a context manager may suppress a
            # denial, and constructing a coroutine does not execute its body.
            propagate = (not self.inside_with and (statement or var != "_ret")
                         and (id(call) in self._awaited_calls) == isinstance(ref.node, ast.AsyncFunctionDef))
            return self._analyze_repo_helper(ref, var, call, line, bound_method,
                                             propagate_guards=propagate)
        if free:
            self._note_pure_cycle(ref, line)
            if (ref is not None and var != "_ret"
                    and self.index.purity._decorators_ok(ref.module, ref.node, ref.owner_class)
                    and any(isinstance(v, ast.Name) and v.id == self.principal and not self.principal_rebound
                            for v in [*call.args, *(kw.value for kw in call.keywords)])):
                # An effect-free helper handed the principal (`svc.check_active(user)`):
                # only what it returns matters, e.g. that it forwards that principal.
                qualified = ".".join(x for x in (ref.module, ref.owner_class, ref.node.name) if x)
                if not self._cut_call(qualified):
                    analysis, bound = self._helper_analysis(ref, call, bound_method)
                    mapped = self._map_origin(analysis.returned_origin, bound, {})
                    if mapped is not None and mapped != prov.NONE:
                        self.origins[var] = mapped
            return  # proven unable to read or write a modeled table
        # An impure constructor stays opaque for unmodeled construction hooks,
        # but report concrete effects in its source-visible initialization too.
        if self.index:
            purity = self.index.purity
            ident = purity.identity(self._pctx(), call.func)
            if ident and ident[0] == "class":
                cls = ident[1]
                for method in ("__init__", "__post_init__"):
                    for owner in purity._mro(cls) or ():
                        hook = self.index.functions.get(f"{owner}.{method}")
                        if hook is None:
                            continue
                        if method == "__post_init__":
                            module, node = purity.class_defs[owner]
                            if not any(purity.identity(purity.module_ctx(module),
                                       dec.func if isinstance(dec, ast.Call) else dec) == ("ext", "dataclasses.dataclass")
                                       for dec in node.decorator_list):
                                break
                        if not hook.node.decorator_list and not purity.function_free(
                                hook.module, hook.node, hook.owner_class):
                            actual = call if method == "__init__" else ast.copy_location(
                                ast.Call(func=call.func, args=[], keywords=[]), call)
                            self._analyze_repo_helper(hook, "_ret", actual, line, True, propagate_guards=False)
                        break
        self._opaque(f"{display_name}(...)", "source_unavailable", line, node=call)

    def _update_row(self, var, line):
        if var in self.rows and var not in self.updated:
            r = self.rows[var]
            self.updated.add(var)
            self._emit("update", r["model"], r["selector"], list(r["guards"]), line, r["assumed_from"], row=r)

    def _call(self, call, line):
        f = call.func
        # setattr(row, "attr", value) mutates a tracked row; the attribute-assignment
        # path misses it and setattr is otherwise in IGNORED_CALLS.
        if (isinstance(f, ast.Name) and f.id == "setattr" and call.args
                and isinstance(call.args[0], ast.Name) and call.args[0].id in self.rows):
            self._visited.add(id(call))
            self._update_row(call.args[0].id, line)
            return
        if isinstance(f, ast.Attribute):
            recv = _dotted(f.value)
            # row.sqlmodel_update(...) writes new values into a tracked row in place.
            if f.attr == "sqlmodel_update" and recv in self.rows:
                self._visited.add(id(call))
                self._update_row(recv, line)
                return
            if recv in self.db_vars and call.args:
                arg = call.args[0]
                var = arg.id if isinstance(arg, ast.Name) else None
                if f.attr == "delete" and var in self.rows:
                    self._visited.add(id(call))
                    r = self.rows[var]
                    self._emit("delete", r["model"], r["selector"], list(r["guards"]), line, r["assumed_from"], row=r)
                    return
                if f.attr in ("add", "merge") and var in self.creates:
                    self._visited.add(id(call))
                    c = self.creates.pop(var)
                    self._emit("create", c["model"], air.and_(*c["fields"]), list(self.global_guards), line)
                    if f.attr == "merge":
                        # merge() is an upsert: with a primary key that already exists it
                        # overwrites that row, whichever row it is.
                        self._emit("update", c["model"], True, list(self.global_guards), line)
                    return
                if f.attr in ("add", "merge") and var in self.rows:
                    # Re-persisting an already-loaded row is a conservative update.
                    self._visited.add(id(call))
                    self._update_row(var, line)
                    return
                if f.attr in ("add", "merge", "delete") and len(call.args) == 1 and not call.keywords:
                    model = self._static_model(arg)
                    if model:
                        # An object of a known mapped type that we did not see loaded or
                        # built here.  We know WHICH table is written but not which row,
                        # nor whether add() inserts or updates: any row, both kinds.
                        self._visited.add(id(call))
                        kinds = ("delete",) if f.attr == "delete" else ("create", "update")
                        for kind in kinds:
                            self._emit(kind, model, True, list(self.global_guards), line)
                        return
        self._expr_effects(call, line, statement=True)

    def _expr_effects(self, e, line, *, statement=False):
        if isinstance(e, ast.Await):
            e = e.value
        if isinstance(e, ast.Call):
            q = self.query(e)
            if q:
                if q.executed:
                    # Only an EXECUTED query is accounted for.  A statement that is
                    # merely built here stays unvisited and is caught by the sweep.
                    self._record_executed_query(e, q, line)
            elif _dotted(e.func) not in self.models:
                self._helper("_ret", e, line, statement=statement)

    def _record_executed_query(self, call, query, line):
        self._mark_spine(call)
        if query.variants and not query.effect_emitted:
            for clauses, guards in query.variants:
                self._emit(query.terminal or "read", query.model, air.and_(*clauses),
                           [*self.global_guards, *guards], line)
            return None  # no single read represents the result
        if not query.effect_emitted:
            effect = self._emit(query.terminal or "read", query.model, air.and_(*query.conds),
                                list(self.global_guards), line)
            key_origin = prov.combine_keys(query.key_origins)
            effect._key_origin = prov.CRED if self.server_secret_verified and key_origin == prov.CONFIG else key_origin
            return effect

    def _emit(self, kind, model, selector, guards, line, assumed_from=None, row=None):
        if kind in ("update", "delete"):
            # A row can predate a global check that dominates this write.
            guards = [*guards, *(pred for pred in self.write_path_guards if pred not in guards)]
        effect = air.Effect(
            kind, model, selector, guards, line,
            assumed_from or self.global_assumed_from,
            facts=[*self.facts, *self.resource_facts.get(model, ()), *((row or {}).get("facts", []))],
        )
        if kind != "read":
            self.resource_facts.pop(model, None)
        if row:
            effect._key_origin = getattr(row.get("effect"), "_key_origin", None)
        effect.origin = (self.ep.file, line)
        effect._analysis_id = self._next_effect_id
        self._next_effect_id += 1
        self.ep.effects.append(effect)
        return effect
