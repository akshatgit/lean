"""Effect-freedom oracle: can a call possibly read or write a modeled table?

The adapter must over-approximate what an endpoint can touch.  It may only leave a
call unmodeled *without* blocking SAFE when that call is provably unable to reach
the database.  This module is the single place that decision is made.

A call is effect-free only when its callee is IDENTIFIED and that identity is known
to be effect-free.  Identity comes from exactly three sources, never from the bare
name of a method on an unknown receiver:

  1. import resolution  - `uuid.uuid4`, `json.dumps`, `pathlib.Path` are resolved
     through the module's imports to a curated set of first-order stdlib/framework
     callables that never invoke their arguments;
  2. receiver type      - `x.get(...)` is effect-free only if the static type of `x`
     is known (a literal, a builtin constructor, a declared annotation, a class
     field annotation, a return annotation) and that type's method is effect-free;
  3. transitive closure - a repository function is effect-free only if EVERY call in
     its body (including nested functions) is effect-free and it performs no
     attribute write on a possibly-ORM object.  An unresolved callee anywhere in the
     closure makes the function not effect-free.

Everything else is "not proven", and the adapter records a `may_have_effects` opaque.

Stated assumptions (what this oracle does NOT prove; they are the trust base):

  A1. Declared annotations are honest: a parameter, class field or return value
      annotated `dict`/`str`/`SomeRepoClass` holds an instance of that type or of a
      repository subclass of it (overrides in repository subclasses ARE checked).
  A2. Implicit dispatch is not modeled: operators, iteration, truthiness, `str()`
      and friends invoking dunder methods, `with obj:` / `await obj` on a non-call
      expression, property access, descriptors, `__getattr__` on untyped objects,
      metaclasses, ORM lazy loading triggered by attribute access, and callbacks
      registered globally (ORM event listeners, structlog processors, middleware,
      signal/atexit hooks).  Repository `logging` handlers ARE checked.
  A3. Code outside the scanned repository reaches modeled tables only through a
      database handle, statement, or callable handed to it.  Only curated
      first-order callables are trusted on that basis; unknown external callables
      are never assumed effect-free.
  A4. No monkeypatching / rebinding of module attributes at runtime, and classes
      defined outside the repository do not subclass repository classes.
"""
from __future__ import annotations

import ast
import builtins as _builtins
from dataclasses import dataclass

from importlib.resources import files
from types import SimpleNamespace

import yaml

from .provenance import JWT_DECODERS

# --------------------------------------------------------------------------- tables

BUILTIN_VALUE_TYPES = {
    "str", "bytes", "int", "float", "bool", "dict", "list", "set", "tuple", "frozenset",
    "bytearray", "complex",
}

# Manual identity tables are package data. Matching still goes through the
# callback, receiver override, constructor and live-query checks below.
with files(__package__).joinpath("neutral.yaml").open(encoding="utf-8") as stream:
    NEUTRAL = {kind: frozenset(row["calls"]) for kind, row in yaml.safe_load(stream).items()}
FIRST_ORDER_BUILTINS = NEUTRAL["builtin"]

# Keyword arguments through which a first-order-looking callable accepts a callback.
HIGHER_ORDER_KW = {
    "key", "default", "cls", "object_hook", "object_pairs_hook", "parse_float", "parse_int",
    "parse_constant", "target", "callback", "func", "default_factory", "initializer",
    "factory", "custom_encoder", "encoder", "decoder", "hook", "handler", "repl", "loader",
    "dumps", "loads", "background", "on_error", "exception_handler",
}

# External value classes: constructing one and calling its methods cannot touch the DB.
EXT_VALUE_CLASSES = NEUTRAL["value_class"]
# Methods of value types that take a callback positionally.
VAL_HIGHER_ORDER_METHODS = {
    ("re.Pattern", "sub"), ("re.Pattern", "subn"),
    ("asyncio.Task", "add_done_callback"), ("asyncio.Future", "add_done_callback"),
}

# Whole external modules whose public callables are first-order (given the kw guard).
EXT_FREE_MODULES = tuple(sorted(NEUTRAL["module_prefix"]))
EXT_FREE_EXACT = NEUTRAL["qualified"]
EXT_NOT_FREE = {"re.sub", "re.subn", "copy.replace", "logging.config.dictConfig",
                "io.open", "pathlib.Path.walk"}

# SQL *expression* constructors: they build a predicate/column expression and execute
# nothing.  select/insert/update/delete/text/exists are deliberately absent.
SQL_EXPR_FREE = NEUTRAL["sql_expression"]
SQL_PREFIXES = tuple(sorted(NEUTRAL["sql_prefix"]))
LOGGER_FACTORIES = {"structlog.get_logger", "structlog.stdlib.get_logger", "logging.getLogger"}
LOGGER_OBJECTS = {"loguru.logger"}
LOGGER_TYPES = {"structlog.BoundLogger", "structlog.stdlib.BoundLogger", "logging.Logger",
                "loguru.Logger"}

# External return types worth knowing (identity -> value type).
EXT_RETURNS = {
    **{decoder: "dict" for decoder in JWT_DECODERS},
    "uuid.uuid4": "uuid.UUID", "uuid.uuid1": "uuid.UUID", "uuid.uuid5": "uuid.UUID",
    "os.path.join": "str", "os.path.basename": "str",
    "os.path.dirname": "str", "os.path.realpath": "str", "os.path.abspath": "str",
    "os.path.exists": "bool", "json.dumps": "str", "time.time": "float",
    "time.monotonic": "float", "time.perf_counter": "float",
    "datetime.datetime.now": "datetime.datetime", "datetime.datetime.utcnow": "datetime.datetime",
    "re.compile": "re.Pattern", "hashlib.sha256": "hashlib.hash", "hashlib.md5": "hashlib.hash",
    "base64.b64encode": "bytes", "base64.b64decode": "bytes",
    "base64.urlsafe_b64encode": "bytes", "base64.urlsafe_b64decode": "bytes",
    "secrets.token_urlsafe": "str", "secrets.token_hex": "str", "traceback.format_exc": "str",
    "urllib.parse.quote": "str", "urllib.parse.unquote": "str",
}
STR_TO_STR = {"strip", "lstrip", "rstrip", "lower", "upper", "title", "replace", "format",
              "join", "removeprefix", "removesuffix", "casefold", "capitalize", "zfill",
              "center", "ljust", "rjust", "swapcase", "expandtabs"}
VAL_METHOD_RETURNS = {("str", m): "str" for m in STR_TO_STR}
VAL_METHOD_RETURNS.update({
    ("str", "split"): "list", ("str", "rsplit"): "list", ("str", "splitlines"): "list",
    ("str", "encode"): "bytes", ("bytes", "decode"): "str", ("str", "startswith"): "bool",
    ("str", "endswith"): "bool", ("str", "isdigit"): "bool",
    ("bytes", "hex"): "str", ("uuid.UUID", "hex"): "str", ("hashlib.hash", "hexdigest"): "str",
    ("hashlib.hash", "digest"): "bytes", ("datetime.datetime", "isoformat"): "str",
    ("datetime.datetime", "timestamp"): "float", ("datetime.datetime", "replace"): "datetime.datetime",
    ("datetime.datetime", "astimezone"): "datetime.datetime",
    ("dict", "keys"): "dictview", ("dict", "values"): "dictview", ("dict", "items"): "dictview",
    ("dict", "copy"): "dict", ("list", "copy"): "list", ("set", "copy"): "set",
    ("set", "union"): "set", ("set", "intersection"): "set", ("set", "difference"): "set",
    ("io.BytesIO", "getvalue"): "bytes", ("io.BytesIO", "read"): "bytes",
    ("io.StringIO", "getvalue"): "str", ("io.StringIO", "read"): "str",
})
for _m in ("expanduser", "resolve", "absolute", "with_suffix", "with_name", "joinpath",
           "with_stem", "relative_to"):
    VAL_METHOD_RETURNS[("pathlib.Path", _m)] = "pathlib.Path"
for _m in ("exists", "is_dir", "is_file", "is_absolute", "is_symlink"):
    VAL_METHOD_RETURNS[("pathlib.Path", _m)] = "bool"
VAL_METHOD_RETURNS.update({("pathlib.Path", "read_text"): "str", ("pathlib.Path", "read_bytes"): "bytes",
                           ("pathlib.Path", "as_posix"): "str"})

TYPING_CONCRETE = {"typing.Dict": "dict", "typing.List": "list", "typing.Set": "set",
                   "typing.Tuple": "tuple", "typing.FrozenSet": "frozenset",
                   "typing.Text": "str"}
TYPING_WRAPPERS = {"typing.Optional", "typing.Annotated", "typing.Union", "typing.Final",
                   "typing.ClassVar", "typing_extensions.Annotated"}

# Framework request/response objects.  Their own methods are first-order; the listed
# attributes are plain data containers.  `.state`, `.app`, `.scope` are NOT listed: they
# can hold arbitrary application objects.
EXT_INSTANCE_TYPES = {
    "fastapi.Request", "starlette.requests.Request", "fastapi.WebSocket",
    "starlette.websockets.WebSocket", "fastapi.Response", "starlette.responses.Response",
    "fastapi.UploadFile", "starlette.datastructures.UploadFile",
    "starlette.requests.HTTPConnection",
} | {f"{m}.{n}" for m in ("fastapi.responses", "starlette.responses")
     for n in ("Response", "JSONResponse", "HTMLResponse", "PlainTextResponse",
               "RedirectResponse", "StreamingResponse", "FileResponse", "ORJSONResponse")}
MAPPING_TYPES = {"typing.Mapping", "collections.abc.Mapping", "starlette.datastructures.Headers",
                 "starlette.datastructures.QueryParams", "starlette.datastructures.ImmutableMultiDict"}
MAPPING_TYPES |= {"typing.MutableMapping", "collections.abc.MutableMapping",
                  "types.MappingProxyType", "starlette.datastructures.FormData"}
MAPPING_METHODS = {"get", "keys", "items", "values", "__contains__"}
MAPPING_DICT_BASES = {"dict", "typing.Dict", "typing.MutableMapping", "collections.abc.MutableMapping",
                      "collections.UserDict", "collections.defaultdict", "collections.OrderedDict",
                      "collections.ChainMap", "collections.Counter"}
REQUEST_TYPES = {"fastapi.Request", "starlette.requests.Request", "starlette.requests.HTTPConnection",
                 "fastapi.WebSocket", "starlette.websockets.WebSocket"}
APP_TYPES = {"fastapi.FastAPI", "fastapi.applications.FastAPI", "starlette.applications.Starlette"}
REQUEST_CONTAINERS = {"headers": ("mapping", "starlette.datastructures.Headers"),
                      "query_params": ("mapping", "starlette.datastructures.QueryParams"),
                      "cookies": ("val", "dict"), "path_params": ("val", "dict"),
                      "scope": ("val", "dict")}
PATH_TYPES = {name for name in EXT_VALUE_CLASSES if name.startswith("pathlib.")}
PATH_READ_METHODS = {method for cls, method in VAL_METHOD_RETURNS if cls == "pathlib.Path"} | {"iterdir"}
SCHEME_PARAM = "fastapi.security.utils.get_authorization_scheme_param"
EXT_INSTANCE_DATA_ATTRS = {"headers", "cookies", "query_params", "path_params", "url",
                           "base_url", "method", "client", "filename", "content_type",
                           "size", "status_code", "media_type", "body"}
ROUTER_TYPES = {"fastapi.APIRouter", "fastapi.FastAPI", "fastapi.routing.APIRouter",
                "fastapi.applications.FastAPI"}
ROUTER_DECORATOR_METHODS = {"get", "post", "put", "patch", "delete", "head", "options",
                            "api_route", "websocket", "on_event", "exception_handler"}

# Bases a repository class may inherit from without making inherited behaviour unknown.
EXT_BASE_OK_PREFIX = ("pydantic.", "pydantic_settings.", "sqlmodel.", "enum.", "typing.",
                      "typing_extensions.", "abc.", "collections.abc.", "dataclasses.",
                      "logging.")
EXT_BASE_OK_EXACT = {"fastapi.HTTPException", "starlette.exceptions.HTTPException",
                     "sqlalchemy.orm.DeclarativeBase", "sqlalchemy.orm.DeclarativeBaseNoMeta",
                     "sqlalchemy.orm.MappedAsDataclass"}
# `Base = declarative_base()`: a module global that is a trusted declarative base class.
DECLARATIVE_FACTORIES = {"sqlalchemy.orm.declarative_base",
                         "sqlalchemy.ext.declarative.declarative_base"}
PYDANTIC_READONLY_METHODS = {"model_dump", "model_dump_json", "dict", "json", "model_copy",
                             "copy"}
PYDANTIC_CLASS_METHODS = {"model_validate", "model_validate_json", "model_construct",
                          "from_orm", "parse_obj", "model_json_schema", "model_rebuild",
                          "construct"}
CONSTRUCTION_METHODS = {"__init__", "__new__", "__post_init__", "model_post_init",
                        "__attrs_post_init__", "__init_subclass__", "__set_name__"}
DECORATOR_OK = {
    "functools.wraps", "functools.cache", "functools.lru_cache", "contextlib.contextmanager",
    "contextlib.asynccontextmanager", "abc.abstractmethod", "typing.overload", "typing.final",
    "typing.override", "typing_extensions.override", "typing.no_type_check",
    "pydantic.field_validator", "pydantic.model_validator", "pydantic.validator",
    "pydantic.root_validator", "pydantic.field_serializer", "pydantic.model_serializer",
    "dataclasses.dataclass",
}
CLASS_DECORATOR_OK = {"dataclasses.dataclass", "typing.final", "typing.runtime_checkable",
                      "enum.unique", "functools.total_ordering"}


def dotted(node) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = dotted(node.value)
        return f"{base}.{node.attr}" if base else None
    return None


def _is_exception_builtin(name: str) -> bool:
    obj = getattr(_builtins, name, None)
    return isinstance(obj, type) and any(
        f"builtins.{base.__name__}" in NEUTRAL["builtin_exception"] for base in obj.__mro__)


JSON_METHODS = {"get", "items", "values", "keys", "update", "strip", "split", "lower",
                "upper", "append", "extend", "copy", "pop", "startswith", "endswith"}
SCHEDULER_TYPES = {"asyncio.AbstractEventLoop": "loop", "asyncio.BaseEventLoop": "loop",
                   "concurrent.futures.ThreadPoolExecutor": "executor",
                   "concurrent.futures.ProcessPoolExecutor": "executor",
                   "concurrent.futures.Executor": "executor"}
SCHEDULERS = {**SCHEDULER_TYPES, "asyncio.get_running_loop": "loop", "asyncio.get_event_loop": "loop"}

_ABSTRACT_DECORATORS_OK = {("ext", "abc.abstractmethod"), ("builtin", "staticmethod"),
                          ("builtin", "classmethod"), ("ext", "typing.override"),
                          ("ext", "typing_extensions.override")}
# Calls that load code by a computed name (plugins); see Purity._open_hierarchy.
_PLUGIN_LOADERS = {"importlib.import_module", "builtins.__import__", "__import__",
                   "importlib.util.spec_from_file_location", "importlib.util.module_from_spec",
                   "importlib.metadata.entry_points", "pkg_resources.iter_entry_points",
                   "pkgutil.iter_modules", "pkgutil.walk_packages"}


class _Ctx:
    """Static, flow- and scope-insensitive facts about one function body."""

    def __init__(self, module: str, fn, owner: str | None):
        self.module = module
        self.fn = fn
        self.owner = owner            # qualified name of the enclosing class, if a method
        self.bindings: dict[str, list] = {}
        self.name_types: dict[str, object] = {}
        # Provenance of the typing done in this function: ids of `returns_type`
        # assumptions any inferred type here rests on.  Types are memoised per name, so
        # the dependency is kept per function and never cleared.
        self.type_deps: set = set()
        self.guards = {}  # guarded Name loads, keyed by AST occurrence
        self.self_name = None
        self.cls_name = None
        if fn is not None:
            self._collect(fn)

    def _bind(self, name, kind, payload=None):
        self.bindings.setdefault(name, []).append((kind, payload))

    def _collect(self, fn):
        decorators = {dotted(d) for d in fn.decorator_list}
        args = fn.args
        positional = [*args.posonlyargs, *args.args]
        for i, arg in enumerate([*positional, *args.kwonlyargs]):
            if i == 0 and self.owner and positional and arg is positional[0]:
                if "staticmethod" not in decorators:
                    if "classmethod" in decorators:
                        self.cls_name = arg.arg
                    else:
                        self.self_name = arg.arg
                    self._bind(arg.arg, "self")
                    continue
            self._bind(arg.arg, "param", arg.annotation)
        # *args is always a real tuple and **kwargs a real dict, whatever is passed.
        if args.vararg is not None:
            self._bind(args.vararg.arg, "exact", ("val", "tuple"))
        if args.kwarg is not None:
            self._bind(args.kwarg.arg, "exact", ("val", "dict"))
        for stmt in fn.body:
            for node in ast.walk(stmt):
                self._collect_node(node)
                if isinstance(node, ast.If):
                    self._collect_guard(node)

    def _collect_guard(self, stmt):
        test = stmt.test
        if not (isinstance(test, ast.Call) and len(test.args) == 2 and not test.keywords
                and isinstance(test.args[0], ast.Name)):
            return
        name = test.args[0].id
        writes = _Ctx(self.module, None, self.owner)
        loads = []
        for part in stmt.body:
            for node in ast.walk(part):
                # A closure can run later, after the tested binding has changed.
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                    return
                writes._collect_node(node)
                if name in writes.bindings:
                    return
                if isinstance(node, ast.Name) and node.id == name:
                    loads.append(node)
        self.guards.update((load, test) for load in loads)

    def _collect_node(self, node):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            self._bind(node.name, "def", node)
            a = node.args
            for arg in [*a.posonlyargs, *a.args, *a.kwonlyargs, a.vararg, a.kwarg]:
                if arg is not None:
                    self._bind(arg.arg, "other")
        elif isinstance(node, ast.Lambda):
            a = node.args
            for arg in [*a.posonlyargs, *a.args, *a.kwonlyargs, a.vararg, a.kwarg]:
                if arg is not None:
                    self._bind(arg.arg, "other")
        elif isinstance(node, ast.ClassDef):
            self._bind(node.name, "other")
        elif isinstance(node, ast.With):
            for item in node.items:
                if isinstance(item.optional_vars, ast.Name):
                    self._bind(item.optional_vars.id, "with", item.context_expr)
        elif isinstance(node, ast.Assign):
            if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                self._bind(node.targets[0].id, "assign", (node.value, None))
            elif len(node.targets) == 1 and isinstance(node.targets[0], (ast.Tuple, ast.List)):
                targets = node.targets[0].elts
                if all(isinstance(t, ast.Name) for t in targets):
                    for target in targets:
                        self._bind(target.id, "unpack", (node.value, len(targets)))
            # other target shapes are picked up as plain Store names below
        elif isinstance(node, ast.For) and isinstance(node.target, ast.Name):
            self._bind(node.target.id, "iteration", node.iter)
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name):
                self._bind(node.target.id, "assign", (node.value, node.annotation))
        elif isinstance(node, ast.AugAssign):
            if isinstance(node.target, ast.Name):
                self._bind(node.target.id, "aug")
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                self._bind(alias.asname or alias.name.split(".")[0], "import", node)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            for name in node.names:
                self._bind(name, "other")
        elif isinstance(node, ast.ExceptHandler):
            if node.name:
                self._bind(node.name, "other")
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)):
            if node.name:
                self._bind(node.name, "other")
        elif isinstance(node, ast.MatchMapping):
            if node.rest:
                self._bind(node.rest, "other")
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            self._bind(node.id, "store", node)

    @classmethod
    def class_scope(cls, module, owner):
        """Collect names introduced in the class namespace, excluding method locals."""
        ctx = cls(module, None, None)
        todo = list(owner.body)
        while todo:
            node = todo.pop()
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                ctx._bind(node.name, "member", node)
            else:
                ctx._collect_node(node)
                todo.extend(ast.iter_child_nodes(node))
        ctx.finalize()
        return ctx

    def finalize(self):
        """A simple-assignment target is recorded twice (assign + store); drop the echo."""
        for name, items in self.bindings.items():
            assigns = sum(1 for kind, _ in items if kind in ("assign", "aug", "with", "iteration", "unpack"))
            stores = [item for item in items if item[0] == "store"]
            keep = [item for item in items if item[0] != "store"]
            # every "assign" produced exactly one matching Store name node
            extra = len(stores) - assigns
            keep.extend([("other", None)] * max(extra, 0))
            self.bindings[name] = keep


@dataclass(frozen=True)
class Hole:
    site: str
    enclosing: str
    expr: str
    kind: str
    detail: tuple[tuple[str, str], ...] = ()

    def packet(self):
        return dict(site=self.site, enclosing=self.enclosing, expr=self.expr,
                    kind=self.kind, detail=dict(self.detail))


class Purity:
    def __init__(self, index, models: set[str], policy=None, assumptions=None):
        self.certified_functions = set()
        self.residual_constructors = {}
        self.certified_logging = False
        self.receiver_types = None
        self.suppressed_lines = {}
        self.index = index
        self.models = models
        # keyhole.assumptions.yaml: bound by resolved identity, see `assumption_for`.
        self.orm_only = getattr(policy, "orm_session_only", False)
        self.assumptions = assumptions
        # Calls the user explicitly declared data-irrelevant in the policy file.  They are
        # bound and screened by `declaration_for`, never matched here by bare name.
        self.declared_free = set(getattr(policy, "ignored_calls", ()) or ())
        # Names the CURRENT top-level call site must not hand to a declared call (db
        # handles, live queries, tracked rows); set by `call_free` for one call.
        self._extra_dangerous: frozenset = frozenset()
        self.repo_tops = {name.split(".")[0] for name in index.modules}
        from ..closure import load_rows
        self.stubs = load_rows(index.repo, self.repo_tops, getattr(index, "python_exe", None))
        self.stub_classes = {name for name, row in self.stubs.items() if row["kind"] == "class"}
        self.stub_classes.update(name.rpartition(".")[0] for name, row in self.stubs.items()
                                 if row["kind"] == "method")
        self.class_defs: dict[str, tuple[str, ast.ClassDef]] = {}
        self.module_bind_count: dict[tuple[str, str], int] = {}
        self.module_globals: dict[tuple[str, str], tuple] = {}
        self.toplevel_funcs: dict[str, tuple[str, ast.AST]] = {}
        self._ctx_cache: dict[int, _Ctx] = {}
        self._module_ctx: dict[str, _Ctx] = {}
        self._class_bindings = {}
        # Every memoised "effect-free" verdict is stored WITH the declarations it rests
        # on: (free, frozenset of assumption ids).  A bare cached True would let a
        # user-declared irrelevance become an unlabelled "proof" for every caller.
        self._free_cache: dict[int, tuple[bool, frozenset]] = {}
        self._stack: list[int] = []
        self._tentative: set[int] = set()
        self._ctor_cache: dict[str, tuple[bool, frozenset]] = {}
        self._ctor_stack: set[str] = set()
        # Collector stack: the innermost set receives the id of every declaration used
        # while establishing the verdict currently being computed.
        self._deps: list[set] = []
        # `if TYPE_CHECKING:` imports: they name types used in annotations.  The names are
        # unbound at runtime, so they can only ever inform annotation types (A1).
        self.type_imports: dict[str, dict[str, str]] = {}
        # Modules containing `from x import *` anywhere: any otherwise-unbound name in
        # them may come from the star import, so nothing there is identified by name.
        self.star_modules: set[str] = set()
        for module, (path, tree) in index.modules.items():
            if any(isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names)
                   for n in ast.walk(tree)):
                self.star_modules.add(module)
            self._index_module(module, tree)
            for node in tree.body:
                if isinstance(node, ast.If) and (dotted(node.test) or "").split(".")[-1] == "TYPE_CHECKING":
                    fake = ast.Module(body=[n for n in node.body
                                            if isinstance(n, (ast.Import, ast.ImportFrom))],
                                      type_ignores=[])
                    self.type_imports.setdefault(module, {}).update(
                        index._imports(module, path, fake))
        self.fact_identities = {}
        self.fact_class_names = {}
        for qualified in self.class_defs:
            self.fact_class_names.setdefault(qualified.rsplit(".", 1)[-1], []).append(qualified)
        self.bases: dict[str, list] = {}
        self.subclasses: dict[str, set[str]] = {}
        for q, (module, node) in self.class_defs.items():
            resolved = []
            for base in node.bases:
                expr = base.value if isinstance(base, ast.Subscript) else base
                ident = self.identity(self.module_ctx(module), expr)
                resolved.append(ident)
                if ident and ident[0] in ("class", "builtin", "ext"):
                    self.subclasses.setdefault(ident[1], set()).add(q)
            self.bases[q] = resolved
        if self.assumptions:
            self.assumptions.resolve(self)   # digests + standing of every entry

    # ---------------------------------------------------------------- indexing
    def _index_module(self, module: str, tree):
        def bump(name):
            self.module_bind_count[(module, name)] = self.module_bind_count.get((module, name), 0) + 1

        package_imports = set()

        def visit(stmts, top):
            for node in stmts:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    bump(node.name)
                    if top:
                        self.toplevel_funcs[f"{module}.{node.name}"] = (module, node)
                elif isinstance(node, ast.ClassDef):
                    bump(node.name)
                    if top:
                        self.class_defs[f"{module}.{node.name}"] = (module, node)
                elif isinstance(node, (ast.Import, ast.ImportFrom)):
                    for alias in node.names:
                        bound = alias.asname or alias.name.split(".")[0]
                        if top and isinstance(node, ast.Import) and not alias.asname:
                            # import pkg.a and import pkg.b bind the same package.
                            if bound in package_imports:
                                continue
                            package_imports.add(bound)
                        bump(bound)
                elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    simple = (len(targets) == 1 and isinstance(targets[0], ast.Name)
                              and not isinstance(node, ast.AugAssign))
                    for target in targets:
                        for sub in ast.walk(target):
                            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                                bump(sub.id)
                    if simple and top:
                        self.module_globals[(module, targets[0].id)] = (
                            node.value, getattr(node, "annotation", None))
                    elif simple:
                        bump(targets[0].id)  # conditional definition: treat as ambiguous
                else:
                    for sub in ast.walk(node):
                        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
                                            ast.Lambda)):
                            continue
                        if isinstance(sub, ast.Name) and isinstance(sub.ctx, (ast.Store, ast.Del)):
                            bump(sub.id)
                            bump(sub.id)
                    for field in ("body", "orelse", "finalbody"):
                        visit(getattr(node, field, []) or [], False)
                    for handler in getattr(node, "handlers", []) or []:
                        visit(handler.body, False)

        visit(tree.body, True)
        # `global x` writes from inside functions make the module binding ambiguous.
        for node in ast.walk(tree):
            if isinstance(node, ast.Global):
                for name in node.names:
                    bump(name)
                    bump(name)

    def _unique(self, qualified: str) -> bool:
        module, _, name = qualified.rpartition(".")
        return self.module_bind_count.get((module, name), 0) == 1

    def module_ctx(self, module: str) -> _Ctx:
        ctx = self._module_ctx.get(module)
        if ctx is None:
            ctx = self._module_ctx[module] = _Ctx(module, None, None)
        return ctx

    def ctx_for(self, module: str, fn, owner_class: str | None = None) -> _Ctx:
        ctx = self._ctx_cache.get(id(fn))
        if ctx is None:
            owner = f"{module}.{owner_class}" if owner_class else None
            if owner not in self.class_defs:
                owner = None
            ctx = _Ctx(module, fn, owner)
            ctx.finalize()
            self._ctx_cache[id(fn)] = ctx
        return ctx

    # ---------------------------------------------------------------- identity
    def _classify(self, qualified: str):
        """What a fully qualified dotted name denotes."""
        seen = set()
        qualified = self.index.resolve_qualified(qualified, seen)
        if qualified in self.toplevel_funcs:
            return ("func", qualified) if self._unique(qualified) else None
        if qualified in self.class_defs:
            return ("class", qualified) if self._unique(qualified) else None
        if qualified in self.index.modules:
            return ("module", qualified)
        top = qualified.split(".")[0]
        if top not in self.repo_tops:
            return ("ext", qualified)
        module, _, name = qualified.rpartition(".")
        if module in self.index.modules:
            if (module, name) in self.module_globals and (
                    self._unique(qualified) or self.module_globals[(module, name)][1] is not None):
                # a module variable: assigned once, or declared with an annotation (A1)
                return ("global", qualified)
            # method of a top-level class addressed as Class.method is handled by callers
        return None

    def _local_import_target(self, ctx: _Ctx, name: str, node) -> str | None:
        path = self.index.modules.get(ctx.module, (None, None))[0]
        if path is None:
            return None
        fake = ast.Module(body=[node], type_ignores=[])
        return self.index._imports(ctx.module, path, fake).get(name)

    def identity(self, ctx: _Ctx, expr):
        """('func'|'class'|'module'|'ext'|'builtin'|'global'|'localfn', name) or None."""
        if isinstance(expr, ast.Name):
            name = expr.id
            items = ctx.bindings.get(name)
            if items:
                kinds = {kind for kind, _ in items}
                if kinds == {"import"}:
                    targets = {self._local_import_target(ctx, name, node) for _, node in items}
                    if len(targets) == 1 and None not in targets:
                        return self._classify(targets.pop())
                    return None
                if kinds == {"def"}:
                    # an undecorated nested function: its body is walked with the
                    # enclosing function, so calling it adds nothing new
                    if all(not node.decorator_list for _, node in items):
                        return ("localfn", name)
                    return None
                if kinds == {"assign"} and all(
                        isinstance(payload[0], ast.Lambda) for _, payload in items):
                    return ("localfn", name)
                if kinds == {"self"} and name == ctx.cls_name and ctx.owner:
                    return ("class", ctx.owner)
                return None
            if ctx.module in self.star_modules:
                return None
            imported = (self.index.imports.get(ctx.module, {}).get(name)
                        or self.type_imports.get(ctx.module, {}).get(name))
            count = self.module_bind_count.get((ctx.module, name), 0)
            if imported is not None:
                return self._classify(imported) if count == 1 else None
            if count:
                return self._classify(f"{ctx.module}.{name}")
            if hasattr(_builtins, name):
                return ("builtin", name)
            return None
        if isinstance(expr, ast.Attribute):
            base = self.identity(ctx, expr.value)
            if base is None:
                return None
            if base[0] == "module":
                return self._classify(f"{base[1]}.{expr.attr}")
            if base[0] == "ext":
                return ("ext", f"{base[1]}.{expr.attr}")
            return None
        return None

    # ---------------------------------------------------------------- class hierarchy
    def _ancestors(self, q: str, seen=None) -> list[str] | None:
        """Repository ancestors of q (inclusive); None if any base is unidentified or an
        external base outside the trusted set."""
        seen = seen if seen is not None else []
        if q in seen:
            return seen
        seen.append(q)
        for ident in self.bases.get(q, []):
            if ident is None:
                return None
            kind, name = ident
            if kind == "class":
                if self._ancestors(name, seen) is None:
                    return None
            elif kind == "builtin":
                if not (name in BUILTIN_VALUE_TYPES or name == "object"
                        or _is_exception_builtin(name)):
                    return None
            elif kind == "ext":
                if not (name.startswith(EXT_BASE_OK_PREFIX) or name in EXT_BASE_OK_EXACT
                        or name in EXT_VALUE_CLASSES):
                    return None
            elif kind == "global":
                module, _, attr = name.rpartition(".")
                value = self.module_globals[(module, attr)][0]
                factory = (self.identity(self.module_ctx(module), value.func)
                           if isinstance(value, ast.Call) else None)
                if not (factory and factory[0] == "ext" and factory[1] in DECLARATIVE_FACTORIES):
                    return None
            else:
                return None
        return seen

    def _descendants(self, q: str) -> set[str]:
        out, todo = set(), [q]
        while todo:
            for sub in self.subclasses.get(todo.pop(), ()):
                if sub not in out:
                    out.add(sub)
                    todo.append(sub)
        return out

    def _hierarchy(self, q: str) -> list[str] | None:
        """Ancestors of q and of every repository descendant of q; None if untrusted."""
        out: list[str] = []
        for cls in [q, *sorted(self._descendants(q))]:
            if self._ancestors(cls, out) is None:
                return None
        return out

    def _methods(self, q: str, name: str) -> list:
        _module, node = self.class_defs[q]
        return [item for item in node.body
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == name]

    def is_model_class(self, q: str) -> bool:
        ancestors = self._ancestors(q)
        if ancestors is None:
            return True  # unknown ancestry: assume it may be mapped
        for cls in ancestors:
            node = self.class_defs[cls][1]
            if node.name in self.models:
                return True
        return False

    def _is_mapped_column(self, q: str, attr: str) -> bool:
        """`Class.attr` is an instrumented column: the class itself is table-mapped and
        `attr` is an annotated (non-ClassVar) field declared in its trusted ancestry."""
        _module, node = self.class_defs[q]
        mapped = any(kw.arg == "table" for kw in node.keywords) or any(
            isinstance(item, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "__tablename__" for t in item.targets)
            for item in node.body)
        ancestors = self._ancestors(q)
        if not mapped or ancestors is None or self._class_dynamic(ancestors):
            return False
        declared = False
        for cls in ancestors:
            for item in self.class_defs[cls][1].body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == attr:
                    return False
                if isinstance(item, ast.Assign) and any(
                        isinstance(t, ast.Name) and t.id == attr for t in item.targets):
                    return False
                if (isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)
                        and item.target.id == attr):
                    if "ClassVar" in ast.unparse(item.annotation):
                        return False
                    declared = True
        return declared

    def scalar_primary_key(self, ctx, entity):
        """Resolve an explicit single-column primary key on a repository model."""
        ident = self.identity(ctx, entity)
        if not ident or ident[0] != "class":
            return None
        ancestors = self._ancestors(ident[1])
        if not ancestors:
            return None
        keys = set()
        declarations = set()
        repeated = set()
        for cls in ancestors:
            module, node = self.class_defs[cls]
            for item in node.body:
                if not isinstance(item, (ast.Assign, ast.AnnAssign)):
                    continue
                targets = item.targets if isinstance(item, ast.Assign) else [item.target]
                names = {t.id for t in targets if isinstance(t, ast.Name)}
                repeated.update(names & declarations)
                declarations.update(names)
                if "__table__" in names:
                    return None
                value = item.value
                if "__mapper_args__" in names:
                    # This warning setting has no bearing on the mapper's identity.
                    if not (isinstance(value, ast.Dict) and all(
                        isinstance(k, ast.Constant) and k.value == "confirm_deleted_rows"
                        and isinstance(v, ast.Constant) and isinstance(v.value, bool)
                        for k, v in zip(value.keys, value.values)
                    )):
                        return None
                if value is None:
                    continue
                for call in (n for n in ast.walk(value) if isinstance(n, ast.Call)):
                    factory = self.identity(self.module_ctx(module), call.func)
                    if ((dotted(call.func) or "").split(".")[-1] == "PrimaryKeyConstraint"
                            or (factory and factory[1].endswith(".PrimaryKeyConstraint"))
                            or any(kw.arg is None for kw in call.keywords)):
                        return None
                    flags = [kw.value for kw in call.keywords if kw.arg == "primary_key"]
                    if not flags:
                        continue
                    if not isinstance(flags[0], ast.Constant):
                        return None
                    if flags[0].value is False:
                        continue
                    if call is not value and not (
                        isinstance(value, ast.Call) and
                        self.identity(self.module_ctx(module), value.func) == ("ext", "sqlmodel.Field")
                        and any(kw.arg == "sa_column" and kw.value is call for kw in value.keywords)
                    ):
                        return None
                    if (flags[0].value is not True or factory not in {
                            ("ext", "sqlmodel.Field"), ("ext", "sqlalchemy.Column"),
                            ("ext", "sqlalchemy.orm.mapped_column")}
                            or len(targets) != 1 or not isinstance(targets[0], ast.Name)):
                        return None
                    keys.add(targets[0].id)
        return next(iter(keys)) if len(keys) == 1 and keys.isdisjoint(repeated) else None

    def _may_be_model_instance(self, q: str) -> bool:
        return any(self.is_model_class(cls) for cls in [q, *self._descendants(q)])

    def _class_dynamic(self, classes: list[str]) -> bool:
        return any(self._methods(cls, hook) for cls in classes
                   for hook in ("__getattr__", "__getattribute__", "__call__"))

    # ---------------------------------------------------------------- provenance
    def _note(self, deps):
        """Record that the verdict being computed depends on these declarations."""
        if self._deps and deps:
            self._deps[-1].update(deps)

    def _scoped(self, compute):
        """Run `compute()` with a fresh collector; return (ok, ids it depended on) and
        pass the ids on to the enclosing computation."""
        self._deps.append(set())
        try:
            ok = compute()
        finally:
            deps = frozenset(self._deps.pop())
        if ok:
            self._note(deps)
        return ok, (deps if ok else frozenset())

    def call_free_deps(self, ctx: "_Ctx", call: ast.Call, tainted: frozenset = frozenset(),
                       dangerous: frozenset = frozenset()):
        """(free, ids): `ids` is empty only when the call is PROVEN effect-free.  A
        non-empty set means "free, provided these declarations are true"."""
        return self._scoped(lambda: self.call_free(ctx, call, tainted, dangerous))

    def function_free_deps(self, module: str, fn, owner_class: str | None = None):
        return self._scoped(lambda: self.function_free(module, fn, owner_class))

    def class_ctor_free(self, q: str) -> bool:
        """Constructing an instance of q (or validating into it) runs no DB code."""
        if q in self._ctor_cache:
            ok, deps = self._ctor_cache[q]
            self._note(deps)
            return ok
        if q in self._ctor_stack:
            return True
        self._ctor_stack.add(q)
        try:
            ok, deps = self._scoped(lambda: self._class_ctor_free(q))
        finally:
            self._ctor_stack.discard(q)
        root = not self._stack and not self._ctor_stack
        if root:
            self._ctor_cache[q] = (ok, deps)
            if ok:
                # members of a cycle share the root's (superset) provenance
                for item in self._tentative:
                    self._free_cache[item] = (True, deps)
            self._tentative = set()
        elif not ok:
            self._ctor_cache[q] = (False, frozenset())
        return ok

    @staticmethod
    def _construction_method(item):
        return item.name in CONSTRUCTION_METHODS or any(
            any(tag in (dotted(d.func if isinstance(d, ast.Call) else d) or "").lower()
                for tag in ("validator", "serializer", "computed", "default"))
            for d in item.decorator_list)

    def _class_ctor_free(self, q: str, *, check_methods=True) -> bool:
        ancestors = self._ancestors(q)
        if ancestors is None:
            return False
        for cls in ancestors:
            module, node = self.class_defs[cls]
            mctx = self.module_ctx(module)
            if any(kw.arg == "metaclass" for kw in node.keywords):
                meta = next(kw.value for kw in node.keywords if kw.arg == "metaclass")
                if self.identity(mctx, meta) not in (("ext", "abc.ABCMeta"),):
                    return False
            for dec in node.decorator_list:
                target = dec.func if isinstance(dec, ast.Call) else dec
                ident = self.identity(mctx, target)
                if not (ident and ident[0] == "ext" and ident[1] in CLASS_DECORATOR_OK):
                    return False
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if check_methods and self._construction_method(item) and not self.function_free(
                            module, item, node.name):
                        return False
                    continue
                if isinstance(item, ast.ClassDef):
                    continue
                if isinstance(item, ast.AnnAssign):
                    # A field typed as another repository class is constructed, validated
                    # and serialized together with this one.
                    for sub in ast.walk(item.annotation):
                        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                            try:
                                sub = ast.parse(sub.value, mode="eval").body
                            except SyntaxError:
                                return False
                        for leaf in ast.walk(sub):
                            if isinstance(leaf, (ast.Name, ast.Attribute)):
                                ident = self.identity(mctx, leaf)
                                if ident and ident[0] == "class" and not self.class_ctor_free(ident[1]):
                                    return False
                # class-body statements run at import, but default factories run per instance
                for sub in ast.walk(item):
                    if isinstance(sub, ast.Call):
                        for kw in sub.keywords:
                            if kw.arg in ("default_factory", "factory") and not self.callable_ref_free(
                                    mctx, kw.value):
                                return False
        return True

    # ---------------------------------------------------------------- types
    def ann_type(self, ctx: _Ctx, ann):
        if ann is None:
            return None
        if isinstance(ann, ast.Constant):
            if ann.value is None:
                return ("none",)
            if isinstance(ann.value, str):
                try:
                    return self.ann_type(ctx, ast.parse(ann.value, mode="eval").body)
                except SyntaxError:
                    return None
            return None
        if isinstance(ann, ast.BinOp) and isinstance(ann.op, ast.BitOr):
            return self._join_optional([self.ann_type(ctx, ann.left), self.ann_type(ctx, ann.right)])
        if isinstance(ann, ast.Subscript):
            ident = self.identity(ctx, ann.value)
            if ident and ident[0] == "ext" and ident[1] in TYPING_WRAPPERS:
                inner = ann.slice
                elts = inner.elts if isinstance(inner, ast.Tuple) else [inner]
                if ident[1].endswith("Annotated"):
                    return self.ann_type(ctx, elts[0])
                return self._join_optional([self.ann_type(ctx, e) for e in elts])
            return self.ann_type(ctx, ann.value)
        ident = self.identity(ctx, ann)
        if ident is None:
            return None
        kind, name = ident
        if kind == "global":
            # a module-level type alias, e.g. `FileName = Annotated[str, Depends(...)]`
            module, _, attr = name.rpartition(".")
            aliases = self.__dict__.setdefault("_alias_stack", set())
            if name in aliases or not self._unique(name):
                return None
            aliases.add(name)
            try:
                value = self.module_globals[(module, attr)][0]
                return self.ann_type(self.module_ctx(module), value) if value is not None else None
            finally:
                aliases.discard(name)
        if kind == "builtin":
            if _is_exception_builtin(name):
                return ("val", "exception")
            return ("val", name) if name in BUILTIN_VALUE_TYPES else None
        if kind == "class":
            return ("inst", name)
        if kind == "ext":
            if name in SCHEDULER_TYPES and not self.subclasses.get(name):
                return ("scheduler", SCHEDULER_TYPES[name])
            if name in ("sqlmodel.ext.asyncio.session.AsyncSession", "sqlmodel.Session",
                        "sqlmodel.orm.session.Session") and not self.subclasses.get(name):
                # Receiver identity only. No session method is effect-free by virtue
                # of this type: the adapter still has to extract the query.
                return ("sqlmodel_session",)
            if name in EXT_BASE_OK_EXACT and "Exception" in name:
                return ("val", "exception")
            if name in MAPPING_TYPES:
                return ("mapping", name)
            if name in REQUEST_TYPES and any(self.subclasses.get(t) for t in REQUEST_TYPES):
                return None
            if name in PATH_TYPES and any(self.subclasses.get(t) for t in PATH_TYPES):
                return None
            if name in TYPING_CONCRETE:
                return ("val", TYPING_CONCRETE[name])
            if name in EXT_VALUE_CLASSES:
                return ("val", name)
            if name in LOGGER_TYPES:
                return ("logger",)
            if name in EXT_INSTANCE_TYPES | APP_TYPES | self.stub_classes:
                return ("extinst", name)
        return None

    @staticmethod
    def _join_optional(types):
        concrete = [t for t in types if t != ("none",)]
        if len(concrete) != len([t for t in concrete if t is not None]):
            return None
        distinct = {t for t in concrete}
        return distinct.pop() if len(distinct) == 1 else None

    def name_type(self, ctx: _Ctx, name: str):
        if name in ctx.name_types:
            return ctx.name_types[name]
        items = ctx.bindings.get(name)
        if not items:
            return self._global_name_type(ctx, name)
        ctx.name_types[name] = None  # provisional: breaks cycles conservatively
        result = self._name_type(ctx, name, items)
        ctx.name_types[name] = result
        return result

    def _name_type(self, ctx, name, items):
        def mentions_self(expr):
            return any(isinstance(n, ast.Name) and n.id == name for n in ast.walk(expr))

        first, deferred, augmented = [], [], False
        for kind, payload in items:
            if kind == "self":
                if name == ctx.self_name and ctx.owner:
                    first.append(("inst", ctx.owner))
                else:
                    return None
            elif kind == "param":
                first.append(self.ann_type(ctx, payload))
            elif kind == "exact":
                first.append(payload)
            elif kind == "unpack":
                expr, arity = payload
                first.append(("val", "str") if self.etype(ctx, expr) == ("str_tuple", arity) else None)
            elif kind == "iteration":
                first.append(("val", "pathlib.Path") if self.etype(ctx, payload) == ("path_iterator",) else None)
            elif kind == "with":
                first.append(self._entered_type(ctx, payload))
            elif kind == "aug":
                augmented = True
            elif kind == "assign":
                value, _annotation = payload
                if value is None:
                    continue  # bare annotation `x: T` binds nothing
                if mentions_self(value):
                    deferred.append(value)
                else:
                    first.append(self.etype(ctx, value))
            else:
                return None
        if not first or any(t is None for t in first):
            return None
        # `x = None` alongside `x = "a"`: a method call on the None value raises and
        # touches nothing, so the optional join is sound.
        candidate = self._join_optional(first)
        if candidate is None:
            return None
        # `x += y` keeps the type only where the in-place operator is total on the left
        # operand (list.__iadd__, dict.__ior__).  For str/int/set it can defer to the
        # right operand's reflected method and yield anything.
        if augmented and candidate not in (("val", "list"), ("val", "dict")):
            return None
        ctx.name_types[name] = candidate
        for value in deferred:
            if self.etype(ctx, value) not in (candidate, ("none",)):
                ctx.name_types[name] = None
                return None
        return candidate

    def session_provider(self, ctx, call, *, wrapper=True):
        if not isinstance(call, ast.Call) or call.args or call.keywords:
            return False
        ident = self.identity(ctx, call.func)
        classes = {"sqlalchemy.ext.asyncio.AsyncSession", "sqlalchemy.orm.Session",
                   "sqlmodel.ext.asyncio.session.AsyncSession"}
        if ident and ident[0] == "ext":
            return ident[1] in classes
        if ident and ident[0] == "global" and self._unique(ident[1]):
            factory = self.index.aliases.get(ident[1])
            if not isinstance(factory, ast.Call):
                return False
            mod = self.module_ctx(ident[1].rpartition(".")[0])
            ctor = self.identity(mod, factory.func)
            if ctor == ("ext", "sqlalchemy.orm.scoped_session"):
                if len(factory.args) != 1 or factory.keywords or not isinstance(factory.args[0], ast.Call):
                    return False
                factory = factory.args[0]
                ctor = self.identity(mod, factory.func)
            return ctor in {("ext", "sqlalchemy.ext.asyncio.async_sessionmaker"),
                            ("ext", "sqlalchemy.orm.sessionmaker")} and all(
                kw.arg and (kw.arg != "class_" or self.identity(mod, kw.value) in
                            {("ext", cls) for cls in classes}) for kw in factory.keywords)
        if not wrapper:
            return False
        targets = self.dispatch_targets(ctx, call) or ()
        for module, fn, owner in targets:
            mod = self.module_ctx(module)
            if len(fn.decorator_list) != 1 or self.identity(mod, fn.decorator_list[0]) not in {
                    ("ext", "contextlib.asynccontextmanager"), ("ext", "contextlib.contextmanager")}:
                return False
            body = [s for s in fn.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
            if len(body) != 1 or not isinstance(body[0], (ast.With, ast.AsyncWith)):
                return False
            block = body[0]
            if len(block.items) != 1 or len(block.body) != 1:
                return False
            item = block.items[0]
            stmt = block.body[0]
            if not (isinstance(item.optional_vars, ast.Name) and isinstance(stmt, ast.Expr)
                    and isinstance(stmt.value, ast.Yield) and isinstance(stmt.value.value, ast.Name)
                    and stmt.value.value.id == item.optional_vars.id
                    and self.session_provider(self.ctx_for(module, fn, owner), item.context_expr, wrapper=False)):
                return False
        return bool(targets)

    def _entered_type(self, ctx, expr):
        """A binary reader from a concrete pathlib constructor has a standard __enter__."""
        if not (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute)
                and expr.func.attr == "open" and len(expr.args) == 1 and not expr.keywords
                and isinstance(expr.args[0], ast.Constant) and expr.args[0].value == "rb"):
            return None
        receiver = expr.func.value
        ident = self.identity(ctx, receiver)
        if ident and ident[0] == "global" and self._unique(ident[1]):
            module, _, name = ident[1].rpartition(".")
            receiver = self.module_globals[module, name][0]
            ctx = self.module_ctx(module)
        if isinstance(receiver, ast.Call) and self.identity(ctx, receiver.func) == ("ext", "pathlib.Path"):
            return ("binary_file_reader",)
        return None

    def _global_name_type(self, ctx: _Ctx, name: str):
        ident = self.identity(ctx, ast.Name(id=name, ctx=ast.Load()))
        return self._identity_value_type(ident, ctx)

    def _identity_value_type(self, ident, ctx=None):
        result = self._identity_value_type_inner(ident)
        if ctx is not None and ident is not None and ident[0] == "global":
            # a module global typed through an assumption taints whoever reads it
            ctx.type_deps |= self.module_ctx(ident[1].rpartition(".")[0]).type_deps
        return result

    def _identity_value_type_inner(self, ident):
        if ident is None:
            return None
        kind, qualified = ident
        if kind == "ext":
            return ("logger",) if qualified in LOGGER_OBJECTS else None
        if kind != "global":
            return None
        module, _, name = qualified.rpartition(".")
        key = (module, name)
        memo = self.__dict__.setdefault("_global_types", {})
        if key in memo:
            return memo[key]
        memo[key] = None
        value, annotation = self.module_globals[key]
        mctx = self.module_ctx(module)
        result = None
        if annotation is not None:
            # Declared type (A1).  It also covers later `global x` rebinding.
            result = self.ann_type(mctx, annotation)
        elif value is not None and self._unique(qualified):
            result = self.etype(mctx, value)
        if result == ("none",):
            result = None
        memo[key] = result
        return result

    def _field_type(self, q: str, attr: str):
        """Declared type of instance attribute `attr` on class q, if every declaration in
        the hierarchy agrees and nothing in the hierarchy defines it as a method."""
        classes = self._hierarchy(q)
        if classes is None or self._class_dynamic(classes):
            return None
        found = []
        for cls in classes:
            module, node = self.class_defs[cls]
            mctx = self.module_ctx(module)
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if item.name == attr:
                        return None
                    if item.name == "__init__":
                        ictx = self.ctx_for(module, item, node.name)
                        for sub in ast.walk(item):
                            target = None
                            if isinstance(sub, ast.AnnAssign):
                                target, declared = sub.target, self.ann_type(ictx, sub.annotation)
                            elif isinstance(sub, ast.Assign) and len(sub.targets) == 1:
                                target, declared = sub.targets[0], None
                            if (isinstance(target, ast.Attribute) and target.attr == attr
                                    and isinstance(target.value, ast.Name)
                                    and target.value.id == ictx.self_name):
                                found.append(declared)
                elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    if item.target.id == attr:
                        found.append(self.ann_type(mctx, item.annotation))
                elif isinstance(item, ast.Assign):
                    if any(isinstance(t, ast.Name) and t.id == attr for t in item.targets):
                        found.append(None)
        if not found or any(t is None for t in found) or len(set(found)) != 1:
            return None
        return found[0] if found[0] != ("none",) else None

    def etype(self, ctx: _Ctx, e):
        native = self._native_type(ctx, e)
        if native is not None or self.receiver_types is None:
            return native
        fact = self.receiver_types.get((ctx.module, getattr(e, "lineno", 0), getattr(e, "col_offset", -1)))
        if fact is not None:
            from .typefacts import inferred_type
            return inferred_type(self, ctx, e, fact)
        return None

    def _native_type(self, ctx, e):
        if isinstance(e, ast.Await):
            return self._call_type(ctx, e.value, awaited=True) if isinstance(e.value, ast.Call) else None
        if isinstance(e, ast.Constant):
            if e.value is None:
                return ("none",)
            return ("val", type(e.value).__name__) if type(e.value).__name__ in BUILTIN_VALUE_TYPES else None
        if isinstance(e, ast.JoinedStr):
            return ("val", "str")
        if isinstance(e, (ast.Dict, ast.DictComp)):
            return ("val", "dict")
        if isinstance(e, (ast.List, ast.ListComp)):
            return ("val", "list")
        if isinstance(e, (ast.Set, ast.SetComp)):
            return ("val", "set")
        if isinstance(e, ast.Tuple):
            return ("val", "tuple")
        if isinstance(e, ast.Name):
            guard = ctx.guards.get(e)
            if guard and self.identity(ctx, guard.func) == ("builtin", "isinstance"):
                spec = guard.args[1]
                ident = self.identity(ctx, spec)
                if ident and ((ident[0] == "ext" and ident[1] in MAPPING_TYPES | {"pathlib.Path"})
                              or (ident[0] == "builtin" and ident[1] in {
                                  "str", "bytes", "dict", "list", "tuple", "set", "frozenset"})):
                    return self.ann_type(ctx, spec)
            return self.name_type(ctx, e.id)
        if isinstance(e, ast.NamedExpr):
            return self.etype(ctx, e.value)
        if isinstance(e, ast.Compare):
            return None  # rich comparisons may return anything (SQL expressions do)
        if isinstance(e, ast.IfExp):
            return self._join_optional([self.etype(ctx, e.body), self.etype(ctx, e.orelse)])
        if isinstance(e, ast.BoolOp):
            types = [self.etype(ctx, v) for v in e.values]
            if any(t is None for t in types):
                return None
            return self._join_optional(types)
        if isinstance(e, ast.BinOp):
            left = self.etype(ctx, e.left)
            if left == ("val", "str") and isinstance(e.op, ast.Mod):
                return left
            if (left == ("val", "pathlib.Path") and isinstance(e.op, ast.Div)
                    and self.etype(ctx, e.right) in {left, ("val", "str")}):
                return left
            if (left is not None and left[0] == "val" and left[1] in ("str", "bytes", "list", "tuple")
                    and isinstance(e.op, ast.Add) and self.etype(ctx, e.right) == left):
                return left
            return None
        if isinstance(e, ast.Subscript):
            base = self.etype(ctx, e.value)
            if base in (("val", "str"), ("val", "bytes")):
                return base
            return None
        if isinstance(e, ast.Attribute):
            ident = self.identity(ctx, e)
            if ident is not None:
                return self._identity_value_type(ident, ctx)
            base_ident = self.identity(ctx, e.value)
            if base_ident and base_ident[0] == "class":
                if self._is_mapped_column(base_ident[1], e.attr):
                    return ("sqlexpr",)  # Model.column: an instrumented attribute
                return None
            base = self.etype(ctx, e.value)
            if base is None:
                return None
            if base[0] == "inst":
                return self._field_type(base[1], e.attr)
            if base[0] == "extinst" and base[1] in APP_TYPES:
                if e.attr == "root_path" and not any(self.subclasses.get(t) for t in APP_TYPES):
                    return ("val", "str")
                return None
            if base[0] == "extinst" and base[1] in REQUEST_TYPES and e.attr in REQUEST_CONTAINERS:
                return REQUEST_CONTAINERS[e.attr]
            if base[0] == "extinst" and base[1] in EXT_INSTANCE_TYPES and e.attr in EXT_INSTANCE_DATA_ATTRS:
                return ("val", "framework-data")
            if base == ("val", "pathlib.Path") and e.attr in ("parent",):
                return base
            if base == ("val", "pathlib.Path") and e.attr in ("name", "suffix", "stem"):
                return ("val", "str")
            return None
        if isinstance(e, ast.Call):
            return self._call_type(ctx, e, awaited=False)
        return None

    def exact_builtin(self, ctx: _Ctx, e, _seen=None) -> bool:
        """The value is an instance of EXACTLY a builtin type (never a subclass): it was
        produced by a literal, a comprehension, a builtin constructor call, or a local
        name only ever bound to such values.  Annotations never qualify."""
        if isinstance(e, (ast.JoinedStr, ast.Dict, ast.DictComp, ast.List, ast.ListComp,
                          ast.Set, ast.SetComp, ast.Tuple)):
            return True
        if isinstance(e, ast.Constant):
            return e.value is not None
        if isinstance(e, ast.Call):
            ident = self.identity(ctx, e.func)
            return bool(ident and ident[0] == "builtin" and ident[1] in BUILTIN_VALUE_TYPES)
        if isinstance(e, ast.Name):
            seen = _seen or set()
            if e.id in seen:
                return True
            items = ctx.bindings.get(e.id)
            if not items:
                return False
            for kind, payload in items:
                if kind == "exact" or kind == "aug":
                    continue
                if kind != "assign" or payload[0] is None:
                    return False
                if not self.exact_builtin(ctx, payload[0], seen | {e.id}):
                    return False
            return True
        return False

    def _call_type(self, ctx: _Ctx, call: ast.Call, awaited: bool):
        if self.assumptions and not self.__dict__.get("_typing_assumption"):
            self._typing_assumption = True   # binding a call types its receiver: no re-entry
            try:
                entry = self.assumption_for(ctx, call, "returns_type")
            finally:
                self._typing_assumption = False
            if entry is not None and entry.claim in self.class_defs:
                # Resolution fact: "this call returns an instance of that class".  From
                # here on the adapter analyses the class's real method bodies.
                ctx.type_deps.add(entry.key)
                return ("inst", entry.claim)
        ident = self.identity(ctx, self._callee(ctx, call))
        if ident is not None:
            kind, name = ident
            if awaited and kind != "func":
                return None
            if kind == "builtin":
                return ("val", name) if name in BUILTIN_VALUE_TYPES else None
            if kind == "class":
                return ("inst", name)
            if kind == "ext":
                if name == "os.getenv":
                    # A missing key returns the supplied default verbatim.
                    if any(isinstance(arg, ast.Starred) for arg in call.args) or any(
                            kw.arg is None for kw in call.keywords):
                        return None
                    default = (call.args[1] if len(call.args) > 1 else
                               next((kw.value for kw in call.keywords if kw.arg == "default"), None))
                    if default is None:
                        return ("val", "str")
                    return self._join_optional([("val", "str"), self.etype(ctx, default)])
                if name == SCHEME_PARAM:
                    return ("str_tuple", 2)
                if name == "json.loads" and len(call.args) == 1 and not call.keywords:
                    return ("json_value",)
                if name in SCHEDULERS and not self.subclasses.get(name):
                    return ("scheduler", SCHEDULERS[name])
                if name in LOGGER_FACTORIES:
                    return ("logger",)
                if name in EXT_VALUE_CLASSES:
                    return ("val", name)
                if name in EXT_RETURNS:
                    return ("val", EXT_RETURNS[name])
                if name in SQL_EXPR_FREE or name.startswith(SQL_PREFIXES):
                    return ("sqlexpr",)
                if name in ROUTER_TYPES | self.stub_classes:
                    return ("extinst", name)
                return None
            if kind == "func":
                module, node = self.toplevel_funcs[name]
                return self._return_type(module, node, awaited)
            return None
        if isinstance(call.func, ast.Attribute):
            attr = call.func.attr
            receiver = call.func.value
            if (attr == "get" and isinstance(receiver, ast.Attribute) and receiver.attr == "scope"
                    and call.args and isinstance(call.args[0], ast.Constant) and call.args[0].value == "app"
                    and ([kw.arg for kw in call.keywords] in ([], ["default"]))
                    and len(call.args) + len(call.keywords) <= 2
                    and all(isinstance(v, ast.Constant) and v.value is None
                            for v in [*call.args[1:], *(kw.value for kw in call.keywords)])
                    and self.etype(ctx, receiver.value) in {("extinst", t) for t in REQUEST_TYPES}
                    and not any(self.subclasses.get(t) for t in APP_TYPES)):
                return ("extinst", "starlette.applications.Starlette")
            base_ident = self.identity(ctx, call.func.value)
            if base_ident and base_ident[0] == "class":
                defs = self._method_defs(base_ident[1], attr, instance=False)
                if defs is None:
                    return None
                if not defs:
                    if attr in ("model_validate", "model_validate_json", "model_construct",
                                "from_orm", "parse_obj", "construct") and not awaited:
                        return ("inst", base_ident[1])
                    return None
                return self._agree([self._return_type(m, n, awaited) for m, n, _ in defs])
            base = self.etype(ctx, call.func.value)
            if base is None or awaited and base[0] != "inst":
                return None
            if base[0] == "val":
                if base[1] == "str" and not self.exact_builtin(ctx, call.func.value):
                    if self.subclasses.get("str") and any(
                            self._methods(cls, attr) or self._class_dynamic([cls])
                            for cls in self._descendants("str")):
                        return None
                if base[1] == "str" and attr in {"partition", "rpartition"}:
                    return ("str_tuple", 3)
                if base[1] == "pathlib.Path" and attr == "iterdir":
                    return ("path_iterator",)
                returned = VAL_METHOD_RETURNS.get((base[1], attr))
                return ("val", returned) if returned else None
            if base[0] == "sqlexpr":
                return ("sqlexpr",)
            if base[0] == "logger":
                return ("logger",) if attr in ("bind", "new", "opt", "getChild") else None
            if base[0] == "inst":
                defs = self._method_defs(base[1], attr)
                if defs is None:
                    return None
                if not defs:
                    # read-only pydantic API inherited from a trusted base
                    if awaited or self._hierarchy(base[1]) is None:
                        return None
                    if attr in ("model_dump", "dict"):
                        return ("val", "dict")
                    if attr in ("model_dump_json", "json"):
                        return ("val", "str")
                    return None
                return self._agree([self._return_type(m, n, awaited) for m, n, _ in defs])
        return None

    @staticmethod
    def _agree(types):
        if not types or any(t is None for t in types) or len(set(types)) != 1:
            return None
        return types[0] if types[0] != ("none",) else None

    def _return_type(self, module: str, node, awaited: bool):
        is_async = isinstance(node, ast.AsyncFunctionDef)
        if is_async != awaited:
            return None
        if any(isinstance(sub, (ast.Yield, ast.YieldFrom)) for sub in ast.walk(node)):
            return None
        mctx = self.module_ctx(module)
        for dec in node.decorator_list:  # a decorator may change what the call returns
            ident = self.identity(mctx, dec)
            if ident not in (("builtin", "staticmethod"), ("builtin", "classmethod"),
                             ("ext", "abc.abstractmethod"), ("ext", "typing.override"),
                             ("ext", "typing_extensions.override"), ("ext", "typing.final")):
                return None
        result = self.ann_type(mctx, node.returns)
        return None if result == ("none",) else result

    def _method_defs(self, q: str, name: str, *, exact=False, instance=True):
        """The definitions `name` may dispatch to on a receiver typed q: [(module, node,
        class name)].  None when the hierarchy is untrusted, dispatch is dynamic, the
        only candidates are abstract declarations, or the dispatch set is open.

        Dispatch is resolved per class: each class the receiver may be (q itself, or,
        unless `exact`, any repository subclass) runs the FIRST definition on its C3
        method resolution order.  An abstract declaration (see `_abstract_decl`) is
        dropped when it can never run normally: its body only raises
        NotImplementedError, or (instance receivers) the class it resolves for cannot
        be instantiated (a Protocol, or an ABC with an unresolved @abstractmethod).
        When a class's MRO cannot be linearized, this falls back to the union of every
        definition in the hierarchy (`_method_defs_all`)."""
        classes = self._ancestors(q) if exact else self._hierarchy(q)
        if classes is None or self._class_dynamic(classes):
            return None
        for cls in classes:
            for item in self.class_defs[cls][1].body:
                targets = (item.targets if isinstance(item, ast.Assign)
                           else [item.target] if isinstance(item, ast.AnnAssign) else [])
                if any(isinstance(t, ast.Name) and t.id == name for t in targets):
                    return None
        if not exact and instance and self._is_protocol(q):
            # Structural typing: any object with matching members satisfies q, not just
            # its nominal repository subclasses.  The dispatch set is open.
            return None
        candidates = [q] if exact else [q, *sorted(self._descendants(q))]
        out, declared, dropped = [], False, set()
        for cls in candidates:
            mro = self._mro(cls)
            if mro is None:
                return self._method_defs_all(q, name, exact=exact)
            owner = next((c for c in mro if self._methods(c, name)), None)
            if owner is None:
                continue          # inherited from a trusted external base, if at all
            declared = True
            module, node = self.class_defs[owner]
            defs = [(module, item, node.name) for item in self._methods(owner, name)]
            if not exact and len(defs) == 1 and (
                    self._raises_not_implemented(module, defs[0][1])
                    or (instance and self._abstract_decl(module, defs[0][1])
                        and not self._instantiable(cls))):
                dropped.add(cls)
                continue
            out.extend(d for d in defs if not any(d[1] is o[1] for o in out))
        if declared and not out:
            return None           # only abstract declarations: nothing concrete to run
        if q in dropped and self._open_hierarchy(q):
            # The receiver is known only as an abstract base and its concrete
            # implementations may come from outside the repository's class statements.
            return None
        return None if exact and len(out) > 1 else out

    # ---------------------------------------------------------------- abstract dispatch
    def _mro(self, q: str, *, include_external=False):
        """C3 linearization over repository classes (external bases are trusted leaves,
        as in `_ancestors`).  None when it does not exist."""
        cache = self.__dict__.setdefault("_mro_cache", {})
        key = (q, include_external)
        if key in cache:
            return cache[key]
        cache[key] = None   # cycle guard
        bases = self.bases.get(q, [])
        if include_external and any(not b or b[0] not in {"class", "ext", "builtin"} for b in bases):
            return None
        parents = [b[1] for b in bases if b and (include_external or b[0] == "class")]
        seqs = []
        for p in parents:
            m = self._mro(p, include_external=include_external)
            if m is None:
                return None
            seqs.append(list(m))
        seqs.append(list(parents))
        out = [q]
        while any(seqs):
            seqs = [s for s in seqs if s]
            head = next((s[0] for s in seqs if not any(s[0] in t[1:] for t in seqs)), None)
            if head is None:
                return None
            out.append(head)
            seqs = [s[1:] if s[0] == head else s for s in seqs]
        cache[key] = out
        return out

    @staticmethod
    def _stub_statements(fn):
        body = list(fn.body)
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                and isinstance(body[0].value.value, str):
            body = body[1:]
        return body

    def _raises_not_implemented(self, module: str, fn) -> bool:
        """The body never returns normally and has no effects: `raise NotImplementedError`
        (optionally with constant arguments), after an optional docstring."""
        body = self._stub_statements(fn)
        if len(body) != 1 or not isinstance(body[0], ast.Raise) or body[0].cause is not None:
            return False
        exc = body[0].exc
        if isinstance(exc, ast.Call):
            if exc.keywords or not all(isinstance(a, ast.Constant) for a in exc.args):
                return False
            exc = exc.func
        if fn.decorator_list and not all(
                self.identity(self.module_ctx(module), d) in _ABSTRACT_DECORATORS_OK
                for d in fn.decorator_list):
            return False
        return self.identity(self.module_ctx(module), exc) == ("builtin", "NotImplementedError")

    def _abstract_decl(self, module: str, fn) -> bool:
        """`@abstractmethod`, or a body of only `...` / `pass` / a docstring."""
        mctx = self.module_ctx(module)
        decorators = [self.identity(mctx, d) for d in fn.decorator_list]
        if any(d not in _ABSTRACT_DECORATORS_OK for d in decorators):
            return False      # a decorator may replace what the stub declares
        if ("ext", "abc.abstractmethod") in decorators:
            return True
        body = self._stub_statements(fn)
        return all(isinstance(s, ast.Pass) or (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant)
                                                and s.value.value is Ellipsis) for s in body)

    def _is_protocol(self, q: str) -> bool:
        return any(b in (("ext", "typing.Protocol"), ("ext", "typing_extensions.Protocol"))
                   for b in self.bases.get(q, []))

    def _instantiable(self, q: str) -> bool:
        """False only when Python itself refuses `q()`: q lists Protocol among its bases,
        or q's metaclass is ABCMeta and some name on its MRO resolves to an
        @abstractmethod.  (Bypasses such as object.__new__ or clearing
        __abstractmethods__ are not modeled.)"""
        if self._is_protocol(q):
            return False
        mro = self._mro(q)
        if mro is None:
            return True
        abcmeta = False
        for cls in mro:
            module, node = self.class_defs[cls]
            mctx = self.module_ctx(module)
            if any(b == ("ext", "abc.ABC") for b in self.bases.get(cls, [])) or any(
                    kw.arg == "metaclass" and self.identity(mctx, kw.value) == ("ext", "abc.ABCMeta")
                    for kw in node.keywords):
                abcmeta = True
        if not abcmeta:
            return True
        seen = set()
        for cls in mro:
            module, node = self.class_defs[cls]
            mctx = self.module_ctx(module)
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    names = [item.name]
                elif isinstance(item, ast.Assign):
                    names = [t.id for t in item.targets if isinstance(t, ast.Name)]
                elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name) and item.value:
                    names = [item.target.id]
                else:
                    continue
                for n in names:
                    if n in seen:
                        continue
                    seen.add(n)
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
                            self.identity(mctx, d) == ("ext", "abc.abstractmethod")
                            for d in item.decorator_list):
                        return False
        return True

    def _open_hierarchy(self, q: str) -> bool:
        """Whether instances of q may belong to classes the repository's class
        statements do not show: a dynamic subclass (`type(name, bases, ns)`,
        `types.new_class`), an ABC virtual subclass (`K.register(X)`), a class statement
        whose base is computed or unresolved but spelled like a family member, or a
        plugin load (a computed import or entry-point load in a function that also
        names a class of q's family).  Classes defined outside the repository are
        otherwise assumed not to subclass repository classes (A4)."""
        family = {q, *self._descendants(q)}
        for c in list(family):
            family.update(self._ancestors(c) or ())
        leaves = {self.class_defs[c][1].name for c in family}
        dyn = self._dynamic_class_index()
        if dyn["any_dynamic_type"] or dyn["unresolved_calls"]:
            return True
        if leaves & dyn["unresolved_leaves"]:
            return True
        if family & dyn["registered"] or family & dyn["type_bases"]:
            return True
        return any(family & named for named in dyn["plugin_functions"])

    def _dynamic_class_index(self):
        cached = self.__dict__.get("_dyn_index")
        if cached is not None:
            return cached
        out = dict(any_dynamic_type=False, unresolved_calls=False, unresolved_leaves=set(),
                   registered=set(), type_bases=set(), plugin_functions=[])
        for c, (module, node) in self.class_defs.items():
            for b, ident in zip(node.bases, self.bases.get(c, [])):
                if ident is not None:
                    continue
                expr = b.value if isinstance(b, ast.Subscript) else b
                if isinstance(expr, ast.Call):
                    out["unresolved_calls"] = True
                for x in ast.walk(expr):
                    if isinstance(x, ast.Name):
                        out["unresolved_leaves"].add(x.id)
                    elif isinstance(x, ast.Attribute):
                        out["unresolved_leaves"].add(x.attr)
        def classes_in(ctx, expr):
            found = set()
            for sub in ast.walk(expr):
                if isinstance(sub, (ast.Name, ast.Attribute)):
                    ident = self.identity(ctx, sub)
                    if ident and ident[0] == "class":
                        found.add(ident[1])
            return found
        scopes = [(self.module_ctx(m), tree) for m, (_p, tree) in self.index.modules.items()]
        scopes += [(self.ctx_for(r.module, r.node, r.owner_class), r.node)
                   for r in self.index.functions.values()]
        for ctx, scope in scopes:
            plugin = False
            for call in ast.walk(scope):
                if not isinstance(call, ast.Call):
                    continue
                ident = self.identity(ctx, call.func)
                target = ident[1] if ident else (dotted(call.func) or "")
                if ident == ("builtin", "type") and len(call.args) == 3:
                    if isinstance(call.args[1], (ast.Tuple, ast.List)):
                        bases = classes_in(ctx, call.args[1])
                        if len(bases) < len(call.args[1].elts):
                            out["any_dynamic_type"] = True
                        out["type_bases"].update(bases)
                    else:
                        out["any_dynamic_type"] = True
                elif target == "types.new_class":
                    out["any_dynamic_type"] = True
                elif isinstance(call.func, ast.Attribute) and call.func.attr == "register" and call.args:
                    base = self.identity(ctx, call.func.value)
                    if base and base[0] == "class":
                        out["registered"].add(base[1])
                if (target in _PLUGIN_LOADERS or target.split(".")[-1] in
                        ("entry_points", "iter_entry_points", "load_entry_point")):
                    if not (target == "importlib.import_module" and call.args
                            and isinstance(call.args[0], ast.Constant)):
                        plugin = True
            if plugin and not isinstance(scope, ast.Module):
                out["plugin_functions"].append(classes_in(ctx, scope))
        self.__dict__["_dyn_index"] = out
        return out

    def _super_defs(self, owner, attr):
        subtree = {owner, *self._descendants(owner)}
        ancestors = self._ancestors(owner)
        if (not ancestors or any(len(self.bases.get(cls, ())) > 1 for cls in subtree)
                or any(base != ("builtin", "object") and (not base or base[0] != "class")
                       for cls in ancestors for base in self.bases.get(cls, ()))):
            return self._method_defs_all(owner, attr)
        if self._class_dynamic(subtree | set(ancestors)):
            return None
        bases = self.bases.get(owner, ())
        if not bases or bases[0] == ("builtin", "object"):
            return []
        return self._method_defs(bases[0][1], attr, exact=True, instance=False)

    def _method_defs_all(self, q: str, name: str, *, exact=False):
        """Every definition of `name` in q's hierarchy (no MRO resolution).  Used for
        fingerprints and `super()` and as the fallback of `_method_defs`."""
        classes = self._ancestors(q) if exact else self._hierarchy(q)
        if classes is None or self._class_dynamic(classes):
            return None
        out = []
        for cls in classes:
            module, node = self.class_defs[cls]
            for item in node.body:
                # `name = something` in a class body: not a def we can read.
                targets = (item.targets if isinstance(item, ast.Assign)
                           else [item.target] if isinstance(item, ast.AnnAssign) else [])
                if any(isinstance(t, ast.Name) and t.id == name for t in targets):
                    return None
            out.extend((module, item, node.name) for item in self._methods(cls, name))
            if exact and cls == q and out:
                return out
        # Multiple inherited definitions require a resolved method resolution order.
        return None if exact and len(out) > 1 else out

    # ---------------------------------------------------------------- effect freedom
    def _decorators_ok(self, module: str, fn, owner_class) -> bool:
        mctx = self.module_ctx(module)
        for dec in fn.decorator_list:
            target = dec.func if isinstance(dec, ast.Call) else dec
            ident = self.identity(mctx, target)
            if ident and ident[0] == "builtin" and ident[1] in ("staticmethod", "classmethod"):
                continue  # `property` is deliberately absent: calling a property's value is unknown
            if ident and ident[0] == "ext" and ident[1] in DECORATOR_OK:
                continue
            if (isinstance(target, ast.Attribute) and target.attr in ROUTER_DECORATOR_METHODS
                    and (self.etype(mctx, target.value) or (None, None))[1] in ROUTER_TYPES):
                continue
            return False
        return True

    def function_free(self, module: str, fn, owner_class: str | None = None) -> bool:
        """True only if no call reachable from fn's body can touch the database."""
        registry = getattr(self.index, "registry", None)
        name = ".".join(filter(None, (module, owner_class, fn.name)))
        if registry and registry.is_bound_dispatch(name):
            return False
        if fn in self.residual_constructors:
            self._note({self.residual_constructors[fn]})
            return True
        if fn in self.certified_functions:
            return True
        key = id(fn)
        if key in self._free_cache:
            ok, deps = self._free_cache[key]
            self._note(deps)
            return ok
        if key in self._stack or key in self._tentative:
            # Coinductive assumption; only cached once the root succeeds.  Whatever this
            # node depended on was already passed up to the root's collector when it
            # was first computed, and the root's set is what every cycle member is
            # cached with.
            return True
        self._stack.append(key)
        try:
            ok, deps = self._scoped(lambda: self._body_free(module, fn, owner_class))
        finally:
            self._stack.pop()
        root = not self._stack and not self._ctor_stack
        if not ok:
            self._free_cache[key] = (False, frozenset())
        elif root:
            self._free_cache[key] = (True, deps)
            for item in self._tentative:
                self._free_cache[item] = (True, deps)
        else:
            self._tentative.add(key)
        if root:
            self._tentative = set()
        return ok

    def _body_free(self, module: str, fn, owner_class) -> bool:
        if not self._decorators_ok(module, fn, owner_class):
            return False
        ctx = self.ctx_for(module, fn, owner_class)
        for stmt in fn.body:
            for node in ast.walk(stmt):
                if isinstance(node, ast.Call):
                    if not self.call_free(ctx, node):
                        return False
                elif isinstance(node, (ast.Attribute, ast.Subscript)) and isinstance(
                        node.ctx, (ast.Store, ast.Del)):
                    if not self.store_free(ctx, node):
                        return False
        self._note(ctx.type_deps)   # every type this proof leaned on, however it was inferred
        return True

    def store_free(self, ctx: _Ctx, target) -> bool:
        """An attribute/item write that cannot be a write to a mapped row."""
        base = self.etype(ctx, target.value)
        if base is None:
            return False
        if base[0] in ("val", "logger") or (base[0] == "extinst" and base[1] in EXT_INSTANCE_TYPES | APP_TYPES):
            return True
        if base[0] == "inst":
            return not self._may_be_model_instance(base[1])
        return False

    def callable_ref_free(self, ctx: _Ctx, expr) -> bool:
        """A callable *reference* whose invocation is effect-free."""
        if isinstance(expr, ast.Lambda):
            return all(self.call_free(ctx, n) for n in ast.walk(expr.body) if isinstance(n, ast.Call))
        ident = self.identity(ctx, expr)
        if ident is None:
            return False
        kind, name = ident
        if kind == "ext" and name == "uuid.uuid4":
            return True
        if kind == "builtin":
            return name in BUILTIN_VALUE_TYPES or name in (FIRST_ORDER_BUILTINS - {"getattr", "iter", "next", "anext"})
        if kind == "func":
            module, node = self.toplevel_funcs[name]
            return self.function_free(module, node)
        if kind == "class":
            return self.class_ctor_free(name)
        if kind == "localfn":
            return True  # its body is part of the enclosing function, checked there
        return False

    def _kw_guard(self, ctx: _Ctx, call: ast.Call, allow_splat: bool = False) -> bool:
        """No callback smuggled in by keyword (or by an opaque ** splat)."""
        for kw in call.keywords:
            if kw.arg is None:
                if not allow_splat:
                    return False
            elif kw.arg in HIGHER_ORDER_KW and not isinstance(kw.value, ast.Constant):
                if not self.callable_ref_free(ctx, kw.value):
                    return False
        return True

    def call_free(self, ctx: _Ctx, call: ast.Call, tainted: frozenset = frozenset(),
                  dangerous: frozenset = frozenset()) -> bool:
        """True only when `call` provably cannot read or write a modeled table."""
        prev = self._extra_dangerous
        # Only this call site's names: nested classifications (other functions' bodies)
        # run through call_free again and install their own (empty) set.
        self._extra_dangerous = frozenset(tainted) | frozenset(dangerous)
        try:
            ok, external = self._call_free(ctx, call)
        finally:
            self._extra_dangerous = prev
        if ok and external and tainted:
            # A trusted first-order callable handed a live query object may iterate
            # (and thereby execute) it.
            # Names inside a nested call belong to that call, which is classified on
            # its own; only a query object passed directly (or inside a display) counts.
            todo = [*call.args, *(kw.value for kw in call.keywords)]
            while todo:
                node = todo.pop()
                if isinstance(node, ast.Call):
                    continue
                if isinstance(node, ast.Name) and node.id in tainted:
                    return False
                todo.extend(ast.iter_child_nodes(node))
        return ok

    def _callee(self, ctx: _Ctx, call: ast.Call):
        """The callee expression, seeing through `Cls[T](...)` generic parametrisation."""
        func = call.func
        if isinstance(func, ast.Subscript):
            ident = self.identity(ctx, func.value)
            if ident and ident[0] in ("class", "ext", "builtin"):
                return func.value
        return func

    def _dataclass_slot_store(self, ctx, call):
        """object.__setattr__(self, literal, value) writing a plain dataclass field."""
        if (not ctx.owner or ctx.fn.name != "__post_init__" or ctx.fn.decorator_list
                or len(call.args) != 3 or call.keywords
                or not isinstance(call.args[0], ast.Name) or call.args[0].id != ctx.self_name
                or self.etype(ctx, call.args[0]) != ("inst", ctx.owner)
                or not isinstance(call.args[1], ast.Constant) or not isinstance(call.args[1].value, str)
                or self._descendants(ctx.owner)):
            return False
        field = call.args[1].value
        module, cls = self.class_defs[ctx.owner]
        if field.startswith("__") or cls.bases or cls.keywords or len(cls.decorator_list) != 1:
            return False
        dec = cls.decorator_list[0]
        mctx = self.module_ctx(module)
        if (not isinstance(dec, ast.Call) or self.identity(mctx, dec.func) != ("ext", "dataclasses.dataclass")
                or not any(k.arg in {"frozen", "slots"} and isinstance(k.value, ast.Constant) and k.value.value is True
                           for k in dec.keywords)):
            return False
        scope = _Ctx.class_scope(module, cls)
        if len(scope.bindings.get(field, ())) != 1:
            return False
        declarations = [s for s in cls.body if isinstance(s, ast.AnnAssign)
                        and isinstance(s.target, ast.Name) and s.target.id == field and s.simple]
        if len(declarations) != 1:
            return False
        item = declarations[0]
        ann = item.annotation
        if isinstance(ann, ast.Constant) and isinstance(ann.value, str):
            try:
                ann = ast.parse(ann.value, mode="eval").body
            except SyntaxError:
                return False
        head = ann.value if isinstance(ann, ast.Subscript) else ann
        if isinstance(head, (ast.Name, ast.Attribute)):
            ident = self.identity(scope, head)
            if not ident or ident[0] == "global" or ident[1] in {
                    "typing.ClassVar", "typing_extensions.ClassVar", "dataclasses.InitVar"}:
                return False
        value = item.value
        if isinstance(value, ast.Call) and self.identity(scope, value.func) == ("ext", "dataclasses.field"):
            if value.args or any(kw.arg is None for kw in value.keywords):
                return False
            if any(kw.arg == "default_factory" and not self.callable_ref_free(scope, kw.value)
                   for kw in value.keywords):
                return False
            value = next((kw.value for kw in value.keywords if kw.arg == "default"), None)
        # An arbitrary class-level default can itself implement __set__.
        return value is None or isinstance(value, ast.Constant) or self.exact_builtin(scope, value)

    def _call_free(self, ctx: _Ctx, call: ast.Call) -> tuple[bool, bool]:
        func = self._callee(ctx, call)
        key, refused = self.declaration_for(ctx, call, self._extra_dangerous)
        if key and not refused:
            # Explicit user declaration (policy adapter.ignore_calls): NOT a proof.  The
            # id travels with the verdict through every cache and every caller.
            self._note({f"declared-free:{key}"})
            return True, False
        claim = self.assumption_for(ctx, call, "effects", self._extra_dangerous)
        if claim is not None and claim.claim == [] and self.irrelevance_refusal(
                ctx, call, claim.id, self._extra_dangerous) is None:
            # `effects: []` from the assumptions file: an assumption (or a reviewed fact),
            # recorded under its id wherever this verdict travels.
            self._note({claim.key})
            return True, False
        # No declaration, or a refused one: classify the call on its own merits.  A
        # refused declaration contributes nothing -- the oracle must prove it or not.
        ident = self.identity(ctx, func)
        if ident is not None:
            kind, name = ident
            if kind == "builtin":
                return self._builtin_free(ctx, name, call), True
            if kind == "ext":
                return self._ext_free(ctx, name, call), True
            if kind == "func":
                module, node = self.toplevel_funcs[name]
                return self.function_free(module, node), False
            if kind == "class":
                return self.class_ctor_free(name), False
            if kind == "localfn":
                return True, False
            return False, False
        if not isinstance(func, ast.Attribute):
            return False, False
        attr = func.attr
        # AnyIO's concrete Path wraps pathlib.Path; exists() dispatches that
        # path's filesystem probe in a worker thread. Keep the trust decision
        # local to this operation on a directly constructed receiver.
        if (attr == "exists" and not call.args and not call.keywords
                and isinstance(func.value, ast.Call)
                and self.identity(ctx, func.value.func) == ("ext", "anyio.Path")):
            return True, True
        if (isinstance(func.value, ast.Call) and not (func.value.args or func.value.keywords) and ctx.owner
                and self.identity(ctx, func.value.func) == ("builtin", "super")):
            defs = self._super_defs(ctx.owner, attr)
            if defs is None:
                return False, False
            others = [d for d in defs if d[1] is not ctx.fn]
            if not all(self.function_free(module, node, cls) for module, node, cls in others):
                return False, False
            trusted_external = (CONSTRUCTION_METHODS | PYDANTIC_READONLY_METHODS
                                | PYDANTIC_CLASS_METHODS)
            return bool(others) or attr in trusted_external, False
        base_ident = self.identity(ctx, func.value)
        if base_ident == ("builtin", "object") and attr == "__setattr__":
            return self._dataclass_slot_store(ctx, call), True
        if base_ident and base_ident[0] == "class":
            return self._class_method_free(base_ident[1], attr), False
        if base_ident and base_ident[0] == "builtin" and base_ident[1] in BUILTIN_VALUE_TYPES:
            if self.receiver_types is not None and call.args and self._native_type(ctx, call.args[0]) is None:
                from .receiver_types import MUTATORS, private_literal
                if attr in MUTATORS and not private_literal(ctx, call.args[0], self):
                    return False, True
            # unbound method of a builtin type: dict.fromkeys, str.join, bytes.fromhex
            return self._kw_guard(ctx, call), True
        base = self.etype(ctx, func.value)
        if base is None:
            return False, False
        return self._method_free(ctx, call, base)

    def _method_free(self, ctx, call, base):
        func = call.func
        attr = func.attr
        if base[0] == "union":
            return all(self._method_free(ctx, call, member)[0] for member in base[1]), True
        if (self.receiver_types is not None and base[0] in {"val", "json_value", "mapping"}
                and self._native_type(ctx, func.value) is None):
            from .receiver_types import MUTATORS, private_literal
            if attr in MUTATORS and not private_literal(ctx, func.value, self):
                return False, True
        if base[0] == "mapping":
            if attr not in MAPPING_METHODS or not self._kw_guard(ctx, call):
                return False, True
            bases = set(MAPPING_TYPES)
            if base[1] in {"typing.Mapping", "collections.abc.Mapping",
                           "typing.MutableMapping", "collections.abc.MutableMapping"}:
                bases.update(MAPPING_DICT_BASES)
            hooks = (attr, "__getattribute__", "__getitem__", "__missing__", "__iter__", "__len__")
            return self._overrides_free(bases, hooks), True
        if base == ("json_value",):
            # The standard decoder yields exact builtin values. A missing
            # method raises; no application override can run on this receiver.
            return attr in JSON_METHODS and self._kw_guard(ctx, call), True
        if base == ("binary_file_reader",):
            return attr == "read" and not call.args and not call.keywords, True
        if base[0] == "val":
            if base[1] in PATH_TYPES and attr not in PATH_READ_METHODS:
                if attr == "open" and self._entered_type(ctx, call) == ("binary_file_reader",):
                    return True, True
                return False, True
            if (base[1], attr) in VAL_HIGHER_ORDER_METHODS or not self._kw_guard(ctx, call):
                return False, True
            if self.exact_builtin(ctx, func.value):
                return True, True
            # A declared `dict`/`list`/... may hold a repository subclass (A1): every
            # override of this method in such a subclass must be effect-free too.
            hooks = {attr, "__getattribute__"}
            if not hasattr(getattr(_builtins, base[1], None), attr):
                hooks.add("__getattr__")
            if base[1] == "dict":
                hooks.update(("__getitem__", "__missing__"))
            return self._overrides_free((base[1],), hooks), True
        if base[0] == "logger":
            return self._loggers_free() and self._kw_guard(ctx, call), True
        if base[0] == "sqlexpr":
            return self._kw_guard(ctx, call), True
        if base[0] == "extinst":
            if self.subclasses.get(base[1]):
                return False, True
            row = self.stubs.get(base[1] + "." + attr) or self.stubs.get(base[1] + ".*")
            if row and row["kind"] == "method":
                return self._stub_free(ctx, call, row), True
            if base[1] + "." + attr in EXT_FREE_EXACT:
                return self._kw_guard(ctx, call), True
            if base[1] not in EXT_INSTANCE_TYPES or base[1] in ROUTER_TYPES | APP_TYPES:
                return False, True
            return self._kw_guard(ctx, call), True
        if base[0] == "inst":
            return self._inst_method_free(base[1], attr), False
        return False, False

    def _overrides_free(self, roots, hooks):
        for root in roots:
            for cls in self._descendants(root):
                module, node = self.class_defs[cls]
                if cls not in self._class_bindings:
                    self._class_bindings[cls] = _Ctx.class_scope(module, node).bindings
                bindings = self._class_bindings[cls]
                for hook in hooks:
                    if hook not in bindings:
                        continue
                    if hook in {"__getattribute__", "__getattr__"}:
                        return False  # a getter may return an arbitrary callable
                    definitions = self._methods(cls, hook)
                    if (len(bindings[hook]) != 1 or len(definitions) != 1
                            or not self.function_free(module, definitions[0], node.name)):
                        return False
        return True

    def _loggers_free(self) -> bool:
        """A log call runs every installed handler/filter/formatter.  If the repository
        defines one (a subclass of something in `logging`), all of its methods must be
        effect-free, otherwise logging itself may write to the database."""
        if self.certified_logging:
            return True
        if getattr(self, "residual_logging", None):
            self._note({self.residual_logging.key})
            return True
        cached = self.__dict__.get("_loggers_free_cache")
        if cached is not None:
            self._note(cached[1])
            return cached[0]
        return self._loggers_free_compute()

    def _loggers_free_compute(self) -> bool:
        self._deps.append(set())
        ok = True
        for cls in sorted(self.logging_classes()):
            module, node = self.class_defs[cls]
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if not self.function_free(module, item, node.name):
                        ok = False
        deps = frozenset(self._deps.pop())
        if ok:
            self._note(deps)
        if not self._stack and not self._ctor_stack:
            self._loggers_free_cache = (ok, deps if ok else frozenset())
        return ok

    def _builtin_free(self, ctx: _Ctx, name: str, call: ast.Call) -> bool:
        if _is_exception_builtin(name):
            return True
        if name in ("setattr", "delattr"):
            if not call.args:
                return False
            base = self.etype(ctx, call.args[0])
            if base is None:
                return False
            if base[0] == "inst":
                return not self._may_be_model_instance(base[1])
            return base[0] == "val" or (base[0] == "extinst" and base[1] in EXT_INSTANCE_TYPES | APP_TYPES)
        if name not in FIRST_ORDER_BUILTINS:
            return False
        if name == "iter" and len(call.args) != 1:
            return False
        return self._kw_guard(ctx, call, allow_splat=name == "dict")

    def _stub_free(self, ctx, call, row):
        if any(isinstance(a, ast.Starred) for a in call.args) or any(k.arg is None for k in call.keywords):
            return False
        values = dict(zip(row["parameters"], call.args))
        values.update((kw.arg, kw.value) for kw in call.keywords)
        callbacks = set()
        for name in row.get("callbacks", []):
            arg = values.get(name)
            if arg is None or (ident := self.identity(ctx, arg)) and ident[0] == "localfn":
                return False
            if not self.callable_ref_free(ctx, arg):
                return False
            callbacks.add(arg)
        guarded = ast.Call(func=call.func, args=[a for a in call.args if a not in callbacks],
                           keywords=[k for k in call.keywords if k.value not in callbacks])
        if self.irrelevance_refusal(ctx, guarded, row["symbol"], self._extra_dangerous):
            return False
        if row["effect"] == "orm_only":
            plain = {("val", t) for t in ("str", "bytes", "bool", "int", "float")} | {("none",)}
            if not self.orm_only or any(self.etype(ctx, arg) not in plain for arg in
                                        [*guarded.args, *(kw.value for kw in guarded.keywords)]):
                return False
            self._note({"adapter:orm_session_only"})
        if row["provenance"] == "drafted":
            self._note({"stub-drafted:" + row["symbol"]})
        return True

    def _ext_free(self, ctx: _Ctx, name: str, call: ast.Call) -> bool:
        row = self.stubs.get(name)
        if row:
            # Unbound methods have a different receiver/argument layout.
            return row["kind"] != "method" and self._stub_free(ctx, call, row)
        if name in NEUTRAL["select_builder"]:
            # Known entity and literal projections only. Execution and query
            # escapes are checked separately by the adapter and totality sweep.
            return not call.keywords and all(
                isinstance(arg, ast.Constant) or
                ((entity := self.identity(ctx, arg)) and entity[0] == "class" and self.is_model_class(entity[1]))
                for arg in call.args)
        if name in NEUTRAL["pydantic_base"]:
            return self._kw_guard(ctx, call)
        path_class, _, method = name.rpartition(".")
        if path_class in PATH_TYPES and method not in PATH_READ_METHODS:
            return False
        if name not in EXT_FREE_EXACT and (
                name in NEUTRAL["orm_only"] or name.startswith(tuple(NEUTRAL["orm_only_prefix"]))):
            if not self.orm_only or not self._kw_guard(ctx, call):
                return False
            # HTTP clients accept custom auth flows, streaming content, and
            # transports. Restrict this premise to plain requests.
            if name.startswith("httpx.") and (len(call.args) > 2 or any(
                    kw.arg not in {"url", "method", "timeout", "follow_redirects"} for kw in call.keywords)
                    or any(self.etype(ctx, a) not in {("val", t) for t in ("str", "float", "int", "bool")}
                           for a in [*call.args, *(kw.value for kw in call.keywords)])):
                return False
            if not self.irrelevance_refusal(ctx, call, name, self._extra_dangerous):
                self._note({"adapter:orm_session_only"})
                return True
            return False
        if name in {"threading.Lock", "threading.RLock"}:
            return not call.args and not call.keywords
        if name == "anyio.Path":
            return not call.keywords and self._kw_guard(ctx, call)
        if name in ("asyncio.to_thread", "anyio.to_thread.run_sync"):
            return bool(call.args) and self.callable_ref_free(ctx, call.args[0]) and self._kw_guard(ctx, call)
        if name in EXT_NOT_FREE:
            if name in ("re.sub", "re.subn") and len(call.args) >= 2:
                return self.etype(ctx, call.args[1]) == ("val", "str") and self._kw_guard(ctx, call)
            return False
        if name == "collections.defaultdict":
            return not call.args or (
                isinstance(call.args[0], ast.Name)
                and self.identity(ctx, call.args[0]) in {("builtin", t) for t in BUILTIN_VALUE_TYPES})
        if (name in EXT_FREE_EXACT or name in EXT_VALUE_CLASSES or name in SQL_EXPR_FREE
                or name in LOGGER_FACTORIES
                or name.startswith(SQL_PREFIXES)
                or name.startswith(EXT_FREE_MODULES)
                or any(name.startswith(obj + ".") for obj in LOGGER_OBJECTS)):
            return self._kw_guard(ctx, call)
        return False

    def _inst_method_free(self, q: str, attr: str) -> bool:
        defs = self._method_defs(q, attr)
        if defs is None:
            return False
        if defs:
            return all(self.function_free(module, node, cls) for module, node, cls in defs)
        # Not defined anywhere in the repository hierarchy: inherited from a trusted
        # external base (pydantic/enum/builtin).  Trust only read-only framework methods.
        if attr not in PYDANTIC_READONLY_METHODS:
            return False
        return all(self.class_ctor_free(cls) for cls in [q, *self._descendants(q)])

    def _class_method_free(self, q: str, attr: str) -> bool:
        defs = self._method_defs(q, attr, instance=False)
        if defs is None:
            return False
        if defs:
            return all(self.function_free(module, node, cls) for module, node, cls in defs)
        if attr not in PYDANTIC_CLASS_METHODS:
            return False
        return all(self.class_ctor_free(cls) for cls in [q, *self._descendants(q)])

    # ---------------------------------------------------------------- dispatch
    def dispatch_targets(self, ctx: _Ctx, call: ast.Call):
        """Every repository definition `call` may dispatch to, as (module, node, class
        name), or None when the callee is not a statically identified repository
        function/method.  More than one entry means overriding definitions exist."""
        func = call.func
        ident = self.identity(ctx, func)
        if ident is not None:
            if ident[0] == "func":
                module, node = self.toplevel_funcs[ident[1]]
                return [(module, node, None)]
            return None
        if not isinstance(func, ast.Attribute):
            return None
        base_ident = self.identity(ctx, func.value)
        if base_ident and base_ident[0] == "class":
            return self._method_defs(base_ident[1], func.attr, instance=False) or None
        base = self.etype(ctx, func.value)
        if base is not None and base[0] == "inst":
            return self._method_defs(base[1], func.attr) or None
        return None

    def logging_classes(self):
        return {cls for base in self.subclasses if base.startswith(("logging.", "structlog."))
                for cls in self._descendants(base)}

    def is_logging_hub(self, symbol):
        return symbol == "<logging>" or (symbol.startswith(("logging.", "structlog."))
                                         and symbol in self.subclasses and symbol not in self.class_defs)

    def _symbol_roots(self, symbol):
        if self.is_logging_hub(symbol):
            return self.logging_classes()
        owner, _, name = symbol.rpartition(".")
        if owner in self.class_defs:
            return {f"{m}.{c}.{n.name}" for m, n, c in self._method_defs_all(owner, name) or ()} or {symbol}
        return {symbol}

    def certificate_roots(self, symbol):
        owner, _, method = symbol.rpartition(".")
        if owner in self.class_defs:
            defs = self._method_defs_all(owner, method, exact=True)
            return {f"{m}.{c}.{fn.name}" for m, fn, c in defs or ()}
        return self._symbol_roots(symbol)

    def _closure(self, roots, local_refs=None, *, exact_methods=False):
        seen = set()
        pending = list(roots)
        exact_pending = []
        expanded = set()
        included_logging = False
        while pending or exact_pending:
            exact_edge = not pending
            symbol = exact_pending.pop() if exact_edge else pending.pop()
            if symbol in seen and (exact_edge or symbol in expanded):
                continue
            if not exact_edge:
                expanded.add(symbol)
            if symbol in self.class_defs:
                seen.add(symbol)
                for cls in self._ancestors(symbol) or [symbol]:
                    _, node = self.class_defs[cls]
                    for item in node.body:
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            if symbol in roots or self._construction_method(item):
                                pending.append(f"{cls}.{item.name}")
                            continue
                        for sub in ast.walk(item):
                            if isinstance(sub, ast.keyword) and sub.arg in {"factory", "default_factory"}:
                                callback = self.identity(self.module_ctx(self.class_defs[cls][0]), sub.value)
                                if callback and callback[0] in {"class", "func"}:
                                    pending.append(callback[1])
                        if isinstance(item, ast.AnnAssign):
                            typ = self.ann_type(self.module_ctx(self.class_defs[cls][0]), item.annotation)
                            if typ and typ[0] == "inst":
                                pending.append(typ[1])
                continue
            ref = (local_refs or {}).get(symbol) or self.index.functions.get(symbol)
            if ref is None:
                continue
            seen.add(symbol)
            ctx = self.ctx_for(ref.module, ref.node, ref.owner_class)
            if ctx.owner and not exact_edge and not (exact_methods and symbol in roots):
                overrides = self._method_defs_all(ctx.owner, ref.node.name) or []
                pending.extend(f"{m}.{c}.{n.name}" for m, n, c in overrides)
            scopes = [(ctx, stmt) for stmt in ref.node.body]
            scopes.extend((self.module_ctx(ref.module), d) for d in ref.node.decorator_list)
            for scope, stmt in scopes:
                for call in ast.walk(stmt):
                    if not isinstance(call, ast.Call):
                        continue
                    ident = self.identity(scope, self._callee(scope, call))
                    if ident and ident[0] == "class":
                        pending.append(ident[1])
                    func = call.func
                    if (not included_logging and isinstance(func, ast.Attribute)
                            and self.etype(scope, func.value) == ("logger",)):
                        # External logger dispatch invokes repository hooks. Walk the
                        # methods even if a class was already visited as a constructor.
                        included_logging = True
                        for cls in self.logging_classes():
                            pending.append(cls)
                            pending.extend(f"{cls}.{m.name}" for m in self.class_defs[cls][1].body
                                           if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)))
                    if (scope.owner and isinstance(func, ast.Attribute) and isinstance(func.value, ast.Call)
                            and self.identity(scope, func.value.func) == ("builtin", "super")):
                        if not (func.value.args or func.value.keywords):
                            exact_pending.extend(f"{m}.{c}.{n.name}" for m, n, c in
                                                 self._super_defs(scope.owner, func.attr) or ())
                        else:
                            pending.extend(f"{m}.{c}.{n.name}" for m, n, c in
                                           self._method_defs_all(scope.owner, func.attr) or ())
                    for arg in [*call.args, *(k.value for k in call.keywords)]:
                        callback = self.identity(scope, arg)
                        if callback and callback[0] == "func":
                            pending.append(callback[1])
                    for m, n, c in self.dispatch_targets(scope, call) or ():
                        pending.append(".".join(filter(None, (m, c, n.name))))
        return sorted(seen)

    def resolved_closure(self, symbol):
        return self._closure(self._symbol_roots(symbol))

    def _needs_decorator_check(self, module, fn, owner):
        return not self._decorators_ok(module, fn, owner) or any(
            isinstance(d, ast.Call) and self.identity(self.module_ctx(module), d.func)
            in {("ext", "functools.lru_cache"), ("ext", "functools.cache")} for d in fn.decorator_list)

    def _call_hole(self, ctx, call):
        func = call.func
        ident = self.identity(ctx, self._callee(ctx, call))
        if self._kernel_call(ctx, call) or self.index.direct_db_call(call, self._db_like_names(ctx)):
            return "db_kernel", {}
        if ident in (("ext", "importlib.import_module"), ("builtin", "__import__"),
                     ("ext", "builtins.__import__")):
            return "dynamic_import", {"callee": ident[1]}
        if ident == ("ext", "typing.get_type_hints"):
            return "annotation_eval", {"callee": ident[1]}
        targets = self.dispatch_targets(ctx, call)
        if targets:
            for m, n, c in targets:
                if self._needs_decorator_check(m, n, c):
                    return "decorated_call", {"callee": ".".join(filter(None, (m, c, n.name))),
                                              "decorators": ", ".join(map(ast.unparse, n.decorator_list))}
            return None
        if ident and ident[0] == "class" and self._class_ctor_free(ident[1], check_methods=False):
            return None
        if self.call_free(ctx, call):
            return None
        if isinstance(func, ast.Call) and self.identity(ctx, func.func) == ("builtin", "getattr"):
            if len(func.args) == 2 and not func.keywords:
                receiver = func.args[0]
                return "dynamic_attr_call", {"receiver": ast.unparse(receiver),
                                             "receiver_type": str(self.etype(ctx, receiver))}
        if ident and ident[0] == "ext":
            return "external_symbol", {"symbol": ident[1]}
        if isinstance(func, ast.Attribute):
            base = self.etype(ctx, func.value)
            if base is None:
                return "untyped_receiver", {"method": func.attr}
            if base[0] == "inst":
                classes = self._hierarchy(base[1])
                if classes and not self._class_dynamic(classes) and not any(
                        self._methods(cls, func.attr) for cls in classes):
                    return "callable_attribute", {"attr": func.attr, "owner": base[1]}
        return "other", {}

    def _holes(self, closure, roots, seen, *, inspect_construction=True, local_refs=None):
        holes = {}
        for symbol in closure:
            ref = (local_refs or {}).get(symbol) or self.index.functions.get(symbol)
            if inspect_construction and not ref and symbol in self.class_defs and symbol in roots:
                module, cls = self.class_defs[symbol]
                structural = self._scoped(lambda: self._class_ctor_free(symbol, check_methods=False))[0]
                if not structural:
                    path = self.index.modules[module][0].relative_to(self.index.repo)
                    site = f"{path}:{cls.lineno}:{cls.col_offset}"
                    holes[site, "other", cls.name] = Hole(site, symbol, cls.name, "other")
            if not ref or ref.node in seen:
                continue
            seen.add(ref.node)
            ctx = self.ctx_for(ref.module, ref.node, ref.owner_class)

            def emit(node, kind, detail):
                expr = ast.unparse(node)
                site = f"{ref.file}:{node.lineno}:{node.col_offset}"
                hole = Hole(site, symbol, expr[:512], kind, tuple(sorted(detail.items())))
                holes[site, kind, hole.expr] = hole

            root_method = symbol in roots or symbol.rpartition(".")[0] in closure
            if root_method and self._needs_decorator_check(ref.module, ref.node, ref.owner_class):
                emit(ref.node.decorator_list[0], "decorated_call",
                     {"callee": symbol, "decorators": ", ".join(map(ast.unparse, ref.node.decorator_list))})
            registry = getattr(self.index, "registry", None)
            if registry and registry.bindings and symbol in registry.guarded_forward:
                guard = registry.guarded_forward[symbol][3]
                emit(guard.test, "branch_on_binding", {})
            for stmt in ref.node.body:
                for node in ast.walk(stmt):
                    if isinstance(node, ast.Call):
                        failure = self._call_hole(ctx, node)
                        if failure:
                            emit(node, *failure)
                    elif isinstance(node, (ast.Attribute, ast.Subscript)) and isinstance(
                            node.ctx, (ast.Store, ast.Del)) and not self.store_free(ctx, node):
                        base = self.etype(ctx, node.value)
                        mapped = base and base[0] == "inst" and self._may_be_model_instance(base[1])
                        emit(node, "db_kernel" if mapped else "other", {})
                    elif isinstance(node, (ast.Global, ast.Nonlocal)) or (
                            isinstance(node, ast.ImportFrom) and any(a.name == "*" for a in node.names)):
                        emit(node, "other", {})
                    elif isinstance(node, ast.If) and registry and any(
                            registry.lookup(ctx, c) for c in ast.walk(node.test) if isinstance(c, ast.Call)):
                        emit(node.test, "branch_on_binding", {})
        return [holes[key] for key in sorted(holes)]

    def function_holes(self, module, fn, owner_class=None, *, _seen=None):
        symbol = ".".join(filter(None, (module, owner_class, fn.name)))
        roots = self._symbol_roots(symbol)
        file = str(self.index.modules[module][0].relative_to(self.index.repo))
        local = {symbol: SimpleNamespace(module=module, node=fn, file=file, owner_class=owner_class)}
        return self._holes(self._closure(roots, local), roots, set() if _seen is None else _seen,
                           local_refs=local)

    def symbol_holes(self, symbol):
        roots = self.certificate_roots(symbol)
        closure = self._closure(roots, exact_methods=True)
        return closure, self._holes(closure, roots, set(), inspect_construction=not self.is_logging_hub(symbol))

    def receiver_is_class_object(self, ctx: _Ctx, call: ast.Call) -> bool:
        func = call.func
        if not isinstance(func, ast.Attribute):
            return False
        ident = self.identity(ctx, func.value)
        return bool(ident and ident[0] == "class")

    # -------------------------------------------------- policy declarations (binding)
    def binding_key(self, ctx: _Ctx, call: ast.Call, names) -> str | None:
        """The entry of `names` (policy ignore_calls / helpers keys) that names THIS call.

        A declaration binds by the callee's exact written spelling or by its resolved
        qualified identity.  A bare leaf name binds only to a callee the adapter cannot
        resolve to repository source (an unreadable receiver such as `vendor.emit`):
        it must never silently apply to an unrelated same-named repository function."""
        if not names:
            return None
        func = self._callee(ctx, call)
        spelling = dotted(func)
        if spelling and spelling in names:
            return spelling
        ident = self.identity(ctx, func)
        qualified = ident[1] if ident and ident[0] in ("func", "class", "ext", "global") else None
        if qualified and qualified in names:
            return qualified
        leaf = spelling.split(".")[-1] if spelling else (
            func.attr if isinstance(func, ast.Attribute) else None)
        if not leaf or leaf not in names:
            return None
        in_repo = bool(ident and ident[0] in ("func", "class", "localfn")) or bool(
            self.dispatch_targets(ctx, call))
        return None if in_repo else leaf

    def _db_like_names(self, ctx: _Ctx) -> set[str]:
        """Parameters of the enclosing function that hold a database handle."""
        if hasattr(ctx, "db_names"):
            return ctx.db_names
        fn = ctx.fn
        if fn is None or not hasattr(fn, "args"):
            return set()
        out = set()
        a = fn.args
        for arg in [*a.posonlyargs, *a.args, *a.kwonlyargs]:
            ann = (dotted(arg.annotation) or "").lower() if arg.annotation is not None else ""
            annotation = arg.annotation
            if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
                try:
                    annotation = ast.parse(annotation.value, mode="eval").body
                except SyntaxError:
                    annotation = None
            session_type = annotation and any(
                ident and ident[0] == "ext" and ident[1].split(".")[0] in {"sqlalchemy", "sqlmodel"}
                and ident[1].split(".")[-1] in {"Session", "AsyncSession"}
                for n in ast.walk(annotation) if isinstance(n, (ast.Name, ast.Attribute))
                for ident in [self.identity(self.module_ctx(ctx.module), n)])
            if arg.arg in {"db", "session"} or "session" in ann or session_type:
                out.add(arg.arg)
        ctx.db_names = out
        return out

    def declaration_for(self, ctx: _Ctx, call: ast.Call, dangerous=frozenset()):
        """(key, refusal) for the policy `adapter.ignore_calls` declaration naming `call`.

        (None, None)  no declaration names this call.
        (key, None)   the declaration applies: the call may be treated as data-irrelevant
                      (recorded as an assumption by the caller, never as a proof).
        (key, why)    a declaration names it but is REFUSED; the call must then be
                      classified on its own merits, exactly as if undeclared.

        A declaration may only suppress what the adapter cannot otherwise see, and only
        when the call cannot reach the database through what it is handed:
          2c  refuted if the callee resolves to repository code that visibly reads or
              writes the database;
          2a  refused if the call is handed a db/session handle, a live query, a tracked
              row, a model class or a callable, or is a method on such a receiver."""
        key = self.binding_key(ctx, call, self.declared_free)
        if key is None:
            return None, None
        return key, self.irrelevance_refusal(ctx, call, key, dangerous)

    # ---------------------------------------------------------------- assumptions file
    def call_symbol(self, ctx: _Ctx, call: ast.Call) -> str | None:
        """Resolved identity of the callee: a qualified function/class/external name, or
        `<qualified class>.<method>` for a method on a receiver of known class.  None when
        the callee has no static identity (it can then only be named as a `site`)."""
        func = self._callee(ctx, call)
        ident = self.identity(ctx, func)
        if ident is not None:
            return ident[1] if ident[0] in ("func", "class", "ext", "global") else None
        if isinstance(func, ast.Attribute):
            base_ident = self.identity(ctx, func.value)
            if base_ident and base_ident[0] == "class":
                return f"{base_ident[1]}.{func.attr}"
            base = self.etype(ctx, func.value)
            if base is not None and base[0] in {"inst", "extinst"}:
                return f"{base[1]}.{func.attr}"
        return None

    @staticmethod
    def enclosing_symbol(ctx: _Ctx) -> str | None:
        if ctx.fn is None:
            return None
        return f"{ctx.owner or ctx.module}.{ctx.fn.name}"

    def call_target(self, ctx: _Ctx, call: ast.Call) -> str:
        """What an assumption has to name to cover this call."""
        if isinstance(call.func, ast.Attribute) and self.etype(ctx, call.func.value) == ("logger",):
            return "<logging>"
        return self.call_symbol(ctx, call) or (
            f"{self.enclosing_symbol(ctx)} :: {ast.unparse(call.func)}")

    def _kernel_call(self, ctx: _Ctx, call: ast.Call, dangerous=frozenset()) -> bool:
        """The database kernel is adapter semantics: no assumption ever applies to a call
        on a session/db/query receiver or to a statement constructor."""
        func = self._callee(ctx, call)
        ident = self.identity(ctx, func)
        if ident and ident[0] == "ext" and ident[1].split(".")[0] in ("sqlalchemy", "sqlmodel"):
            return True
        if isinstance(func, ast.Attribute):
            recv = dotted(func.value)
            bad = set(dangerous) | self._db_like_names(ctx) | {"db", "session"}
            if recv and (recv in bad or recv.split(".")[0] in bad
                         or recv.split(".")[-1] in ("db", "session")):
                return True
        return False

    def assumption_for(self, ctx: _Ctx, call: ast.Call, kind: str, dangerous=frozenset()):
        """The entry of the assumptions file that makes a `kind` claim about THIS call, or
        None.  Binding is by exact call site or by the callee's resolved identity; an
        unresolvable target, a short name or another module's namesake never binds."""
        entries = self.assumptions
        if not entries or ctx is None:
            return None
        entry = None
        if entries.by_site and ctx.fn is not None:
            entry = entries.by_site.get(
                (self.enclosing_symbol(ctx), ast.unparse(call.func)), {}).get(kind)
        if entry is None and entries.by_symbol:
            symbol = self.call_symbol(ctx, call)
            if symbol is not None:
                entry = entries.by_symbol.get(symbol, {}).get(kind)
        if entry is None or entry.status == "unbound":
            return None
        if self._kernel_call(ctx, call, dangerous):
            return None
        return entry

    def irrelevance_refusal(self, ctx: _Ctx, call: ast.Call, key: str, dangerous=frozenset()):
        """Why a "this call touches no data" claim must NOT apply at this call site, or
        None when it may.  Shared by policy ignore_calls and `effects: []` assumptions."""
        return next((reason for _, reason in self.irrelevance_objections(ctx, call, key, dangerous)), None)

    def irrelevance_objections(self, ctx, call, key, dangerous=frozenset()):
        """Independent source, handle and callback contradictions for a no-effects claim."""
        for module, node, cls in (self.dispatch_targets(ctx, call) or []):
            ref = SimpleNamespace(module=module, node=node, file="",
                                  owner_class=cls.rsplit(".", 1)[-1] if cls else None)
            if self.index.function_may_touch_db(ref):
                yield "R4", f"{key} is declared data-irrelevant but visibly reads or writes the database"
        bad = set(dangerous) | self._db_like_names(ctx)
        func = self._callee(ctx, call)
        if isinstance(func, ast.Attribute):
            recv = dotted(func.value)
            if recv and (recv in bad or recv.split(".")[0] in bad):
                yield "R2", f"{key} is called on a database handle, live query or tracked row"
        for kw in call.keywords:
            if kw.arg in HIGHER_ORDER_KW and not isinstance(kw.value, ast.Constant):
                yield "R3", f"{key} is handed a callback ({kw.arg}=)"
        for value in [*call.args, *(kw.value for kw in call.keywords)]:
            for node in ast.walk(value):
                if isinstance(node, ast.Lambda):
                    yield "R3", f"{key} is handed a callable"
                if not isinstance(node, ast.Name):
                    continue
                if node.id in bad:
                    yield "R2", f"{key} is handed {node.id} (a database handle, live query or tracked row)"
                if node.id in self.models:
                    yield "R2", f"{key} is handed the model class {node.id}"
                ident = self.identity(ctx, node)
                if ident and ident[0] in ("func", "localfn"):
                    yield "R3", f"{key} is handed a callable ({node.id})"
