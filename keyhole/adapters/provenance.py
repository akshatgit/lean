"""Value provenance for the FastAPI adapter: where a lookup key, or a returned value,
comes from.  Used for two things, both deliberately narrow:

1. Configuration keys.  A field of a pydantic `BaseSettings` object is server
   configuration.  `ConfigIndex` decides, once per repository, which settings fields are
   never written from code outside their own class (no attribute store, `setattr`,
   constructor keyword or `**` splat, `model_copy(update=...)` or `model_validate`), so
   the adapter can name them as `config:<Class>.<FIELD>` terms instead of dropping them.

2. Caller rows.  An origin says what a value is, on the current path:

     ("none",)                      the literal None
     ("caller", eids, principal)    a row read by a credential- or config-keyed lookup
                                    (one of the read effects `eids`), or, if `principal`,
                                    the function's principal argument itself
     ("callers", eids)              a result list of such a lookup
     ("struct", cls, fields)        a plain repository object built as cls(k=v, ...)
     ("secret",)                    a raw request credential (API key, bearer token)
     ("cred",)                      a server-verified identity value (verified JWT claims,
                                    a column of a caller row)
     ("config",)                    a server configuration value
     ("params", names)              one of this helper's parameters, unchanged or through
                                    a credential-preserving transform (hash, encode)
     ("rowfield", pairs)            a column of a row whose read is keyed by helper
                                    parameters (pairs of (param, column)); verified once
                                    those resolve to a credential or config value

   A "caller" origin only says which reads the row may come from; it is the caller's
   row only if each of those reads is keyed by a credential or config value, which is
   checked where the identity is used (the principal-dependency boundary).

   Unknown is None.  `join` is the path merge: a name or return keeps an origin only if
   every path agrees on its kind; anything else is unknown.
"""
from __future__ import annotations

import ast

NONE = ("none",)
SECRET = ("secret",)
NONEMPTY_SECRET = ("nonempty-secret",)
CRED = ("cred",)
CONFIG = ("config",)

BASE_SETTINGS = {
    "pydantic_settings.BaseSettings", "pydantic_settings.main.BaseSettings",
    "pydantic.BaseSettings", "pydantic.v1.BaseSettings", "pydantic.env_settings.BaseSettings",
}
# fastapi.security request-credential extractors (and their repository subclasses).
SECURITY_SCHEMES = {
    "fastapi.security.APIKeyHeader", "fastapi.security.APIKeyQuery", "fastapi.security.APIKeyCookie",
    "fastapi.security.OAuth2PasswordBearer", "fastapi.security.OAuth2AuthorizationCodeBearer",
    "fastapi.security.HTTPBearer", "fastapi.security.api_key.APIKeyHeader",
    "fastapi.security.api_key.APIKeyQuery", "fastapi.security.api_key.APIKeyCookie",
    "fastapi.security.oauth2.OAuth2AuthorizationCodeBearer",
    "fastapi.security.oauth2.OAuth2PasswordBearer", "fastapi.security.http.HTTPBearer",
}
JWT_DECODERS = {"jwt.decode", "jose.jwt.decode", "jwt.api_jwt.decode"}
HASHES = {"hashlib.sha256", "hashlib.sha512", "hashlib.sha384", "hashlib.sha224", "hashlib.sha1",
          "hashlib.md5", "hashlib.blake2b", "hashlib.blake2s", "hashlib.sha3_256", "hashlib.sha3_512"}
# Columns that hold a secret: a lookup by a raw request credential on one of them selects
# the credential holder's row (the requester must know the secret).
SECRET_COLUMNS = {"api_key", "token", "access_token", "refresh_token"}


def secret_column(field: str) -> bool:
    return field in SECRET_COLUMNS or (field.endswith("_hash") and field[:-5] in SECRET_COLUMNS)


def server_side(ctx, fn, e, untrackable=frozenset(), depth=0) -> bool:
    """e is computed only from `self`, module globals/imports, constants, and locals that
    are themselves server-side (assigned from such values, or loop targets over such an
    iterable): no parameter and no request value flows into it."""
    if depth > 6:
        return False
    for node in ast.walk(e):
        if isinstance(node, (ast.Lambda, ast.NamedExpr, ast.Await, ast.Yield, ast.YieldFrom)):
            return False
        if not isinstance(node, ast.Name) or isinstance(node.ctx, ast.Store):
            continue
        if node.id in untrackable:
            return False
        items = ctx.bindings.get(node.id)
        if not items:
            continue          # module global, import or builtin
        for kind, payload in items:
            if kind == "self" and node.id == ctx.self_name:
                continue
            if kind == "import":
                continue
            if kind == "assign" and payload[0] is not None and server_side(
                    ctx, fn, payload[0], untrackable, depth + 1):
                continue
            if kind in {"iteration", "other"} and fn is not None and _loop_target_server_side(
                    ctx, fn, node.id, untrackable, depth):
                continue
            return False
    return True


def _loop_target_server_side(ctx, fn, name, untrackable, depth) -> bool:
    """`name` is stored only as the target of `for ... in ITER` loops over server-side
    iterables (and by nothing else)."""
    loops, stores = 0, 0
    for node in ast.walk(fn):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id == name:
            stores += 1
        if isinstance(node, (ast.For, ast.AsyncFor)) and any(
                isinstance(t, ast.Name) and t.id == name for t in ast.walk(node.target)):
            if isinstance(node, ast.AsyncFor) or not server_side(ctx, fn, node.iter, untrackable, depth + 1):
                return False
            loops += 1
    return loops > 0 and loops == stores


def is_caller(o) -> bool:
    return bool(o) and o[0] == "caller" and (bool(o[1]) or o[2])


def return_paths(origin):
    if origin and origin[0] == "paths":
        return origin[1]
    return ((origin, frozenset()),)


def join(a, b):
    if a is None or b is None:
        return None
    if a == NONE:
        return b
    if b == NONE:
        return a
    if "paths" in (a[0], b[0]):
        return ("paths", tuple(dict.fromkeys((*return_paths(a), *return_paths(b)))))
    if a[0] == b[0] == "caller":
        return ("caller", a[1] | b[1], a[2] or b[2])
    if a[0] == b[0] and a[0] in ("callers", "params", "rowfield"):
        return (a[0], a[1] | b[1])
    if a == b:
        return a
    if {a[0], b[0]} <= {"cred", "config"}:
        return CRED
    if a[0] == b[0] == "struct" and a[1] == b[1]:
        fa, fb = dict(a[2]), dict(b[2])
        fields = tuple(sorted((k, v) for k in fa.keys() & fb.keys()
                              if (v := join(fa[k], fb[k])) is not None))
        return ("struct", a[1], fields)
    return None


def join_all(origins):
    out = NONE
    for o in origins:
        out = join(out, o)
        if out is None:
            return None
    return out


def key_of(origin, field: str):
    """Key origin of an equality `row.field == value` whose value has `origin`."""
    if origin is None:
        return None
    if origin in (CRED, CONFIG):
        return origin
    if origin in (SECRET, NONEMPTY_SECRET):
        return CRED if secret_column(field) else None
    if origin[0] == "params":
        return ("params", frozenset((p, field) for p in origin[1]))
    if origin[0] == "rowfield":
        return ("params", origin[1])
    return None


def combine_keys(keys):
    """Effect key origin from the key origins of its top-level selector conjuncts: one
    credential/config-keyed conjunct suffices (a conjunction only narrows)."""
    keys = [k for k in keys if k is not None]
    if CRED in keys:
        return CRED
    if CONFIG in keys:
        return CONFIG
    pairs = frozenset().union(*(k[1] for k in keys if k[0] == "params")) if keys else frozenset()
    return ("params", pairs) if pairs else None


class ConfigIndex:
    """Which settings fields can be named as configuration values (see module doc)."""

    def __init__(self, index):
        self.index = index
        self.purity = index.purity
        self.settings = {q for q in self.purity.class_defs if self._reaches_base_settings(q, set())}
        self.poisoned_leaves: set[str] = set()     # written somewhere outside its class
        self.poisoned_classes: set[str] = set()    # every field may be written
        self._containers = {}
        self.notes: list[str] = []
        self.module_flags: set[str] = set()
        self.poisoned_module_flags: set[str] = set()
        self._flag_sources = {}
        self._bool_flags = set()
        self._index_module_flags()
        if self.settings:
            for module, (_path, tree) in index.modules.items():
                self._scan(module, tree)

    def _index_module_flags(self):
        purity = self.purity
        assignments = {}
        initial_targets = set()
        imports = {}
        for module, (_, tree) in self.index.modules.items():
            for stmt in tree.body:
                target = (stmt.target if isinstance(stmt, ast.AnnAssign) else stmt.targets[0]
                          if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 else None)
                if isinstance(target, ast.Name) and stmt.value is not None:
                    initial_targets.add(target)
                    assignments[f"{module}.{target.id}"] = module, stmt.value
                if isinstance(stmt, ast.ImportFrom):
                    for alias in stmt.names:
                        name = alias.asname or alias.name
                        if name in self.index.imports[module]:
                            imports[f"{module}.{name}"] = self.index.imports[module][name]
        if not any(isinstance(n, (ast.Call, ast.Subscript))
                   and purity.identity(purity.module_ctx(module), n.func if isinstance(n, ast.Call) else n.value)
                   in {("ext", "os.getenv"), ("ext", "os.environ.get"), ("ext", "os.environ")}
                   for module, expr in assignments.values() for n in ast.walk(expr)):
            return
        candidates = assignments.keys() | imports.keys()
        self.poisoned_module_flags.update(q for q in candidates
                                          if not purity._unique(q) or q.rpartition(".")[0] in purity.star_modules)
        self._scan_flag_writes(candidates, initial_targets)
        while True:
            size = len(self.module_flags)
            for q, source in imports.items():
                if q not in self.poisoned_module_flags and source in self.module_flags:
                    self._record_flag(q, self._flag_sources[source], source in self._bool_flags)
            for q, (module, expr) in assignments.items():
                if q in self.module_flags or q in self.poisoned_module_flags or module in purity.star_modules:
                    continue
                ctx = purity.module_ctx(module)
                info = self._env_expr(ctx, expr)
                if info and info[0]:
                    self._record_flag(q, self.lookup_module_flag(ctx, expr) or q, info[1])
            if size == len(self.module_flags):
                break

    def _scan_flag_writes(self, candidates, initial_targets):
        purity = self.purity
        # Check writes before following aliases so a re-export cannot launder a
        # poisoned binding. Unknown receivers of named writes may also be module aliases.
        from .registry import scoped_nodes
        leaves = {q.rpartition(".")[2] for q in candidates}
        ambiguous = set()
        for module, (_, tree) in self.index.modules.items():
            for node, fn, owner in scoped_nodes(tree):
                if fn is None and owner is None:
                    # Stores nested in expressions and pattern/exception bindings
                    # are not necessarily counted as top-level assignments.
                    if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                        if node not in initial_targets and node.id in leaves:
                            self.poisoned_module_flags.add(f"{module}.{node.id}")
                    elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar, ast.MatchMapping)):
                        name = node.rest if isinstance(node, ast.MatchMapping) else node.name
                        if name in leaves:
                            self.poisoned_module_flags.add(f"{module}.{name}")
                if (isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del))
                        and isinstance(node.value, ast.Call)):
                    ctx = purity.ctx_for(module, fn, owner) if fn else purity.module_ctx(module)
                    ident = purity.identity(ctx, node.value.func)
                    key = node.slice
                    name = key.value if isinstance(key, ast.Constant) and isinstance(key.value, str) else None
                    if ident == ("builtin", "globals") and not node.value.args:
                        if name is None:
                            self.poisoned_module_flags.update(q for q in candidates if q.rpartition(".")[0] == module)
                        else:
                            self.poisoned_module_flags.add(f"{module}.{name}")
                        continue
                    if ident != ("builtin", "vars") or len(node.value.args) != 1:
                        continue
                    receiver = node.value.args[0]
                elif (isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del))
                        and isinstance(node.value, ast.Attribute) and node.value.attr == "__dict__"):
                    receiver, key = node.value.value, node.slice
                    name = key.value if isinstance(key, ast.Constant) and isinstance(key.value, str) else None
                elif isinstance(node, ast.Attribute) and isinstance(node.ctx, (ast.Store, ast.Del)):
                    receiver, name = node.value, node.attr
                elif isinstance(node, ast.Call) and len(node.args) >= 2:
                    ctx = purity.ctx_for(module, fn, owner) if fn else purity.module_ctx(module)
                    if purity.identity(ctx, node.func) not in {("builtin", "setattr"), ("builtin", "delattr")}:
                        continue
                    receiver, key = node.args[:2]
                    name = key.value if isinstance(key, ast.Constant) and isinstance(key.value, str) else None
                else:
                    continue
                if name is not None and name not in leaves:
                    continue
                ctx = purity.ctx_for(module, fn, owner) if fn else purity.module_ctx(module)
                base = purity.identity(ctx, receiver)
                if base and base[0] == "module":
                    if name is None:
                        self.poisoned_module_flags.update(q for q in candidates if q.rpartition(".")[0] == base[1])
                    else:
                        self.poisoned_module_flags.add(f"{base[1]}.{name}")
                elif (not base or base[0] == "global") and name is not None:
                    ambiguous.add(name)
        self.poisoned_module_flags.update(q for q in candidates if q.rpartition(".")[2] in ambiguous)

    def _record_flag(self, name, source, boolean):
        self.module_flags.add(name)
        self._flag_sources[name] = source
        if boolean:
            self._bool_flags.add(name)

    def lookup_module_flag(self, ctx, expr):
        if ctx.module in self.purity.star_modules:
            return None
        if isinstance(expr, ast.Name) and expr.id not in ctx.bindings:
            return self._flag_sources.get(f"{ctx.module}.{expr.id}")
        if isinstance(expr, ast.Attribute):
            base = self.purity.identity(ctx, expr.value)
            if base and base[0] == "module":
                return self._flag_sources.get(f"{base[1]}.{expr.attr}")
        return None

    def _env_expr(self, ctx, expr):
        """Return (depends on env, definitely bool) for a closed immutable expression."""
        flag = self.lookup_module_flag(ctx, expr)
        if flag:
            return True, flag in self._bool_flags
        if isinstance(expr, ast.Constant) and type(expr.value) in (str, bool, type(None)):
            return False, type(expr.value) is bool
        if isinstance(expr, ast.Subscript) and self.purity.identity(ctx, expr.value) == ("ext", "os.environ"):
            if isinstance(expr.slice, ast.Constant) and isinstance(expr.slice.value, str):
                return True, False
        if isinstance(expr, ast.Call) and not expr.keywords:
            ident = self.purity.identity(ctx, expr.func)
            if ident in {("ext", "os.getenv"), ("ext", "os.environ.get")} and 1 <= len(expr.args) <= 2:
                if all(isinstance(a, ast.Constant) and type(a.value) in (str, type(None)) for a in expr.args):
                    return True, False
            if ident == ("builtin", "bool") and len(expr.args) == 1:
                args, boolean = expr.args, True
            elif isinstance(expr.func, ast.Attribute) and expr.func.attr in ("lower", "strip") and not expr.args:
                args, boolean = [expr.func.value], False
            else:
                return None
        elif isinstance(expr, ast.Compare) and all(isinstance(op, (ast.Eq, ast.NotEq, ast.In)) for op in expr.ops):
            args, boolean = [expr.left, *expr.comparators], True
        elif isinstance(expr, ast.Tuple) and all(isinstance(x, ast.Constant) for x in expr.elts):
            return False, False
        elif isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
            args, boolean = [expr.operand], True
        elif isinstance(expr, (ast.BoolOp, ast.IfExp)):
            args = expr.values if isinstance(expr, ast.BoolOp) else [expr.test, expr.body, expr.orelse]
            boolean = None
        else:
            return None
        infos = [self._env_expr(ctx, arg) for arg in args]
        if any(info is None for info in infos):
            return None
        if boolean is None:
            boolean = all(b for _, b in (infos[1:] if isinstance(expr, ast.IfExp) else infos))
        return any(derived for derived, _ in infos), boolean

    def _reaches_base_settings(self, q, seen) -> bool:
        if q in seen:
            return False
        seen.add(q)
        for ident in self.purity.bases.get(q, []):
            if ident is None:
                continue
            if ident[0] == "ext" and ident[1] in BASE_SETTINGS:
                return True
            if ident[0] == "class" and self._reaches_base_settings(ident[1], seen):
                return True
        return False

    def family(self, q: str) -> set[str]:
        out = {q} | self.purity._descendants(q)
        todo = [q]
        while todo:
            for ident in self.purity.bases.get(todo.pop(), []):
                if ident and ident[0] == "class" and ident[1] not in out:
                    out.add(ident[1])
                    todo.append(ident[1])
        return {c for c in out if c in self.settings}

    def _poison_class(self, q, why):
        for c in self.family(q):
            self.poisoned_classes.add(c)
        self.notes.append(why)

    def _scan(self, module, tree):
        purity = self.purity

        def visit(node, cls, fn):
            for child in ast.iter_child_nodes(node):
                if isinstance(child, ast.ClassDef):
                    q = f"{module}.{child.name}" if cls is None and fn is None else None
                    visit(child, q, None)
                    continue
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    visit(child, cls, child)
                    continue
                inside_settings = cls in self.settings
                ctx = purity.ctx_for(module, fn, cls.rsplit(".", 1)[1] if cls else None) \
                    if fn is not None else purity.module_ctx(module)
                if isinstance(child, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Delete)):
                    targets = (child.targets if isinstance(child, (ast.Assign, ast.Delete))
                               else [child.target])
                    for target in targets:
                        for sub in ast.walk(target):
                            if isinstance(sub, ast.Attribute) and not isinstance(sub.ctx, ast.Load):
                                if not (inside_settings and isinstance(sub.value, ast.Name)
                                        and sub.value.id == ctx.self_name):
                                    self.poisoned_leaves.add(sub.attr)
                if isinstance(child, ast.Call):
                    self._call(ctx, child, cls)
                visit(child, cls, fn)

        visit(tree, None, None)

    def _settings_type(self, ctx, expr):
        try:
            t = self.purity.etype(ctx, expr)
        except Exception:   # noqa: BLE001 - typing is best effort here
            return None
        return t[1] if t and t[0] == "inst" and t[1] in self.settings else None

    def _call(self, ctx, call, cls):
        purity = self.purity
        func = call.func
        ident = purity.identity(ctx, func)
        if ident == ("builtin", "setattr") and len(call.args) >= 2:
            name = call.args[1]
            if isinstance(name, ast.Constant) and isinstance(name.value, str):
                self.poisoned_leaves.add(name.value)
                return
            target = call.args[0]
            q = (cls if isinstance(target, ast.Name) and target.id == ctx.self_name and cls in self.settings
                 else self._settings_type(ctx, target))
            if q and len(call.args) == 3 and server_side(ctx, ctx.fn, call.args[2]):
                # e.g. copying os.environ into the settings at startup: whatever field is
                # set, its value is still server-side.
                self.notes.append(f"setattr with a computed name on {q} from a server-side value "
                                  f"({ast.unparse(call)[:80]})")
                return
            if q:
                self._poison_class(q, f"setattr with a computed name on {q}")
            return
        if ident and ident[0] == "class" and ident[1] in self.settings:
            for kw in call.keywords:
                if kw.arg is None:
                    self._poison_class(ident[1], f"{ident[1]}(**...) construction")
                else:
                    self.poisoned_leaves.add(kw.arg)
            return
        if isinstance(func, ast.Attribute):
            base = purity.identity(ctx, func.value)
            if (base and base[0] == "class" and base[1] in self.settings
                    and func.attr in ("model_validate", "model_validate_json", "parse_obj", "model_construct",
                                      "construct", "parse_raw")):
                self._poison_class(base[1], f"{base[1]}.{func.attr}(...)")
                return
            if func.attr in ("model_copy", "copy"):
                update = next((kw.value for kw in call.keywords if kw.arg == "update"), None)
                if update is None:
                    return
                q = self._settings_type(ctx, func.value)
                if isinstance(update, ast.Dict) and all(isinstance(k, ast.Constant) for k in update.keys):
                    self.poisoned_leaves.update(str(k.value) for k in update.keys)
                elif q:
                    self._poison_class(q, f"{q}.{func.attr}(update=<computed>)")

    def declared_field(self, q: str, leaf: str) -> bool:
        """leaf is a declared data field of settings class q (class-level annotation or
        assignment somewhere in its repository ancestry), and nothing in q's hierarchy
        defines it as a method or property."""
        if q not in self.settings or q in self.poisoned_classes or leaf in self.poisoned_leaves:
            return False
        hierarchy = self.purity._hierarchy(q)
        if hierarchy is None:
            return False
        declared = False
        for c in hierarchy:
            _module, node = self.purity.class_defs[c]
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == leaf:
                    return False
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name) \
                        and item.target.id == leaf:
                    declared = True
                if isinstance(item, ast.Assign) and any(
                        isinstance(t, ast.Name) and t.id == leaf for t in item.targets):
                    declared = True
        return declared

    def receiver(self, ctx, expr, excluded, receivers):
        if not self.settings:
            return None
        typ = self.settings_type(ctx, expr, excluded, receivers=receivers)
        if not typ or typ[0] != "inst" or typ[1] in self.poisoned_classes:
            return None
        cls = typ[1]
        if cls not in self._containers:
            names = set()
            for base in self.purity._hierarchy(cls) or ():
                for stmt in self.purity.class_defs[base][1].body:
                    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                        names.add(stmt.target.id)
                    elif isinstance(stmt, ast.FunctionDef):
                        if stmt.decorator_list:
                            names.add(stmt.name)
                        if stmt.name == "__init__" and stmt.args.args:
                            self_name = stmt.args.args[0].arg
                            for node in ast.walk(stmt):
                                if (isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store)
                                        and isinstance(node.value, ast.Name) and node.value.id == self_name):
                                    names.add(node.attr)
            valid = self.settings - self.poisoned_classes
            self._containers[cls] = cls in valid or any(
                (field := self._property_type(cls, name) or self.purity._field_type(cls, name))
                and field[0] == "inst" and field[1] in valid for name in names)
        return typ if self._containers[cls] else None

    def settings_type(self, ctx, e, excluded, depth=0, receivers=None):
        """Static type of a settings-object expression: a chain of attributes and
        properties rooted at `self`, a typed parameter, a module global, a no-argument
        call, or a local assigned exactly once from one of those."""
        if depth > 6:
            return None
        purity = self.purity
        if isinstance(e, ast.Name):
            if e.id in excluded:
                return None
            items = ctx.bindings.get(e.id)
            if items:
                if len(items) != 1:
                    return None
                kind, payload = items[0]
                if kind == "param" and receivers and e.id in receivers:
                    return receivers[e.id]
                if kind == "assign":
                    return self.settings_type(ctx, payload[0], excluded, depth + 1, receivers) if payload[0] is not None else None
                if kind not in ("self", "param"):
                    return None
            return purity.name_type(ctx, e.id)
        if isinstance(e, ast.Attribute):
            base = self.settings_type(ctx, e.value, excluded, depth + 1, receivers)
            if not base or base[0] != "inst":
                return None
            return self._property_type(base[1], e.attr) or purity._field_type(base[1], e.attr)
        if isinstance(e, ast.Call) and not e.args and not e.keywords:
            return purity.etype(ctx, e)
        return None

    def _property_type(self, q, attr):
        """Return annotation of a plain `@property` `attr`, if every definition of it in
        q's hierarchy is one and they agree."""
        purity = self.index.purity
        hierarchy = purity._hierarchy(q)
        if hierarchy is None:
            return None
        found = []
        for cls in hierarchy:
            module, node = purity.class_defs[cls]
            mctx = purity.module_ctx(module)
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == attr:
                    if (isinstance(item, ast.AsyncFunctionDef) or len(item.decorator_list) != 1
                            or purity.identity(mctx, item.decorator_list[0]) != ("builtin", "property")):
                        return None
                    found.append(purity.ann_type(mctx, item.returns))
                elif isinstance(item, (ast.Assign, ast.AnnAssign)) and any(
                        isinstance(t, ast.Name) and t.id == attr
                        for t in (item.targets if isinstance(item, ast.Assign) else [item.target])):
                    return None
        if not found or any(t is None for t in found) or len(set(found)) != 1:
            return None
        return found[0] if found[0][0] == "inst" else None

    def field_name(self, ctx, expr, excluded, receivers=None):
        root = expr
        while isinstance(root, ast.Attribute):
            root = root.value
        if isinstance(root, ast.Name) and root.id not in excluded:
            flag = self.lookup_module_flag(ctx, expr)
            if flag:
                return flag
        if not self.settings or not isinstance(expr, ast.Attribute):
            return None
        t = self.settings_type(ctx, expr.value, excluded, receivers=receivers)
        if t and t[0] == "inst" and self.declared_field(t[1], expr.attr):
            return f"{t[1]}.{expr.attr}"
        return None

    def boolean(self, name):
        cls, _, leaf = name.rpartition(".")
        if name in self.module_flags:
            return name in self._bool_flags
        return self.purity._field_type(cls, leaf) == ("val", "bool")


def decrypts_argument(purity, ctx, name):
    """Every non-empty result is the input or its Fernet plaintext.

    An empty error sentinel is admissible only at a non-empty credential match.
    Bind local receivers by their unique assignment, including typed key providers.
    """
    fernet = {("ext", "cryptography.fernet.Fernet"), ("ext", "cryptography.fernet.MultiFernet")}
    if [kind for kind, _ in ctx.bindings.get(name, ())] != ["param"]:
        return False

    def cipher(expr):
        if isinstance(expr, ast.Name):
            bindings = ctx.bindings.get(expr.id, ())
            if len(bindings) != 1 or bindings[0][0] != "assign":
                return False
            expr = bindings[0][1][0]
        if not isinstance(expr, ast.Call):
            return False
        if purity.identity(ctx, expr.func) in fernet:
            return True
        targets = purity.dispatch_targets(ctx, expr) or []
        for module, fn, _ in targets:
            if fn.decorator_list or fn.returns is None:
                return False
            types = [fn.returns]
            while types:
                typ = types.pop()
                if isinstance(typ, ast.BinOp) and isinstance(typ.op, ast.BitOr):
                    types.extend((typ.left, typ.right))
                elif purity.identity(purity.module_ctx(module), typ) not in fernet:
                    return False
        return bool(targets)

    def input_value(expr):
        if (isinstance(expr, ast.Call) and not expr.args and not expr.keywords
                and isinstance(expr.func, ast.Attribute) and expr.func.attr == "encode"):
            expr = expr.func.value
        return isinstance(expr, ast.Name) and expr.id == name

    def derived(expr):
        if isinstance(expr, ast.Constant):
            return expr.value == ""
        if isinstance(expr, ast.Name):
            return expr.id == name
        if (isinstance(expr, ast.Call) and not expr.args and not expr.keywords
                and isinstance(expr.func, ast.Attribute) and expr.func.attr == "decode"):
            expr = expr.func.value
        return (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute)
                and expr.func.attr == "decrypt" and len(expr.args) == 1 and not expr.keywords
                and input_value(expr.args[0]) and cipher(expr.func.value))

    returns = [n for n in ast.walk(ctx.fn) if isinstance(n, ast.Return)]
    return bool(returns) and all(derived(r.value) for r in returns)
