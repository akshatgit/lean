"""AST witnesses for the closed certificate discharge menu."""
import ast
from functools import partial
from itertools import product
from string import Formatter

from .adapters.purity import dotted

MENU = {"callable_attribute": "single_assignment", "dynamic_attr_call": "all_members_free",
        "decorated_call": "transparent_decorator", "dynamic_import": "closed_module_set",
        "annotation_eval": "call_free_annotations", "branch_on_binding": "branch_on_binding"}
FUNCTION = (ast.FunctionDef, ast.AsyncFunctionDef)
CACHE_DECORATORS = {"functools.cache", "functools.lru_cache", "cachetools.cached", "cachetools.cachedmethod"}


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _site(p, hole):
    ref = p.index.functions[hole.enclosing]
    ctx = p.ctx_for(ref.module, ref.node, ref.owner_class)
    matches = [n for n in ast.walk(ref.node) if isinstance(n, ast.expr)
               and f"{ref.file}:{n.lineno}:{n.col_offset}" == hole.site
               and ast.unparse(n)[:512] == hole.expr]
    _require(len(matches) == 1, "source location is missing or ambiguous")
    return ctx, matches[0]


def _scope_nodes(p, module, tree):
    from .adapters.registry import scoped_nodes
    for node, fn, owner in scoped_nodes(tree):
        yield (p.ctx_for(module, fn, owner) if fn else p.module_ctx(module)), node


def _checked_callable(p, ctx, value, hub=None):
    ident = p.identity(ctx, value)
    if ident and ident[0] == "localfn":
        return False
    if ident and ident[0] in ("func", "class"):
        closure, holes = p.symbol_holes(ident[1])
        return (not run_refuters(p, ident[1], closure, db_stack_symbols=getattr(p, "db_stack_symbols", ()))
                and all(hub and hub.evaluate(h)[0] == "VERIFIED" for h in holes))
    if isinstance(value, ast.Lambda):
        # A lambda has its own formals. The module scope must not resolve a
        # shadowed parameter to a same-named pure global.
        params = {n.arg for n in ast.walk(value.args) if isinstance(n, ast.arg)}
        for call in (n for n in ast.walk(value.body) if isinstance(n, ast.Call)):
            if any(isinstance(x, ast.Name) and x.id in params for x in ast.walk(call.func)):
                return False
            if _tripwire(p, ctx, call) or p._kernel_call(ctx, call) or not p.call_free(ctx, call):
                return False
            if p.dispatch_targets(ctx, call) and not _checked_callable(p, ctx, call.func, hub):
                return False
    return p.callable_ref_free(ctx, value)


def _factory(p, ctx, value, hub):
    if not isinstance(value, ast.Call):
        return False
    ident = p.identity(ctx, value.func)
    if not ident or ident[0] != "func" or not _checked_callable(p, ctx, value.func, hub):
        return False
    if any(not p.call_free(ctx, n) for arg in [*value.args, *(kw.value for kw in value.keywords)]
           for n in ast.walk(arg) if isinstance(n, ast.Call)):
        return False
    module, fn = p.toplevel_funcs[ident[1]]
    fctx = p.ctx_for(module, fn)
    todo, results = list(fn.body), []
    while todo:
        n = todo.pop()
        if isinstance(n, ast.Return):
            results.append(n.value)
        elif not isinstance(n, (*FUNCTION, ast.Lambda, ast.ClassDef)):
            todo.extend(ast.iter_child_nodes(n))
    return bool(results) and all(isinstance(v, ast.Lambda) or (
        isinstance(v, ast.Name) and len(fctx.bindings.get(v.id, ())) == 1
        and p.identity(fctx, v) == ("localfn", v.id)) for v in results)


def _single(p, ctx, call, hole, hub):
    attr = call.func.attr
    owner = dict(hole.detail)["owner"]
    classes = p._hierarchy(owner)
    _require(classes and not p._class_dynamic(classes) and not p._open_hierarchy(owner),
             "unknown or dynamic attribute owner")
    owner_store = False
    for cls in classes:
        module, definition = p.class_defs[cls]
        for item in definition.body:
            targets = item.targets if isinstance(item, ast.Assign) else (
                [item.target] if isinstance(item, (ast.AnnAssign, ast.AugAssign)) else [])
            if any(isinstance(t, ast.Name) and t.id == attr for t in targets):
                if isinstance(item, ast.AnnAssign) and item.value is None:
                    continue
                # Class scope lookup can shadow a module global.
                scope = type(ctx).class_scope(module, definition)
                _require(not isinstance(item, ast.AugAssign) and _checked_callable(p, scope, item.value, hub),
                         f"unverified class attribute store in {cls}")
                owner_store = True
    for module, (_, tree) in p.index.modules.items():
        for scope, n in _scope_nodes(p, module, tree):
            if isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Delete)):
                targets = n.targets if isinstance(n, (ast.Assign, ast.Delete)) else [n.target]
                if not any(isinstance(t, ast.Attribute) and t.attr == attr for target in targets
                           for t in ast.walk(target) if isinstance(getattr(t, 'ctx', None), (ast.Store, ast.Del))):
                    continue
                _require(isinstance(n, (ast.Assign, ast.AnnAssign)) and all(
                    isinstance(t, ast.Attribute) for t in targets), "unresolved attribute store")
                owner_store |= any(t.attr == attr and p.etype(scope, t.value) == ("inst", owner) for t in targets)
                value = n.value
            elif isinstance(n, ast.Call) and (p.identity(scope, n.func) in (
                    ("builtin", "setattr"), ("ext", "builtins.setattr")) or
                    isinstance(n.func, ast.Attribute) and n.func.attr == "__setattr__"):
                if isinstance(n.func, ast.Attribute) and n.func.attr == "__setattr__":
                    _require(p.identity(scope, n.func.value) == ("builtin", "object"), "unresolved attribute setter")
                _require(len(n.args) == 3 and not n.keywords, "unresolved setattr arguments")
                obj, key, value = n.args
                if isinstance(key, ast.Constant):
                    owner_store |= key.value == attr and p.etype(scope, obj) == ("inst", owner)
                    if key.value != attr:
                        continue
                else:
                    typ = p.etype(scope, obj)
                    _require(typ and (typ[0] == "val" or typ[0] == "inst" and typ[1] not in classes),
                             "computed setattr may change the callable")
                    continue
            else:
                continue
            _require(value and (_checked_callable(p, scope, value, hub) or _factory(p, scope, value, hub)),
                     f"unverified callable store in {module} at line {n.lineno}")
    _require(owner_store, "no callable stores on the receiver hierarchy")


def _members(p, ctx, call, hub):
    receiver = p.etype(ctx, call.func.args[0])
    if receiver == ("logger",):
        return hub.logging_members() if hasattr(hub, "logging_members") else (
            "REFUTED", "logger dispatch requires the complete logging hub")
    if receiver and receiver[0] in {"val", "mapping"}:
        name = call.func.args[1]
        _require(isinstance(name, ast.Constant) and isinstance(name.value, str)
                 and not name.value.startswith("_"), "dynamic name may select an unsafe builtin member")
        from .adapters.purity import VAL_HIGHER_ORDER_METHODS, PATH_READ_METHODS, PATH_TYPES
        _require((receiver[1], name.value) not in VAL_HIGHER_ORDER_METHODS and
                 (receiver[1] not in PATH_TYPES or name.value in PATH_READ_METHODS),
                 "unsafe builtin member")
        direct = ast.Call(func=ast.Attribute(value=call.func.args[0], attr=name.value, ctx=ast.Load()),
                          args=call.args, keywords=call.keywords)
        _require(p.call_free(ctx, direct), "unverified builtin member")
        return
    _require(receiver and receiver[0] == "inst", "receiver has unknown or unsafe members")
    classes = p._hierarchy(receiver[1])
    _require(classes and not p._class_dynamic(classes) and not p._open_hierarchy(receiver[1]),
             "open or dynamic receiver hierarchy")
    for cls in classes:
        module, node = p.class_defs[cls]
        _require(not node.decorator_list and not node.keywords and all(
            b and b[0] in {"class", "builtin"} and (b[0] != "builtin" or b[1] == "object")
            for b in p.bases[cls]), "unknown inherited members")
        for item in node.body:
            if isinstance(item, FUNCTION):
                symbol = f"{cls}.{item.name}"
                holes = p.symbol_holes(symbol)[1]
                _require(all(hub and hub.evaluate(h)[0] == "VERIFIED" for h in holes)
                         and not run_refuters(p, symbol, p.resolved_closure(symbol),
                                              db_stack_symbols=getattr(p, 'db_stack_symbols', ())),
                         f"unverified member {symbol}")
            else:
                _require(isinstance(item, ast.Pass) or isinstance(item, ast.Expr)
                         and isinstance(item.value, ast.Constant), "unverified class member")
    for module, (_, tree) in p.index.modules.items():
        for scope, n in _scope_nodes(p, module, tree):
            if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store):
                typ = p.etype(scope, n.value)
                _require(typ and not (typ[0] == "inst" and typ[1] in classes),
                         "instance attributes may introduce callable members")
            if isinstance(n, ast.Call) and p.identity(scope, n.func) == ("builtin", "setattr"):
                _require(n.args and p.etype(scope, n.args[0]) and
                         p.etype(scope, n.args[0]) not in {("inst", c) for c in classes},
                         "setattr may introduce callable members")


def _cache_value(p, ctx, arg, seen=frozenset()):
    ident = p.identity(ctx, arg)
    if ident and ident[0] == "global" and ident[1] not in seen and p._unique(ident[1]):
        module, _, name = ident[1].rpartition(".")
        value = p.module_globals[module, name][0]
        return _cache_value(p, p.module_ctx(module), value, seen | {ident[1]})
    if isinstance(arg, ast.Dict):
        return all(isinstance(n, ast.Constant) for n in [*arg.keys, *arg.values])
    if isinstance(arg, ast.Call):
        return p.identity(ctx, arg.func) in {("ext", "cachetools.LRUCache"), ("builtin", "dict")} and all(
            isinstance(n, ast.Constant) for n in [*arg.args, *(kw.value for kw in arg.keywords)])
    return False


def _decorator(p, hole, call, ctx):
    root_decorator = any(call is dec for dec in ctx.fn.decorator_list)
    refs = p.dispatch_targets(ctx, call) if isinstance(call, ast.Call) and not root_decorator else None
    if not refs:
        ref = p.index.functions[dict(hole.detail)["callee"]]
        refs = [(ref.module, ref.node, ref.owner_class)]
    for module, fn, owner in refs:
        mctx = p.module_ctx(module)
        for dec in fn.decorator_list:
            ident = p.identity(mctx, dec.func if isinstance(dec, ast.Call) else dec)
            _require(ident and ident[0] == "ext", "unresolved decorator")
            name = ident[1]
            row = p.stubs.get(name, {})
            _require(name in CACHE_DECORATORS or (row.get("transparent") is True and
                     row.get("provenance") in ("derived", "reviewed")), f"unapproved decorator {name}")
            if not isinstance(dec, ast.Call):
                continue
            slots = (["cache", "key", "lock"] if name.startswith("cachetools.") else
                     ["maxsize", "typed"] if name == "functools.lru_cache" else row.get("parameters", []))
            _require(len(dec.args) <= len(slots), "unknown positional decorator argument")
            for key, value in [*zip(slots, dec.args), *((k.arg, k.value) for k in dec.keywords)]:
                if key == "cache":
                    ok = _cache_value(p, mctx, value)
                elif key in {"key", "lock", "condition"}:
                    ok = _checked_callable(p, mctx, value)
                else:
                    ok = key in {"maxsize", "typed", "info"} and isinstance(value, ast.Constant)
                _require(ok, f"unverified decorator argument {key}")


def _enum_values(p, domain):
    _require(isinstance(domain, str) and domain in p.class_defs and p._unique(domain), "unknown enum domain")
    module, enum = p.class_defs[domain]
    bases = p.bases[domain]
    enums = {("ext", "enum.Enum"), ("ext", "enum.StrEnum")}
    _require(not enum.decorator_list and not enum.keywords and any(b in enums for b in bases)
             and all(b in enums | {("builtin", "str")} for b in bases), "expected a plain string enum")
    members = set()
    for stmt in enum.body:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            continue
        _require(isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)
                 and not stmt.targets[0].id.startswith("_") and isinstance(stmt.value, ast.Constant)
                 and isinstance(stmt.value.value, str), "enum has nonconstant members")
        members.add(stmt.value.value)
    _require(members, "empty enum")
    return members


def _paths(p, ctx, arg, domain, values, seen=frozenset()):
    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
        return {arg.value}
    if isinstance(arg, ast.JoinedStr):
        parts = [_paths(p, ctx, v, domain, values, seen) for v in arg.values]
        return {"".join(parts) for parts in product(*parts)}
    if isinstance(arg, ast.FormattedValue) and arg.conversion == -1 and arg.format_spec is None:
        return _paths(p, ctx, arg.value, domain, values, seen)
    if isinstance(arg, ast.BinOp) and isinstance(arg.op, ast.Add):
        return {a + b for a in _paths(p, ctx, arg.left, domain, values, seen)
                for b in _paths(p, ctx, arg.right, domain, values, seen)}
    if (isinstance(arg, ast.Call) and isinstance(arg.func, ast.Attribute) and arg.func.attr == "format"
            and isinstance(arg.func.value, ast.Constant) and isinstance(arg.func.value.value, str)):
        fields = {str(i): v for i, v in enumerate(arg.args)}
        fields.update({k.arg: k.value for k in arg.keywords})
        results = {""}
        auto = 0
        for prefix, field, fmt, conv in Formatter().parse(arg.func.value.value):
            results = {s + prefix for s in results}
            if field is None:
                continue
            if not field:
                field = str(auto)
                auto += 1
            _require(field in fields and not fmt and not conv, "unverified format field")
            results = {s + v for v in _paths(p, ctx, fields[field], domain, values, seen) for s in results}
        return results
    if isinstance(arg, ast.IfExp):
        return _paths(p, ctx, arg.body, domain, values, seen) | _paths(p, ctx, arg.orelse, domain, values, seen)
    if isinstance(arg, ast.Attribute) and arg.attr == "value" and isinstance(arg.value, ast.Name):
        bindings = ctx.bindings.get(arg.value.id, [])
        if len(bindings) == 1 and bindings[0][0] == "param" and p.ann_type(ctx, bindings[0][1]) == ("inst", domain):
            return values
    if isinstance(arg, ast.Name) and arg.id not in seen:
        bindings = ctx.bindings.get(arg.id, [])
        if bindings and all(k == "assign" for k, v in bindings):
            return set.union(*(_paths(p, ctx, v[0], domain, values, seen | {arg.id}) for k, v in bindings))
    raise ValueError("import path is not closed over the declared enum")


def _import_time(p, ctx, tree):
    """Walk executable module/class suites and definition-time expressions."""
    todo = [(ctx, n) for n in tree.body]
    while todo:
        ctx, n = todo.pop()
        if isinstance(n, ast.If) and p.identity(ctx, n.test) == ("ext", "typing.TYPE_CHECKING"):
            todo.extend((ctx, c) for c in n.orelse)
        elif isinstance(n, (*FUNCTION, ast.ClassDef)):
            for dec in n.decorator_list:
                target = dec.func if isinstance(dec, ast.Call) else dec
                _require(p.identity(ctx, target) in {("builtin", "staticmethod"), ("builtin", "classmethod"),
                         ("builtin", "property")} or _checked_callable(p, ctx, target),
                         "unverified import-time decorator")
            todo.extend((ctx, c) for c in n.decorator_list)
            if isinstance(n, ast.ClassDef):
                todo.extend((ctx, c) for c in [*n.bases, *n.keywords])
                class_ctx = type(ctx).class_scope(ctx.module, n)
                todo.extend((class_ctx, c) for c in n.body)
            else:
                todo.append((ctx, n.args))
                if n.returns:
                    todo.append((ctx, n.returns))
        elif isinstance(n, ast.Lambda):
            todo.append((ctx, n.args))
        else:
            yield ctx, n
            todo.extend((ctx, c) for c in ast.iter_child_nodes(n))


def _imports(p, ctx, spec):
    domain = spec.get("domain")
    values = _enum_values(p, domain)
    paths = set()
    for call in ast.walk(ctx.fn):
        if isinstance(call, ast.Call) and p.identity(ctx, call.func) in (
                ("ext", "importlib.import_module"), ("builtin", "__import__"), ("ext", "builtins.__import__")):
            _require(len(call.args) == 1 and not call.keywords, "unverified import arguments")
            paths.update(_paths(p, ctx, call.args[0], domain, values))
    pending = list(paths)
    visited = set()
    while pending:
        path = pending.pop()
        for end in range(1, len(path.split("."))+1):
            module = ".".join(path.split(".")[:end])
            if module != path and module not in p.index.modules:
                continue
            _require(module in p.index.modules, f"missing module {module}")
            if module in visited:
                continue
            visited.add(module)
            mctx = p.module_ctx(module)
            file, tree = p.index.modules[module]
            for mctx, n in _import_time(p, mctx, tree):
                if isinstance(n, (ast.Import, ast.ImportFrom)):
                    names = ([a.name for a in n.names] if isinstance(n, ast.Import) else
                             p.index._imports(module, file, ast.Module(body=[n], type_ignores=[])).values())
                    for name in names:
                        parts = name.split(".")
                        pending.extend(candidate for end in range(1, len(parts) + 1)
                                       if (candidate := ".".join(parts[:end])) in p.index.modules)
                elif isinstance(n, ast.Call):
                    targets = p.dispatch_targets(mctx, n) or ()
                    _require(not p._kernel_call(mctx, n) and not _tripwire(p, mctx, n)
                             and p.call_free(mctx, n), f"unverified import-time call in {module}")
                    for mod, fn, cls in targets:
                        name = ".".join(filter(None, (mod, cls, fn.name)))
                        _require(not run_refuters(p, name, p.resolved_closure(name),
                                                  db_stack_symbols=getattr(p, "db_stack_symbols", ())),
                                 f"refuted import-time callee {name}")
                elif isinstance(n, (ast.Attribute, ast.Subscript)) and isinstance(n.ctx, (ast.Store, ast.Del)):
                    _require(p.store_free(mctx, n), f"unverified import-time store in {module}")
                elif isinstance(n, (ast.For, ast.With, ast.comprehension)):
                    raise ValueError(f"unverified import-time protocol in {module}")


def _annotation(node):
    allowed = (ast.Name, ast.Attribute, ast.Subscript, ast.BinOp, ast.BitOr, ast.Tuple,
               ast.List, ast.Constant, ast.Load, ast.Slice)
    for n in ast.walk(node):
        _require(isinstance(n, allowed), "executable annotation expression")
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            _annotation(ast.parse(n.value, mode="eval").body)


def _annotations(p, ctx, call):
    _require(1 <= len(call.args) <= 3, "unresolved annotation target")
    for key, arg in [*zip(("globalns", "localns"), call.args[1:]), *((k.arg, k.value) for k in call.keywords)]:
        if key == "include_extras" and isinstance(arg, ast.Constant):
            continue
        _require(key in ("globalns", "localns") and isinstance(arg, ast.Dict) and
                 all(isinstance(n, ast.Constant) for n in [*arg.keys, *arg.values]), "unverified annotation namespace")
    target = call.args[0]
    defs = p.dispatch_targets(ctx, ast.Call(func=target, args=[], keywords=[]))
    _require(defs, "unresolved annotation target")
    for module, fn, cls in list(defs):
        if cls:
            overrides = p._method_defs_all(f"{module}.{cls}", fn.name)
            _require(overrides, "unresolved annotation hierarchy")
            defs.extend(entry for entry in overrides if entry not in defs)
    for module, fn, cls in defs:
        _require(p._decorators_ok(module, fn, cls), "unverified decorated annotation target")
        for arg in ast.walk(fn.args):
            if isinstance(arg, ast.arg) and arg.annotation:
                _annotation(arg.annotation)
        if fn.returns:
            _annotation(fn.returns)


def _check(use, purity, hole, discharge_spec, *, registry=None, hub_context=None):
    if (MENU.get(hole.kind) != use or not isinstance(discharge_spec, dict)
            or discharge_spec.get("use", use) != use):
        return "REFUTED", f"invalid discharge for {hole.kind}"
    try:
        ctx, n = _site(purity, hole)
        if isinstance(n, ast.Call) and _protected_sink(purity, ctx, n):
            return "REFUTED", "R13 protected sink"
        if use == "single_assignment":
            _single(purity, ctx, n, hole, hub_context)
        elif use == "all_members_free":
            result = _members(purity, ctx, n, hub_context)
            if result:
                return result
        elif use == "transparent_decorator":
            _decorator(purity, hole, n, ctx)
        elif use == "closed_module_set":
            _imports(purity, ctx, discharge_spec)
        elif use == "call_free_annotations":
            _annotations(purity, ctx, n)
        else:
            env = {}
            guarded = getattr(registry, "guarded_forward", {}).get(hole.enclosing)
            if guarded and guarded[3].test is n:
                result = registry.lookup(ctx, guarded[2])
                if result and result[2] and result[4] is not None and len(result[1]) == 1:
                    env[guarded[4]] = ("inst", result[1][0])
            if not registry or registry.decide(ctx, n, env) is None:
                return "RESIDUAL", "registry cannot decide this branch"
    except (ValueError, KeyError, TypeError, SyntaxError, RecursionError) as exc:
        return "REFUTED", str(exc)
    return "VERIFIED", use


single_assignment = partial(_check, "single_assignment")
all_members_free = partial(_check, "all_members_free")
transparent_decorator = partial(_check, "transparent_decorator")
closed_module_set = partial(_check, "closed_module_set")
call_free_annotations = partial(_check, "call_free_annotations")
branch_on_binding = partial(_check, "branch_on_binding")


def check(purity, hole, discharge_spec, *, registry=None, hub_context=None):
    use = discharge_spec.get("use") if isinstance(discharge_spec, dict) else None
    if not use or use != MENU.get(hole.kind):
        return "REFUTED", f"invalid discharge for {hole.kind}"
    return _check(use, purity, hole, discharge_spec, registry=registry, hub_context=hub_context)


def _tripwire(p, ctx, call):
    ident = p.identity(ctx, call.func)
    name = ident[1] if ident and ident[0] in ("ext", "builtin") else dotted(call.func) or ""
    leaf = call.func.attr if isinstance(call.func, ast.Attribute) else name.rpartition(".")[2]
    return (leaf in {"execute", "executemany", "commit", "rollback", "flush", "cursor", "listens_for",
                     "eval", "exec"} or name.endswith("event.listen") or name == "sqlalchemy.text"
            or name.startswith("subprocess."))


def _protected_sink(p, ctx, call):
    ident = p.identity(ctx, call.func)
    name = ident[1] if ident else dotted(call.func) or ""
    leaf = call.func.attr if isinstance(call.func, ast.Attribute) else name.rpartition(".")[2]
    if isinstance(call.func, ast.Attribute):
        receiver = call.func.value
        sources = [receiver]
        if isinstance(receiver, ast.Name):
            for kind, payload in ctx.bindings.get(receiver.id, ()):
                if kind == "assign":
                    sources.append(payload[0])
                elif kind in {"param", "with"}:
                    sources.append(payload)
        for source in sources:
            base = p.identity(ctx, source.func if isinstance(source, ast.Call) else source)
            if base and base[1].startswith(("aiohttp.ClientSession", "httpx.", "requests.", "boto3.")):
                return True
    if name.startswith(("httpx.", "aiohttp.", "requests.", "urllib.request.", "subprocess.",
                        "asyncio.create_subprocess_", "boto3.")):
        return True
    return (name in {"os.system", "os.popen", "asyncio.create_task", "aiofiles.open",
                     "builtins.exec", "builtins.eval"} or ident in {("builtin", "eval"), ("builtin", "exec")}
            or leaf in {"get_file", "save_file", "delete_file", "handle_request",
                        "handle_post_message", "add_task"})


def _scheduled_free(p, ctx, call, method):
    pos = int(method in {"run_in_executor", "call_later", "call_at"})
    if len(call.args) <= pos:
        return False
    callback = call.args[pos]
    if method in {"ensure_future", "create_task", "run_until_complete"}:
        if not isinstance(callback, ast.Call):
            return False
        callback = callback.func
    return p.callable_ref_free(ctx, callback)


def run_refuters(purity, root_symbol, closure_symbols, *, db_stack_symbols=()):
    p = purity
    objections = set()
    owner, _, method = root_symbol.rpartition(".")
    if not p.is_logging_hub(root_symbol) and not (p._unique(root_symbol) and
            (root_symbol in p.toplevel_funcs or root_symbol in p.class_defs) or
            owner in p.class_defs and p._unique(owner) and p._method_defs_all(owner, method)):
        objections.add(f"R0 ambiguous or missing root {root_symbol}")
    for symbol in closure_symbols:
        ref = p.index.functions.get(symbol)
        if symbol in p.class_defs and not p._unique(symbol):
            objections.add(f"R0 ambiguous class {symbol}")
        if not ref:
            continue
        if ref.owner_class:
            owner = symbol.rpartition(".")[0]
            if not p._unique(owner) or len(p._methods(owner, ref.node.name)) != 1:
                objections.add(f"R0 ambiguous method {symbol}")
        elif not p._unique(symbol):
            objections.add(f"R0 ambiguous function {symbol}")
        if p.index.function_may_touch_db(ref):
            objections.add(f"R1 database reachable from {symbol}")
        ctx = p.ctx_for(ref.module, ref.node, ref.owner_class)
        body_calls = {n for stmt in ref.node.body for n in ast.walk(stmt) if isinstance(n, ast.Call)}
        for n in ast.walk(ref.node):
            if not isinstance(n, ast.Call):
                continue
            scope = ctx if n in body_calls else p.module_ctx(ref.module)
            ident = p.identity(scope, n.func)
            name = (ident[1] if ident and ident[0] in ("builtin", "ext") else dotted(n.func)) or ""
            leaf = n.func.attr if isinstance(n.func, ast.Attribute) else name.rpartition(".")[2]
            if p._kernel_call(scope, n):
                objections.add(f"R1 database kernel at {symbol}:{n.lineno}")
            if n in body_calls and not p.call_free(scope, n):
                called_funcs = {id(c.func) for c in ast.walk(n) if isinstance(c, ast.Call)}
                targets = p.dispatch_targets(scope, n) or []
                in_closure = bool(targets) and all(
                    ".".join(part for part in (m, cls, fn.name) if part) in closure_symbols
                    for m, fn, cls in targets)
                for rule, reason in p.irrelevance_objections(scope, n, symbol):
                    # Signature inspection has its own deterministic checker.
                    if rule == "R3" and ident == ("ext", "typing.get_type_hints"):
                        continue
                    # Calling another closure helper to compute an argument value (f(g()))
                    # or passing a provably effect-free callable/lambda (sorted(..., key=len),
                    # re.Pattern.sub(lambda m: ...)) is not an unverified callback.
                    if rule == "R3" and not any(
                        (isinstance(node, ast.Lambda) and not p.callable_ref_free(scope, node))
                        or (isinstance(node, ast.Name) and (not in_closure or id(node) not in called_funcs)
                            and (p.identity(scope, node) or (None,))[0] in ("func", "localfn")
                            and not p.callable_ref_free(scope, node))
                        for arg in [*n.args, *(kw.value for kw in n.keywords)]
                        for node in ast.walk(arg)
                    ) and not any(
                        kw.arg in {"key", "default", "callback", "handler", "predicate", "func", "fn"}
                        and not isinstance(kw.value, ast.Constant)
                        and not p.callable_ref_free(scope, kw.value)
                        for kw in n.keywords
                    ):
                        continue
                    objections.add(f"{rule} {reason}")
            if _protected_sink(p, scope, n):
                objections.add(f"R13 protected sink at {symbol}:{n.lineno} calls {name or leaf}")
            if _tripwire(p, scope, n):
                objections.add(f"R5 {symbol}:{n.lineno} calls {name or leaf}")
            if leaf in {"create_task", "to_thread", "submit", "run_in_executor", "call_soon",
                        "call_later", "call_at", "ensure_future", "start_soon", "add_task",
                        "run_sync", "run_until_complete"} and not _scheduled_free(p, scope, n, leaf):
                objections.add(f"R6 unverified deferred callback at {symbol}:{n.lineno}")
    for symbol in set(closure_symbols).intersection(db_stack_symbols):
        objections.add(f"R9 cursor executed under {symbol}")
    return sorted(objections)
