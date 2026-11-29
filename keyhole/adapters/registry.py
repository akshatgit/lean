"""Closed syntactic models for dictionaries of repository service classes.

Index only a dictionary whose reads, initialization and registration writes can
all be accounted for. Even then reflection and runtime configuration are outside
the static index, so a successful lookup carries a named configuration premise.
"""
import ast
from collections import defaultdict
from copy import copy
from dataclasses import dataclass, replace

from .purity import _Ctx, _is_exception_builtin, dotted


@dataclass(frozen=True)
class StartupInit:
    """A binding whose service instance was already stored when startup was captured.

    `family` is the locator's owning class hierarchy; `chain` lists the forwarding
    functions from the call site to the locator.  Under the binding-init premise the
    whole chain is a lookup in the initialized-service map at request time: the
    registration and creation code it guards ran during startup, so its effects are
    startup effects, not effects of the request being analyzed."""
    locator: str
    family: frozenset
    chain: tuple = ()
    pruned: tuple = ()    # branch decisions made under the premise (see Registry.decide)
    deps: frozenset = frozenset()
    lookup_only: bool = True  # no additional expression can raise into an enclosing handler


# Statement kinds a forwarding wrapper may run before its forwarded return while the
# binding-init premise still discharges it (see Registry._startup_wrapper).
_WRAPPER_STMTS = (ast.Assign, ast.AnnAssign, ast.Expr, ast.If, ast.Import, ast.ImportFrom, ast.Pass)


def single_body(fn):
    body = [n for n in fn.body if not (isinstance(n, ast.Expr)
            and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str))]
    return body[0] if len(body) == 1 and not fn.decorator_list else None


def leaf(expr):
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        return expr.attr
    return None


def mapping_name(expr, ref):
    if isinstance(expr, ast.Attribute) and ref.owner_class and ref.node.args.args:
        if dotted(expr.value) == ref.node.args.args[0].arg:
            return expr.attr
    if isinstance(expr, ast.Name) and all(expr.id != a.arg for a in ref.node.args.args):
        return expr.id
    return None


def scoped_nodes(tree):
    """Yield the function and class context needed to resolve a registration."""
    pending = [(tree, None, None)]
    while pending:
        node, fn, owner = pending.pop()
        yield node, fn, owner
        if isinstance(node, ast.ClassDef):
            owner = node.name
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if fn is not None:
                owner = None
            fn = node
        pending.extend((child, fn, owner) for child in ast.iter_child_nodes(node))


class _Undecided(Exception):
    pass


def _is_none(value):
    if value[0] == "none":
        return True
    if value[0] in ("inst", "cls", "mod", "bool", "str", "type_of"):
        return False
    return None


def _truth(value):
    kind = value[0]
    if kind == "bool":
        return value[1]
    if kind == "none":
        return False
    if kind in ("mod", "cls", "type_of"):
        return True
    if kind == "str":
        return bool(value[1])
    if kind == "inst":
        # Even when a later boolean operand fixes the result, testing this
        # operand can execute __bool__ or __len__ on the way there.
        raise _Undecided
    return None


def guarded_forward_shape(fn):
    """Find a single-call assignment whose stored value can reach the return."""
    if fn.decorator_list:
        return None
    body = fn.body
    for i, stmt in enumerate(body[:-1]):
        if any(isinstance(n, (ast.Return, ast.Raise)) for n in ast.walk(stmt)):
            break
        guard = body[i + 1]
        if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name) and isinstance(stmt.value, ast.Call)
                and isinstance(guard, ast.If) and not guard.orelse):
            continue
        var = stmt.targets[0].id
        fallthrough = len(body) == i + 3 and isinstance(body[-1], ast.Return) and dotted(body[-1].value) == var
        branch = len(guard.body) == 1 and isinstance(guard.body[0], ast.Return) and dotted(guard.body[0].value) == var
        if fallthrough or branch:
            return i, stmt.value, guard, var, branch
    return None


def prune_note(ref, test, var, cls, value):
    where = f"{ref.file}:{test.lineno}" if getattr(ref, "file", None) else f"line {test.lineno}"
    return (f"`if {ast.unparse(test.test)[:100]}` ({where}) is {value} because {var} is the "
            f"stored {cls} instance, so only its {'if' if value else 'else'} branch is analyzed and the other path is pruned")


class Registry:
    def is_bound_dispatch(self, symbol: str) -> bool:
        return (isinstance(self.bindings, Bindings) or bool(self.bindings)) and (
            symbol in self.guarded_forward or any(locator == symbol for locator, _ in self.bindings))

    def __init__(self, index):
        self.index = index
        self.purity = index.purity
        self.bindings = {}
        self._member_scopes = {}
        self._shadowed_methods = None
        self.runtime_forward = {}
        # `X = <locator call>; if <test on X>: return X; ...`: forwards X when the
        # binding decides <test> (see guarded_forward_shape / Registry.decide).
        self.guarded_forward = {}
        self.readers = {}
        self.forward = {}
        self.maps = defaultdict(lambda: defaultdict(set))
        self.invalid = set()
        writers = {}
        allowed = set()
        for name, ref in index.functions.items():
            stmt = single_body(ref.node)
            params = [a.arg for a in ref.node.args.args][int(bool(ref.owner_class)):]
            value = getattr(stmt, "value", None)
            if isinstance(stmt, ast.Return) and isinstance(value, ast.Call) and not value.args and not value.keywords:
                lookup = value.func
                if isinstance(lookup, ast.Subscript):
                    mapping, key = lookup.value, lookup.slice
                elif (isinstance(lookup, ast.Call) and isinstance(lookup.func, ast.Attribute)
                      and lookup.func.attr == "get" and len(lookup.args) == 1 and not lookup.keywords):
                    mapping, key = lookup.func.value, lookup.args[0]
                else:
                    continue
                if isinstance(key, ast.Name) and params == [key.id] and mapping_name(mapping, ref):
                    self.readers[name] = leaf(mapping)
                    allowed.add(mapping)
            if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Subscript) and len(params) == 2):
                target = stmt.targets[0]
                if dotted(target.slice) == params[0] and dotted(value) == params[1] and mapping_name(target.value, ref):
                    writers[name] = leaf(target.value)
                    allowed.add(target.value)
        names = set(self.readers.values())
        if not names:
            return
        self.readers = {q: m for q, m in self.readers.items() if m in names}
        writers = {q: m for q, m in writers.items() if m in names}
        # Deliberately conflate same-spelled map attributes across objects: union all
        # candidates and invalidate them together on an escape or unsupported write.
        write_names = {q.split(".")[-1] for q in writers}
        initialized = set()
        for module, (_, tree) in index.modules.items():
            def context(fn, owner):
                return self.purity.ctx_for(module, fn, owner) if fn else self.purity.module_ctx(module)

            for n, fn, owner in scoped_nodes(tree):
                if isinstance(n, (ast.Assign, ast.AnnAssign)):
                    targets = n.targets if isinstance(n, ast.Assign) else [n.target]
                    if len(targets) == 1 and isinstance(n.value, ast.Dict) and not n.value.keys:
                        slot = targets[0]
                        global_init = isinstance(slot, ast.Name) and n in tree.body
                        instance_init = (isinstance(slot, ast.Attribute) and owner and fn
                                         and fn.name == "__init__" and fn.args.args
                                         and dotted(slot.value) == fn.args.args[0].arg)
                        if leaf(slot) in names and (global_init or instance_init):
                            if global_init and leaf(slot) in initialized:
                                self.invalid.add(leaf(slot))
                            allowed.add(slot)
                            initialized.add(leaf(slot))
                if isinstance(n, ast.For) and isinstance(n.iter, ast.Call) and isinstance(n.target, ast.Tuple):
                    self._discovery(context(fn, owner), n, writers, allowed)
                if isinstance(n, ast.Call) and leaf(n.func) in write_names and n.func not in allowed:
                    ctx = context(fn, owner)
                    target = self._target(ctx, n)
                    if target in writers and len(n.args) == 2 and not n.keywords:
                        key = self.key(ctx, n.args[0])
                        cls = self.purity.identity(ctx, n.args[1])
                        if key is not None and cls and cls[0] == "class":
                            self.maps[writers[target]][key].add(cls[1])
                            allowed.add(n.func)
            for n in ast.walk(tree):
                if n in allowed:
                    continue
                if isinstance(n, ast.Call) and leaf(n.func) in {"setattr", "delattr", "getattr"} and len(n.args) >= 2:
                    attr = n.args[1]
                    if isinstance(attr, ast.Constant) and isinstance(attr.value, str):
                        if attr.value in names:
                            self.invalid.add(attr.value)
                        self.invalid.update(m for q, m in writers.items() if q.split(".")[-1] == attr.value)
                    elif leaf(n.func) in {"setattr", "delattr"}:
                        self.invalid.update(names)
                spelling = leaf(n)
                if isinstance(n, ast.alias):
                    spelling = n.name.split(".")[-1]
                    if n.asname is None and spelling in write_names:
                        continue
                if spelling in names:
                    self.invalid.add(spelling)
                if spelling in write_names:
                    self.invalid.update(m for q, m in writers.items() if q.split(".")[-1] == spelling)
        self.invalid.update(names - initialized)
        for name, ref in index.functions.items():
            stmt = single_body(ref.node)
            if isinstance(stmt, ast.Return) and isinstance(stmt.value, ast.Call):
                self.forward[name] = (ref, stmt.value)

    def _target(self, ctx, call):
        targets = self.purity.dispatch_targets(ctx, call)
        if targets and len(targets) == 1:
            module, node, cls = targets[0]
            return ".".join(filter(None, [module, cls, node.name]))
        return None

    def key(self, ctx, e):
        if isinstance(e, ast.Constant) and type(e.value) in (str, int):
            return e.value
        if isinstance(e, ast.Attribute):
            ident = self.purity.identity(ctx, e.value)
            if ident and ident[0] == "class":
                module, cls = self.purity.class_defs[ident[1]]
                mctx = self.purity.module_ctx(module)
                if any(self.purity.identity(mctx, b) in {("ext", "enum.Enum"), ("ext", "enum.StrEnum"),
                           ("ext", "enum.IntEnum")} for b in cls.bases):
                    for s in cls.body:
                        if isinstance(s, ast.Assign) and any(dotted(t) == e.attr for t in s.targets):
                            if isinstance(s.value, ast.Constant) and type(s.value.value) in (str, int):
                                return s.value.value
        return None

    def _discovery(self, ctx, loop, writers, allowed):
        # for _, cls in inspect.getmembers(import_module("pkg"), inspect.isclass):
        #     if issubclass(cls, Base): register(cls.key, cls)
        if len(loop.body) != 1 or not isinstance(loop.body[0], ast.If):
            return
        stmt = loop.body[0].body
        if len(stmt) != 1:
            return
        stmt = stmt[0]
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Subscript):
            slot = stmt.targets[0]
            mapping, key, cls, use = leaf(slot.value), slot.slice, stmt.value, slot.value
            if mapping not in self.readers.values():
                return
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            call = stmt.value
            if len(call.args) != 2 or call.keywords or leaf(call.func) not in {q.split(".")[-1] for q in writers}:
                return
            mapping = writers.get(self._target(ctx, call))
            if mapping is None:
                return
            key, cls = call.args
            use = call.func
        else:
            return
        source = loop.iter
        if (not isinstance(source, ast.Call) or self.purity.identity(ctx, source.func) != ("ext", "inspect.getmembers")
                or not source.args or not isinstance(loop.target, ast.Tuple) or len(loop.target.elts) != 2):
            return
        mod = source.args[0]
        if isinstance(mod, ast.Name):
            bindings = ctx.bindings.get(mod.id)
            if bindings:
                mod = bindings[0][1][0] if len(bindings) == 1 and bindings[0][0] == "assign" else None
            else:
                q = f"{ctx.module}.{mod.id}"
                mod = self.index.aliases.get(q) if self.purity._unique(q) else None
        if (not isinstance(mod, ast.Call) or self.purity.identity(ctx, mod.func) != ("ext", "importlib.import_module")
                or len(mod.args) != 1 or mod.keywords or not isinstance(mod.args[0], ast.Constant)
                or not isinstance(mod.args[0].value, str)):
            return
        module = mod.args[0].value
        if module not in self.index.modules:
            return
        test = loop.body[0].test
        var = dotted(loop.target.elts[1])
        tests = test.values if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And) else [test]
        bases = [self.purity.identity(ctx, t.args[1]) for t in tests if isinstance(t, ast.Call)
                 and self.purity.identity(ctx, t.func) == ("builtin", "issubclass")
                 and len(t.args) == 2 and dotted(t.args[0]) == var]
        if len(bases) != 1 or not bases[0] or bases[0][0] != "class":
            return
        base = bases[0]
        excludes_base = any(isinstance(t, ast.Compare) and dotted(t.left) == var
                            and len(t.ops) == 1 and isinstance(t.ops[0], ast.IsNot)
                            and self.purity.identity(ctx, t.comparators[0]) == base for t in tests)
        if dotted(cls) != var or not isinstance(key, ast.Attribute) or dotted(key.value) != var:
            return
        # Enumerate a static module namespace. A computed export or wildcard
        # import can add a class our source index never saw.
        members = set()
        mctx = self.purity.module_ctx(module)
        for item in self.index.modules[module][1].body:
            if isinstance(item, ast.ClassDef):
                members.add(f"{module}.{item.name}")
            elif isinstance(item, ast.ImportFrom):
                if item.module == "__future__":
                    continue
                for alias in item.names:
                    if alias.name == "*":
                        return
                    exported = self.purity.identity(mctx, ast.Name(id=alias.asname or alias.name))
                    if not exported or exported[0] not in {"class", "func", "module"}:
                        return
                    if exported[0] == "class":
                        members.add(exported[1])
            elif isinstance(item, ast.Expr) and isinstance(item.value, ast.Constant):
                continue
            elif not isinstance(item, ast.Import):
                return
        descendants = self.purity._descendants(base[1]) | {base[1]}
        for q in sorted(members):
            m, node = self.purity.class_defs[q]
            if self.purity._ancestors(q) is None or not self.purity._unique(q):
                return
            if q not in descendants or (excludes_base and q == base[1]):
                continue
            fields = [s.value for s in node.body if isinstance(s, ast.Assign)
                      and any(dotted(t) == key.attr for t in s.targets)]
            k = self.key(self.purity.module_ctx(m), fields[0]) if len(fields) == 1 else None
            if k is None:
                return
            self.maps[mapping][k].add(q)
        allowed.add(use)

    def lookup(self, ctx, call, bound=None, seen=()):
        if not (self.maps or self.bindings) or not isinstance(call, ast.Call):
            return None
        target = self._target(ctx, call)
        if target is None or target in seen or (not self.bindings and (call.keywords or len(call.args) > 1)):
            return None
        def argument_key(arg):
            if isinstance(arg, ast.Name):
                bindings = ctx.bindings.get(arg.id, ())
                if len(bindings) == 1 and bindings[0][0] == "param":
                    return (bound or {}).get(arg.id)
            return self.key(ctx, arg)
        ref = self.index.functions[target]
        signature = ref.node.args
        positional = [*signature.posonlyargs, *signature.args][int(bool(ref.owner_class)):]
        params = [*positional, *signature.kwonlyargs]
        if len(call.args) > len(positional) or any(isinstance(a, ast.Starred) for a in call.args):
            return None
        actual = {p.arg: arg for p, arg in zip(positional, call.args)}
        keywords = {p.arg for p in params if p not in signature.posonlyargs}
        for kw in call.keywords:
            if kw.arg not in keywords or kw.arg in actual:
                return None
            actual[kw.arg] = kw.value
        required = positional[:max(0, len(positional) - len(signature.defaults))]
        required += [p for p, default in zip(signature.kwonlyargs, signature.kw_defaults) if default is None]
        if any(p.arg not in actual for p in required):
            return None
        values = {name: argument_key(expr) for name, expr in actual.items()}
        key = values.get(params[0].arg) if params else None
        if not self.bindings and actual and key is None:
            return None
        mapping = self.readers.get(target)
        binding = self.bindings.get((target, key))
        if binding:
            cls, label, fingerprint, initialized = binding
            closed = mapping is not None and mapping not in self.invalid
            if not closed or cls in self.maps.get(mapping, {}).get(key, ()):
                # A reader constructs on every call, so an instance seen at startup
                # says nothing about its result; only a stored-instance getter qualifies.
                init = self._init(target) if initialized and target not in self.readers else None
                return key, [cls], (label, fingerprint), target in self.readers, init
        if len(actual) <= 1 and mapping in self.maps and mapping not in self.invalid:
            classes = self.maps[mapping].get(key)
            if classes and all(self._ordinary_construction(q) for q in classes):
                return key, sorted(classes), None, True, None
        if self.bindings and target in self.runtime_forward:
            ref, inner, tail = self.runtime_forward[target]
            child = self.purity.ctx_for(ref.module, ref.node, ref.owner_class)
            result = self.lookup(child, inner, values, (*seen, target))
            if result and result[2]:
                init = result[4]
                prefix = ref.node.body[:-1]
                if tail:
                    if init is None or not (init.lookup_only and self._nonthrowing_lookup(child, inner, tail.body[:-1])):
                        return None
                    prefix = [*prefix, *tail.body[:-1]]
                    notes = tuple(f"binding-init pruned except handler in {target} ({ref.file}:{h.lineno})"
                                  for h in tail.handlers)
                    init = replace(init, pruned=(*init.pruned, *notes))
                outer = self._extend(init, target, child, ref, inner, prefix)
                if tail and outer is None:
                    return None
                return (*result[:3], False, outer)
        if self.bindings and target in self.guarded_forward:
            ref, index, inner, test, var, branch = self.guarded_forward[target]
            child = self.purity.ctx_for(ref.module, ref.node, ref.owner_class)
            result = self.lookup(child, inner, values, (*seen, target))
            # Only an initialized binding (exact class of the stored instance) decides
            # the guard; the other paths of the function are then unreachable.
            if result and result[2] and result[4] is not None and len(result[1]) == 1:
                init = result[4]
                cls = result[1][0]
                decided = self.decide(child, test.test, {var: ("inst", cls)})
                if decided is branch:
                    note = prune_note(ref, test, var, cls, decided)
                    init = replace(init, pruned=(*init.pruned, note))
                elif branch or not self._raise_guard_free(child, test, var, cls):
                    return None
                outer = self._extend(init, target, child, ref, inner, ref.node.body[:index])
                return (*result[:3], False, outer)
            return None
        if target in self.forward and (not self.bindings or target in self.runtime_forward):
            ref, inner = self.forward[target]
            args = ref.node.args.args[int(bool(ref.owner_class)):]
            if len(args) == len(actual) <= 1 and not inner.keywords and dotted(inner.func):
                child = self.purity.ctx_for(ref.module, ref.node, ref.owner_class)
                result = self.lookup(child, inner, values, (*seen, target))
                if result:
                    return (*result[:4], self._extend(result[4], target, child, ref, inner))
                return None
        return None

    def _nonthrowing_lookup(self, ctx, inner, protected_prefix):
        """Purity alone cannot exclude exceptions from argument or prefix evaluation."""
        available = {name for name, entries in ctx.bindings.items()
                     if len(entries) == 1 and entries[0][0] in {"param", "self"}}
        def safe(value):
            return (isinstance(value, ast.Constant) or isinstance(value, ast.Name) and value.id in available
                    or isinstance(value, ast.Attribute) and self.key(ctx, value) is not None)
        if isinstance(ctx.fn.body[-1], ast.Try):
            # These statements completed before control entered the try.
            for stmt in ctx.fn.body[:-1]:
                if isinstance(stmt, (ast.ImportFrom, ast.Import)):
                    available.update(a.asname or a.name.split(".")[0] for a in stmt.names)
                if isinstance(stmt, ast.Assign):
                    available.update(t.id for t in stmt.targets if isinstance(t, ast.Name))
        for stmt in protected_prefix:
            if isinstance(stmt, ast.Pass):
                continue
            if not (isinstance(stmt, ast.Assign) and safe(stmt.value)
                    and all(isinstance(t, ast.Name) for t in stmt.targets)):
                return False
            available.update(t.id for t in stmt.targets)
        if isinstance(inner.func, ast.Attribute) and not safe(inner.func.value):
            return False
        if isinstance(inner.func, ast.Name) and ctx.bindings.get(inner.func.id) and inner.func.id not in available:
            return False
        return all(safe(v) for v in [*inner.args, *(kw.value for kw in inner.keywords)])

    def _raise_guard_free(self, ctx, guard, var, cls):
        if not isinstance(guard.body[-1], ast.Raise) or not self._plain_class(cls):
            return False
        # Only straight-line local assignments, expressions and raises. No
        # context managers, callbacks, suspension or nonlocal writes.
        typed = copy(ctx)
        typed.name_types = {var: ("inst", cls)}
        # A truth test on the service itself can invoke repository code.
        truths = [guard.test]
        for node in ast.walk(guard.test):
            if isinstance(node, ast.BoolOp):
                truths.extend(node.values)
            elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
                truths.append(node.operand)
        if any(dotted(expr) == var for expr in truths) and any(
                self.guard_member(cls, hook)[0] != "data" for hook in ("__bool__", "__len__")):
            return False
        for stmt in guard.body:
            if isinstance(stmt, ast.Assign):
                if not all(isinstance(t, ast.Name) and not any(k == "other" for k, _ in
                           ctx.bindings.get(t.id, ())) for t in stmt.targets):
                    return False
            elif isinstance(stmt, ast.Raise):
                # Raising an exception class implicitly constructs it.
                for expr in (stmt.exc, stmt.cause):
                    if expr is None or isinstance(expr, (ast.Call, ast.Constant)):
                        continue
                    ident = self.purity.identity(typed, expr)
                    if not (ident and ident[0] == "builtin" and _is_exception_builtin(ident[1])):
                        return False
            elif not isinstance(stmt, (ast.Expr, ast.Pass)):
                return False
        ok, deps = self.purity._scoped(lambda: all(
            self._guard_tree_free(typed, node, var, set()) for node in [guard.test, *guard.body]))
        return ok and not deps

    def guard_member(self, cls, attr):
        """Resolve implicit reads on an exact instance, rejecting unknown descriptors."""
        purity = self.purity
        if not self._plain_class(cls) or purity.is_model_class(cls):
            return "unknown", None
        mro = purity._mro(cls, include_external=True)
        if mro is None:
            return "unknown", None
        member = None
        for owner in mro:
            if owner in {"object", "abc.ABC"}:
                continue
            if owner not in purity.class_defs:
                return "unknown", None
            module, node = purity.class_defs[owner]
            if owner not in self._member_scopes:
                self._member_scopes[owner] = _Ctx.class_scope(module, node)
            scope = self._member_scopes[owner]
            if (node.decorator_list or "__getattr__" in scope.bindings
                    or "__getattribute__" in scope.bindings):
                return "unknown", None
            entries = scope.bindings.get(attr)
            if not entries or member:
                continue
            if len(entries) != 1:
                return "unknown", None
            kind, payload = entries[0]
            if kind == "assign":
                value, _ = payload
                if value is None:
                    continue  # an annotation alone does not hide an inherited descriptor
                if not isinstance(value, ast.Constant):
                    return "unknown", None
                member = "data", None
            elif kind == "member" and isinstance(payload, ast.FunctionDef) and payload in node.body:
                ref = self.index.functions[f"{owner}.{attr}"]
                if not payload.decorator_list:
                    member = "method", ref
                elif (len(payload.decorator_list) == 1
                      and purity.identity(scope, payload.decorator_list[0]) == ("builtin", "property")):
                    member = "property", ref
                else:
                    return "unknown", None
            else:
                return "unknown", None
        return member or ("data", None)

    def _guard_tree_free(self, ctx, tree, exact, active):
        purity = self.purity
        for node in ast.walk(tree):
            if isinstance(node, ast.expr) and not isinstance(node, (
                    ast.Name, ast.Constant, ast.Attribute, ast.Call, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.Tuple)):
                return False
            if isinstance(node, ast.UnaryOp) and not isinstance(node.op, ast.Not):
                return False
            if isinstance(node, ast.Compare) and not all(isinstance(op, (ast.Is, ast.IsNot)) for op in node.ops):
                return False
            if isinstance(node, ast.Call):
                if not purity.call_free(ctx, node):
                    return False
                if any(kw.arg is None for kw in node.keywords):
                    return False
                ident = purity.identity(ctx, node.func)
                if ident and ident[0] == "builtin" and _is_exception_builtin(ident[1]):
                    continue
                env = {exact: ctx.name_types[exact]} if exact is not None else {}
                if self.decide(ctx, node, env) is not None:
                    continue
                # Ordinary call purity abstracts away implicit descriptor reads.
                # Inspect source-visible helpers as strictly as property getters.
                targets = purity.dispatch_targets(ctx, node)
                if not targets:
                    return False
                for module, fn, owner in targets:
                    if fn.decorator_list or fn in active:
                        return False
                    child = copy(purity.ctx_for(module, fn, owner))
                    child.name_types = {}
                    receiver = None
                    if owner and exact and isinstance(node.func, ast.Attribute) and dotted(node.func.value) == exact:
                        receiver = child.self_name
                        child.name_types[receiver] = ctx.name_types[exact]
                    if not self._guard_reads_free(child, fn, receiver, active):
                        return False
            if isinstance(node, ast.Attribute):
                base = purity.etype(ctx, node.value)
                if not base or base[0] != "inst":
                    return False
                # Only the binding (and the getter's self) has an exact class.
                # A nested annotated field could hold an overriding subclass.
                if dotted(node.value) != exact and purity._descendants(base[1]):
                    return False
                kind, getter = self.guard_member(base[1], node.attr)
                if kind == "unknown":
                    return False
                if kind == "property":
                    if getter.node in active:
                        return False
                    child = copy(purity.ctx_for(getter.module, getter.node, getter.owner_class))
                    child.name_types = {child.self_name: base}
                    if not self._guard_reads_free(child, getter.node, child.self_name, active):
                        return False
        purity._note(ctx.type_deps)
        return True

    def _guard_reads_free(self, ctx, fn, exact, active):
        for stmt in fn.body:
            if isinstance(stmt, ast.Assign):
                if not all(isinstance(t, ast.Name) and len(ctx.bindings.get(t.id, ())) == 1
                           for t in stmt.targets):
                    return False
            elif not isinstance(stmt, (ast.Return, ast.Expr, ast.Pass)):
                return False
            if not self._guard_tree_free(ctx, stmt, exact, active | {fn}):
                return False
        return True

    def _init(self, locator):
        ref = self.index.functions.get(locator)
        family = frozenset()
        if ref is not None and ref.owner_class:
            owner = f"{ref.module}.{ref.owner_class}"
            family = frozenset(self.purity._hierarchy(owner) or (owner,))
        return StartupInit(locator, family)

    def _extend(self, init, target, ctx, ref, inner, prefix=None):
        """Carry the binding-init premise out through one forwarding wrapper, or drop it.

        The caller then falls back to analyzing the wrapper normally; the premise
        can still apply to the inner locator call when that call is reached."""
        if init is None:
            return None
        ok, deps = self.purity._scoped(lambda: self._startup_wrapper(ctx, ref, inner, init.family, prefix))
        if not ok:
            return None
        # A guarded forward may return only the stored instance, yet still
        # raise. Such a chain cannot by itself make an outer handler unreachable.
        lookup_only = (init.lookup_only and target not in self.guarded_forward
                       and not isinstance(ref.node.body[-1], ast.Try)
                       and self._nonthrowing_lookup(ctx, inner, ref.node.body[:-1]))
        return replace(init, chain=(target, *init.chain), lookup_only=lookup_only,
                       deps=init.deps | deps | ctx.type_deps)

    def _startup_wrapper(self, ctx, ref, inner, family, prefix=None):
        """Whether `ref` only performs locator bookkeeping before forwarding `inner`.

        Allowed before the return: imports, local assignments, conditionals and
        expression statements whose calls are provably table-free or go to the
        locator's own class (or to an accessor returning that class), e.g. the
        `if not manager.are_factories_registered(): manager.register_factories(...)`
        guard.  Those are startup registration and creation steps.  The forwarded
        call's own arguments are evaluated on every request, even when the instance
        already exists, so they must be table-free outright."""
        purity = self.purity
        def machinery(call):
            if purity.call_free(ctx, call):
                return True
            targets = purity.dispatch_targets(ctx, call)
            if not targets:
                return False
            if all(owner and f"{module}.{owner}" in family for module, _, owner in targets):
                return True
            if len(targets) == 1 and targets[0][2] is None:
                module, node, _ = targets[0]
                returned = purity._return_type(module, node, isinstance(node, ast.AsyncFunctionDef))
                return bool(returned) and returned[0] == "inst" and returned[1] in family
            return False
        for stmt in (ref.node.body[:-1] if prefix is None else prefix):
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
                continue
            for node in ast.walk(stmt):
                if isinstance(node, ast.stmt) and not isinstance(node, _WRAPPER_STMTS):
                    return False
                if isinstance(node, (ast.Assign, ast.AnnAssign)):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    if not all(isinstance(t, ast.Name) for t in targets):
                        return False
                if isinstance(node, (ast.Await, ast.Yield, ast.YieldFrom, ast.NamedExpr, ast.Lambda)):
                    return False
                if isinstance(node, ast.Call) and not machinery(node):
                    return False
        for value in [*inner.args, *(kw.value for kw in inner.keywords)]:
            for node in ast.walk(value):
                if isinstance(node, (ast.Await, ast.Yield, ast.YieldFrom, ast.NamedExpr, ast.Lambda)):
                    return False
                if isinstance(node, ast.Call) and not purity.call_free(ctx, node):
                    return False
        return True

    # ------------------------------------------------------ deciding binding guards
    def decide(self, ctx, test, env):
        """Evaluate `test` when the names in `env` hold exact instances of known classes
        (an initialized binding's stored instance): True / False, or None when the
        value is not determined by the binding.

        Only a closed, effect-free fragment is evaluated: `not`/`and`/`or`, `is
        [not] None`, `isinstance(x, K)`, `type(x) is K`, a module looked up by literal
        name in `sys.modules`, a top-level class read off such a module, and calls of
        undecorated repository functions made only of local assignments and a return
        over that same fragment.  Anything else makes the whole test undecided, so a
        decided test is also proven to have no effects."""
        try:
            return _truth(self._eval(ctx, test, dict(env), 0))
        except _Undecided:
            return None

    def _eval(self, ctx, e, env, depth):
        purity = self.purity
        if isinstance(e, ast.Constant):
            if e.value is None:
                return ("none",)
            if isinstance(e.value, bool):
                return ("bool", e.value)
            if isinstance(e.value, str):
                return ("str", e.value)
            raise _Undecided
        if isinstance(e, ast.Name):
            if e.id in env:
                return env[e.id]
            ident = purity.identity(ctx, e)
            if ident and ident[0] == "class":
                return ("cls", ident[1])
            raise _Undecided
        if isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.Not):
            t = _truth(self._eval(ctx, e.operand, env, depth))
            return ("bool", not t) if t is not None else ("unknown",)
        if isinstance(e, ast.BoolOp):
            # Every operand is in the effect-free fragment, so evaluating all of them
            # changes nothing observable; an operand is read under "the earlier ones
            # did not short-circuit", which is when its value matters.
            local = dict(env)
            truths = []
            for value in e.values:
                truths.append(_truth(self._eval(ctx, value, local, depth)))
                # Subsequent conjuncts run only after the module-presence check.
                if (isinstance(e.op, ast.And) and isinstance(value, ast.Compare)
                        and isinstance(value.left, ast.Name) and len(value.ops) == 1
                        and isinstance(value.ops[0], ast.IsNot) and isinstance(value.comparators[0], ast.Constant)
                        and value.comparators[0].value is None):
                    mod = local.get(value.left.id)
                    if mod and mod[0] == "mod_or_none":
                        local[value.left.id] = ("mod", mod[1])
            stop = isinstance(e.op, ast.Or)
            if any(t is stop for t in truths):
                return ("bool", stop)
            if all(t is (not stop) for t in truths):
                return ("bool", not stop)
            return ("unknown",)
        if isinstance(e, ast.Compare) and len(e.ops) == 1:
            op, left, right = e.ops[0], e.left, e.comparators[0]
            if isinstance(op, (ast.Is, ast.IsNot)):
                lv = self._eval(ctx, left, env, depth)
                rv = self._eval(ctx, right, env, depth)
                if rv == ("none",) or lv == ("none",):
                    other = lv if rv == ("none",) else rv
                    same = _is_none(other)
                elif lv[0] == "type_of" and rv[0] == "cls":
                    same = lv[1] == rv[1]
                elif rv[0] == "type_of" and lv[0] == "cls":
                    same = lv[1] == rv[1]
                else:
                    raise _Undecided
                if same is None:
                    return ("unknown",)
                return ("bool", same if isinstance(op, ast.Is) else not same)
            raise _Undecided
        if isinstance(e, ast.Attribute):
            base = self._eval(ctx, e.value, env, depth)
            if base[0] == "mod":
                q = f"{base[1]}.{e.attr}"
                module_node = self.index.modules[base[1]][1]
                if (q in purity.class_defs and purity._unique(q)
                        and any(isinstance(n, ast.ClassDef) and n.name == e.attr for n in module_node.body)):
                    return ("cls", q)
            raise _Undecided
        if isinstance(e, ast.Subscript):
            if purity.identity(ctx, e.value) == ("ext", "sys.modules"):
                key = e.slice
                if isinstance(key, ast.Constant) and key.value in self.index.modules:
                    return ("mod", key.value)   # a KeyError raises: no branch is taken
            raise _Undecided
        if isinstance(e, ast.Call):
            if any(isinstance(a, ast.Starred) for a in e.args) or any(k.arg is None for k in e.keywords):
                raise _Undecided
            ident = purity.identity(ctx, e.func)
            if ident == ("builtin", "isinstance") and len(e.args) == 2 and not e.keywords:
                obj = self._eval(ctx, e.args[0], env, depth)
                spec = e.args[1]
                kinds = ([self._eval(ctx, x, env, depth) for x in spec.elts]
                         if isinstance(spec, ast.Tuple) else [self._eval(ctx, spec, env, depth)])
                if obj[0] != "inst" or any(k[0] != "cls" for k in kinds):
                    raise _Undecided
                results = [self._isinstance(obj[1], k[1]) for k in kinds]
                if None in results:
                    raise _Undecided  # an unresolved instance check can run a hook
                if any(r is True for r in results):
                    return ("bool", True)
                if all(r is False for r in results):
                    return ("bool", False)
                return ("unknown",)
            if ident == ("builtin", "type") and len(e.args) == 1 and not e.keywords:
                obj = self._eval(ctx, e.args[0], env, depth)
                if obj[0] != "inst" or not self._plain_class(obj[1]):
                    raise _Undecided
                return ("type_of", obj[1])
            if (isinstance(e.func, ast.Attribute) and e.func.attr == "get" and len(e.args) == 1
                    and not e.keywords and purity.identity(ctx, e.func.value) == ("ext", "sys.modules")):
                key = e.args[0]
                if isinstance(key, ast.Constant) and key.value in self.index.modules:
                    return ("mod_or_none", key.value)
                raise _Undecided
            if (isinstance(e.func, ast.Attribute) and isinstance(e.func.value, ast.Name)
                    and not e.args and not e.keywords):
                receiver = env.get(e.func.value.id)
                if receiver and receiver[0] == "inst":
                    kind, ref = self.guard_member(receiver[1], e.func.attr)
                    if kind == "method" and self._constant_method(ref):
                        return ("bool", single_body(ref.node).value.value)
            if ident and ident[0] == "func" and depth < 1:
                return self._inline(e, ident[1], ctx, env, depth)
        raise _Undecided

    def _constant_method(self, ref):
        """Only a non-shadowed, exact-instance method returning a boolean literal."""
        fn = ref.node
        stmt = single_body(fn)
        if not (isinstance(stmt, ast.Return) and isinstance(stmt.value, ast.Constant)
                and type(stmt.value.value) is bool and len(fn.args.args) == 1
                and not (fn.args.kwonlyargs or fn.args.posonlyargs or fn.args.vararg or fn.args.kwarg)):
            return False
        if self._shadowed_methods is None:
            names = set()
            for _, tree in self.index.modules.values():
                for n in ast.walk(tree):
                    if isinstance(n, ast.Attribute):
                        if isinstance(n.ctx, (ast.Store, ast.Del)):
                            names.add(n.attr)
                        if n.attr == "__dict__":
                            names.add(None)
                    if isinstance(n, ast.Call) and leaf(n.func) in ("setattr", "delattr", "__setattr__", "vars"):
                        key = n.args[1] if len(n.args) > 1 else None
                        names.add(key.value if isinstance(key, ast.Constant) and isinstance(key.value, str) else None)
            self._shadowed_methods = names
        return fn.name not in self._shadowed_methods and None not in self._shadowed_methods

    def _inline(self, call, name, ctx, env, depth):
        module, fn = self.purity.toplevel_funcs[name]
        a = fn.args
        if (fn.decorator_list or isinstance(fn, ast.AsyncFunctionDef) or a.vararg or a.kwarg
                or a.kwonlyargs or a.posonlyargs or a.defaults or call.keywords
                or len(call.args) != len(a.args)):
            raise _Undecided
        if len(a.args) != 1 or not isinstance(call.args[0], ast.Name):
            raise _Undecided
        instance = env.get(call.args[0].id)
        if not instance or instance[0] != "inst":
            raise _Undecided
        local = {a.args[0].arg: instance}
        child = self.purity.ctx_for(module, fn, None)
        body = list(fn.body)
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
            body = body[1:]
        if not body or not isinstance(body[-1], ast.Return) or body[-1].value is None:
            raise _Undecided
        for stmt in body[:-1]:
            if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)
                    and len(child.bindings.get(stmt.targets[0].id, ())) == 1):
                raise _Undecided
            local[stmt.targets[0].id] = self._eval(child, stmt.value, local, depth + 1)
        return self._eval(child, body[-1].value, local, depth + 1)

    def _identity_class_decorator(self, mctx, dec) -> bool:
        """True if `dec` is a repository decorator (or decorator factory) that returns its
        class argument unchanged without mutating class hooks or virtual subclass tables."""
        purity = self.purity
        factory = isinstance(dec, ast.Call)
        ident = purity.identity(mctx, dec.func if factory else dec)
        if not ident or ident[0] != "func" or ident[1] not in purity.toplevel_funcs:
            return False
        _mod, fn = purity.toplevel_funcs[ident[1]]
        if fn.decorator_list or isinstance(fn, ast.AsyncFunctionDef):
            return False
        if factory:
            # Decorator factory: returns a single nested function taking the class.
            rets = [n for n in ast.walk(fn) if isinstance(n, ast.Return) and n is not fn]
            # Only inspect returns directly inside fn (not inside nested defs).
            direct_rets = []
            nested_defs = {}
            def _collect_direct(stmts):
                for s in stmts:
                    if isinstance(s, ast.FunctionDef):
                        nested_defs[s.name] = s
                        continue
                    if isinstance(s, (ast.AsyncFunctionDef, ast.ClassDef)):
                        continue
                    if isinstance(s, ast.Return):
                        direct_rets.append(s)
                        continue
                    for child in ast.iter_child_nodes(s):
                        if isinstance(child, list):
                            _collect_direct(child)
                    for field_name in ("body", "orelse", "finalbody"):
                        sub = getattr(s, field_name, None)
                        if isinstance(sub, list):
                            _collect_direct(sub)
                    for h in getattr(s, "handlers", ()):
                        _collect_direct(h.body)
            _collect_direct(fn.body)
            if not direct_rets or any(not isinstance(r.value, ast.Name) or r.value.id not in nested_defs for r in direct_rets):
                return False
            targets = [nested_defs[r.value.id] for r in direct_rets]
        else:
            targets = [fn]
        for target in targets:
            if target.decorator_list or isinstance(target, ast.AsyncFunctionDef):
                return False
            args = target.args
            if len(args.args) != 1 or args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg:
                return False
            cls_param = args.args[0].arg
            # Collect returns directly in target; reject any mutation of cls_param.
            t_rets = []
            for node in ast.walk(target):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node is not target:
                    return False
                if isinstance(node, ast.Return):
                    t_rets.append(node)
                if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Delete)):
                    lhs = node.targets if isinstance(node, (ast.Assign, ast.Delete)) else [node.target]
                    for t in lhs:
                        for sub in ast.walk(t):
                            if isinstance(sub, ast.Name) and sub.id == cls_param:
                                return False
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == cls_param:
                        return False
                    if isinstance(node.func, ast.Name) and node.func.id in ("setattr", "delattr"):
                        if node.args and isinstance(node.args[0], ast.Name) and node.args[0].id == cls_param:
                            return False
            if not t_rets or any(not isinstance(r.value, ast.Name) or r.value.id != cls_param for r in t_rets):
                return False
        return True

    def _plain_class(self, q):
        """q's instances report their class honestly: no metaclass other than ABCMeta,
        no `__class__` override, no dynamic attribute hooks on its MRO."""
        purity = self.purity
        mro = purity._mro(q)
        if mro is None or purity._ancestors(q) is None or purity._class_dynamic(mro):
            return False
        for cls in mro:
            module, node = purity.class_defs[cls]
            mctx = purity.module_ctx(module)
            if any(not self._identity_class_decorator(mctx, d) for d in node.decorator_list) or any(
                    kw.arg != "metaclass" or purity.identity(
                        mctx, kw.value) != ("ext", "abc.ABCMeta") for kw in node.keywords):
                return False
            for item in node.body:
                names = ([item.name] if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                         else [t.id for t in getattr(item, "targets", [getattr(item, "target", None)])
                               if isinstance(t, ast.Name)])
                if "__class__" in names:
                    return False
        return True

    def _isinstance(self, c, k):
        """isinstance(<exact instance of repository class c>, k) for repository class k."""
        purity = self.purity
        if not self._plain_class(c):
            return None
        if k in (purity._ancestors(c) or ()):
            return True
        # Not a nominal superclass.  It is still a virtual one if k (or a class below
        # it) customizes the check, is a runtime Protocol, or has registrations.
        family = {k, *purity._descendants(k)}
        for cls in list(family):
            if purity._ancestors(cls) is None or not self._plain_class(cls):
                return None
            family.update(purity._ancestors(cls))
        for cls in family:
            if purity._is_protocol(cls):
                return None
            for hook in ("__instancecheck__", "__subclasscheck__", "__subclasshook__"):
                if purity._methods(cls, hook):
                    return None
        if family & purity._dynamic_class_index()["registered"]:
            return None
        return False

    def _ordinary_construction(self, cls):
        ancestors = self.purity._ancestors(cls)
        return bool(ancestors) and all(
            not self.purity._methods(q, "__new__") and not self.purity.class_defs[q][1].keywords
            for q in ancestors)

    def receiver(self, ctx, expr):
        if isinstance(expr, ast.Name):
            items = ctx.bindings.get(expr.id, [])
            if len(items) != 1 or items[0][0] != "assign":
                return None
            expr = items[0][1][0]
        return self.lookup(ctx, expr)


def snapshot_locators(repo, registries):
    """Associate maps with an actual return subscript in the owning source."""
    from .fastapi_sqla import _python_files, _module_name
    from ..snapshot import digest
    by_map = defaultdict(list)
    for row in registries:
        by_map[row["registry"]].append(row)
    namespaces = {prefix for name in by_map for prefix in (name.rpartition(".")[0],
                  name.rpartition(".")[0].rpartition(".")[0])}
    out = []
    for path in _python_files(repo):
        module = _module_name(repo, path)
        if module not in namespaces:
            continue
        for node, fn, owner in scoped_nodes(ast.parse(path.read_bytes())):
            if not fn or not isinstance(node, ast.Return):
                continue
            value = node.value
            constructs = isinstance(value, ast.Call) and isinstance(value.func, (ast.Subscript, ast.Call))
            if constructs:
                value = value.func
            if isinstance(value, ast.Subscript):
                mapping, key = value.value, value.slice
            elif isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) and value.func.attr == "get" and len(value.args) == 1:
                mapping, key = value.func.value, value.args[0]
            else:
                continue
            params = fn.args.args
            if len(params) <= bool(owner) or dotted(key) != params[int(bool(owner))].arg:
                continue
            if owner and isinstance(mapping, ast.Attribute) and dotted(mapping.value) == params[0].arg:
                source = f"{module}.{owner}.{mapping.attr}"
            elif isinstance(mapping, ast.Name):
                source = f"{module}.{mapping.id}"
            else:
                continue
            if fn.decorator_list or any((isinstance(x, ast.Return) and x is not node)
                                        or (isinstance(x, ast.Name) and x.id == dotted(key)
                                            and isinstance(x.ctx, (ast.Store, ast.Del))) for x in ast.walk(fn)):
                continue
            for row in by_map.get(source, ()):
                if row["kind"] != ("class" if constructs else "instance"):
                    continue
                record = dict(locator=".".join(filter(None, (module, owner, fn.name))),
                              file=str(path.relative_to(repo)), sha256=digest(path.read_bytes()),
                              key=row["key"], bound=row["bound"])
                if not constructs:
                    # The getter returns the stored value and that map already held
                    # an instance under this key: the service was initialized at
                    # capture time, so a request-time call is a lookup of it.
                    record["initialized"] = True
                out.append(record)
    return out


class Bindings(dict):
    def __init__(self, config_values):
        super().__init__()
        self.config_values = config_values


def load_bindings(index, path):
    import yaml
    from ..snapshot import digest
    from pathlib import Path
    data = yaml.safe_load(Path(path).read_text())
    if data["schema"] != 1:
        raise ValueError("unsupported bindings schema")
    values = data.get("config_values", {})
    if not isinstance(values, dict) or not all(isinstance(k, str) and type(v) in (str, bool)
                                                for k, v in values.items()):
        raise ValueError("config_values must map names to strings or booleans")
    bindings = Bindings(values)
    symbols = data.get("db_stack_symbols", [])
    if not isinstance(symbols, list) or not all(isinstance(name, str) for name in symbols):
        raise ValueError("db_stack_symbols must be a list of qualified names")
    index.registry.db_stack_symbols = set(symbols)
    for name, ref in index.functions.items():
        node = ref.node
        if (node.decorator_list or not node.body or isinstance(node, ast.AsyncFunctionDef)
                or any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in ast.walk(node))):
            continue
        tail = node.body[-1]
        prefix = node.body[:-1]
        protected = tail if isinstance(tail, ast.Try) else None
        if protected:
            if protected.orelse or protected.finalbody:
                continue
            prefix = [*prefix, *protected.body[:-1]]
            tail = protected.body[-1]
        if (isinstance(tail, ast.Return) and isinstance(tail.value, ast.Call)
                and not any(isinstance(n, ast.Return) for stmt in prefix for n in ast.walk(stmt))):
            index.registry.runtime_forward[name] = ref, tail.value, protected
        else:
            shape = guarded_forward_shape(node)
            if shape:
                ctx = index.purity.ctx_for(ref.module, node, ref.owner_class)
                if len(ctx.bindings.get(shape[3], ())) == 1:
                    index.registry.guarded_forward[name] = (ref, *shape)
    choices = defaultdict(set)
    if any(data.get("dependency_overrides", {}).values()):
        return bindings
    hashes = {}
    def valid(module, record):
        src = index.modules[module][0]
        if src not in hashes:
            hashes[src] = digest(src.read_bytes())
        return str(src.relative_to(index.repo)) == record["file"] and hashes[src] == record["sha256"]
    for row in data.get("locators", []):
        bound = row["bound"]
        cls = bound["name"]
        ref = index.functions.get(row["locator"])
        slot = row["locator"], row["key"]
        if ref and cls in index.purity.class_defs and valid(ref.module, row) and valid(index.purity.class_defs[cls][0], bound):
            # Only an explicit capture-time observation enables the binding-init premise.
            choices[slot].add((cls, f"binding:{data['profile']}:{row['key']} -> {cls}",
                               f"{row['sha256']}:{bound['sha256']}", row.get("initialized") is True))
        else:
            choices[slot].add(None)
    bindings.update({slot: next(iter(values)) for slot, values in choices.items()
                     if len(values) == 1 and None not in values})
    return bindings
