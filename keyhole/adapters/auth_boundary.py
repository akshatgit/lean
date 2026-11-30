"""Structural admission for FastAPI-injected authentication providers."""
from __future__ import annotations

import ast
from . import provenance as prov
from .. import air


def _credential_key(node):
    return (isinstance(node, ast.Constant) and isinstance(node.value, str)
            and node.value.lower().replace("-", "_") in {"token", "access_token", "api_key", "x_api_key",
                                                        "authorization"})


def request_credential(ctx, purity, call):
    if (not isinstance(call.func, ast.Attribute) or call.func.attr != "get" or len(call.args) != 1
            or call.keywords or not _credential_key(call.args[0])):
        return False
    source = call.func.value
    if (not isinstance(source, ast.Attribute) or source.attr not in {"headers", "query_params", "cookies"}
            or not isinstance(source.value, ast.Name)):
        return False
    items = ctx.bindings.get(source.value.id, ())
    if len(items) != 1 or items[0][0] != "param":
        return False
    annotation = items[0][1]
    typ = purity.identity(purity.module_ctx(ctx.module), annotation)
    return bool(typ and typ[1] in {"fastapi.Request", "starlette.requests.Request", "fastapi.WebSocket",
                                  "starlette.websockets.WebSocket"})


def scheme_inputs(analyzer, ref):
    if ref is None or ref.node.decorator_list:
        return False
    args = ref.node.args
    positional = [*args.posonlyargs, *args.args]
    if len(positional) != 2 or args.kwonlyargs or args.vararg or args.kwarg:
        return False
    return not _request_input(ref.node, positional[1].arg, analyzer, ref, scheme=True)


def _request_input(fn, name, analyzer, ref, *, scheme=False, seen=frozenset()):
    parents = {child: parent for parent in ast.walk(fn) for child in ast.iter_child_nodes(parent)}
    for node in ast.walk(fn):
        if not isinstance(node, ast.Name) or node.id != name or not isinstance(node.ctx, ast.Load):
            continue
        attr = parents.get(node)
        if not isinstance(attr, ast.Attribute):
            call = parents.get(attr) if isinstance(attr, ast.keyword) else attr
            if isinstance(call, ast.Call) and scheme:
                purity = analyzer.index.purity
                ctx = purity.ctx_for(ref.module, fn, ref.owner_class)
                ident = purity.identity(ctx, call.func)
                child = analyzer.index.functions.get(ident[1]) if ident and ident[0] == "func" else None
                if (child and not child.node.decorator_list and child.node not in seen
                        and not child.node.args.vararg and not child.node.args.kwarg
                        and all(kw.arg for kw in call.keywords)
                        and not any(isinstance(a, ast.Starred) for a in call.args)):
                    bound = analyzer._bound_arguments(child.node, call)
                    formal = next((k for k, value in bound.items() if value is node), None)
                    if formal and not _request_input(child.node, formal, analyzer, child,
                                                     scheme=True, seen=seen | {fn}):
                        continue
            return True
        access = parents.get(attr)
        if attr.attr in {"headers", "query_params", "cookies"}:
            if attr.attr in {"headers", "cookies"}:
                continue
            if isinstance(access, ast.Subscript) and _credential_key(access.slice):
                continue
            call = parents.get(access)
            if (isinstance(access, ast.Attribute) and access.attr == "get" and isinstance(call, ast.Call)
                    and len(call.args) == 1 and not call.keywords and _credential_key(call.args[0])):
                continue
        if scheme and attr.attr == "scope":
            call = parents.get(access)
            if (isinstance(access, ast.Subscript) and isinstance(access.slice, ast.Constant)
                    and access.slice.value == "app"):
                continue
            if (isinstance(access, ast.Attribute) and access.attr == "get" and isinstance(call, ast.Call)
                    and len(call.args) == 1 and not call.keywords and isinstance(call.args[0], ast.Constant)
                    and call.args[0].value == "app"):
                continue
        path = (attr.attr == "url" and isinstance(access, ast.Attribute) and access.attr == "path"
                or attr.attr == "scope" and isinstance(access, ast.Subscript)
                and isinstance(access.slice, ast.Constant) and access.slice.value == "path")
        if path:
            test = parents.get(access)
            if isinstance(test, ast.Compare):
                guard = parents.get(test)
                if isinstance(guard, ast.If) and guard.test is test and len(guard.body) == 1 and isinstance(
                        guard.body[0], ast.Raise) and not guard.orelse:
                    continue
        return True
    return False


def _params(analyzer, ref, seen, params, reasons):
    idx = analyzer.index
    symbol = f"{ref.module}.{ref.node.name}"
    if symbol in seen:
        return
    seen.add(symbol)
    args = ref.node.args
    positional = [*args.posonlyargs, *args.args]
    defaults = [None] * (len(positional) - len(args.defaults)) + list(args.defaults) + list(args.kw_defaults)
    if args.vararg or args.kwarg:
        reasons.add(f"{symbol} has variadic request inputs")
    for arg, default in zip([*positional, *args.kwonlyargs], defaults):
        params.add(f"{symbol}.{arg.arg}")
        dep = (analyzer._depends_target(default) or analyzer._depends_target(arg.annotation)
               or idx.annotation_dependency(ref.module, arg.annotation))
        module = idx.annotation_dependency_module(ref.module, arg.annotation) or ref.module
        if dep:
            scheme = analyzer._callable_dependency(module, dep, auth_inputs=True)
            if scheme and scheme[0] in {"ext", "scheme"}:
                continue
            target = idx.resolve_name(module, dep)
            child = idx.functions.get(target)
            if child:
                _params(analyzer, child, seen, params, reasons)
                continue

        ctx = idx.purity.module_ctx(ref.module)
        typ = idx.purity.identity(ctx, arg.annotation)
        if typ and typ[1] in {"fastapi.Response", "starlette.responses.Response", "fastapi.BackgroundTasks"}:
            continue
        if typ and typ[1] in {"fastapi.Request", "starlette.requests.Request", "fastapi.WebSocket",
                             "starlette.websockets.WebSocket"} and not _request_input(ref.node, arg.arg, analyzer, ref):
            continue
        if isinstance(default, ast.Call) and idx.purity.identity(ctx, default.func) in {
                ("ext", "fastapi.Header"), ("ext", "fastapi.Cookie")}:
            continue
        reasons.add(f"{symbol}.{arg.arg} has an unisolated input")


def _constant_key(pred):
    if not isinstance(pred, dict):
        return False
    if "and" in pred:
        return any(map(_constant_key, pred["and"]))
    if "or" in pred:
        return all(map(_constant_key, pred["or"]))
    terms = pred.get("eq", [])
    return any("field" in t for t in terms) and any("const" in t for t in terms)


def _guard_role_facts(test, principal):
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or):
        out = []
        for value in test.values:
            out.extend(_guard_role_facts(value, principal))
        return out
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        attr, val = test.operand, True
    elif (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.NotEq)
          and isinstance(test.comparators[0], ast.Constant)):
        attr, val = test.left, test.comparators[0].value
    else:
        return []
    if isinstance(attr, ast.Attribute) and isinstance(attr.value, ast.Name) and attr.value.id == principal:
        return [air.Fact(True, air.eq(air.principal(attr.attr), air.const(val)))]
    return []


def role_facts(fn, principal, analyzer=None):
    # A top-level raise-unless followed immediately by forwarding the same
    # principal. Earlier returns or intervening mutations defeat dominance.
    if not principal or len(fn.body) < 2:
        return []
    guard, ret = fn.body[-2:]
    if (isinstance(ret, ast.Return) and isinstance(ret.value, ast.Name) and ret.value.id == principal
            and isinstance(guard, ast.If) and not guard.orelse and len(guard.body) == 1
            and isinstance(guard.body[0], ast.Raise)
            and not any(isinstance(n, ast.Return) for s in fn.body[:-2] for n in ast.walk(s))):
        return _guard_role_facts(guard.test, principal)
    # Thin wrapper delegating the role check to a single resolved helper:
    # `res = [await] svc.check(principal); if res is None: raise ...; return res`
    if (analyzer is None or analyzer.index is None or len(fn.body) < 3
            or any(isinstance(n, ast.Return) for s in fn.body[:-3] for n in ast.walk(s))):
        return []
    assign, check, ret = fn.body[-3:]
    if not (isinstance(assign, ast.Assign) and len(assign.targets) == 1 and isinstance(assign.targets[0], ast.Name)
            and isinstance(ret, ast.Return) and isinstance(ret.value, ast.Name)
            and ret.value.id == assign.targets[0].id
            and isinstance(check, ast.If) and not check.orelse and len(check.body) == 1
            and isinstance(check.body[0], ast.Raise)
            and isinstance(check.test, ast.Compare) and len(check.test.ops) == 1
            and isinstance(check.test.ops[0], ast.Is)
            and isinstance(check.test.left, ast.Name) and check.test.left.id == assign.targets[0].id
            and isinstance(check.test.comparators[0], ast.Constant) and check.test.comparators[0].value is None):
        return []
    call = assign.value.value if isinstance(assign.value, ast.Await) else assign.value
    if not isinstance(call, ast.Call) or call.keywords or len(call.args) != 1:
        return []
    if not (isinstance(call.args[0], ast.Name) and call.args[0].id == principal):
        return []
    ctx = analyzer._pctx()
    targets = analyzer.index.purity.dispatch_targets(ctx, call) or []
    if not targets and isinstance(call.func, ast.Attribute):
        reg = analyzer.index.registry.receiver(ctx, call.func.value)
        if reg and len(reg[1]) == 1:
            targets = analyzer.index.purity._method_defs(reg[1][0], call.func.attr, exact=bool(reg[2])) or []
    if len(targets) != 1:
        return []
    _, helper_fn, owner = targets[0]
    pos = [*helper_fn.args.posonlyargs, *helper_fn.args.args]
    formal_args = pos[1:] if owner else pos
    if len(formal_args) != 1 or len(helper_fn.body) < 2:
        return []
    formal = formal_args[0].arg
    first, last = helper_fn.body[0], helper_fn.body[-1]
    if not (isinstance(first, ast.If) and not first.orelse and len(first.body) == 1
            and isinstance(first.body[0], ast.Return)
            and isinstance(first.body[0].value, ast.Constant) and first.body[0].value.value is None
            and isinstance(last, ast.Return) and isinstance(last.value, ast.Name) and last.value.id == formal
            and not any(isinstance(n, ast.Return) for s in helper_fn.body[1:-1] for n in ast.walk(s))
            and not any(isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)) and n.id == formal
                        for s in helper_fn.body for n in ast.walk(s))):
        return []
    return _guard_role_facts(first.test, formal)


def build(analyzer, ref, qualified, dep, trusted):
    reasons, params, seen, side = set(), set(), set(), set()
    _params(analyzer, ref, seen, params, reasons)
    pins = {(k, v) for k, v, _ in dep.world_pruned}
    origins = {getattr(e, "_analysis_id", None): getattr(e, "_key_origin", None) for e in dep.effects}
    for effect in dep.effects:
        key = getattr(effect, "_key_origin", None)
        if effect.kind == "read":
            if (key not in (prov.CRED, prov.CONFIG) and not _constant_key(effect.selector)
                    and not getattr(effect, "_cred_compare_scan", False)):
                reasons.add(f"{effect.resource}.read lacks an isolated key")
        elif effect.kind == "update" and key == prov.CRED:
            side.add(f"{effect.resource}.{getattr(effect, '_written_field', 'update')}")
        else:
            reasons.add(f"{effect.resource}.{effect.kind} lacks an authenticated write target")
    for child in dep.boundary_records.values():
        if child.status not in {"CONDITIONAL", "ISOLATED", "OPTIONAL"}:
            reasons.add(f"{child.provider} is {child.status}")
    optional = dep.optional or any(b.status == "OPTIONAL" for b in dep.boundary_records.values())
    weak = False
    for origin, path in prov.return_paths(dep.returned_origin):
        if origin == prov.NONE:
            optional = True
            continue
        if prov.is_caller(origin):
            ids, forwarded = origin[1:]
            if ((ids and (not forwarded or dep.forwarded_verified) and all(origins.get(i) == prov.CRED for i in ids))
                    or (not ids and forwarded and dep.forwarded_verified)):
                continue
        if path:
            # A conjunction is excluded by one opposite pin. Do not invent an
            # invariant for ambiguous multi-flag fallback paths.
            if len(path) == 1:
                flag, active = next(iter(path))
                required = "false" if active else "true"
                pins.discard((flag, "true" if active else "false"))
                pins.add((flag, required))
                if flag not in analyzer.index.world:
                    continue
                if analyzer.index.world.get(flag) == required:
                    continue
                weak |= analyzer.index.world.get(flag) in {"false", "true"}
            else:
                excluded = [(flag, "false" if active else "true") for flag, active in path
                            if analyzer.index.world.get(flag) == ("false" if active else "true")]
                if excluded:
                    for flag, required in excluded:
                        pins.discard((flag, "true" if required == "false" else "false"))
                        pins.add((flag, required))
                    continue
                if all(analyzer.index.world.get(flag) == ("true" if active else "false")
                       for flag, active in path):
                    weak = True

        reasons.add("return path lacks verified credentials")
    internal = [o for o in dep.opaque if o.may_have_effects]
    opaque = any(o.reason in {"protected_sink", "dependency_source_unavailable",
                              "principal_dependency_unverified", "recursion_or_depth_limit"} for o in internal)
    status = ("REFUSED" if reasons - {"return path lacks verified credentials"} else
              "WEAK" if weak else "REFUSED" if reasons else "OPAQUE" if opaque else
              "OPTIONAL" if optional else "CONDITIONAL" if pins else "ISOLATED")
    if opaque:
        reasons.add("unresolved operation may have effects")
    if trusted and status == "REFUSED":
        reasons.add("policy-listed principal failed structural verification")
    return air.AuthBoundary(qualified, (qualified, *sorted(seen - {qualified})), status,
                            sorted(reasons), sorted(params), sorted(pins), sorted(side),
                            internal_effects=len(dep.effects), internal_opaques=len(internal))
