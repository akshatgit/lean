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


def _request_input(fn, name):
    parents = {child: parent for parent in ast.walk(fn) for child in ast.iter_child_nodes(parent)}
    for node in ast.walk(fn):
        if not isinstance(node, ast.Name) or node.id != name or not isinstance(node.ctx, ast.Load):
            continue
        attr = parents.get(node)
        if not isinstance(attr, ast.Attribute):
            return True
        access = parents.get(attr)
        if attr.attr in {"headers", "query_params", "cookies"}:
            if isinstance(access, ast.Subscript) and _credential_key(access.slice):
                continue
            call = parents.get(access)
            if (isinstance(access, ast.Attribute) and access.attr == "get" and isinstance(call, ast.Call)
                    and len(call.args) == 1 and not call.keywords and _credential_key(call.args[0])):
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
            target = idx.resolve_name(module, dep)
            child = idx.functions.get(target)
            if child:
                _params(analyzer, child, seen, params, reasons)
                continue
            scheme = analyzer._callable_dependency(module, dep)
            if scheme and scheme[0] == "ext" and scheme[1] in prov.SECURITY_SCHEMES:
                continue
        ctx = idx.purity.module_ctx(ref.module)
        typ = idx.purity.identity(ctx, arg.annotation)
        if typ and typ[1] in {"fastapi.Request", "starlette.requests.Request", "fastapi.WebSocket",
                             "starlette.websockets.WebSocket"} and not _request_input(ref.node, arg.arg):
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


def role_facts(fn, principal):
    # A top-level raise-unless followed immediately by forwarding the same
    # principal. Earlier returns or intervening mutations defeat dominance.
    if not principal or len(fn.body) < 2:
        return []
    guard, ret = fn.body[-2:]
    if (not isinstance(ret, ast.Return) or not isinstance(ret.value, ast.Name) or ret.value.id != principal
            or not isinstance(guard, ast.If) or guard.orelse or len(guard.body) != 1
            or not isinstance(guard.body[0], ast.Raise)
            or any(isinstance(n, ast.Return) for s in fn.body[:-2] for n in ast.walk(s))):
        return []
    test = guard.test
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


def build(analyzer, ref, qualified, dep, trusted):
    reasons, params, seen, side = set(), set(), set(), set()
    _params(analyzer, ref, seen, params, reasons)
    pins = {(k, v) for k, v, _ in dep.world_pruned}
    origins = {getattr(e, "_analysis_id", None): getattr(e, "_key_origin", None) for e in dep.effects}
    for effect in dep.effects:
        key = getattr(effect, "_key_origin", None)
        if effect.kind == "read":
            if key not in (prov.CRED, prov.CONFIG) and not _constant_key(effect.selector):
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
                    or (not ids and forwarded and dep.forwards_principal and dep.forwarded_verified)):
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

        reasons.add("return path lacks verified credentials")
    opaque = any(o.may_have_effects for o in dep.opaque)
    status = ("REFUSED" if reasons - {"return path lacks verified credentials"} else
              "WEAK" if weak else "REFUSED" if reasons else "OPAQUE" if opaque else
              "OPTIONAL" if optional else "CONDITIONAL" if pins else "ISOLATED")
    if opaque:
        reasons.add("unresolved operation may have effects")
    if trusted and status == "REFUSED":
        reasons.add("policy-listed principal failed structural verification")
    return air.AuthBoundary(qualified, (qualified, *sorted(seen - {qualified})), status,
                            sorted(reasons), sorted(params), sorted(pins), sorted(side),
                            internal_effects=len(dep.effects), internal_opaques=len(dep.opaque))
