"""Check guard certificates against executable syntax without executing repository code."""
from __future__ import annotations

import ast
import hashlib
import itertools
import json
import tokenize
import uuid
from dataclasses import dataclass
from pathlib import Path

from . import air
from .guard_summaries import GuardSummary, _predicate, when_atoms


@dataclass(frozen=True)
class GuardVerification:
    status: str
    verified_guard: object
    objections: tuple[str, ...]
    premises: dict[str, str]
    checks: dict[str, str]


class _Objection(ValueError):
    pass


def _atoms(pred):
    if isinstance(pred, dict):
        op, args = next(iter(pred.items()))
        if op in ("and", "or"):
            for part in args:
                yield from _atoms(part)
        else:
            yield pred


def _key(atom):
    op, args = next(iter(atom.items()))
    terms = [json.dumps(t, sort_keys=True) for t in args]
    return (op, *(sorted(terms) if op == "eq" else terms))


def _implies(derived, claimed):
    atoms = sorted({_key(a) for p in (derived, claimed) for a in _atoms(p)})
    if len(atoms) > 8:
        raise _Objection("G2: predicate exceeds verification bound")

    def evaluate(p, values):
        if isinstance(p, bool):
            return p
        if "and" in p:
            return all(evaluate(x, values) for x in p["and"])
        if "or" in p:
            return any(evaluate(x, values) for x in p["or"])
        return values[_key(p)]

    for bits in itertools.product((False, True), repeat=len(atoms)):
        values = dict(zip(atoms, bits))
        if evaluate(derived, values) and not evaluate(claimed, values):
            return False
    return True


def _evidence(repo, ref, doc):
    with tokenize.open(Path(repo) / ref.file) as stream:
        lines = stream.read().splitlines()
    fn = ref.node
    executable = set()
    for stmt in fn.body:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            continue
        for node in ast.walk(stmt):
            if isinstance(node, (ast.expr, ast.stmt)):
                executable.add(node.lineno)
    cited = set()
    error = "G1: evidence must cite executable check statement(s) inside the helper body"
    for quote in doc.get("evidence") or ():
        matches = {n for n in executable if " ".join(lines[n-1].split()) == " ".join(quote.split())}
        if not matches:
            raise _Objection(error)
        cited.update(matches)
    for span in doc.get("evidence_spans") or ():
        if (not isinstance(span, (list, tuple)) or len(span) != 2 or
                any(type(x) is not int for x in span) or not fn.body[0].lineno <= span[0] <= span[1] <= fn.end_lineno):
            raise _Objection(error)
        matches = {n for n in executable if span[0] <= n <= span[1]}
        if not matches:
            raise _Objection(error)
        cited.update(matches)
    if not cited:
        raise _Objection(error)
    return cited


def checked_when(index, when):
    from .adapters.provenance import ConfigIndex
    cfg = getattr(index, "_config_index", None)
    if cfg is None:
        cfg = index._config_index = ConfigIndex(index)
    for name, _ in when_atoms(when):
        cls, _, leaf = name.rpartition(".")
        if not cfg.declared_field(cls, leaf) or not cfg.boolean(name):
            raise _Objection("G5: when-precondition may only reference verified server configuration flags")
    return cfg


class _Compiler:
    def __init__(self, index, module, owner, fn, mode, terms, cited, claimed, premises, depth=0):
        self.index, self.module, self.fn = index, module, fn
        self.ctx = index.purity.ctx_for(module, fn, owner)
        self.mode, self.terms, self.cited = mode, terms, cited
        self.claimed, self.premises, self.depth = claimed, premises, depth
        self.config = None
        self.success = []
        self.steps = 0
        mctx = index.purity.module_ctx(module)
        transparent = {("ext", "typing.final"), ("ext", "typing.override"),
                       ("ext", "typing_extensions.override"), ("builtin", "staticmethod"),
                       ("builtin", "classmethod")}
        if any(index.purity.identity(mctx, d) not in transparent for d in fn.decorator_list) or any(
            isinstance(n, (ast.Yield, ast.YieldFrom, ast.NamedExpr)) for n in ast.walk(fn)
        ):
            raise _Objection("G5: unsupported helper calling convention")

    def term(self, e):
        if isinstance(e, ast.Constant) and type(e.value) in (str, int, bool, type(None)):
            return air.const(e.value)
        if isinstance(e, ast.Name):
            return self.terms.get(e.id)
        if self.config is not None and isinstance(e, ast.Attribute):
            name = self.config.field_name(self.ctx, e, set(self.terms))
            if name and self.config.boolean(name):
                return air.config(name)
        if isinstance(e, ast.Attribute) and isinstance(e.value, ast.Name):
            base = self.terms.get(e.value.id)
            if base and "arg" in base:
                return {"arg_field": [base["arg"], e.attr]}
        if isinstance(e, ast.Call) and len(e.args) == 1 and not e.keywords:
            purity, operand = self.index.purity, e.args[0]
            identity = purity.identity(self.ctx, e.func)
            if identity == ("builtin", "str") and purity.etype(self.ctx, operand) == ("val", "str"):
                return self.term(operand)
            if identity == ("ext", "uuid.UUID"):
                if isinstance(operand, ast.Constant) and isinstance(operand.value, str):
                    try:
                        return air.const(str(uuid.UUID(operand.value)))
                    except ValueError:
                        return None
                if (isinstance(operand, ast.Call) and len(operand.args) == 1 and not operand.keywords
                        and purity.identity(self.ctx, operand.func) == ("builtin", "str")
                        and purity.etype(self.ctx, operand.args[0]) == ("val", "uuid.UUID")):
                    return self.term(operand.args[0])
        return None

    def condition(self, e, truth, aliases):
        if isinstance(e, ast.Name) and e.id in aliases:
            return aliases[e.id][not truth]
        if isinstance(e, ast.Constant):
            return bool(e.value) == truth
        if isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.Not):
            return self.condition(e.operand, not truth, aliases)
        if isinstance(e, ast.BoolOp):
            combine = air.and_ if isinstance(e.op, ast.And) == truth else air.or_
            return combine(*(self.condition(v, truth, aliases) for v in e.values))
        if (self.config is not None and isinstance(e, ast.Compare) and len(e.ops) == 1
                and isinstance(e.ops[0], (ast.Is, ast.IsNot, ast.Eq, ast.NotEq))):
            for operand, literal in ((e.left, e.comparators[0]), (e.comparators[0], e.left)):
                if isinstance(literal, ast.Constant) and type(literal.value) is bool:
                    polarity = literal.value == (truth != isinstance(e.ops[0], (ast.IsNot, ast.NotEq)))
                    if isinstance(operand, ast.Name) and operand.id in aliases:
                        definitions = self.ctx.bindings.get(operand.id, ())
                        if len(definitions) == 1 and definitions[0][0] == "assign":
                            assigned = definitions[0][1][0]
                            if air.is_config_term(self.term(assigned)):
                                return aliases[operand.id][not polarity]
                    term = self.term(operand)
                    if air.is_config_term(term):
                        return air.eq(term, air.const(polarity))
        if isinstance(e, ast.Compare) and len(e.ops) == 1 and (
                (truth and isinstance(e.ops[0], ast.Eq)) or (not truth and isinstance(e.ops[0], ast.NotEq))):
            left, right = e.left, e.comparators[0]
            # Erase only matching conversions of statically canonical operands. str
            # and UUID are not injective over arbitrary Python values.
            if isinstance(left, ast.Call) and isinstance(right, ast.Call):
                purity = self.index.purity
                wrapper = purity.identity(self.ctx, left.func)
                if (wrapper == purity.identity(self.ctx, right.func) and
                    wrapper == ("builtin", "str") and
                    all(len(c.args) == 1 and not c.keywords for c in (left, right))):
                    operands = [c.args[0] for c in (left, right)]
                    types = [purity.etype(self.ctx, x) for x in operands]
                    if types[0] == types[1] and types[0] in (("val", "str"), ("val", "int"), ("val", "uuid.UUID")):
                        left, right = operands
            a, b = self.term(left), self.term(right)
            return air.eq(a, b) if a and b and a != b else True
        if isinstance(e, (ast.Await, ast.Call)):
            return self.call(e, "bool") if truth else True
        term = self.term(e)
        if air.is_config_term(term):
            return air.eq(term, air.const(truth))
        if truth and term and "const" not in term:
            return air.eq(term, air.const(True))
        return True

    def call(self, expr, mode):
        call = expr.value if isinstance(expr, ast.Await) else expr
        if not isinstance(call, ast.Call):
            return True
        purity = self.index.purity
        targets = purity.dispatch_targets(self.ctx, call)
        members = [a for a in _atoms(self.claimed) if "member" in a]
        actuals = [self.term(x) for x in call.args]
        if targets:
            if self.depth or len(targets) != 1:
                raise _Objection("G5: unresolved or recursive delegation")
            module, fn, owner = targets[0]
            args = [*fn.args.posonlyargs, *fn.args.args]
            if owner:
                decorators = {purity.identity(purity.module_ctx(module), d) for d in fn.decorator_list}
                if ("builtin", "staticmethod") not in decorators:
                    if purity.receiver_is_class_object(self.ctx, call) and ("builtin", "classmethod") not in decorators:
                        raise _Objection("G5: unsupported unbound method delegation")
                    args = args[1:]
            if (isinstance(expr, ast.Await) != isinstance(fn, ast.AsyncFunctionDef) or
                    fn.args.vararg or fn.args.kwarg or len(actuals) > len(args)):
                raise _Objection("G5: unsupported delegation convention")
            bound = dict(zip((a.arg for a in args), actuals))
            for kw in call.keywords:
                if kw.arg is None or kw.arg in bound:
                    raise _Objection("G5: ambiguous delegation arguments")
                bound[kw.arg] = self.term(kw.value)
            try:
                child = _Compiler(self.index, module, owner, fn, mode, bound, None,
                                  self.claimed, self.premises, self.depth + 1)
                derived = child.compile()
                if not members or any("member" in a for a in _atoms(derived)):
                    return derived
                # A visible implementation must depend on both operands on
                # every successful path before we can attribute relation meaning.
                matches = [a for a in members if a["member"][1:] == actuals]
                if len(matches) != 1 or len(actuals) != 2:
                    raise _Objection("G6: delegated arguments do not match the relation")
                for term in actuals:
                    witnesses = [atom for atom in _atoms(derived) if term in atom.get("eq", [])]
                    if not _implies(derived, air.or_(*witnesses)):
                        raise _Objection("G6: delegated check can bypass a relation operand")
                symbol = ".".join(x for x in (module, owner, fn.name) if x)
                self.relation(matches[0], symbol, fn)
                return matches[0]
            except _Objection as exc:
                if members:
                    raise _Objection(f"G6: delegated check is not enforced ({exc})") from exc
                raise
        if not members:
            return True
        if mode == "raises":
            raise _Objection("G6: an ignored opaque call has no verified failure edge")
        ident = purity.identity(self.ctx, call.func)
        if ident and ident[0] != "ext":
            raise _Objection("G6: callee is not an authorization service")
        if not ident and isinstance(call.func, ast.Attribute) and self.index.methods_by_name.get(call.func.attr):
            raise _Objection("G6: unresolved dispatch to a visible repository method")
        if not ident and not (isinstance(call.func, ast.Attribute) and
                              isinstance(call.func.value, ast.Name) and call.func.value.id in self.terms):
            raise _Objection("G6: unresolved authorization predicate")
        if call.keywords or len(actuals) != 2 or None in actuals:
            raise _Objection("G6: service operands do not establish subject and object")
        matches = [a for a in members if a["member"][1:] == actuals]
        if len(matches) != 1:
            raise _Objection("G6: service operands do not establish the claimed relation")
        symbol = ident[1] if ident else self.module + "." + ast.unparse(call.func)
        self.relation(matches[0], symbol, call.func)
        return matches[0]

    def relation(self, atom, symbol, node):
        rel = atom["member"][0]
        digest = hashlib.sha256(ast.dump(node).encode()).hexdigest()
        binding = symbol + "#" + digest
        key = "relation-meaning:" + rel
        if self.premises.setdefault(key, binding) != binding:
            raise _Objection("G6: inconsistent service binding for relation")

    def compile(self):
        live = self.block(self.fn.body, [(True, {})])
        if self.mode == "raises":
            for facts, _ in live:
                self.finish(facts, self.fn.end_lineno)
        if not self.success:
            raise _Objection("G5: no successful checked exit")
        return air.or_(*self.success)

    def finish(self, facts, line):
        if facts is True:
            reason = "early truthy return" if self.mode == "bool" else "early return"
            raise _Objection(f"G5: {reason} at line {line} bypasses the cited check")
        if facts is not False:
            self.success.append(facts)

    def block(self, stmts, paths):
        for stmt in stmts:
            live = []
            for fact, aliases in paths:
                self.steps += 1
                if self.steps > 512:
                    raise _Objection("G5: control flow exceeds verification bound")
                expr = getattr(stmt, "test", getattr(stmt, "value", None))
                cited = self.cited is None or stmt.lineno in self.cited or (
                    expr is not None and any(getattr(n, "lineno", None) in self.cited for n in ast.walk(expr)))
                # A later unknown call could invalidate a previously observed field
                # or local boolean alias. No heap frame contract is available here.
                if not isinstance(stmt, ast.Raise) and expr is not None and (fact is not True or aliases) and any(
                        isinstance(n, ast.Call) for n in ast.walk(expr)):
                    raise _Objection(f"G5: call at line {stmt.lineno} may invalidate the cited check")
                if isinstance(stmt, ast.If):
                    for truth, arm in ((True, stmt.body), (False, stmt.orelse)):
                        edge = self.condition(stmt.test, truth, aliases) if cited else True
                        if not cited and self.config is not None and not any(
                                isinstance(n, (ast.Call, ast.Await)) for n in ast.walk(stmt.test)):
                            candidate = self.condition(stmt.test, truth, aliases)
                            if all("eq" in a and any(air.is_config_term(t) for t in a["eq"])
                                   for a in _atoms(candidate)) and air.config_flags_in_pred(candidate):
                                edge = candidate
                        path = air.and_(fact, edge)
                        if path is not False:
                            live.extend(self.block(arm, [(path, aliases)]))
                    continue
                if isinstance(stmt, ast.Raise):
                    continue
                if isinstance(stmt, ast.Return):
                    if self.mode == "bool":
                        if stmt.value is None or isinstance(stmt.value, ast.Constant) and not stmt.value.value:
                            continue
                        if isinstance(stmt.value, ast.Constant) and fact is True and len(self.fn.body) == 1:
                            raise _Objection(f"G5: unconditional truthy return at line {stmt.lineno} establishes no check")
                        if cited:
                            fact = air.and_(fact, self.condition(stmt.value, True, aliases))
                    self.finish(fact, stmt.lineno)
                    continue
                if isinstance(stmt, ast.Assert):
                    if cited:
                        fact = air.and_(fact, self.condition(stmt.test, True, aliases))
                elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                    name = stmt.targets[0].id
                    if name in self.terms or name in aliases:
                        raise _Objection("G5: reassignment invalidates the cited check")
                    aliases = dict(aliases)
                    aliases[name] = tuple(self.condition(stmt.value, truth, aliases) for truth in (True, False))
                elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, (ast.Await, ast.Call)):
                    if not cited:
                        raise _Objection(f"G5: failing branch at line {stmt.lineno} does not raise or return")
                    guard = self.call(stmt.value, "raises")
                    if guard is True:
                        raise _Objection(f"G5: failing branch at line {stmt.lineno} does not raise or return")
                    fact = air.and_(fact, guard)
                elif isinstance(stmt, ast.Try):
                    if stmt.finalbody:
                        raise _Objection(f"G5: finally can replace an exit at line {stmt.lineno}")
                    normal = self.block(stmt.body, [(fact, aliases)])
                    live.extend(self.block(stmt.orelse, normal))
                    for handler in stmt.handlers:
                        if handler.name in self.terms or handler.name in aliases:
                            raise _Objection("G5: exception handler rebinds a guard operand")
                        caught = self.block(handler.body, [(True, {})])
                        if caught and not normal and self.mode == "raises":
                            raise _Objection(f"G5: exception handler at line {handler.lineno} can swallow check failure and return normally")
                        live.extend(caught)
                    continue
                elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                    if any(item.optional_vars is not None for item in stmt.items):
                        raise _Objection("G5: unsupported context manager binding")
                    # __exit__ may suppress a failed check or change the object.
                    self.block(stmt.body, [(True, {})])
                    live.append((True, {}))
                    continue
                elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
                    # Inspect returns inside the loop, allowing zero iterations.
                    # Forget loop-carried facts and aliases at the next iteration.
                    if isinstance(stmt, (ast.For, ast.AsyncFor)) and any(
                            isinstance(n, ast.Name) and n.id in self.terms for n in ast.walk(stmt.target)):
                        raise _Objection("G5: loop rebinds a helper argument")
                    self.block(stmt.body, [(True, {})])
                    live.extend(self.block(stmt.orelse, [(True, {})]))
                    continue
                elif not (isinstance(stmt, ast.Pass) or isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)):
                    raise _Objection(f"G5: unsupported control flow at line {stmt.lineno}")
                live.append((fact, aliases))
            paths = live
        return paths


def verify_helper_guard(repo, index, ref, doc):
    checks, premises = {}, {}
    try:
        if isinstance(doc, GuardSummary):
            doc = doc.certificate or {}
        cited = _evidence(repo, ref, doc)
        checks["G1"] = "pass"
        args = doc["args"]
        claimed = _predicate(doc["guard"], args)
        if isinstance(claimed, bool):
            raise _Objection("G2: constant claim establishes no authorization check")
        module, fn, owner = ref.module, ref.node, ref.owner_class
        targets = [(module, fn, owner)]
        if owner:
            overrides = index.purity._method_defs_all(module + "." + owner, fn.name)
            if not overrides:
                raise _Objection("G5: unresolved method hierarchy")
            targets.extend(t for t in overrides if t[1] is not fn)
        for mod, target, cls in targets:
            if type(target) is not type(fn):
                raise _Objection("G5: override changes helper calling convention")
            params = [*target.args.posonlyargs, *target.args.args]
            static = any(isinstance(d, ast.Name) and d.id == "staticmethod" for d in target.decorator_list)
            if cls and not static:
                params = params[1:]
            if args != [p.arg for p in [*params, *target.args.kwonlyargs]] or doc["mode"] not in ("bool", "raises"):
                raise _Objection("G2: unbindable helper signature or mode")
            compiler = _Compiler(index, mod, cls, target, doc["mode"], {a: {"arg": a} for a in args},
                                 cited if target is fn else None, claimed, premises)
            when = doc.get("when")
            goal = claimed
            if when is not None:
                try:
                    compiler.config = checked_when(index, when)
                except ValueError as exc:
                    raise _Objection(str(exc)) from exc
                goal = air.or_(claimed, *(air.eq(air.config(n), air.const(v != "true"))
                                          for n, v in when_atoms(when)))
            derived = compiler.compile()
            if when is not None and not _implies(derived, goal):
                raise _Objection("G5: a normal return under the configuration precondition bypasses the check")
            if not _implies(derived, goal):
                raise _Objection(f"G2: cited code establishes {derived}, which does not imply claimed {claimed}")
        for atom in _atoms(claimed):
            if "member" in atom and "relation-meaning:" + atom["member"][0] not in premises:
                raise _Objection("G6: no grounded relation meaning")
        if owner:
            purity = index.purity
            _, cls_node = purity.class_defs[module + "." + owner]
            mctx = purity.module_ctx(module)
            if not any(purity.identity(mctx, d) == ("ext", "typing.final")
                       for d in [*fn.decorator_list, *cls_node.decorator_list]):
                premises["method-dispatch:" + module + "." + owner] = (
                    "runtime receiver uses a checked repository implementation of " + fn.name)
        checks.update(G2="pass", G5="pass", G6="pass")
        return GuardVerification("RESIDUAL" if premises else "VERIFIED", claimed, (), premises, checks)
    except (ValueError, TypeError, KeyError, OSError, RecursionError) as exc:
        reason = str(exc)
        checks[reason.split(":")[0] if isinstance(exc, _Objection) else "G2"] = "fail"
        return GuardVerification("REFUTED", None, (reason,), {}, checks)
