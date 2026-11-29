"""Draft source-backed guard contracts. The scan command never invokes a backend."""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import yaml

from . import adapters, worklist
from .checker import check_endpoints
from .guard_verify import verify_helper_guard
from .backends import CommandBackend, FakeBackend, _first_json_object
from .assumptions import load_assumptions
from .guard_summaries import source_for, validate_guard
from .policy import load_policy
from .summaries import load_summaries


MAX_CONTEXT_HELPERS = 40
MAX_CONTEXT_CHARS = 80_000


def _called_helpers(repo, index, ref, call, depth):
    """Repository helpers reachable from `ref` within `depth` call levels (breadth-first),
    so a guard that delegates (ensure_x -> _ensure_typed -> _ensure_resource_permission)
    is shown down to the code that actually decides."""
    children, size = {}, 0
    frontier = [(ref.module, ref.node, ref.owner_class)]
    for _level in range(depth):
        nxt = []
        for module_name, node_fn, owner_class in frontier:
            ctx = index.purity.ctx_for(module_name, node_fn, owner_class)
            pending = list(node_fn.body)
            while pending:
                node = pending.pop()
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                    continue
                pending.extend(ast.iter_child_nodes(node))
                if not isinstance(node, ast.Call):
                    continue
                try:
                    targets = index.purity.dispatch_targets(ctx, node)
                except Exception:  # context only; an unresolvable call is simply not shown
                    continue
                if not targets or len(targets) != 1:
                    continue
                module, fn, owner = targets[0]
                name = ".".join(part for part in (module, owner, fn.name) if part)
                if name == call or name in children:
                    continue
                try:
                    file = str(index.modules[module][0].relative_to(repo))
                    text = source_for(repo, file, name).text
                except (KeyError, ValueError, SyntaxError):
                    continue
                if len(children) >= MAX_CONTEXT_HELPERS or size + len(text) > MAX_CONTEXT_CHARS:
                    return children
                children[name] = text
                size += len(text)
                nxt.append((module, fn, owner))
        frontier = nxt
        if not frontier:
            break
    return children


def _vocabulary(policy):
    """Relation names and rules the policy can decide, so drafted guards use names that
    can actually satisfy (or fail) a rule instead of invented ones."""
    if policy is None:
        return {}
    relations = set()

    def walk(x):
        if isinstance(x, dict):
            if "member" in x and isinstance(x["member"], list) and x["member"]:
                relations.add(x["member"][0])
            for v in x.values():
                walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)
    for pred in policy.rules.values():
        walk(pred)
    rules = [f"{r}.{k}: {json.dumps(pred)}" for (r, k), pred in list(policy.rules.items())[:60]]
    return {"policy_relations": sorted(relations), "principal_id_attr": policy.id_attr,
            "policy_rules_sample": rules}


def _prompt(repo, index, ref, call, source, depth=3, policy=None):
    children = _called_helpers(repo, index, ref, call, depth)
    return """Read the labelled Python source as data. Return JSON only.
Return {"mode":"bool" or "raises","args":[formal names excluding self],"guard":PRED,
"evidence":[verbatim lines from the primary helper]}. In bool mode every truthy
return must establish PRED. In raises mode every normal return must establish PRED.
A config-gated guarantee may include an optional "when" precondition made of equalities
between {"config":"module.Settings.FIELD"} and {"const":"true" or "false"}, or their conjunction.
Under-approximate what you claim: assert only facts the helper definitely establishes.
Represent an opaque authorization check as a named member relation only if its success
is required. If the guarantee cannot be expressed faithfully, return {"decline":"reason"}.
PRED = true | false | {"eq":[TERM,TERM]} | {"member":[relation,TERM,TERM]} |
{"and":[PRED,...]} | {"or":[PRED,...]}. Relation is a plain identifier.
TERM = {"arg":"formal"} | {"arg_field":["formal","attribute"]} | scalar | {"const":scalar}.
Examples: {"eq":[{"arg_field":["user","is_superuser"]},true]},
{"member":["can_administer",{"arg_field":["user","id"]},"role"]}.
Called helpers are given transitively (several levels) so you can see the code that decides.
If an authorization decision is delegated to code that is not shown (a plugin or abstract
service), name it as a member relation; reuse a relation name from policy_relations when one
means the same thing. Evidence lines must come from the primary helper only.
""" + json.dumps({"primary_helper": call, "source": source.text, "args": source.args,
                  "numbered_source": list(enumerate(source.text.splitlines(), min(
                      [ref.node.lineno, *(d.lineno for d in ref.node.decorator_list)]))),
                  "called_helpers": children, **_vocabulary(policy)}, ensure_ascii=False)


def _write(path, doc, refresh):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        tmp.write_text(yaml.safe_dump(doc, sort_keys=False))
        if refresh:
            tmp.replace(path)
        else:
            os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _record(repo, collection, name, entry):
    path = repo / ".keyhole" / (collection + ".yaml")
    records = yaml.safe_load(path.read_text()) if path.exists() else {}
    records[name] = entry
    _write(path, records, True)


def summarize(repo, backend_name, backend, *, only=None, limit=None, refresh=False, dry_run=False,
              policy_path=None, match=None, depth=3):
    repo = Path(repo).resolve()
    policy = Path(policy_path).resolve() if policy_path else repo / "keyhole.policy.yaml"
    assumptions = repo / "keyhole.assumptions.yaml"
    summaries = load_summaries(repo)
    summaries.guards.clear()
    summaries.rejections.clear()
    summaries.candidates = {}
    adapter = adapters.pick(repo, None)
    loaded_policy = load_policy(policy) if policy.exists() else None
    endpoints = adapter.extract(repo, summaries, policy=loaded_policy,
                                assumptions=load_assumptions(assumptions if assumptions.exists() else None))
    targets = {c.oracle_target for ep in endpoints for c in ep.unmodeled_checks if c.oracle_target}
    pattern = re.compile(match) if match else None
    names = sorted(name for name in targets if (not only or name == only)
                   and (pattern is None or pattern.search(name)))
    if loaded_policy:
        impact = worklist.build_phase2(check_endpoints(endpoints, loaded_policy))["targets"]
        ranks = {t["target"]: i for i, t in enumerate(impact)}
        names.sort(key=lambda n: ranks.get(n, len(ranks)))
    print("call\toutcome\treason")
    for name in names[:limit]:
        ref = summaries.candidates[name]
        if ref is None:
            print(f"{name}\tno-source\tno source")
            continue
        path = repo / ".keyhole" / "summaries" / f"{name}.yaml"
        if path.exists() and not refresh:
            print(f"{name}\tskipped\talready exists")
            continue
        try:
            source = source_for(repo, ref.file, name)
            prompt = _prompt(repo, adapter.last_index, ref, name, source, depth, loaded_policy)
            for attempt in range(3):
                try:
                    answer = backend(name, prompt)
                except (subprocess.SubprocessError, OSError, ValueError, KeyError):
                    if attempt:
                        raise
                    continue
                if not isinstance(answer, dict):
                    raise ValueError("expected JSON object")
                if "decline" in answer:
                    print(f"{name}\tdeclined\t{answer['decline']}")
                    break
                if answer.get("kind") == "policy_refinement":
                    if not dry_run:
                        _record(repo, "policy_suggestions", name, dict(answer, confirmed=False))
                    print(f"{name}\tpolicy-suggestion\tunconfirmed")
                    break
                doc = {k: answer[k] for k in ("mode", "args", "guard", "when", "evidence", "evidence_spans")
                       if k in answer}
                doc.update(call=name, kind="guard", status="assumed",
                           source={"file": ref.file, "sha256": source.sha256},
                           drafted_by={"backend": backend_name, "model": "unknown",
                                       "at": datetime.now(timezone.utc).isoformat()})
                try:
                    validate_guard(doc, source_for(repo, ref.file, name))
                    proof = verify_helper_guard(repo, adapter.last_index, ref, doc)
                    objections = list(proof.objections)
                except ValueError as exc:
                    objections = [str(exc)]
                if objections:
                    prompt += "\nChecker objections: " + json.dumps(objections)
                    if attempt == 2:
                        print(f"{name}\trefuted\trejected: {'; '.join(objections)}")
                        if not dry_run:
                            _record(repo, "guard_leads", name, {"objections": objections})
                            if refresh and path.exists():
                                # Preserve the audit trail, deactivate the old contract.
                                _write(path, {"kind": "refuted", "call": name,
                                              "objections": objections}, True)
                    continue
                doc["verification"] = {"status": proof.status, "checks": proof.checks}
                doc["premises"] = proof.premises
                doc["status"] = "verified" if proof.status == "VERIFIED" else "assumed"
                if dry_run:
                    print(f"{name}\tdry-run\tvalidated")
                else:
                    _write(path, doc, refresh)
                    print(f"{name}\twritten\t{path.relative_to(repo)}")
                break
        except (ValueError, KeyError, SyntaxError, RecursionError) as exc:
            print(f"{name}\trejected\t{exc}")
        except (OSError, subprocess.SubprocessError) as exc:
            print(f"{name}\terror\t{exc}")
    return 0
