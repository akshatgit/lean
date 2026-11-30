"""Bridge to the verified Lean checker (core/, binary `keyhole-core`).

Python never decides safety. It sends AIR effects + policy as JSON and reads
back verdicts that come from `Keyhole.check`, which is proven sound in Lean.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from . import air
from .air import Endpoint
from .policy import Policy

RANK = {"no_effects": 0, "safe": 0, "no_effects_assumed": 1, "safe_assumed": 1, "unknown": 2,
        "possible_violation": 3, "violation": 4}


def core_binary() -> str:
    env = os.environ.get("KEYHOLE_CORE")
    if env:
        return env
    local = Path(__file__).resolve().parent.parent / "core" / ".lake" / "build" / "bin" / "keyhole-core"
    if local.exists():
        return str(local)
    found = shutil.which("keyhole-core")
    if found:
        return found
    raise SystemExit("keyhole-core not found: build it with `cd core && lake build`, "
                     "or set KEYHOLE_CORE")


@dataclass
class ConfigFlip:
    flag: str
    safe_value: str
    unsafe_value: str
    observed_value: str | None = None
    witness: dict | None = None


@dataclass
class EffectResult:
    effect: object
    verdict: str              # safe | safe_assumed | violation | possible_violation | unknown
    witness: dict | None = None
    why: str | None = None
    blocking_calls: list[str] = field(default_factory=list)

    config_flips: list[ConfigFlip] = field(default_factory=list)


@dataclass
class EndpointResult:
    endpoint: Endpoint
    effects: list = field(default_factory=list)
    assumptions: list = field(default_factory=list)   # human-readable, one per provenance id
    # Assumption provenance set: id -> reason.  The union of everything the adapter
    # assumed while extracting this endpoint and every unconfirmed policy it was checked
    # against.  A clean green verdict requires this to be empty.
    provenance: dict = field(default_factory=dict)
    verdict: str = "safe"
    world: dict[str, str] = field(default_factory=dict)
    authz_status: str = "no_modeled_effects"
    coverage_status: str = "complete"
    effect_opaque_count: int = 0


CONFIG_ASSUMPTION = ("{key} is server configuration (a settings field), assumed operator-controlled "
                     "and not request input; the policy allows {res}.{kind} rows keyed by it (config_keyed)")


def _config_keyed_rules(endpoints: list, policy: Policy) -> list:
    """The policy rules sent to Lean.  A config_keyed (resource, kind) also allows every
    row pinned to a configuration value that some effect of that kind selects by.  The
    extension is a plain disjunct `row.F == config:K`, so Lean still decides
    rows-touched ⊆ rows-allowed; the trust is that K is not attacker-chosen."""
    rules = policy.to_json()
    if not policy.config_keyed:
        return rules
    extra: dict[tuple, list] = {}
    for ep in endpoints:
        for e in ep.effects:
            if not policy.allows_config_keyed(e.resource, e.kind):
                continue
            for atom in air.config_atoms(e.selector):
                atoms = extra.setdefault((e.resource, e.kind), [])
                if atom not in atoms:
                    atoms.append(atom)
    for rule in rules:
        atoms = extra.pop((rule["resource"], rule["kind"]), None)
        if atoms:
            rule["allow"] = air.or_(rule["allow"], *atoms)
    for (res, kind), atoms in extra.items():
        rules.append({"resource": res, "kind": kind, "allow": air.or_(*atoms)})
    return rules


def effect_flags(effect):
    return air.config_flags_in_pred([effect.selector, effect.guards, [f.to_json() for f in effect.facts]])


def resolve_world(world, names):
    normalized = {}
    for key, value in (world or {}).items():
        key = key.removeprefix(air.CONFIG_PREFIX)
        normalized[key] = air.const(value)["const"]
    resolved = {}
    for key, value in normalized.items():
        if key in names:
            resolved[key] = value
        else:
            matches = [n for n in names if n.endswith("." + key)]
            if len(matches) == 1 and matches[0] not in normalized:
                resolved[matches[0]] = value
    return resolved


def check_endpoints(endpoints: list, policy: Policy, *, world: dict[str, str] | None = None) -> list:
    effects_json = []
    flags = {(i, j): effect_flags(e) for i, ep in enumerate(endpoints) for j, e in enumerate(ep.effects)}
    observed = resolve_world(world, {name for refs in flags.values() for name in refs})
    worlds, probes = {}, {}
    for i, ep in enumerate(endpoints):
        for j, e in enumerate(ep.effects):
            refs = flags[i, j]
            pins = worlds[i, j] = {name: observed[name] for name in refs if name in observed}
            entry = {"id": f"{i}:{j}", "kind": e.kind, "resource": e.resource, "world": pins,
                     "selector": air.to_lean_pred(e.selector), "guards": air.to_lean_pred(e.guards),
                     "facts": air.to_lean_pred([f.to_json() for f in e.facts])}
            effects_json.append(entry)
            probes[i, j] = sorted(n for n, vals in refs.items() if vals or pins.get(n) in ("true", "false"))[:16]
            for name in probes[i, j]:
                for value in ("true", "false"):
                    effects_json.append({**entry, "id": f"flip:{i}:{j}:{name}:{value}",
                                         "world": {**pins, name: value}})
    verdicts = {}
    if effects_json:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump({"policy": air.to_lean_pred(_config_keyed_rules(endpoints, policy)), "effects": effects_json}, f)
            path = f.name
        try:
            out = subprocess.run([core_binary(), path], capture_output=True, text=True, check=True)
        except subprocess.CalledProcessError as ex:
            raise SystemExit(f"keyhole-core failed: {ex.stderr.strip()}")
        finally:
            os.unlink(path)
        verdicts = {r["id"]: r for r in json.loads(out.stdout)["results"]}

    results = []
    for i, ep in enumerate(endpoints):
        res = EndpointResult(ep)
        res.world.update((k, v) for k, v, _ in ep.world_pruned)
        res.provenance = dict(ep.assumptions)
        for e in ep.effects:
            if e.assumed_from and not ep.assumptions:
                # Defensive: an effect labelled by a path that recorded no id.
                res.provenance[f"assumed:{e.assumed_from}"] = (
                    f"trusted helper/summary for {e.assumed_from} (not reviewed)")
            if not policy.is_confirmed(e.resource):
                res.provenance[f"policy-unconfirmed:{e.resource}"] = (
                    f"policy for {e.resource} is inferred, not confirmed")
        # Assumptions that SUPPRESSED code (a call declared irrelevant) may have removed
        # a denial, so a counterexample past them is only a lead.  Assumptions that add
        # a guard or an identity fact can only make a counterexample harder to find; a
        # violation that survives them needs no demotion.
        suppressions = sorted(key for key in res.provenance
                              if key.startswith(("ignore:", "declared-free:", "assume:")))
        profile_assumptions = [key for key in res.provenance
                               if key.startswith(("binding:", "type:pyright", "stub-drafted:"))]
        suppressions.extend(profile_assumptions)
        for j, e in enumerate(ep.effects):
            r = verdicts[f"{i}:{j}"]
            verdict = r["verdict"]
            pins = worlds[i, j]
            res.world.update(pins)
            if verdict == "safe" and pins:
                verdict = "safe_assumed"
                for name, value in pins.items():
                    res.provenance[f"config-world:{name}={value}"] = f"deployment pins {name} to {value}"
            flips = []
            for name in probes[i, j]:
                results_by_value = {v: verdicts[f"flip:{i}:{j}:{name}:{v}"] for v in ("true", "false")}
                for safe, unsafe in (("true", "false"), ("false", "true")):
                    bad = results_by_value[unsafe]
                    if results_by_value[safe]["verdict"] == "safe" and bad["verdict"] == "violation":
                        flips.append(ConfigFlip(name, safe, unsafe, pins.get(name), bad.get("witness")))
                        if pins.get(name) == unsafe:
                            res.provenance[f"config-misconfigured:{name}={unsafe}"] = (
                                f"deployment pins {name} to {unsafe}, policy requires {safe} for this effect")
            config_keys = sorted({atom["eq"][1]["param"] for atom in air.config_atoms(e.selector)})
            if config_keys and policy.allows_config_keyed(e.resource, e.kind):
                for key in config_keys:
                    res.provenance[f"config-keyed:{key[len(air.CONFIG_PREFIX):]}"] = CONFIG_ASSUMPTION.format(
                        key=key, res=e.resource, kind=e.kind)
                if verdict == "safe":
                    verdict = "safe_assumed"
            if verdict == "safe" and ("generated_by" in policy.metadata or profile_assumptions or e.uses_assumed_guard or
                                      (e.assumed_from and e.assumed_from.startswith("helper-guard:"))):
                verdict = "safe_assumed"
            blockers = []
            if verdict == "violation":
                blockers = sorted({
                    o.call for o in ep.opaque
                    if o.may_block and o.line <= e.line
                })
                blockers.extend(
                    f"unmodelled check at line {check.line}: {check.expression}"
                    for check in ep.unmodeled_checks
                    if check.line <= e.line
                )
                # A hard VIOLATION is only reportable against a confirmed policy. An
                # inferred/auto-generated policy may itself be wrong, so an unconfirmed
                # policy demotes the counterexample to a lead, never a finding.
                if not policy.is_confirmed(e.resource):
                    blockers.append(f"policy for {e.resource} is not confirmed")
                # Likewise a counterexample over a model from which a call was removed
                # by declaration is a lead, not a finding.
                blockers.extend(f"rests on assumption {key}" for key in suppressions)
                # A witness assigns the configuration value freely; the operator picks
                # it, not the attacker.
                blockers.extend(f"selector keyed by server configuration {key}" for key in config_keys)
                blockers = sorted(set(blockers))
                if blockers:
                    verdict = "possible_violation"
            weak = sorted(k for k in ep.auth_blockers if k.startswith("auth-boundary-weak:"))
            if weak and verdict in {"safe", "safe_assumed"}:
                verdict = "possible_violation"
                blockers.extend(weak)
            res.effects.append(EffectResult(
                e, verdict, r.get("witness"), r.get("why"), blockers, flips
            ))
            if e.assumed_from:
                res.assumptions.append(f"trusted helper/summary for {e.assumed_from} (not reviewed)")
        res.assumptions = sorted(set(res.assumptions) | set(res.provenance.values()))
        res.effect_opaque_count = sum(o.may_have_effects for o in ep.opaque)
        res.coverage_status = "partial" if res.effect_opaque_count else "complete"
        issues = [er for er in res.effects if er.verdict not in ("safe", "safe_assumed")]
        if any(er.verdict == "violation" for er in issues):
            res.authz_status = "violation"
        elif issues:
            missing = all(er.verdict == "possible_violation" and
                          (er.effect.resource, er.effect.kind) not in policy.rules for er in issues)
            res.authz_status = "missing_policy" if missing else "possible_violation"
        elif res.effects:
            res.authz_status = "proved"
        res.verdict = _aggregate(res, ep)
        results.append(res)
    return results


def _aggregate(res: EndpointResult, ep: Endpoint) -> str:
    # Only opacity that may hide a read/write makes the extracted effects incomplete.
    # Opacity that can merely hide a guard (may_block only) never blocks SAFE: losing
    # a guard widens the modeled row set, so a proof over it still covers the code.
    incomplete = any(o.may_have_effects for o in ep.opaque)
    # No modeled object access at all. If something effect-capable was left
    # unmodeled the adapter *failed* to model it -> UNKNOWN. Otherwise there is
    # genuinely nothing to check, but that is still not a proof of safety, so it
    # is reported as its own `no_effects` state and never counted as SAFE.
    # The provenance set gates every green verdict, effects or not: "nothing to check"
    # that holds only because a call was declared irrelevant is not a clean result.
    # A REVIEWED assumption (digests over claim and target still match) has the standing
    # of a confirmed policy: it is recorded and shown, but it does not make a result amber.
    unreviewed = [key for key in res.provenance if not key.startswith("reviewed:") or
                  key.removeprefix("reviewed:").startswith(("auth-boundary:", "auth-boundary-inferred:",
                                                            "config-world:"))]
    if ep.auth_blockers and not any(er.verdict == "violation" for er in res.effects):
        return "possible_violation"
    if not res.effects:
        if incomplete:
            return "unknown"
        return "no_effects_assumed" if unreviewed else "no_effects"
    worst = "safe"
    for er in res.effects:
        if RANK[er.verdict] > RANK[worst]:
            worst = er.verdict
    if incomplete and RANK[worst] < RANK["unknown"]:
        worst = "unknown"
    if worst == "safe" and unreviewed:
        worst = "safe_assumed"
    return worst


def summarize_config_invariants(results: list[EndpointResult]) -> list[dict]:
    groups = {}
    for res in results:
        for effect in res.effects:
            for flip in effect.config_flips:
                key = flip.flag, flip.safe_value, flip.unsafe_value
                group = groups.setdefault(key, dict(flag=flip.flag, required_value=flip.safe_value,
                    flip_value=flip.unsafe_value, kind="lean_flip", endpoints=set(), effect_count=0,
                    observed_value=flip.observed_value, status="unverified"))
                group["endpoints"].add(res.endpoint.key)
                group["effect_count"] += 1
    for res in results:
        for name, value, site in set(res.endpoint.world_pruned):
            flip = {"true": "false", "false": "true"}.get(value, "<changed>")
            group = groups.setdefault((name, value, flip), dict(flag=name, required_value=value,
                flip_value=flip, kind="world_pruned", endpoints=set(), effect_count=0,
                observed_value=value, status="ok"))
            group["endpoints"].add(res.endpoint.key)
            if group["kind"] == "world_pruned":
                group["effect_count"] += 1
    for group in groups.values():
        group["endpoints"] = sorted(group["endpoints"])
        group["endpoint_count"] = len(group["endpoints"])
        if group["observed_value"] is not None:
            group["status"] = "ok" if group["observed_value"] == group["required_value"] else "misconfigured"
    return sorted(groups.values(), key=lambda g: (g["status"] != "misconfigured", -g["endpoint_count"],
                                                   -g["effect_count"], g["flag"], g["required_value"]))
