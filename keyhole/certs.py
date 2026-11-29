"""Recompute hub certificates against the current repository before admission."""
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from . import discharge
from .adapters.purity import Purity
from .assumptions import AssumptionSet, closure_digest, parse_entry


@dataclass
class VerifiedCert:
    id: str
    symbol: str
    closure_symbols: list
    sha256: str
    holes: list
    status: str
    objections: list = field(default_factory=list)

    def document(self, drafted_by):
        return {"schema": 1, "id": self.id, "target": {"symbol": self.symbol}, "claim": {"effects": []},
                "closure": {"symbols": self.closure_symbols, "sha256": self.sha256},
                "holes": self.holes, "status": self.status, "objections": self.objections,
                "drafted_by": drafted_by}


def proof_context(purity):
    # Keep policy declarations, assumed types, other certificates and their memoized
    # results outside the proof. The read-only source index is shared.
    from copy import copy
    index = copy(purity.index)
    index.assumptions = None
    proof = index.purity = Purity(index, purity.models)
    if hasattr(index, "registry"):
        index.registry = copy(index.registry)
        index.registry.purity = proof
        index.registry.index = index
        index.registry._member_scopes = {}
    proof.stubs = {name: row for name, row in proof.stubs.items() if row["provenance"] != "drafted"}
    proof.stub_classes = {name if row["kind"] == "class" else name.rpartition(".")[0]
                          for name, row in proof.stubs.items() if row["kind"] in {"class", "method"}}
    return proof


def verify_certificate(purity, cert_data, *, registry=None, db_stack_symbols=()):
    proof = proof_context(purity)
    if registry is getattr(purity.index, "registry", None):
        registry = getattr(proof.index, "registry", None)
    return _verify(proof, cert_data, registry, db_stack_symbols)


def _verify(p, data, registry, db_stack_symbols):
    data = data if isinstance(data, dict) else {}
    target = data.get("target")
    symbol = target.get("symbol") if isinstance(target, dict) else None
    if not isinstance(symbol, str):
        symbol = ""
    def refused():
        return VerifiedCert(data.get("id", ""), symbol, [], "", [], "REFUSED",
                            ["bound service locator cannot be certified effect-free"])

    registry = registry or getattr(p.index, "registry", None)
    if registry and registry.is_bound_dispatch(symbol):
        return refused()
    closure, live = p.symbol_holes(symbol)
    if registry and any(registry.is_bound_dispatch(name) for name in closure):
        return refused()
    digest = closure_digest(p, symbol, closure)
    objections = discharge.run_refuters(p, symbol, closure, db_stack_symbols=db_stack_symbols)
    if not closure:
        objections.append("missing or ambiguous certificate root")
    p.db_stack_symbols = set(db_stack_symbols)
    cert = VerifiedCert(data.get("id", ""), symbol, closure, digest, [], "VERIFIED", objections)
    if data.get("schema") != 1 or data.get("claim") != {"effects": []} or not isinstance(cert.id, str) or not cert.id:
        objections.append("invalid certificate header or claim")
    saved = data.get("closure")
    stale = not isinstance(saved, dict) or saved.get("sha256") != digest
    proposals = {}
    entries = data.get("holes", [])
    if not isinstance(entries, list):
        objections.append("holes must be a list")
        entries = []
    for row in entries:
        if not isinstance(row, dict) or not all(isinstance(row.get(k), str) for k in ("site", "kind")):
            objections.append("invalid hole proposal")
            continue
        proposal = row.get("discharge")
        if proposal is None:
            continue
        key = (row["site"], row["kind"], row["expr"]) if isinstance(row.get("expr"), str) else (row["site"], row["kind"])
        if key in proposals:
            objections.append(f"duplicate proposal at {key[0]}")
        proposals[key] = proposal
    evidence = _HubEvidence(p, symbol, live, proposals, registry, objections)
    for hole in live:
        proposal = proposals.get((hole.site, hole.kind, hole.expr))
        if proposal is None:
            proposal = proposals.get((hole.site, hole.kind))
        state, reason = evidence.evaluate(hole)
        row = dict(hole.packet(), state=state, reason=reason)
        if proposal is not None:
            row["discharge"] = proposal
        cert.holes.append(row)
        if state == "REFUTED":
            objections.append(f"{hole.site} {reason}")
        elif state == "RESIDUAL":
            cert.status = state
    if objections:
        cert.status = "REFUTED"
    if stale:
        cert.status = "STALE"
    return cert


class _HubEvidence:
    """Dependencies are other live obligations in this proof, never YAML verdicts."""
    def __init__(self, purity, symbol, holes, proposals, registry, objections):
        self.purity = purity
        self.symbol = symbol
        self.holes = set(holes)
        self.proposals = proposals
        self.registry = registry
        self.refuted = bool(objections)
        self.active = set()
        self.results = {}

    def evaluate(self, hole):
        if hole in self.results:
            return self.results[hole]
        if hole not in self.holes or hole in self.active:
            return "REFUTED", "unproven or circular discharge dependency"
        proposal = self.proposals.get((hole.site, hole.kind, hole.expr))
        if proposal is None:
            proposal = self.proposals.get((hole.site, hole.kind))
        if hole.kind == "db_kernel":
            return "REFUTED", "database kernel"
        if proposal is None:
            return "RESIDUAL", "missing discharge"
        self.active.add(hole)
        try:
            result = discharge.check(self.purity, hole, proposal, registry=self.registry, hub_context=self)
        finally:
            self.active.remove(hole)
        self.results[hole] = result
        return result

    def logging_members(self):
        if self.refuted or not self.purity.is_logging_hub(self.symbol):
            return "REFUTED", "logger dispatch requires the complete unrefuted logging hub"
        for hole in sorted(self.holes, key=lambda h: (h.site, h.kind)):
            if hole.kind == "dynamic_attr_call":
                ctx, node = discharge._site(self.purity, hole)
                if self.purity.etype(ctx, node.func.args[0]) == ("logger",):
                    prop = self.proposals.get((hole.site, hole.kind, hole.expr)) or self.proposals.get((hole.site, hole.kind))
                    if prop == {"use": "all_members_free"}:
                        continue
            state, reason = self.evaluate(hole)
            if state != "VERIFIED":
                return state, f"logging member at {hole.site}: {reason}"
        return "VERIFIED", "all logging hub members checked"


def compile_residual_assumptions(verified_certs):
    entries = []
    for cert in verified_certs:
        if cert.status == "RESIDUAL":
            entries.append({"id": cert.id, "target": {"symbol": cert.symbol}, "claim": {"effects": []},
                            "fingerprint": {"kind": "repo-ast-closure", "sha256": cert.sha256},
                            "drafted_by": {"tool": "keyhole certify"}})
    return {"schema": 1, "assumptions": entries}


def admit(index, directory, db_stack_symbols):
    paths = sorted(Path(directory).glob("H-*.yaml")) if directory is not False else []
    entries = list(index.assumptions.entries) if index.assumptions else []
    ordinary = [entry for entry in entries if entry.drafted_by.get("tool") != "keyhole certify"]
    if not paths and len(entries) == len(ordinary):
        return
    p = index.purity
    proof = proof_context(p)
    certs = []
    for path in paths:
        try:
            data = yaml.safe_load(path.read_text())
        except yaml.YAMLError:
            continue
        certs.append(_verify(proof, data, proof.index.registry, db_stack_symbols))
    index.certificates = certs
    for cert in certs:
        if cert.status != "VERIFIED":
            continue
        if p.is_logging_hub(cert.symbol):
            p.certified_logging = True
        elif cert.symbol in p.class_defs:
            # Preserve ctor metaclass, class decorator and default-factory checks.
            for name in cert.closure_symbols:
                if name.rpartition(".")[0] == cert.symbol:
                    p.certified_functions.add(index.functions[name].node)
        else:
            p.certified_functions.update(index.functions[q].node for q in p.certificate_roots(cert.symbol)
                                         if q in index.functions)
    for row in compile_residual_assumptions(certs)["assumptions"]:
        if any(e.id == row["id"] or (e.symbol == row["target"]["symbol"] and e.kind == "effects")
               for e in ordinary):
            continue
        entry = parse_entry(row)
        ordinary.append(entry)
        if entry.symbol.endswith(".__init__") and entry.symbol in index.functions:
            p.residual_constructors[index.functions[entry.symbol].node] = entry.key
    index.assumptions = p.assumptions = AssumptionSet(ordinary)
    index.assumptions.resolve(p)
    p.residual_logging = next((e for e in ordinary if e.symbol and p.is_logging_hub(e.symbol)
                               and e.drafted_by.get("tool") == "keyhole certify" and e.status == "assumed"), None)
    p._free_cache.clear()
    p._ctor_cache.clear()
    p.__dict__.pop("_loggers_free_cache", None)


def draft_packets(p, packs, directory, backend, model, registry=None):
    import json
    from datetime import datetime, timezone

    existing = {}
    for path in directory.glob("H-*.yaml"):
        data = yaml.safe_load(path.read_text())
        if isinstance(data, dict) and isinstance(data.get("target"), dict):
            existing[data["target"].get("symbol")] = path
    number = 1
    results = []
    for pack in packs:
        symbol = pack["target"]
        active_registry = registry or getattr(p.index, "registry", None)
        if active_registry and active_registry.is_bound_dispatch(symbol):
            continue
        path = existing.get(symbol)
        if path is None:
            while (directory / f"H-{number:04d}.yaml").exists():
                number += 1
            path = directory / f"H-{number:04d}.yaml"
        data = {"schema": 1, "id": path.stem, "claim": {"effects": []}, "target": {"symbol": symbol},
                "closure": {"sha256": closure_digest(p, symbol, pack["closure_symbols"])}}
        dischargeable_kinds = {
            "callable_attribute", "dynamic_attr_call", "decorated_call",
            "dynamic_import", "annotation_eval", "branch_on_binding",
        }
        objections = []
        for _ in range(3):
            prompt = json.dumps({
                "task": ("Return JSON {\"holes\": [...]} with discharges ONLY for holes whose kind is in "
                         "discharge_menu (callable_attribute, dynamic_attr_call, decorated_call, "
                         "dynamic_import, annotation_eval, branch_on_binding). Do NOT include entries "
                         "for other, untyped_receiver, or external_symbol holes (they stay RESIDUAL)."),
                "packet": pack,
                "objections": objections,
            })
            try:
                proposal = backend(symbol, prompt)
                if isinstance(proposal, str):
                    proposal = yaml.safe_load(proposal)
                data["holes"] = proposal.get("holes", []) if isinstance(proposal, dict) else proposal
            except (ValueError, yaml.YAMLError) as exc:
                objections = [str(exc)]
                data["holes"] = []
                continue
            cert = _verify(p, data, registry, getattr(registry, "db_stack_symbols", ()))
            objections = cert.objections + [
                f"{r['site']} {r['reason']}" for r in cert.holes
                if r["state"] == "RESIDUAL" and r.get("kind") in dischargeable_kinds
            ]
            if not objections:
                break
        cert = _verify(p, data, registry, getattr(registry, "db_stack_symbols", ()))
        document = cert.document({"tool": "keyhole certify", "model": model,
                                  "at": datetime.now(timezone.utc).isoformat()})
        _write_yaml(path, document)
        results.append(cert)
    return results


def _write_yaml(path, document):
    from tempfile import NamedTemporaryFile
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        yaml.safe_dump(document, stream, sort_keys=False)
    Path(stream.name).replace(path)


def update_assumptions(path, certs):
    document = yaml.safe_load(path.read_text()) if path.exists() else {"schema": 1, "assumptions": []}
    touched = {c.symbol for c in certs}
    previous = document["assumptions"]
    rows = [row for row in previous if row.get("drafted_by", {}).get("tool") != "keyhole certify"
            or row.get("target", {}).get("symbol") not in touched]
    additions = compile_residual_assumptions(certs)["assumptions"]
    for row in additions:
        if not any(old["id"] == row["id"] or (old["target"] == row["target"] and "effects" in old["claim"])
                   for old in rows):
            rows.append(row)
    if rows != previous:
        _write_yaml(path, dict(document, assumptions=rows))
