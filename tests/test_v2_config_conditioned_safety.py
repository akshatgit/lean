"""Deployment worlds, conditional authorization and configuration disclosure boundaries."""
import json
import subprocess
import sys
import types
from enum import Enum
from pathlib import Path
from textwrap import indent

import pytest
import yaml

from keyhole import air, report, snapshot
from keyhole.adapters import FastAPISQLAlchemyAdapter
from keyhole.checker import check_endpoints, core_binary, summarize_config_invariants
from keyhole.guard_summaries import source_for
from keyhole.guard_verify import verify_helper_guard
from keyhole.policy import Policy
from keyhole.summaries import load_summaries


FLAG = "app.AuthSettings.AUTHZ_ENABLED"
WHEN = air.eq(air.config(FLAG), air.const(True))
RULE = air.eq(air.fld("user_id"), air.principal("id"))
POLICY = Policy(rules={("Doc", "read"): RULE}, confirmed={"Doc": True},
                principal_dependencies={"get_current_user"})
BASE = """from fastapi import Depends, FastAPI
from sqlmodel import Field, SQLModel, Session
from pydantic_settings import BaseSettings
app = FastAPI()
class Doc(SQLModel, table=True):
    id: int = Field(primary_key=True)
    user_id: int
class AuthSettings(BaseSettings):
    AUTHZ_ENABLED: bool = True
    EXTERNAL_AUTH_ENABLED: bool = False
auth_settings = AuthSettings()
def get_current_user(): pass
def get_db(): pass
"""
CHECK = "if doc.user_id != user.id:"
GUARD = air.eq({"arg_field": ["doc", "user_id"]}, {"arg_field": ["user", "id"]})
ROUTE = """@app.get("/{doc_id}")
def route(doc_id: int, db: Session=Depends(get_db), user=Depends(get_current_user)):
"""
HANDLER = "doc = db.get(Doc, doc_id)\ncheck(doc, user)\nreturn doc"


def model(path, gate, handler=HANDLER, extra=""):
    body = gate + "\n    return\n" + CHECK + "\n    raise ValueError()"
    (path / "app.py").write_text(BASE + extra + "def check(doc, user):\n" + indent(body, "    ")
                                 + "\n" + ROUTE + indent(handler, "    ") + "\n")
    adapter = FastAPISQLAlchemyAdapter()
    endpoints = adapter.extract(path, load_summaries(path), policy=POLICY)
    return endpoints, adapter.last_index


def test_deployment_kernel(tmp_path):
    root = Path(__file__).resolve().parents[1]
    data = json.loads((root / "scratchpad/fable-config-design/langflow.json").read_text())
    data["world"] = {"AuthSettings.AUTHZ_ENABLED": False}
    data["effects"][0]["world"]["AuthSettings.AUTHZ_ENABLED"] = True
    path = tmp_path / "air.json"
    path.write_text(json.dumps(data))
    rows = json.loads(subprocess.check_output([core_binary(), path]))["results"]
    assert [r["verdict"] for r in rows] == [
        "safe", "safe", "violation", "safe", "safe", "violation", "safe", "violation"]
    for effect, result in zip(data["effects"], rows):
        if result["verdict"] == "violation":
            pins = {**data["world"], **effect.get("world", {})}
            values = {t["config"]: v for t, v in result["witness"]["values"] if "config" in t}
            assert all(values[k] == air.const(v)["const"] for k, v in pins.items())


@pytest.mark.parametrize("gate", ["if not auth_settings.AUTHZ_ENABLED:",
                                  "enabled = auth_settings.AUTHZ_ENABLED\nif enabled is False:",
                                  "enabled = auth_settings.AUTHZ_ENABLED\nif not enabled:"])
def test_gated_row_guard(tmp_path, gate):
    eps, _ = model(tmp_path, gate)
    assert FLAG in {air.config_name(air.param(p)) for p in eps[0].params}
    assert eps[0].effects[0].facts
    for pin, status in [(True, "ok"), (False, "misconfigured"), (None, "unverified")]:
        results = check_endpoints(eps, POLICY, world={} if pin is None else {"AuthSettings.AUTHZ_ENABLED": pin})
        result, = results
        effect, = result.effects
        flip, = effect.config_flips
        assert (flip.flag, flip.safe_value, flip.unsafe_value) == (FLAG, "true", "false")
        invariant, = summarize_config_invariants(results)
        assert invariant["status"] == status
        if pin:
            assert effect.verdict == "safe_assumed"
            assert f"config-world:{FLAG}=true" in result.provenance
        elif pin is False:
            assert effect.verdict in ("violation", "possible_violation")
            assert f"config-misconfigured:{FLAG}=false" in result.provenance
            assert isinstance(json.loads(report.json_report(results)), list)
            assert json.loads(report.stats_report(results))["config_invariants"] == [invariant]
            text = report.text_report(results, POLICY)
            assert "Security-critical configuration invariants" in text and "MISCONFIGURED" in text
            assert "Deployment Configuration Invariants" in report.html_report(results, POLICY)


def test_unreachable_effect(tmp_path):
    eps, _ = model(tmp_path, "if not auth_settings.AUTHZ_ENABLED:",
                   "if auth_settings.EXTERNAL_AUTH_ENABLED:\n    return db.get(Doc, doc_id)")
    result, = check_endpoints(eps, POLICY, world={"EXTERNAL_AUTH_ENABLED": False})
    effect, = result.effects
    assert effect.verdict == "safe_assumed"
    flip, = effect.config_flips
    assert (flip.safe_value, flip.unsafe_value) == ("false", "true")


def test_verified_precondition(tmp_path):
    eps, index = model(tmp_path, "if not auth_settings.AUTHZ_ENABLED:")
    source = source_for(tmp_path, "app.py", "app.check")
    doc = dict(kind="guard", call="app.check", mode="raises", status="verified", guard=GUARD,
               args=["doc", "user"], evidence=[CHECK], when=WHEN,
               source=dict(file="app.py", sha256=source.sha256),
               drafted_by=dict(backend="fixture", model="test", at="2026-01-01"))
    def verify(index, claim):
        return verify_helper_guard(tmp_path, index, index.functions["app.check"], claim)
    assert verify(index, doc).status == "VERIFIED"
    path = tmp_path / ".keyhole/summaries/app.check.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump(doc))
    eps = FastAPISQLAlchemyAdapter().extract(tmp_path, load_summaries(tmp_path), policy=POLICY)
    assert eps[0].effects[0].facts
    for when in (air.eq(air.param("bypass"), air.const(True)), air.eq(air.config("spoof.flag"), air.const(True))):
        assert verify(index, dict(doc, when=when)).checks["G5"] == "fail"
    _, poisoned = model(tmp_path, "if not auth_settings.AUTHZ_ENABLED:",
                        extra="def overwrite(value): auth_settings.AUTHZ_ENABLED = value\n")
    assert verify(poisoned, doc).checks["G5"] == "fail"
    _, bypass = model(tmp_path, "if user.bypass:\n    return\nif not auth_settings.AUTHZ_ENABLED:")
    assert verify(bypass, doc).checks["G5"] == "fail"


def test_snapshot_values(monkeypatch):
    class Mode(Enum):
        BASIC = "basic"
    class SecretStr(str):
        pass
    base = type("BaseSettings", (), {"__module__": "pydantic_settings.main"})
    module = types.ModuleType(base.__module__)
    module.BaseSettings = base
    monkeypatch.setitem(sys.modules, module.__name__, module)
    values = dict(ENABLED=True, MODE=Mode.BASIC, TEXT="private", PASS=SecretStr("sensitive"),
                  API_KEY=True, SECRET_KEY=Mode.BASIC, DATABASE_URL=True, PASSWORD=False, TOKEN=Mode.BASIC)
    cls = type("AuthSettings", (base,), {"__module__": "app", "model_fields": values})
    obj = cls()
    vars(obj).update(values)
    assert snapshot.settings_values(obj) == {"app.AuthSettings.ENABLED": "true", "app.AuthSettings.MODE": "basic"}


def test_ambiguous_suffix_and_probe_batch(monkeypatch):
    original = subprocess.run
    calls = []
    def counted(*args, **kwargs):
        calls.append(args[0][0])
        return original(*args, **kwargs)
    monkeypatch.setattr(subprocess, "run", counted)
    endpoints = []
    for name in ("a.Settings.ENABLED", "b.Settings.ENABLED"):
        effect = air.Effect("read", "Doc", True, facts=[air.Fact(air.eq(air.config(name), air.const(True)), RULE)])
        endpoints.append(air.Endpoint("GET", "/" + name, "app.py", 1, effects=[effect]))
    results = check_endpoints(endpoints, POLICY, world={"Settings.ENABLED": True, "config:a.Settings.ENABLED": True})
    assert calls == [core_binary()]
    assert results[0].world == {"a.Settings.ENABLED": "true"}
    assert results[1].world == {}
    assert [r.effects[0].config_flips[0].observed_value for r in results] == ["true", None]


def test_cli_world_overrides_bindings(tmp_path):
    from keyhole.cli import main
    model(tmp_path, "if not auth_settings.AUTHZ_ENABLED:")
    (tmp_path / "policy.yaml").write_text("resources:\n  Doc:\n    read: owner(user_id)\n")
    bindings = tmp_path / "bindings.yaml"
    bindings.write_text(yaml.safe_dump({"schema": 1, "config_values": {FLAG: True}}))
    stats = tmp_path / "stats.json"
    args = ["scan", str(tmp_path), "--policy", str(tmp_path / "policy.yaml"),
            "--bindings", str(bindings), "--stats", str(stats)]
    main(args)
    assert json.loads(stats.read_text())["config_invariants"][0]["status"] == "ok"
    main(args + ["--world", "AuthSettings.AUTHZ_ENABLED=false"])
    assert json.loads(stats.read_text())["config_invariants"][0]["status"] == "misconfigured"


def test_rebound_row_guard(tmp_path):
    path = tmp_path / "app.py"
    path.write_text(BASE + """def check(doc, db, user):
    if not auth_settings.AUTHZ_ENABLED:
        return
    doc = db.get(Doc, 123)
    if doc.user_id != user.id:
        raise ValueError()
""" + ROUTE + indent(HANDLER.replace("check(doc, user)", "check(doc, db, user)"), "    "))
    eps = FastAPISQLAlchemyAdapter().extract(tmp_path, {}, policy=POLICY)
    res, = check_endpoints(eps, POLICY, world={FLAG: True})
    assert res.effects[0].verdict in ("violation", "possible_violation")


def test_global_void_helper(tmp_path):
    (tmp_path / "app.py").write_text(BASE + """def ensure(user):
    if not auth_settings.AUTHZ_ENABLED:
        return
    if not user.is_superuser:
        raise ValueError()
""" + ROUTE + "    ensure(user)\n    return db.get(Doc, doc_id)\n")
    policy = Policy(rules={("Doc", "read"): air.eq(air.principal("is_superuser"), air.const(True))},
                    confirmed={"Doc": True}, principal_dependencies={"get_current_user"})
    eps = FastAPISQLAlchemyAdapter().extract(tmp_path, {}, policy=policy)
    result, = check_endpoints(eps, policy, world={FLAG: True})
    effect, = result.effects
    assert effect.effect.facts and effect.verdict == "safe_assumed"
    assert effect.config_flips[0].unsafe_value == "false"


def test_replacement_read_does_not_authorize_previous_read(tmp_path):
    (tmp_path / "app.py").write_text(BASE + ROUTE + """    doc = db.get(Doc, doc_id)
    if auth_settings.AUTHZ_ENABLED:
        if doc.user_id != user.id: raise ValueError()
    else:
        doc = db.get(Doc, 8)
        if doc.user_id != user.id: raise ValueError()
    return doc
""")
    eps = FastAPISQLAlchemyAdapter().extract(tmp_path, {}, policy=POLICY)
    result, = check_endpoints(eps, POLICY, world={FLAG: False})
    assert result.effects[0].verdict in ("violation", "possible_violation")
