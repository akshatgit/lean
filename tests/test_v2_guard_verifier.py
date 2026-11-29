"""Adversarial guard certificates and end-to-end checks of their scope."""
from textwrap import dedent, indent

import pytest
import yaml

from keyhole import air, worklist
from keyhole.adapters import FastAPISQLAlchemyAdapter
from keyhole.checker import check_endpoints, EndpointResult, EffectResult
from keyhole.guard_summaries import source_for
from keyhole.guard_verify import verify_helper_guard
from keyhole.oracle import summarize
from keyhole.policy import Policy
from keyhole.summaries import load_summaries


OWNER = air.eq({"arg_field": ["doc", "user_id"]}, {"arg_field": ["user", "id"]})
ADMIN = air.eq({"arg_field": ["user", "is_superuser"]}, True)
MEMBER = air.member("access", {"arg_field": ["user", "id"]}, {"arg_field": ["doc", "id"]})
CHECK = "if doc.user_id != user.id:"
DENIAL = CHECK + "\n    raise ValueError()"


def verify(root, body, evidence, claim=OWNER, mode="raises", prefix=""):
    (root / "app.py").write_text(prefix + "\ndef check(doc, user):\n" + indent(body, "    ") + "\n")
    adapter = FastAPISQLAlchemyAdapter()
    adapter.extract(root, {})
    index = adapter.last_index
    return verify_helper_guard(root, index, index.functions["app.check"], dict(
        args=["doc", "user"], mode=mode, guard=claim, evidence=evidence))


@pytest.mark.parametrize("body,evidence,claim,mode", [
    (DENIAL, CHECK, OWNER, "raises"),
    ("ok = doc.user_id == user.id\nif not ok:\n    raise ValueError()", "if not ok:", OWNER, "raises"),
    ("if not (doc.user_id == user.id or user.is_superuser):\n    raise ValueError()",
     "if not (doc.user_id == user.id or user.is_superuser):", air.or_(OWNER, ADMIN), "raises"),
    ("return doc.user_id == user.id", "return doc.user_id == user.id", OWNER, "bool"),
    (CHECK + "\n    return False\nreturn True", CHECK, OWNER, "bool"),
    ("assert doc.user_id == user.id", "assert doc.user_id == user.id", OWNER, "raises"),
])
def test_verified(tmp_path, body, evidence, claim, mode):
    proof = verify(tmp_path, body, [evidence], claim, mode)
    assert (proof.status, proof.objections, proof.premises) == ("VERIFIED", (), {})


@pytest.mark.parametrize("body,evidence,mode,check", [
    (DENIAL, "def check(doc, user):", "raises", "G1"),
    ('"authorization"\n' + DENIAL, '"authorization"', "raises", "G1"),
    ('if doc.status != "published":\n    raise ValueError()', 'if doc.status != "published":', "raises", "G2"),
    ("if not enabled:\n    return\n" + DENIAL, CHECK, "raises", "G5"),
    (CHECK + "\n    log('warn')", CHECK, "raises", "G5"),
    ("try:\n" + indent(DENIAL, "    ") + "\nexcept Exception:\n    pass", CHECK, "raises", "G5"),
    ("return True", "return True", "bool", "G5"),
    ("if not enabled:\n    return True\nreturn doc.user_id == user.id", "return doc.user_id == user.id", "bool", "G5"),
    ("doc = user\n" + DENIAL, CHECK, "raises", "G5"),
    ("if not (doc.user_id == user.id or user.is_superuser):\n    raise ValueError()",
     "if not (doc.user_id == user.id or user.is_superuser):", "raises", "G2"),
])
def test_refuted(tmp_path, body, evidence, mode, check):
    proof = verify(tmp_path, body, [evidence], mode=mode)
    assert proof.status == "REFUTED"
    assert proof.checks[check] == "fail"


@pytest.mark.parametrize("impl,expected", [
    ("from vendor import authz\n", "RESIDUAL"),
    ("class Auth:\n    def allowed(self, a, b): return True\nauthz = Auth()\n", "REFUTED"),
    ("class Auth:\n    def allowed(self, a, b):\n        if not enabled: return True\n"
     "        return a == b\nauthz = Auth()\n", "REFUTED"),
])
def test_relation_quarantine(tmp_path, impl, expected):
    test = "if not authz.allowed(user.id, doc.id):"
    proof = verify(tmp_path, test + "\n    raise ValueError()", [test], MEMBER, prefix=impl)
    assert proof.status == expected, proof
    if expected == "RESIDUAL":
        assert "#" in proof.premises["relation-meaning:access"]


BASE = dedent("""\
    from fastapi import FastAPI, Depends
    from sqlmodel import SQLModel, Field, Session, select
    from vendor import authz
    app = FastAPI()
    class Doc(SQLModel, table=True):
        id: int = Field(primary_key=True)
        user_id: int
    def get_db(): pass
    def get_current_user(): pass
""")


def app(root, handler, helper=DENIAL):
    (root / "app.py").write_text(BASE + "from typing import final\n@final\nclass Gate:\n    def ensure(self, doc, user):\n" +
        indent(helper, "        ") + '\ngate = Gate()\n@app.get("/{doc_id}")\n' +
        "def endpoint(doc_id: int, actor_id: int, db: Session=Depends(get_db), user=Depends(get_current_user)):\n"
        + indent(dedent(handler).strip(), "    ") + "\n")


def write_guard(root, guard, status, evidence):
    source = source_for(root, "app.py", "app.Gate.ensure")
    path = root / ".keyhole/summaries/app.Gate.ensure.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump(dict(kind="guard", call="app.Gate.ensure", args=source.args, guard=guard,
        status=status, evidence=[evidence], mode="raises", source={"file": "app.py", "sha256": source.sha256},
        drafted_by=dict(backend="fake", model="test", at="2026-01-01"))))


def scan(root, read, **kwargs):
    policy = Policy(rules={("Doc", "read"): read, ("Doc", "delete"): read},
                    confirmed={"Doc": True}, principal_dependencies={"get_current_user"})
    eps = FastAPISQLAlchemyAdapter().extract(root, load_summaries(root), policy=policy, **kwargs)
    return check_endpoints(eps, policy)[0]


RULE = air.eq(air.fld("user_id"), air.principal("id"))
LOAD = "doc = db.get(Doc, doc_id)\n"


@pytest.mark.parametrize("handler,expected", [
    (LOAD + "gate.ensure(doc, user)\nreturn doc", "safe"),
    (LOAD + "gate.ensure(doc, actor_id)\nreturn doc", "blocked"),
    ("other = db.get(Doc, actor_id)\ngate.ensure(other, user)\n" + LOAD + "return doc", "blocked"),
    ("fake = Doc(id=doc_id, user_id=user.id)\ngate.ensure(fake, user)\n" + LOAD + "db.delete(doc)", "blocked"),
])
def test_call_site_provenance(tmp_path, handler, expected):
    app(tmp_path, handler)
    write_guard(tmp_path, OWNER, "verified", CHECK)
    result = scan(tmp_path, RULE)
    if expected == "safe":
        assert result.verdict == "safe"
    else:
        assert result.effects[-1].verdict in ("violation", "possible_violation")


def test_per_effect_attribution(tmp_path):
    test = "if not authz.allowed(user.id, doc.id):"
    app(tmp_path, "owned = db.exec(select(Doc).where(Doc.user_id == user.id)).first()\n"
        + LOAD + "gate.ensure(doc, user)\nreturn doc", test + "\n    raise ValueError()")
    write_guard(tmp_path, MEMBER, "assumed", test)
    result = scan(tmp_path, air.or_(RULE, air.member("access", air.principal("id"), air.fld("id"))))
    assert [(e.verdict, e.effect.uses_assumed_guard) for e in result.effects] == [
        ("safe", False), ("safe_assumed", True)]


@pytest.mark.parametrize("switch,allowed", [("actor_id", False), ("user.is_superuser", True)])
def test_split_queries(tmp_path, switch, allowed):
    app(tmp_path, f"stmt = select(Doc).where(Doc.id == doc_id)\nif {switch}:\n    pass\n"
        "else:\n    stmt = stmt.where(Doc.user_id == user.id)\nreturn db.exec(stmt).first()")
    result = scan(tmp_path, air.or_(RULE, air.eq(air.principal("is_superuser"), air.const(True))))
    assert len(result.effects) == 2
    assert sum(e.verdict == "safe" for e in result.effects) == 1 + allowed


def test_worklist_counts(tmp_path):
    results = []
    for path in ("/x", "/y"):
        ep = air.Endpoint("GET", path, "api.py", 1)
        ep.unmodeled_checks.append(air.UnmodeledCheck("check()", 2, oracle_target="auth.check"))
        e = air.Effect("read", "Doc", air.eq(air.fld("id"), air.param("key")), line=3)
        results.append(EndpointResult(ep, [EffectResult(e, "violation")]))
    report = worklist.build_phase2(results)
    g, = report["groups"]
    t, = report["targets"]
    assert g["triage"] == "opaque_guard_on_path" and g["selector_shape"] == "id==param"
    assert g["effect_count"] == t["effect_count"] == g["endpoint_count"] == t["endpoint_count"] == 2


@pytest.mark.parametrize("outcome,attempts", [("corrected", 2), ("refuted", 3), ("suggestion", 1)])
def test_oracle_objections_and_policy_separation(tmp_path, outcome, attempts):
    app(tmp_path, LOAD + "gate.ensure(doc, user)\nreturn doc",
        'visible = doc.status == "public"\n' + DENIAL)
    prompts = []
    def backend(_, prompt):
        prompts.append(prompt)
        if outcome == "suggestion":
            return {"kind": "policy_refinement", "proposal": "allow public documents", "confirmed": True}
        evidence = CHECK if outcome == "corrected" and len(prompts) > 1 else 'visible = doc.status == "public"'
        return dict(args=["doc", "user"], guard=OWNER, mode="raises", evidence=[evidence])

    # A boolean method candidate remains opaque to deterministic call synthesis.
    path = tmp_path / "app.py"
    text = path.read_text().replace("gate.ensure(doc, user)\n    return doc",
        "if gate.ensure(doc, user):\n        return doc")
    text = text.replace("raise ValueError()", "return False\n        return True")
    path.write_text(text)
    def answer(name, prompt):
        data = backend(name, prompt)
        return dict(data, mode="bool")

    summarize(tmp_path, "fake", answer, only="app.Gate.ensure")
    assert len(prompts) == attempts
    folder = tmp_path / ".keyhole"
    if outcome == "suggestion":
        assert yaml.safe_load((folder / "policy_suggestions.yaml").read_text())["app.Gate.ensure"]["confirmed"] is False
    else:
        assert "Checker objections" in prompts[1] and "G5:" in prompts[1]
    if outcome == "corrected":
        summary = load_summaries(tmp_path).guards["app.Gate.ensure"]
        assert summary.status == "verified"
    else:
        assert not load_summaries(tmp_path).guards
        if outcome == "refuted":
            assert (folder / "guard_leads.yaml").is_file()


def test_initialized_service_splits_only_live_query_arm(tmp_path):
    from test_unknown_binding_init import APP, _project
    source = APP.replace("class Reader:", "class Reader:\n    def is_enabled(self): return False\n")
    routes = BASE + dedent("""
        from app import get_reader
        def fetch(db, doc_id, user, authz):
            stmt = select(Doc).where(Doc.id == doc_id)
            if not authz.is_enabled():
                stmt = stmt.where(Doc.user_id == user.id)
            return db.exec(stmt).first()

        @app.get("/{doc_id}")
        def endpoint(doc_id: int, db: Session=Depends(get_db), user=Depends(get_current_user)):
            service = get_reader()
            return fetch(db, doc_id, user, service)
    """)
    binding = _project(tmp_path, app=source, routes=routes)
    res = scan(tmp_path, RULE, bindings=binding)
    assert [e.verdict for e in res.effects] == ["safe_assumed"]
    assert any(k.startswith("binding-branch:") for k in res.provenance)


def test_bad_override_refutes_base(tmp_path):
    (tmp_path / "app.py").write_text("class Gate:\n    def guard(self, doc, user):\n" +
        indent(DENIAL, "        ") + "\nclass Bypass(Gate):\n    def guard(self, doc, user): pass\n")
    adapter = FastAPISQLAlchemyAdapter()
    adapter.extract(tmp_path, {})
    index = adapter.last_index
    proof = verify_helper_guard(tmp_path, index, index.functions["app.Gate.guard"],
        dict(evidence=[CHECK], guard=OWNER, mode="raises", args=["doc", "user"]))
    assert proof.status == "REFUTED" and proof.checks["G5"] == "fail"


def test_callee_changes_invalidate_old_certificate(tmp_path):
    app(tmp_path, LOAD + "gate.ensure(doc, user)\nreturn doc", "delegate(doc, user)")
    path = tmp_path / "app.py"
    path.write_text(path.read_text() + "\ndef delegate(doc, user):\n" + indent(DENIAL, "    ") + "\n")
    write_guard(tmp_path, OWNER, "verified", "delegate(doc, user)")
    assert scan(tmp_path, RULE).verdict == "safe"
    path.write_text(path.read_text().replace("def delegate(doc, user):\n" + indent(DENIAL, "    "),
                                              "def delegate(doc, user): pass"))
    assert scan(tmp_path, RULE).verdict in ("violation", "possible_violation")


def test_key_guard_only_constrains_matching_selector(tmp_path):
    app(tmp_path, "gate.ensure(doc_id, user)\n" + LOAD + "other = db.get(Doc, actor_id)\nreturn other",
        "if not authz.allowed(user.id, doc):\n    raise ValueError()")
    claim = air.member("access", {"arg_field": ["user", "id"]}, {"arg": "doc"})
    write_guard(tmp_path, claim, "assumed", "if not authz.allowed(user.id, doc):")
    res = scan(tmp_path, air.member("access", air.principal("id"), air.fld("id")))
    first, second = res.effects
    assert first.verdict == "safe_assumed"
    assert second.verdict in ("violation", "possible_violation") and not second.effect.uses_assumed_guard


def test_ignored_permission_result_has_no_passing_edge(tmp_path):
    stmt = "authz.allowed(user.id, doc.id)"
    proof = verify(tmp_path, stmt, [stmt], MEMBER, prefix="from vendor import authz\n")
    assert proof.status == "REFUTED" and proof.checks["G6"] == "fail"
