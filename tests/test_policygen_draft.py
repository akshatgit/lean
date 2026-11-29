import json

import pytest
import yaml

from keyhole import air
from keyhole.checker import check_endpoints
from keyhole.cli import main
from keyhole.policy import parse_policy
from keyhole.policy_draft import draft
from keyhole.policy_evidence import collect, serialize


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "app.py").write_text('''
from enum import Enum
class Role(Enum):
    ADMIN = "admin"

class Item(SQLModel, table=True):
    owner_id: int = Field(foreign_key="users.id")
    user: User = Relationship()
    def validate(self):
        return "PRIVATE_BODY_CANARY"

def dependency():
    return "PRIVATE_BODY_CANARY"

@router.get("/items", dependencies=[Depends(dependency)])
async def read_items():
    """Owners may read items."""
    return "PRIVATE_BODY_CANARY"
''')
    (tmp_path / "test_app.py").write_text('''
def test_read_item():
    """Items have owners."""
    assert "PRIVATE_BODY_CANARY"
''')
    return tmp_path


def test_firewall(repo):
    (repo / "README.py").write_text('def helper(): return "PRIVATE_BODY_CANARY"')
    (repo / "README.md").symlink_to(repo / "app.py")
    (repo / "openapi.json").write_text(json.dumps({"paths": {"/items": {"get": {
        "summary": "Lists items", "example": "PRIVATE_BODY_CANARY"}}}}))
    for with_tests in (False, True):
        bundle = collect(repo, with_tests)
        text = serialize(bundle)
        assert "PRIVATE_BODY_CANARY" not in text
        assert "dependency" not in text
        assert "Owners may read items." in text and "GET /items read_items" in text
        assert "foreign_key users.id" in text and "relationship User" in text
        assert "Role.ADMIN" in text and "Lists items" in text
        assert ("test_read_item" in text) == with_tests
        assert ("Items have owners." in text) == with_tests


def answer(**rationale):
    return {"yaml": yaml.safe_dump({"resources": {"Item": {
        "confirmed": True, "read": "owner(owner_id)", "rationale": {"read": rationale}}}})}


def test_cli_defaults_and_provenance(repo, monkeypatch, capsys):
    out = repo / "draft.yaml"
    monkeypatch.setenv("KEYHOLE_FAKE_RESPONSES", json.dumps({
        "policy": answer(default=True, sources=["models2"])}))
    args = ["draft-policy", str(repo), "--backend", "fake", "--out", str(out)]
    assert main(args + ["--dry-run"]) == 0
    assert not out.exists()
    assert main(args) == 0
    doc = yaml.safe_load(out.read_text())
    assert doc["status"] == "unconfirmed" and doc["resources"]["Item"]["confirmed"] is False
    assert doc["intent_source"] == "model-defaults-only" and "model-defaults-only" in capsys.readouterr().err
    assert len(doc["bundle_sha256"]) == 64
    assert "Item.owner_id" in doc["resources"]["Item"]["rationale"]["read"]["sources"][0]
    assert main(["validate-policy", str(out)]) == 0


def test_one_repair_preserves_existing_output(repo):
    out = repo / "out.yaml"
    out.write_text("existing")
    prompts = []

    def backend(_, prompt):
        prompts.append(prompt)
        return answer(sources=["invented"])

    with pytest.raises(ValueError, match="after one repair"):
        draft(repo, "fake", backend, out=out)
    assert len(prompts) == 2 and out.read_text() == "existing"
    assert all("PRIVATE_BODY_CANARY" not in p for p in prompts)
    responses = iter([answer(sources=["invented"]), answer(sources=["endpoints1"])])
    draft(repo, "fake", lambda *_: next(responses), out=out)
    assert yaml.safe_load(out.read_text())["intent_source"] == "source-backed"


def test_generated_verdicts_even_if_confirmed_flag_is_set():
    policy = parse_policy({"generated_by": "test", "resources": {"Item": {
        "confirmed": True, "read": True}}})
    ep = air.Endpoint("GET", "/", "app.py", 1, effects=[air.Effect("read", "Item", True)])
    result, = check_endpoints([ep], policy)
    assert result.verdict == result.effects[0].verdict == "safe_assumed"


@pytest.mark.parametrize("rule,source", [
    ("true", "models2"),
    ("owner(other)", "models2"),
    ("owner(owner_id)", "endpoints1"),
])
def test_default_requires_exact_model_field(repo, rule, source):
    raw = yaml.safe_load(answer(default=True, sources=[source])["yaml"])
    raw["resources"]["Item"]["read"] = rule
    with pytest.raises(ValueError, match="matching ownership field"):
        draft(repo, "fake", lambda *_: {"yaml": yaml.safe_dump(raw)}, dry_run=True)


def test_model_only_policy(repo, capsys):
    (repo / "app.py").write_text("class Item(SQLModel, table=True):\n    owner_id: int\n")
    draft(repo, "fake", lambda *_: answer(default=True, sources=["models2"]), dry_run=True)
    captured = capsys.readouterr()
    doc = yaml.safe_load(captured.out)
    assert doc["evidence_kinds"] == ["models"]
    assert doc["intent_source"] == "model-defaults-only"
    assert doc["intent_source"] in captured.err
