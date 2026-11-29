import json
import shutil
from pathlib import Path

import pytest
import yaml

from keyhole.backends import FakeBackend
from keyhole.cli import main
from keyhole.policy_draft import normalize
from keyhole.policy_refine import INTENTS, refine, validate_revision


def test_refinement_firewall_and_history(tmp_path):
    repo = tmp_path / "sample"
    shutil.copytree(Path(__file__).resolve().parents[1] / "examples/docs_app", repo)
    path = next(p for p in repo.glob("*.py") if "def get_doc_v1" in p.read_text())
    path.write_text(path.read_text().replace("    doc = db.get(Document, doc_id)",
        '    """An owner may read a document."""\n    internal = "HANDLER_CANARY"\n'
        '    doc = db.get(Document, doc_id)', 1) + '\ndef helper(): return "HELPER_CANARY"\n')
    policy = tmp_path / "start.yaml"
    policy.write_text("resources: {}")
    out = tmp_path / "final.yaml"
    calls = []
    def backend(call, prompt):
        assert call == "refine"
        assert "HANDLER_CANARY" not in prompt and "HELPER_CANARY" not in prompt
        packet = json.loads(prompt.splitlines()[-1])
        assert set(packet) == {"groups", "evidence"}
        decisions = {}
        for group in packet["groups"]:
            assert set(group) == {"resource", "action", "rule", "endpoints"}
            key = f"{group['resource']}.{group['action']}"
            if group["resource"] == "Document" and group["action"] == "read" and not group["rule"]:
                assert ["GET", "/v1/documents/{doc_id}", "An owner may read a document."] in group["endpoints"]
                decisions[key] = dict(decision="revise", rule="owner(owner_id)", source="common-sense",
                                      reason=INTENTS["owner"])
            else:
                decisions[key] = dict(decision="keep")
        calls.append(call)
        return FakeBackend({"refine": {"decisions": decisions}})(call, prompt)
    refine(repo, policy, 3, backend, out)
    final = yaml.safe_load(out.read_text())
    assert len(calls) == 3
    record, = final["history"]
    assert record["before"] is False and record["after"] == "owner(owner_id)"
    assert record["round"] == 1 and final["resources"]["Document"]["confirmed"] is False
    assert main(["validate-policy", str(out)]) == 0


@pytest.mark.parametrize("source,reason,rule,action", [
    ("common-sense", INTENTS["owner"], True, "read"),
    ("common-sense", "The implementation returns every row.", "owner(id)", "read"),
    ("common-sense", INTENTS["owner"], "principal.is_admin", "read"),
    ("doc:no-such-id", "Items are public.", "true", "read"),
    ("doc:prose1", "Items are public.", "true", "update"),
    ("doc:prose1", "Items are public.", "id == id", "read"),
    ("doc:prose1", "", "true", "read"),
])
def test_rejected_revisions(source, reason, rule, action):
    with pytest.raises(ValueError):
        validate_revision(dict(decision="revise", rule=rule, source=source, reason=reason),
                          dict(action=action, resource="Item", rule=False),
                          {"prose1": ("prose", "README.md:1 | Items are public.")})


def test_public_read_requires_unqualified_quote():
    group = dict(action="read", resource="Item", rule=False)
    decision = dict(decision="revise", rule=True, source="doc:prose1", reason="Items are public.")
    validate_revision(decision, group, {"prose1": ("prose", "README.md:1 | Items are public.")})
    with pytest.raises(ValueError):
        validate_revision(decision, group, {"prose1": ("prose", "README.md:1 | Items are public. Except private items.")})


def test_principal_evidence():
    raw = {"resources": {}, "principal": dict(id="current_user.id", bypass="current_user.is_admin",
           justification="Administrators manage the service.", source="common-sense", sources=["models1", "auth1"])}
    refs = {"models1": ("models", "u.py:1 | User.id: int"), "auth1": ("auth", "u.py:2 | User.is_admin")}
    policy = normalize({"yaml": yaml.safe_dump(raw)}, refs, {}, "fake")
    assert policy["principal"]["confirmed"] is False
    assert policy["intent_source"] == "common-sense"
    del refs["auth1"]
    with pytest.raises(ValueError):
        normalize({"yaml": yaml.safe_dump(raw)}, refs, {}, "fake")
