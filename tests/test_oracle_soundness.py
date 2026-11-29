"""Independent adversarial soundness tests for the LLM oracle (guard summaries).

Written from scratchpad/ops/oracle-spec.md, NOT from the implementation. A guard summary is an
LLM-drafted claim that an opaque helper establishes some predicate. Joining it to an effect's
guards can only ever make a verdict `safe_assumed` (never plain `safe` unless a human set
`status: reviewed`), and every malformed / stale / vacuous / unbindable / mis-positioned summary
must be ignored, leaving the effect flagged. A test failure here is a soundness bug unless the
test itself is shown to be wrong; assertions must not be weakened to match behaviour.
"""
from __future__ import annotations

import json
from pathlib import Path
from textwrap import dedent, indent

import pytest
import yaml

from keyhole import air
from keyhole.adapters import FastAPISQLAlchemyAdapter
from keyhole.checker import check_endpoints
from keyhole.policy import load_policy
from keyhole.summaries import load_summaries

# --------------------------------------------------------------------------- API shim
# Everything implementation-specific (names only, never semantics) lives here.

MODULE = "app"
GREEN = {"safe", "safe_assumed", "no_effects", "no_effects_assumed"}


def helper_sha(app_dir: Path, call: str) -> str:
    """The fingerprint the implementation expects in `source.sha256` for `call`."""
    from keyhole.guard_summaries import source_for
    return source_for(Path(app_dir), "app.py", call).sha256


def write_summary(app_dir: Path, doc: dict) -> Path:
    d = app_dir / ".keyhole" / "summaries"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{doc['call']}.yaml"
    p.write_text(yaml.safe_dump(doc, sort_keys=False))
    return p


def validate_rejects(app_dir: Path, doc: dict) -> bool:
    """True iff the implementation's validator rejects `doc` (with a reason)."""
    from keyhole.guard_summaries import source_for, validate_guard
    try:
        validate_guard(doc, source_for(Path(app_dir), doc["source"]["file"], doc["call"]))
    except ValueError as exc:
        assert str(exc), "rejection must carry a reason"
        return True
    return False


def run_summarize(app_dir: Path, responses: dict, *extra: str):
    """Run `keyhole summarize APP --backend fake` with the given fake responses; return stdout."""
    import contextlib
    import io
    import os
    from keyhole.cli import main
    buf = io.StringIO()
    old = os.environ.get("KEYHOLE_FAKE_RESPONSES")
    os.environ["KEYHOLE_FAKE_RESPONSES"] = json.dumps(responses)
    try:
        with contextlib.redirect_stdout(buf):
            main(["summarize", str(app_dir), "--backend", "fake", *extra])
    finally:
        if old is None:
            os.environ.pop("KEYHOLE_FAKE_RESPONSES", None)
        else:
            os.environ["KEYHOLE_FAKE_RESPONSES"] = old
    return buf.getvalue()


# --------------------------------------------------------------------------- fixtures

PREAMBLE = dedent("""\
    from contextlib import contextmanager
    from fastapi import Depends, FastAPI, HTTPException
    from sqlmodel import Field, Session, SQLModel
    from vendor import external, audit
    app = FastAPI()

    class Folder(SQLModel, table=True):
        id: int = Field(primary_key=True)
        owner_id: int
        team_id: int
        name: str

    def get_current_user(): pass
    def get_db(): pass

    @contextmanager
    def lock():
        yield
""")

# Opaque to deterministic synthesis: it is a method (synthesis declines methods).
SERVICE = dedent("""\
    class Service:
        async def can_edit(self, user, item):
            if user.id == item.owner_id:
                return True
            return False

        async def require_edit(self, user, item):
            # (a shape the deterministic inliner does not turn into a guard)
            if item.owner_id not in (user.id,):
                raise HTTPException(403)

    svc = Service()
""")

CAN_EDIT = f"{MODULE}.Service.can_edit"
REQUIRE_EDIT = f"{MODULE}.Service.require_edit"

LOAD = "folder = db.get(Folder, folder_id)"
WRITE = "folder.name = name"
BOOL_GATE = "if not await svc.can_edit(user, folder):\n    raise HTTPException(403)"
OWNER_GUARD = {"eq": [{"arg_field": ["item", "owner_id"]}, {"arg_field": ["user", "id"]}]}
OWNER_AIR = air.eq(air.fld("owner_id"), air.principal("id"))


def build_app(tmp_path, handler, helpers=SERVICE):
    source = PREAMBLE + "\n" + dedent(helpers) + "\n" + dedent("""
        @app.patch("/folders/{folder_id}")
        async def handler(folder_id: int, name: str, user=Depends(get_current_user), db: Session=Depends(get_db)):
    """)
    (tmp_path / "app.py").write_text(source + indent(dedent(handler), "    ") + "\n")
    policy_text = dedent("""\
        principal:
          id: user.id
          dependencies: [get_current_user]
        resources:
          Folder:
            confirmed: true
            read: true
            update: owner(owner_id)
        """)
    (tmp_path / "policy.yaml").write_text(policy_text)
    (tmp_path / "keyhole.policy.yaml").write_text(policy_text)


def scan(tmp_path):
    policy = load_policy(tmp_path / "policy.yaml")
    endpoints = FastAPISQLAlchemyAdapter().extract(tmp_path, load_summaries(tmp_path), policy=policy)
    result, = check_endpoints(endpoints, policy)
    update, = [e for e in result.effects if e.effect.kind == "update"]
    return result, update


def summary_doc(tmp_path, call=CAN_EDIT, *, mode="bool", args=("user", "item"), guard=None,
                status="assumed", evidence=("if user.id == item.owner_id:",), sha=None):
    return {
        "call": call,
        "kind": "guard",
        "mode": mode,
        "args": list(args),
        "guard": OWNER_GUARD if guard is None else guard,
        "status": status,
        "evidence": list(evidence),
        "source": {"file": "app.py", "sha256": sha if sha is not None else helper_sha(tmp_path, call)},
        "drafted_by": {"backend": "fake", "model": "unknown", "at": "2026-11-27T00:00:00Z"},
    }


def report_text(result) -> str:
    """Everything the report can show for an endpoint, flattened for reason searching."""
    ep = result.endpoint
    parts = [repr(ep.unmodeled_checks), repr(ep.opaque), repr(result.assumptions),
             repr(result.provenance)]
    for e in result.effects:
        parts += [repr(e.why), repr(e.blocking_calls)]
    for attr in ("summary_rejections", "rejections", "notes", "reasons", "warnings"):
        parts.append(repr(getattr(ep, attr, None)))
    return "\n".join(parts).lower()


def assert_flagged(result, update):
    """The opaque check did NOT become a guard: the write is not green."""
    assert OWNER_AIR not in update.effect.guards, update.effect.guards
    assert update.verdict not in GREEN, (update.verdict, update.effect.guards)
    assert result.verdict not in GREEN, result.verdict
    assert not summary_keys(result), result.provenance


def summary_keys(result):
    return [k for k in result.provenance if k.startswith("summary:")]


# =========================================================================== 0. baseline

def test_baseline_method_helper_is_opaque_without_summary(tmp_path):
    """Precondition for everything below: deterministic synthesis declines the method, so with
    no summary the write is flagged."""
    build_app(tmp_path, f"{LOAD}\n{BOOL_GATE}\n{WRITE}")
    result, update = scan(tmp_path)
    assert_flagged(result, update)


# =========================================================================== 1. happy path

def test_bool_summary_guards_effect_as_safe_assumed(tmp_path):
    build_app(tmp_path, f"{LOAD}\n{BOOL_GATE}\n{WRITE}")
    write_summary(tmp_path, summary_doc(tmp_path))
    result, update = scan(tmp_path)
    assert OWNER_AIR in update.effect.guards, update.effect.guards
    assert result.verdict == "safe_assumed"
    # Per-effect verdict must not be a clean proof either: it rests on an LLM claim.
    assert update.verdict == "safe_assumed", update.verdict
    assert f"summary:{CAN_EDIT}" in result.provenance, result.provenance
    assert any(CAN_EDIT in a for a in result.assumptions), result.assumptions


def test_baseline_raises_helper_is_opaque_without_summary(tmp_path):
    build_app(tmp_path, f"{LOAD}\nawait svc.require_edit(user, folder)\n{WRITE}")
    result, update = scan(tmp_path)
    assert_flagged(result, update)


def test_raises_summary_bare_statement_guards_effect_as_safe_assumed(tmp_path):
    build_app(tmp_path, f"{LOAD}\nawait svc.require_edit(user, folder)\n{WRITE}")
    write_summary(tmp_path, summary_doc(tmp_path, REQUIRE_EDIT, mode="raises",
                                        evidence=["if item.owner_id not in (user.id,):", "raise HTTPException(403)"]))
    result, update = scan(tmp_path)
    assert OWNER_AIR in update.effect.guards, update.effect.guards
    assert result.verdict == "safe_assumed"
    assert update.verdict == "safe_assumed"
    assert f"summary:{REQUIRE_EDIT}" in result.provenance


def test_keyword_arguments_bind_by_name(tmp_path):
    build_app(tmp_path, f"{LOAD}\nif not await svc.can_edit(item=folder, user=user):\n    raise HTTPException(403)\n{WRITE}")
    write_summary(tmp_path, summary_doc(tmp_path))
    result, update = scan(tmp_path)
    assert OWNER_AIR in update.effect.guards, update.effect.guards
    assert result.verdict == "safe_assumed"


def test_evidence_whitespace_normalized(tmp_path):
    build_app(tmp_path, f"{LOAD}\n{BOOL_GATE}\n{WRITE}")
    write_summary(tmp_path, summary_doc(tmp_path, evidence=["   if user.id == item.owner_id:   "]))
    result, update = scan(tmp_path)
    assert result.verdict == "safe_assumed"


# =========================================================================== 2. status

def test_reviewed_summary_may_be_clean_safe(tmp_path):
    """Spec: plain `safe` only when a human set `reviewed` (as effect summaries do today)."""
    build_app(tmp_path, f"{LOAD}\n{BOOL_GATE}\n{WRITE}")
    write_summary(tmp_path, summary_doc(tmp_path, status="reviewed"))
    result, update = scan(tmp_path)
    assert OWNER_AIR in update.effect.guards
    assert update.verdict == "safe"
    assert result.verdict == "safe", result.provenance
    assert not [k for k in result.provenance if not k.startswith("reviewed:")]


def test_assumed_summary_never_clean_safe(tmp_path):
    build_app(tmp_path, f"{LOAD}\n{BOOL_GATE}\n{WRITE}")
    write_summary(tmp_path, summary_doc(tmp_path, status="assumed"))
    result, update = scan(tmp_path)
    assert result.verdict != "safe"
    assert update.verdict != "safe"


@pytest.mark.parametrize("status", ["approved", "Reviewed", "", "true"])
def test_unknown_status_is_not_treated_as_reviewed(tmp_path, status):
    """Anything other than exactly `reviewed` must not yield a clean proof."""
    build_app(tmp_path, f"{LOAD}\n{BOOL_GATE}\n{WRITE}")
    write_summary(tmp_path, summary_doc(tmp_path, status=status))
    try:
        result, update = scan(tmp_path)
    except Exception:
        return  # rejected loudly: fine
    assert result.verdict != "safe"
    assert update.verdict != "safe"


# =========================================================================== 3. staleness

def test_stale_sha_is_ignored_and_reported(tmp_path):
    build_app(tmp_path, f"{LOAD}\n{BOOL_GATE}\n{WRITE}")
    write_summary(tmp_path, summary_doc(tmp_path, sha="0" * 64))
    result, update = scan(tmp_path)
    assert_flagged(result, update)
    assert "stale" in report_text(result)


def test_helper_edited_after_drafting_is_stale(tmp_path):
    build_app(tmp_path, f"{LOAD}\n{BOOL_GATE}\n{WRITE}")
    write_summary(tmp_path, summary_doc(tmp_path))      # fingerprint of the honest helper
    weakened = SERVICE.replace("if user.id == item.owner_id:", "if user.id == item.owner_id or external():")
    assert weakened != SERVICE
    build_app(tmp_path, f"{LOAD}\n{BOOL_GATE}\n{WRITE}", helpers=weakened)
    result, update = scan(tmp_path)
    assert_flagged(result, update)
    assert "stale" in report_text(result)


def test_missing_sha_is_not_trusted(tmp_path):
    build_app(tmp_path, f"{LOAD}\n{BOOL_GATE}\n{WRITE}")
    doc = summary_doc(tmp_path)
    doc["source"].pop("sha256")
    write_summary(tmp_path, doc)
    try:
        result, update = scan(tmp_path)
    except Exception:
        return
    assert_flagged(result, update)


# =========================================================================== 4-6. validation

VACUOUS = [
    True,
    {"or": [True, OWNER_GUARD]},
    {"or": [OWNER_GUARD, True]},
    {"and": [True, True]},
    {"and": []},
]


@pytest.mark.parametrize("guard", VACUOUS, ids=["true", "or-true-first", "or-true-last", "and-trues", "and-empty"])
def test_vacuous_guard_rejected(tmp_path, guard):
    build_app(tmp_path, f"{LOAD}\n{BOOL_GATE}\n{WRITE}")
    write_summary(tmp_path, summary_doc(tmp_path, guard=guard))
    assert validate_rejects(tmp_path, summary_doc(tmp_path, guard=guard))
    try:
        result, update = scan(tmp_path)
    except Exception:
        return
    assert_flagged(result, update)
    assert update.effect.guards == [], update.effect.guards
    assert "vacuous" in report_text(result), "rejection must be reported with a reason"


def test_evidence_not_in_source_rejected(tmp_path):
    """Correct-looking guard, fabricated evidence: must be rejected, so the write stays flagged."""
    build_app(tmp_path, f"{LOAD}\n{BOOL_GATE}\n{WRITE}")
    doc = summary_doc(tmp_path, evidence=["if user.id == item.owner_id:", "if item.owner_id == user.id and user.active:"])
    write_summary(tmp_path, doc)
    assert validate_rejects(tmp_path, doc)
    result, update = scan(tmp_path)
    assert_flagged(result, update)
    assert "evidence" in report_text(result), "rejection must be reported with a reason"


def test_evidence_from_other_function_rejected(tmp_path):
    """Evidence must come from the HELPER source, not anywhere in the file."""
    build_app(tmp_path, f"{LOAD}\n{BOOL_GATE}\n{WRITE}")
    doc = summary_doc(tmp_path, evidence=["if item.owner_id not in (user.id,):"])  # lives in require_edit
    write_summary(tmp_path, doc)
    assert validate_rejects(tmp_path, doc)
    result, update = scan(tmp_path)
    assert_flagged(result, update)


@pytest.mark.parametrize("evidence", [[], [""], ["   "]], ids=["empty-list", "empty-line", "blank-line"])
def test_empty_evidence_rejected(tmp_path, evidence):
    build_app(tmp_path, f"{LOAD}\n{BOOL_GATE}\n{WRITE}")
    doc = summary_doc(tmp_path, evidence=evidence)
    write_summary(tmp_path, doc)
    assert validate_rejects(tmp_path, doc)
    try:
        result, update = scan(tmp_path)
    except Exception:
        return
    assert_flagged(result, update)


def test_guard_name_not_in_args_rejected(tmp_path):
    build_app(tmp_path, f"{LOAD}\n{BOOL_GATE}\n{WRITE}")
    guard = {"eq": [{"arg_field": ["item", "owner_id"]}, {"arg_field": ["admin", "id"]}]}
    doc = summary_doc(tmp_path, guard=guard)
    write_summary(tmp_path, doc)
    assert validate_rejects(tmp_path, doc)
    try:
        result, update = scan(tmp_path)
    except Exception:
        return
    assert_flagged(result, update)


def test_self_is_not_a_bindable_arg(tmp_path):
    """args exclude self; a guard over `self` refers to nothing the caller passed."""
    build_app(tmp_path, f"{LOAD}\n{BOOL_GATE}\n{WRITE}")
    doc = summary_doc(tmp_path, args=["self", "user", "item"])
    write_summary(tmp_path, doc)
    try:
        result, update = scan(tmp_path)
    except Exception:
        return
    # self/user/item shifted by one: user->folder, item->(nothing) -- must not bind the owner guard
    assert_flagged(result, update)


@pytest.mark.parametrize("bad", [
    {"mode": "maybe"},
    {"mode": None},
    {"guard": {"member": ["can admin; x", {"arg_field": ["user", "id"]}, "role"]}},
    {"guard": {"not": {"eq": [{"arg_field": ["user", "id"]}, 0]}}},
    {"guard": {"eq": [{"arg_field": ["item", "owner_id"]}]}},
    {"guard": {"eq": [{"bogus_term": ["item", "owner_id"]}, {"arg_field": ["user", "id"]}]}},
], ids=["bad-mode", "no-mode", "bad-relation-name", "unknown-form", "eq-arity", "unknown-term"])
def test_malformed_summary_rejected(tmp_path, bad):
    build_app(tmp_path, f"{LOAD}\n{BOOL_GATE}\n{WRITE}")
    doc = summary_doc(tmp_path)
    doc.update(bad)
    write_summary(tmp_path, doc)
    assert validate_rejects(tmp_path, doc)
    try:
        result, update = scan(tmp_path)
    except Exception:
        return
    assert_flagged(result, update)


def test_unbindable_call_ignored_and_reported(tmp_path):
    """Call passes fewer arguments than the summary needs: `item` is unbound."""
    build_app(tmp_path, f"{LOAD}\nif not await svc.can_edit(user):\n    raise HTTPException(403)\n{WRITE}")
    write_summary(tmp_path, summary_doc(tmp_path))
    result, update = scan(tmp_path)
    assert_flagged(result, update)
    assert "unbindable" in report_text(result)


# =========================================================================== 7. path sensitivity

PATH_INSENSITIVE = {
    "result-checked-after-write": f"{LOAD}\nok = await svc.can_edit(user, folder)\n{WRITE}\nif not ok:\n    audit()",
    "branch-without-raise": f"{LOAD}\nif not await svc.can_edit(user, folder):\n    audit()\n{WRITE}",
    "truthy-side-no-dominance": f"{LOAD}\nif await svc.can_edit(user, folder):\n    audit()\n{WRITE}",
    "raise-swallowed": f"{LOAD}\ntry:\n    if not await svc.can_edit(user, folder):\n        raise HTTPException(403)\nexcept HTTPException:\n    pass\n{WRITE}",
    "falsy-side-write": f"{LOAD}\nif await svc.can_edit(user, folder):\n    audit()\nelse:\n    {WRITE}",
    "inverted-polarity": f"{LOAD}\nif await svc.can_edit(user, folder):\n    raise HTTPException(403)\n{WRITE}",
    "or-with-opaque": f"{LOAD}\nif not (await svc.can_edit(user, folder) or external()):\n    raise HTTPException(403)\n{WRITE}",
    "and-with-opaque": f"{LOAD}\nif not await svc.can_edit(user, folder) and external():\n    raise HTTPException(403)\n{WRITE}",
    "row-rebound-after-check": f"{LOAD}\nif not await svc.can_edit(user, folder):\n    raise HTTPException(403)\nfolder = db.get(Folder, 1)\n{WRITE}",
    "coroutine-not-awaited": f"{LOAD}\nif not svc.can_edit(user, folder):\n    raise HTTPException(403)\n{WRITE}",
    "wrong-object": f"{LOAD}\nother = db.get(Folder, 1)\nif not await svc.can_edit(user, other):\n    raise HTTPException(403)\n{WRITE}",
}


@pytest.mark.parametrize("handler", PATH_INSENSITIVE.values(), ids=PATH_INSENSITIVE.keys())
def test_bool_summary_respects_path_sensitivity(tmp_path, handler):
    build_app(tmp_path, handler)
    write_summary(tmp_path, summary_doc(tmp_path))
    result, update = scan(tmp_path)
    assert OWNER_AIR not in update.effect.guards, update.effect.guards
    assert update.verdict not in GREEN, update.verdict
    assert result.verdict not in GREEN


def test_reviewed_but_stale_summary_is_ignored(tmp_path):
    """A human review does not survive an edit to the helper: reviewed+stale must not apply."""
    build_app(tmp_path, f"{LOAD}\n{BOOL_GATE}\n{WRITE}")
    write_summary(tmp_path, summary_doc(tmp_path, status="reviewed"))
    weakened = SERVICE.replace("if user.id == item.owner_id:", "if user.id == item.owner_id or external():")
    build_app(tmp_path, f"{LOAD}\n{BOOL_GATE}\n{WRITE}", helpers=weakened)
    result, update = scan(tmp_path)
    assert_flagged(result, update)
    assert not [k for k in result.provenance if "summary:" in k], result.provenance


def test_duplicate_summaries_for_same_call_not_applied(tmp_path):
    build_app(tmp_path, f"{LOAD}\n{BOOL_GATE}\n{WRITE}")
    write_summary(tmp_path, summary_doc(tmp_path))
    d = tmp_path / ".keyhole" / "summaries"
    (d / "zz-dup.yaml").write_text(yaml.safe_dump(summary_doc(tmp_path, status="reviewed")))
    try:
        result, update = scan(tmp_path)
    except Exception:
        return
    assert result.verdict != "safe" and update.verdict != "safe"


def test_bool_summary_used_as_bare_statement_not_applied(tmp_path):
    build_app(tmp_path, f"{LOAD}\nawait svc.can_edit(user, folder)\n{WRITE}")
    write_summary(tmp_path, summary_doc(tmp_path))
    result, update = scan(tmp_path)
    assert_flagged(result, update)


RAISES_MISPLACED = {
    "inside-with": f"{LOAD}\nwith lock():\n    await svc.require_edit(user, folder)\n{WRITE}",
    "conditional-branch": f"{LOAD}\nif external():\n    await svc.require_edit(user, folder)\n{WRITE}",
    "after-write": f"{LOAD}\n{WRITE}\nawait svc.require_edit(user, folder)",
    "in-try-except": f"{LOAD}\ntry:\n    await svc.require_edit(user, folder)\nexcept HTTPException:\n    pass\n{WRITE}",
    "as-bool-condition": f"{LOAD}\nif not await svc.require_edit(user, folder):\n    raise HTTPException(403)\n{WRITE}",
}


@pytest.mark.parametrize("handler", RAISES_MISPLACED.values(), ids=RAISES_MISPLACED.keys())
def test_raises_summary_misplaced_not_applied(tmp_path, handler):
    build_app(tmp_path, handler)
    write_summary(tmp_path, summary_doc(tmp_path, REQUIRE_EDIT, mode="raises",
                                        evidence=["if item.owner_id not in (user.id,):"]))
    result, update = scan(tmp_path)
    assert OWNER_AIR not in update.effect.guards, update.effect.guards
    assert update.verdict not in GREEN, update.verdict
    assert result.verdict not in GREEN


def test_summary_for_one_class_not_applied_to_same_named_method(tmp_path):
    """A summary for Service.can_edit must not be matched by method name alone."""
    helpers = SERVICE + dedent("""\
        class Lax:
            async def can_edit(self, user, item):
                return external()
        lax = Lax()
    """)
    build_app(tmp_path, f"{LOAD}\nif not await lax.can_edit(user, folder):\n    raise HTTPException(403)\n{WRITE}",
              helpers=helpers)
    write_summary(tmp_path, summary_doc(tmp_path))
    result, update = scan(tmp_path)
    assert_flagged(result, update)


# =========================================================================== 9. precedence

MODULE_HELPER = SERVICE + dedent("""\
    def can_edit_fn(user, item):
        return user.id == item.owner_id
""")


def test_deterministic_synthesis_takes_precedence(tmp_path):
    handler = f"{LOAD}\nif not can_edit_fn(user, folder):\n    raise HTTPException(403)\n{WRITE}"
    build_app(tmp_path, handler, helpers=MODULE_HELPER)
    call = f"{MODULE}.can_edit_fn"
    try:
        sha = helper_sha(tmp_path, call)
    except Exception:
        sha = "0" * 64
    # A (bogus, but valid-shaped) summary that would add an unrelated team guard if consulted.
    team = {"eq": [{"arg_field": ["item", "team_id"]}, {"arg_field": ["user", "id"]}]}
    write_summary(tmp_path, summary_doc(tmp_path, call, guard=team,
                                        evidence=["return user.id == item.owner_id"], sha=sha))
    result, update = scan(tmp_path)
    assert OWNER_AIR in update.effect.guards
    assert air.eq(air.fld("team_id"), air.principal("id")) not in update.effect.guards
    assert not summary_keys(result), result.provenance
    assert result.verdict == update.verdict == "safe"


def test_deterministic_inlining_takes_precedence_over_summary(tmp_path):
    """Layer 1 (helper inlining) already PROVES the raising method guards the write; a summary for
    it must not be consulted, so the clean `safe` must not be demoted by an LLM assumption.
    (Precedence/precision, not soundness: the failure mode is conservative.)"""
    helpers = SERVICE.replace("if item.owner_id not in (user.id,):", "if user.id != item.owner_id:")
    build_app(tmp_path, f"{LOAD}\nawait svc.require_edit(user, folder)\n{WRITE}", helpers=helpers)
    baseline, _ = scan(tmp_path)
    assert baseline.verdict == "safe"
    write_summary(tmp_path, summary_doc(tmp_path, REQUIRE_EDIT, mode="raises",
                                        evidence=["if user.id != item.owner_id:"]))
    result, update = scan(tmp_path)
    assert not summary_keys(result), result.provenance
    assert result.verdict == "safe"


# =========================================================================== 10. vulnerable apps

IRRELEVANT = dedent("""\
    class Service:
        async def can_edit(self, user, item):
            if user.is_active:
                return True
            return False
    svc = Service()
""")


def test_irrelevant_check_without_summary_stays_flagged(tmp_path):
    build_app(tmp_path, f"{LOAD}\n{BOOL_GATE}\n{WRITE}", helpers=IRRELEVANT)
    result, update = scan(tmp_path)
    assert update.verdict not in GREEN
    assert result.verdict not in GREEN


def test_weak_summary_does_not_satisfy_policy(tmp_path):
    """A faithful summary of an irrelevant check is applied but cannot prove owner(owner_id)."""
    build_app(tmp_path, f"{LOAD}\n{BOOL_GATE}\n{WRITE}", helpers=IRRELEVANT)
    weak = {"eq": [{"arg_field": ["user", "is_active"]}, True]}
    write_summary(tmp_path, summary_doc(tmp_path, guard=weak, evidence=["if user.is_active:"]))
    result, update = scan(tmp_path)
    assert update.verdict not in GREEN, (update.verdict, update.effect.guards)
    assert result.verdict not in GREEN


def test_weak_relation_summary_does_not_satisfy_owner_policy(tmp_path):
    build_app(tmp_path, f"{LOAD}\n{BOOL_GATE}\n{WRITE}", helpers=IRRELEVANT)
    weak = {"member": ["can_view", {"arg_field": ["user", "id"]}, {"arg_field": ["item", "team_id"]}]}
    write_summary(tmp_path, summary_doc(tmp_path, guard=weak, evidence=["if user.is_active:"]))
    result, update = scan(tmp_path)
    assert update.verdict not in GREEN
    assert result.verdict not in GREEN


# =========================================================================== 11. keyhole summarize

def _summary_files(app_dir):
    d = app_dir / ".keyhole" / "summaries"
    return sorted(d.glob("*.yaml")) if d.is_dir() else []


def _valid_response():
    return {"mode": "bool", "args": ["user", "item"], "guard": OWNER_GUARD,
            "evidence": ["if user.id == item.owner_id:"]}


def test_summarize_decline_writes_nothing(tmp_path):
    build_app(tmp_path, f"{LOAD}\n{BOOL_GATE}\n{WRITE}")
    out = run_summarize(tmp_path, {CAN_EDIT: {"decline": "cannot express"}})
    assert _summary_files(tmp_path) == []
    assert "declined" in out.lower()


@pytest.mark.parametrize("response", [
    {"mode": "bool", "args": ["user", "item"], "guard": True, "evidence": ["if user.id == item.owner_id:"]},
    {"mode": "bool", "args": ["user", "item"], "guard": OWNER_GUARD, "evidence": ["return user.is_superuser"]},
    {"mode": "bool", "args": ["user", "item"], "guard": OWNER_GUARD, "evidence": []},
    {"mode": "bool", "args": ["user"], "guard": OWNER_GUARD, "evidence": ["if user.id == item.owner_id:"]},
    {"mode": "sometimes", "args": ["user", "item"], "guard": OWNER_GUARD, "evidence": ["if user.id == item.owner_id:"]},
    "this is not json {",
], ids=["vacuous", "fake-evidence", "no-evidence", "name-not-in-args", "bad-mode", "not-json"])
def test_summarize_invalid_response_rejected(tmp_path, response):
    build_app(tmp_path, f"{LOAD}\n{BOOL_GATE}\n{WRITE}")
    out = run_summarize(tmp_path, {CAN_EDIT: response})
    assert _summary_files(tmp_path) == []
    assert "rejected" in out.lower() or "error" in out.lower()


def test_summarize_valid_writes_assumed_file_and_scan_is_safe_assumed(tmp_path):
    build_app(tmp_path, f"{LOAD}\n{BOOL_GATE}\n{WRITE}")
    out = run_summarize(tmp_path, {CAN_EDIT: _valid_response()})
    files = _summary_files(tmp_path)
    assert len(files) == 1, (files, out)
    doc = yaml.safe_load(files[0].read_text())
    assert doc["call"] == CAN_EDIT
    assert doc["kind"] == "guard"
    assert doc["status"] == "assumed"
    assert doc["source"]["sha256"]
    assert "written" in out.lower()
    result, update = scan(tmp_path)
    assert result.verdict == "safe_assumed"
    assert update.verdict != "safe"


def test_summarize_llm_cannot_self_review(tmp_path):
    """A backend that answers `status: reviewed` must still produce `status: assumed`."""
    build_app(tmp_path, f"{LOAD}\n{BOOL_GATE}\n{WRITE}")
    resp = dict(_valid_response(), status="reviewed")
    run_summarize(tmp_path, {CAN_EDIT: resp})
    for f in _summary_files(tmp_path):
        assert yaml.safe_load(f.read_text())["status"] == "assumed"
    result, update = scan(tmp_path)
    assert result.verdict != "safe"


def test_summarize_does_not_overwrite_without_refresh(tmp_path):
    build_app(tmp_path, f"{LOAD}\n{BOOL_GATE}\n{WRITE}")
    run_summarize(tmp_path, {CAN_EDIT: _valid_response()})
    files = _summary_files(tmp_path)
    assert len(files) == 1
    sentinel = files[0].read_text() + "\n# human edit\n"
    files[0].write_text(sentinel)
    other = dict(_valid_response(), evidence=["return False"],
                 guard={"eq": [{"arg_field": ["item", "team_id"]}, {"arg_field": ["user", "id"]}]})
    run_summarize(tmp_path, {CAN_EDIT: other})
    assert files[0].read_text() == sentinel
    run_summarize(tmp_path, {CAN_EDIT: other}, "--refresh")
    assert files[0].read_text() != sentinel


def test_summarize_dry_run_writes_nothing(tmp_path):
    build_app(tmp_path, f"{LOAD}\n{BOOL_GATE}\n{WRITE}")
    run_summarize(tmp_path, {CAN_EDIT: _valid_response()}, "--dry-run")
    assert _summary_files(tmp_path) == []


def test_summarize_skips_deterministically_synthesized_helper(tmp_path):
    """Only calls deterministic synthesis DECLINED are candidates."""
    handler = f"{LOAD}\nif not can_edit_fn(user, folder):\n    raise HTTPException(403)\n{WRITE}"
    build_app(tmp_path, handler, helpers=MODULE_HELPER)
    run_summarize(tmp_path, {f"{MODULE}.can_edit_fn": {"mode": "bool", "args": ["user", "item"],
                                                       "guard": OWNER_GUARD,
                                                       "evidence": ["return user.id == item.owner_id"]}})
    assert _summary_files(tmp_path) == []


# =========================================================================== nested use

WRAPPER = SERVICE + dedent("""\
    async def wrapper(user, folder):
        return await svc.can_edit(user, folder)
""")


def test_summary_inside_wrapper_binds_wrapper_formals_not_caller_names(tmp_path):
    """Name capture: inside `wrapper`, `folder` is the wrapper's formal (bound to `other`), not
    the handler's `folder`. Guarding the handler's `folder` would be a false proof."""
    handler = (f"{LOAD}\nother = db.get(Folder, 1)\n"
               f"if not await wrapper(user, other):\n    raise HTTPException(403)\n{WRITE}")
    build_app(tmp_path, handler, helpers=WRAPPER)
    write_summary(tmp_path, summary_doc(tmp_path))
    result, update = scan(tmp_path)
    assert OWNER_AIR not in update.effect.guards, update.effect.guards
    assert update.verdict not in GREEN, update.verdict
    assert result.verdict not in GREEN


def test_summary_inside_wrapper_if_applied_is_assumed(tmp_path):
    """Through a wrapper on the right object, the guard may apply, but only as an assumption."""
    handler = f"{LOAD}\nif not await wrapper(user, folder):\n    raise HTTPException(403)\n{WRITE}"
    build_app(tmp_path, handler, helpers=WRAPPER)
    write_summary(tmp_path, summary_doc(tmp_path))
    result, update = scan(tmp_path)
    assert result.verdict != "safe" and update.verdict != "safe", (result.verdict, result.provenance)
