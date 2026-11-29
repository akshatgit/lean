from textwrap import dedent, indent

import pytest
import yaml

from keyhole import air
from keyhole.adapters import FastAPISQLAlchemyAdapter
from keyhole.checker import check_endpoints
from keyhole.guard_summaries import source_for
from keyhole.policy import Policy
from keyhole.summaries import load_summaries


def application(root, body):
    source = dedent("""\
        from fastapi import FastAPI, Depends
        from sqlmodel import SQLModel, Session
        from vendor import context
        app = FastAPI()

        class Role(SQLModel, table=True):
            id: int
            name: str

        class Service:
            async def admin(self, user, *, resource="role"):
                return user.check(resource)
        service = Service()

        def get_current_user(): pass
        def get_db(): pass

        @app.patch("/role/{id}")
        async def handler(id: int, user=Depends(get_current_user), db: Session=Depends(get_db)):
            role = db.get(Role, id)
    """) + indent(dedent(body).strip(), "    ") + "\n"
    path = root / "app.py"
    path.write_text(source)
    call = "app.Service.admin"
    helper = source_for(root, "app.py", call)
    directory = root / ".keyhole/summaries"
    directory.mkdir(parents=True)
    (directory / f"{call}.yaml").write_text(yaml.safe_dump({
        "call": call, "kind": "guard", "args": helper.args, "mode": "bool", "status": "assumed",
        "guard": {"member": ["admin", {"arg_field": ["user", "id"]}, {"arg": "resource"}]},
        "source": {"file": "app.py", "sha256": helper.sha256},
        "evidence": ["return user.check(resource)"],
        "drafted_by": {"backend": "fake", "model": "unknown", "at": "2026-11-27T00:00:00Z"},
    }))
    return path


def verdict(root, summaries):
    rule = air.member("admin", air.principal("id"), air.const("role"))
    policy = Policy(rules={("Role", "update"): rule, ("Role", "read"): True},
                    confirmed={"Role": True}, principal_dependencies={"get_current_user"})
    ep, = FastAPISQLAlchemyAdapter().extract(root, summaries, policy=policy)
    result, = check_endpoints([ep], policy)
    update, = [effect for effect in result.effects if effect.effect.kind == "update"]
    return update, ep


@pytest.mark.parametrize(("body", "guarded"), [
    ("""
        with context():
            if await service.admin(user):
                role.name = "updated"
    """, True),
    ("""
        with context():
            if not await service.admin(user):
                raise RuntimeError()
        role.name = "updated"
    """, False),
])
def test_truthy_branch_in_suppressing_context(tmp_path, body, guarded):
    application(tmp_path, body)
    update, _ = verdict(tmp_path, load_summaries(tmp_path))
    assert (update.verdict == "safe_assumed") == guarded
    assert bool(update.effect.guards) == guarded


def test_source_rechecked_when_loaded_mapping_is_reused(tmp_path):
    path = application(tmp_path, """
        if await service.admin(user):
            role.name = "updated"
    """)
    loaded = load_summaries(tmp_path)
    path.write_text(path.read_text().replace("return user.check(resource)", "return True"))
    update, ep = verdict(tmp_path, loaded)
    assert update.effect.guards == []
    assert any("stale summary" in c.expression for c in ep.unmodeled_checks)
