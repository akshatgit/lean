from textwrap import dedent

import pytest

from keyhole import air
from keyhole.adapters import FastAPISQLAlchemyAdapter
from keyhole.policy import parse_policy


def extract(tmp_path, functions, trusted=False):
    (tmp_path / "app.py").write_text(dedent("""\
        from fastapi import Depends, FastAPI, Security
        from fastapi.security import APIKeyHeader, APIKeyQuery
        from enum import Enum
        from sqlmodel import Field, SQLModel, col, select
        from external import log_auth
        app = FastAPI()
        header = APIKeyHeader(name="X-Api-Key")
        query = APIKeyQuery(name="key")
        def get_db(): pass
        class User(SQLModel, table=True):
            api_key: str = Field(primary_key=True)
            id: int
            status: str
        class Mode(str, Enum):
            LIVE = "LIVE"
            DRAFT = "DRAFT"
        """) + dedent(functions))
    policy = parse_policy({"principal": {"dependencies": ["get_current_user"] if trusted else []},
                           "resources": {"User": {"read": "owner(id)"}}})
    endpoint, = FastAPISQLAlchemyAdapter().extract(tmp_path, {}, policy=policy)
    return endpoint


@pytest.mark.parametrize("trusted", [False, True])
def test_only_returned_credential_read_is_self(tmp_path, trusted):
    ep = extract(tmp_path, """
        def get_current_user(uid: int, token=Security(header), db=Depends(get_db)):
            sibling = db.get(User, uid)
            log_auth()
            actor = db.get(User, token)
            return actor
        @app.get("/{uid}")
        def route(uid: int, actor=Depends(get_current_user)):
            return 1
    """, trusted)
    sibling, actor = ep.effects
    assert sibling.selector == air.eq(air.fld("api_key"), air.param("uid"))
    assert not sibling.guards
    assert actor.guards == [air.eq(air.fld("id"), air.principal("id"))]
    assert any(o.call == "log_auth(...)" for o in ep.opaque)


@pytest.mark.parametrize("argument", ["uid: str", "uid=Security(query)"])
def test_request_key_does_not_authenticate_returned_row(tmp_path, argument):
    ep = extract(tmp_path, f"""
        def get_current_user({argument}, db=Depends(get_db)):
            actor = db.get(User, uid)
            return actor
        @app.get("/{{uid}}")
        def route(uid: str, actor=Depends(get_current_user)):
            return actor
    """, True)
    effect, = ep.effects
    assert effect.resource == "User" and not effect.guards


@pytest.mark.parametrize(("predicate", "expected"), [
    ("col(User.status).in_(('a','b'))", air.or_(*(air.eq(air.fld("status"), air.const(s)) for s in "ab"))),
    ("User.status == Mode.LIVE", air.eq(air.fld("status"), air.const("LIVE"))),
    ("((User.status == 'a') & (User.id != 0)) | User.status.in_(['b'])",
     air.or_(air.eq(air.fld("status"), air.const("a")), air.eq(air.fld("status"), air.const("b")))),
    ("(User.status == 'a') | (User.id != 0)", True),
    ("User.status.in_(['a', unknown()])", True),
    ("True", True),
    ("User.status == User.status", True),
    ("(User.status == Mode.LIVE) or True", True),
])
def test_sql_selector(tmp_path, predicate, expected):
    ep = extract(tmp_path, f"""
        @app.get("/")
        def route(db=Depends(get_db)):
            return db.exec(select(User).where({predicate})).all()
    """)
    read, = ep.effects
    assert read.selector == expected


@pytest.mark.parametrize("forward", [True, False])
def test_nested_credential_must_reach_endpoint_principal(tmp_path, forward):
    wrapper = "return user" if forward else "return db.get(User, uid)"
    ep = extract(tmp_path, f"""
        def get_inner_user(token=Security(header), db=Depends(get_db)):
            return db.get(User, token)
        def get_current_user(uid: str, user=Depends(get_inner_user), db=Depends(get_db)):
            {wrapper}
        @app.get("/{{uid}}")
        def route(uid: str, actor=Depends(get_current_user)):
            return actor
    """, True)
    assert bool(ep.effects[0].guards) is forward
    assert all(not e.guards for e in ep.effects[1:])


@pytest.mark.parametrize("trusted", [False, True])
def test_header_only_authentication_opaque_boundary(tmp_path, trusted):
    ep = extract(tmp_path, """
        def get_current_user(token=Security(header), db=Depends(get_db)):
            log_auth()
            return db.exec(select(User).where(User.api_key == token)).first()
        @app.get("/")
        def route(actor=Depends(get_current_user)):
            return actor
    """, trusted)
    effect, = ep.effects
    assert effect.guards == [air.eq(air.fld("id"), air.principal("id"))]
    assert bool(ep.opaque) is (not trusted)


def test_nonunique_credential_search_does_not_scope_all_matches(tmp_path):
    ep = extract(tmp_path, """
        def get_current_user(token=Security(header), db=Depends(get_db)):
            return db.exec(select(User).where(User.status == token)).first()
        @app.get("/")
        def route(actor=Depends(get_current_user)):
            return actor
    """, True)
    read, = ep.effects
    assert read.selector == air.eq(air.fld("status"), air.param("token"))
    assert not read.guards
