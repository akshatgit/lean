"""Caller-row identity through principal dependencies with several return paths.

A principal dependency's reads get the identity guard only when EVERY non-None,
non-raising return path hands back a row fetched by a credential- or
configuration-keyed lookup (or a DTO copy of one, or the principal it was given).
A row keyed by a request parameter on any path defeats the guard for all paths."""
from textwrap import dedent

import pytest

from keyhole import air
from keyhole.adapters import FastAPISQLAlchemyAdapter
from keyhole.adapters import fastapi_sqla
from keyhole.policy import parse_policy

HEADER = """\
import jwt
from fastapi import Depends, FastAPI, Security
from fastapi.security import APIKeyHeader
from pydantic_settings import BaseSettings
from sqlmodel import Field, SQLModel, select
app = FastAPI()
header = APIKeyHeader(name="X-Api-Key", auto_error=False)
SECRET_KEY = "k"
def get_db(): pass
class User(SQLModel, table=True):
    id: int = Field(primary_key=True)
    username: str
    api_key: str
class UserRead(SQLModel):
    id: int
    username: str
class AuthSettings(BaseSettings):
    SUPERUSER: str = "admin"
    AUTO_LOGIN: bool = False
settings = AuthSettings()
def by_key(db, key: str):
    return db.exec(select(User).where(User.api_key == key)).first()
def by_name(db, name: str):
    return db.exec(select(User).where(User.username == name)).first()
def by_id(db, uid):
    return db.exec(select(User).where(User.id == uid)).first()
"""
IDENTITY = air.eq(air.fld("id"), air.principal("id"))


def extract(tmp_path, body):
    (tmp_path / "app.py").write_text(HEADER + dedent(body))
    pol = parse_policy({"resources": {"User": {"read": "owner(id)"}}})
    eps = FastAPISQLAlchemyAdapter().extract(tmp_path, {}, policy=pol)
    return next(ep for ep in eps if ep.path == "/me")


def guarded(ep):
    reads = [e for e in ep.effects if e.resource == "User" and e.kind == "read"]
    assert reads
    return [IDENTITY in e.guards for e in reads]


MULTI = """
        def authenticate(db, key):
            if key:
                user = by_key(db, key)
                if user is None:
                    raise ValueError("bad key")
                return user
            if settings.AUTO_LOGIN:
                return by_name(db, settings.SUPERUSER)
            raise ValueError("no credentials")
"""


def test_every_path_credential_or_config_keyed(tmp_path):
    ep = extract(tmp_path, MULTI + """
        def get_current_user(token=Security(header), db=Depends(get_db)):
            return authenticate(db, token)
        @app.get("/me")
        def route(current_user=Depends(get_current_user)):
            return 1
    """)
    assert guarded(ep) == [True, True]
    assert "principal-return:get_current_user" in ep.assumptions


def test_one_request_keyed_path_defeats_all(tmp_path):
    ep = extract(tmp_path, MULTI.replace(
        'raise ValueError("no credentials")', "return by_id(db, uid)").replace(
        "def authenticate(db, key):", "def authenticate(db, key, uid):") + """
        def get_current_user(uid: int, token=Security(header), db=Depends(get_db)):
            return authenticate(db, token, uid)
        @app.get("/me")
        def route(current_user=Depends(get_current_user)):
            return 1
    """)
    assert not any(guarded(ep))
    assert "principal-return:get_current_user" not in ep.assumptions


def test_reassigned_on_one_path_is_not_merged(tmp_path):
    # u = A(); if c: u = B(uid); return u  -- A must not look like a self-read.
    ep = extract(tmp_path, """
        def get_current_user(uid: int, flag: bool, token=Security(header), db=Depends(get_db)):
            u = by_key(db, token)
            if flag:
                u = by_id(db, uid)
            return u
        @app.get("/me")
        def route(current_user=Depends(get_current_user)):
            return 1
    """)
    assert not any(guarded(ep))


def test_request_param_through_hash_is_not_a_credential(tmp_path):
    ep = extract(tmp_path, """
        import hashlib
        def h(value: str) -> str:
            return hashlib.sha256(value.encode()).hexdigest()
        def get_current_user(name: str, db=Depends(get_db)):
            return db.exec(select(User).where(User.api_key == h(name))).first()
        @app.get("/me")
        def route(current_user=Depends(get_current_user)):
            return 1
    """)
    reads = [e for e in ep.effects if e.resource == "User"]
    assert all(getattr(e, "_key_origin", None) != ("cred",) for e in reads)
    assert "principal-return:get_current_user" not in ep.assumptions


def test_credential_through_hash_helper(tmp_path):
    ep = extract(tmp_path, """
        import hashlib
        def h(value: str) -> str:
            return hashlib.sha256(value.encode()).hexdigest()
        def lookup(db, key):
            digest = h(key)
            return db.exec(select(User).where(User.api_key_hash == digest)).first()
        def get_current_user(token=Security(header), db=Depends(get_db)):
            user = lookup(db, token)
            if user is None:
                raise ValueError()
            return user
        @app.get("/me")
        def route(current_user=Depends(get_current_user)):
            return 1
    """)
    assert guarded(ep) == [True]


def test_dto_copy_preserves_identity(tmp_path):
    ep = extract(tmp_path, MULTI + """
        def get_current_user(token=Security(header), db=Depends(get_db)):
            user = authenticate(db, token)
            return UserRead.model_validate(user, from_attributes=True)
        @app.get("/me")
        def route(current_user=Depends(get_current_user)):
            return 1
    """)
    assert guarded(ep) == [True, True]


def test_model_copy_with_update_is_not_identity(tmp_path):
    ep = extract(tmp_path, MULTI + """
        def get_current_user(uid: int, token=Security(header), db=Depends(get_db)):
            user = authenticate(db, token)
            return user.model_copy(update={"id": uid})
        @app.get("/me")
        def route(current_user=Depends(get_current_user)):
            return 1
    """)
    assert not any(guarded(ep))


def test_wrapper_returning_its_principal(tmp_path):
    ep = extract(tmp_path, MULTI + """
        class Svc:
            def check_active(self, current_user):
                if not current_user:
                    return None
                return current_user
        svc = Svc()
        def get_current_user(token=Security(header), db=Depends(get_db)):
            return authenticate(db, token)
        def get_current_active_user(user=Depends(get_current_user)):
            result = svc.check_active(user)
            if result is None:
                raise ValueError("inactive")
            return result
        @app.get("/me")
        def route(current_user=Depends(get_current_active_user)):
            return 1
    """)
    assert guarded(ep) == [True, True]


def test_wrapper_returning_other_row_is_not_identity(tmp_path):
    ep = extract(tmp_path, MULTI + """
        def get_current_user(token=Security(header), db=Depends(get_db)):
            return authenticate(db, token)
        def get_current_active_user(uid: int, user=Depends(get_current_user), db=Depends(get_db)):
            other = by_id(db, uid)
            if other is not None:
                return other
            return user
        @app.get("/me")
        def route(current_user=Depends(get_current_active_user)):
            return 1
    """)
    reads = [e for e in ep.effects if e.resource == "User" and e.kind == "read"]
    other, = [e for e in reads if e.selector == air.eq(air.fld("id"), air.param("uid"))]
    assert IDENTITY not in other.guards
    # It returns a request-chosen row on one path: it is a loader, not the caller.
    assert ep.principal_binding is None


@pytest.mark.parametrize(("decode", "expected"), [
    ('jwt.decode(token, SECRET_KEY, algorithms=["HS256"])', True),
    ('jwt.decode(token, SECRET_KEY, algorithms=["HS256"], options={"verify_signature": False})', False),
    ('jwt.decode(token, key, algorithms=["HS256"])', False),      # key from the request
    ('jwt.decode(token, SECRET_KEY)', False),                      # no algorithm pinning
])
def test_verified_jwt_claims_key_the_caller(tmp_path, decode, expected):
    ep = extract(tmp_path, f"""
        def get_current_user(key: str, token=Security(header), db=Depends(get_db)):
            payload = {decode}
            uid = payload.get("sub")
            user = by_id(db, uid)
            if user is None:
                raise ValueError()
            return user
        @app.get("/me")
        def route(current_user=Depends(get_current_user)):
            return 1
    """)
    assert guarded(ep) == [expected]


def test_raw_token_as_row_id_is_not_identity(tmp_path):
    # An attacker-supplied "credential" used directly as a user id is an IDOR.
    ep = extract(tmp_path, """
        def get_current_user(token=Security(header), db=Depends(get_db)):
            user = by_id(db, token)
            if user is None:
                raise ValueError()
            return user
        @app.get("/me")
        def route(current_user=Depends(get_current_user)):
            return 1
    """)
    assert not any(guarded(ep))


def test_principal_chain_depth_extension_is_recorded(tmp_path, monkeypatch):
    monkeypatch.setattr(fastapi_sqla, "MAX_HELPER_DEPTH", 2)
    monkeypatch.setattr(fastapi_sqla, "PRINCIPAL_CHAIN_EXTRA_DEPTH", 4)
    ep = extract(tmp_path, MULTI + """
        def a(db, key):
            return b(db, key)
        def b(db, key):
            return authenticate(db, key)
        def get_current_user(token=Security(header), db=Depends(get_db)):
            return a(db, token)
        @app.get("/me")
        def route(current_user=Depends(get_current_user)):
            return 1
    """)
    assert guarded(ep) == [True, True]
    assert "depth:principal-chain" in ep.assumptions
    assert not any(o.reason == "recursion_or_depth_limit" for o in ep.opaque)


def test_depth_extension_not_used_off_the_principal_chain(tmp_path, monkeypatch):
    monkeypatch.setattr(fastapi_sqla, "MAX_HELPER_DEPTH", 2)
    monkeypatch.setattr(fastapi_sqla, "PRINCIPAL_CHAIN_EXTRA_DEPTH", 4)
    ep = extract(tmp_path, """
        def a(db, uid):
            return b(db, uid)
        def b(db, uid):
            return c(db, uid)
        def c(db, uid):
            return by_id(db, uid)
        @app.get("/me")
        def route(uid: int, db=Depends(get_db)):
            a(db, uid)
            return 1
    """)
    assert any(o.reason == "recursion_or_depth_limit" for o in ep.opaque)
    assert "depth:principal-chain" not in ep.assumptions


def test_unresolved_key_is_not_absorbed_by_name(tmp_path):
    # Selector widens to `true` (the key is an unmodeled transform of a request
    # value); the name-based identity must not treat it as the caller (step 1d Risk).
    ep = extract(tmp_path, """
        from external import transform
        def get_current_user(uid: int, db=Depends(get_db)):
            user = by_id(db, transform(uid))
            if user is None:
                raise ValueError()
            return user
        @app.get("/me")
        def route(current_user=Depends(get_current_user)):
            return 1
    """)
    assert not any(guarded(ep))


def test_result_object_carrying_the_row(tmp_path):
    ep = extract(tmp_path, """
        from dataclasses import dataclass
        import hashlib
        @dataclass
        class AuthResult:
            user: User
            source: str
        class ApiKey(SQLModel, table=True):
            id: int = Field(primary_key=True)
            api_key_hash: str
            user_id: int
        def check_key(db, api_key):
            digest = hashlib.sha256(api_key.encode()).hexdigest()
            key_row = db.exec(select(ApiKey).where(ApiKey.api_key_hash == digest)).first()
            if key_row is None:
                return None
            user = db.get(User, key_row.user_id)
            if user is None:
                return None
            return AuthResult(user=user, source="db")
        def get_current_user(token=Security(header), db=Depends(get_db)):
            result = check_key(db, token)
            if not result:
                raise ValueError()
            return UserRead.model_validate(result.user, from_attributes=True)
        @app.get("/me")
        def route(current_user=Depends(get_current_user)):
            return 1
    """)
    assert guarded(ep) == [True]


def test_result_object_with_request_row_is_not_identity(tmp_path):
    ep = extract(tmp_path, """
        from dataclasses import dataclass
        @dataclass
        class AuthResult:
            user: User
        def check(db, uid):
            user = db.get(User, uid)
            return AuthResult(user=user)
        def get_current_user(uid: int, db=Depends(get_db)):
            return check(db, uid).user
        @app.get("/me")
        def route(current_user=Depends(get_current_user)):
            return 1
    """)
    assert not any(guarded(ep))
