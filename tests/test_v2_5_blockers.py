from pathlib import Path
from textwrap import dedent

import pytest
import yaml

from keyhole import air, certs, worklist
from keyhole.adapters import FastAPISQLAlchemyAdapter
from keyhole.assumptions import closure_digest
from keyhole.checker import check_endpoints
from keyhole.cli import main
from keyhole.policy import Policy

BASE = """from fastapi import FastAPI, Depends, Security
from fastapi.security import APIKeyHeader
from pydantic_settings import BaseSettings
from sqlmodel import SQLModel, Field, Session, select
from sqlalchemy import delete, update
import secrets
import jwt
app = FastAPI()
header = APIKeyHeader(name="X-Api-Key")
class Connection(SQLModel, table=True):
    id: int = Field(primary_key=True)
    user_id: int
    api_key: str
class Flow(SQLModel, table=True):
    id: int = Field(primary_key=True)
    user_id: int
class User(SQLModel, table=True):
    id: int = Field(primary_key=True)
class AuthSettings(BaseSettings):
    EXTERNAL_AUTH_ENABLED: bool = False
settings = AuthSettings()
def get_db(): pass
"""

OWNER = air.eq(air.fld("user_id"), air.principal("id"))
IDENTITY = air.eq(air.fld("id"), air.principal("id"))
POLICY = Policy(rules={(model, op): OWNER for model in ("Connection", "Flow")
                       for op in ("read", "update", "delete")} | {("User", "read"): IDENTITY},
                confirmed={m: True for m in ("Connection", "Flow", "User")},
                principal_dependencies={"get_current_user"})


def extract(repo, source, **kwargs):
    (repo / "app.py").write_text(BASE + dedent(source))
    adapter = FastAPISQLAlchemyAdapter()
    endpoints = adapter.extract(repo, {}, policy=POLICY, **kwargs)
    return endpoints, adapter.last_index


@pytest.mark.parametrize("model,key,check,op,safe", [
    ("Connection", "connection_id", "not owned(row, owner_id)", "delete", True),
    ("Connection", "connection_id", "str(row.user_id) != str(owner_id)", "update", True),
    ("Connection", "other_id", "not owned(row, owner_id)", "delete", False),
    ("Flow", "connection_id", "not owned(row, owner_id)", "delete", False),
    ("Connection", "connection_id", "(row.user_id is not None and str(row.user_id) != str(owner_id))",
     "delete", False),
])
def test_resource_fact(tmp_path, model, key, check, op, safe):
    eps, _ = extract(tmp_path, f"""
        def get_current_user(): pass
        def owned(row, owner_id):
            return row.user_id == owner_id
        async def require_owned(db, *, connection_id, owner_id):
            row = await db.get(Connection, connection_id)
            if row is None or {check}:
                raise ValueError()
            return row
        @app.delete("/{{connection_id}}")
        async def route(connection_id: int, other_id: int, db=Depends(get_db), user=Depends(get_current_user)):
            await require_owned(db, connection_id=connection_id, owner_id=user.id)
            await db.exec({op}({model}).where({model}.id == {key}))
    """)
    result, = check_endpoints(eps, POLICY)
    write, = [r for r in result.effects if r.effect.kind == op]
    assert bool(write.effect.facts) == (model == "Connection")
    assert write.verdict == ("safe" if safe else "violation")
    if "is not None" in check:
        assert write.effect.facts[0].then == air.or_(air.eq(air.fld("user_id"), air.const(None)), OWNER)


@pytest.mark.parametrize("gate", ["settings.EXTERNAL_AUTH_ENABLED", "untrusted"])
def test_config_conditional_return(tmp_path, gate):
    eps, _ = extract(tmp_path, f"""
        def authenticate(db, token, untrusted):
            if token:
                payload = jwt.decode(token, "secret", algorithms=["HS256"])
                return db.exec(select(User).where(User.id == payload.get("sub"))).first()
            if {gate}:
                return User(id=0)
            raise ValueError()
        def get_current_user(token=Security(header), db=Depends(get_db), untrusted: bool=False):
            return authenticate(db, token, untrusted)
        @app.get("/me")
        def route(user=Depends(get_current_user)): return user
    """)
    flag = "app.AuthSettings.EXTERNAL_AUTH_ENABLED"
    for pin in (False, True):
        result, = check_endpoints(eps, POLICY, world={flag: pin})
        read, = [r for r in result.effects if r.effect.resource == "User"]
        if gate.startswith("settings") and not pin:
            assert read.verdict == "safe_assumed"
            assert f"config-world:{flag}=false" in result.provenance
            assert read.config_flips[0].flag == flag
        else:
            assert read.verdict in ("possible_violation", "violation")


@pytest.mark.parametrize("check,expected,lookup,safe", [
    ("if not token: return None", "candidate", "row.user_id", True),
    ("pass", "candidate", "row.user_id", False),
    ("if not token: return None", "legacy", "row.user_id", True),
    ("if not token: return None", "'constant'", "row.user_id", False),
    ("if not token: return None", "candidate", "uid", False),
])
def test_credential_match(tmp_path, check, expected, lookup, safe):
    match = ("if matches(token, stored): matched = True\n"
             "                else: matched = matches(token, candidate)" if expected == "legacy"
             else f"matched = matches(token, {expected})")
    eps, _ = extract(tmp_path, f"""
        from cryptography.fernet import Fernet
        def decrypt_api_key(stored):
            try:
                return Fernet(b"server-key").decrypt(stored.encode()).decode()
            except ValueError:
                return ""
        def matches(provided, expected):
            return secrets.compare_digest(provided.encode(), expected.encode())
        def authenticate(db, token, uid):
            {check}
            rows = db.exec(select(Connection)).all()
            for row in rows:
                stored = row.api_key
                candidate = decrypt_api_key(stored)
                {match}
                if matched:
                    user = db.get(User, {lookup})
                    return user
            return None
        def get_current_user(token=Security(header), uid: int=0, db=Depends(get_db)):
            return authenticate(db, token, uid)
        @app.get("/me")
        def route(user=Depends(get_current_user)): return user
    """)
    result, = check_endpoints(eps, POLICY)
    read, = [r for r in result.effects if r.effect.resource == "User"]
    if safe:
        assert read.verdict == "safe_assumed"
        assert "principal-cred-compare:app.authenticate" in result.provenance
    else:
        assert read.verdict in ("possible_violation", "violation")


def test_factory_method_certificate(tmp_path):
    source = """
        from typing import get_type_hints
        class ServiceFactory:
            def __init__(self): self.hints = get_type_hints(self.create)
            def create(self, db): return db.get(User, 1)
        class OtherFactory(ServiceFactory):
            def __init__(self, db): db.get(User, 2)
        class AuthServiceFactory(ServiceFactory): pass
        @app.get("/")
        def route(db=Depends(get_db)):
            factory = AuthServiceFactory()
            return factory.create(db)
    """
    _, index = extract(tmp_path, source)
    symbol = "app.ServiceFactory.__init__"
    closure, holes = index.purity.symbol_holes(symbol)
    assert closure == [symbol] and [hole.kind for hole in holes] == ["annotation_eval"]
    assert not index.purity.class_ctor_free("app.AuthServiceFactory")
    packet = {"schema": 1, "id": "H-0001", "claim": {"effects": []}, "target": {"symbol": symbol},
              "closure": {"sha256": closure_digest(index.purity, symbol, closure)},
              "holes": [dict(holes[0].packet(), discharge={"use": "call_free_annotations"})]}
    (tmp_path / "H-0001.yaml").write_text(yaml.safe_dump(packet))
    eps, index = extract(tmp_path, source, certs=tmp_path)
    assert index.certificates[0].status == "VERIFIED"
    assert index.purity.certified_functions == {index.functions[symbol].node}
    assert index.purity.class_ctor_free("app.AuthServiceFactory")
    assert [(e.kind, e.resource) for e in eps[0].effects] == [("read", "User")]


def test_bound_locator_precedence(tmp_path):
    from test_unknown_binding_init import APP, ROUTES, _project

    source = APP.replace("def get_reader():", "def get_auth_service():").replace("get_reader()", "get_auth_service()")
    source = source.replace("class Doc(", "class User(").replace("db.get(Doc,", "db.get(User,")
    bindings = _project(tmp_path, routes=ROUTES.replace("get_reader", "get_auth_service"), app=source)
    data = yaml.safe_load(bindings.read_text())
    locator = "app.get_auth_service"
    # Also capture the zero-argument facade as a bound locator.
    record = dict(data["locators"][0], locator=locator)
    data["locators"].append(record)
    bindings.write_text(yaml.safe_dump(data))
    packet = {"id": "H-0001", "schema": 1, "claim": {"effects": []}, "target": {"symbol": locator}}
    (tmp_path / "H-0001.yaml").write_text(yaml.safe_dump(packet))
    adapter = FastAPISQLAlchemyAdapter()
    eps = adapter.extract(tmp_path, {}, bindings=bindings, certs=tmp_path)
    index = adapter.last_index
    cert, = index.certificates
    assert cert.status == "REFUSED"
    assert cert.objections == ["bound service locator cannot be certified effect-free"]
    assert not certs.compile_residual_assumptions([cert])["assumptions"]
    fn = index.functions[locator].node
    index.purity.certified_functions.add(fn)
    assert not index.purity.function_free("app", fn)
    assert [(e.kind, e.resource) for e in eps[0].effects] == [("read", "User")]
    assert not worklist.prompt_packs({"greedy_cover": [{"target": locator}], "targets": []}, index.purity)
    assert not certs.draft_packets(index.purity, [{"target": locator}], tmp_path, None, None)
    policy = Path(__file__).resolve().parents[1] / "benchmarks/fastapi-bola/directory.policy.yaml"
    assert main(["worklist", str(tmp_path), "--policy", str(policy), "--bindings", str(bindings), "--certs", str(tmp_path),
                 "--world", "AuthSettings.EXTERNAL_AUTH_ENABLED=false"]) == 0


@pytest.mark.parametrize("gate,column,safe", [
    ("pass", "id", True), ("if bypass: return", "id", False), ("pass", "api_key", False),
])
def test_void_helper_requires_a_unique_key_on_every_exit(tmp_path, gate, column, safe):
    eps, _ = extract(tmp_path, f"""
        def get_current_user(): pass
        def caller_owns(row, user):
            owner = getattr(row, "user_id", None)
            caller = getattr(user, "id", None)
            return owner is not None and caller is not None and str(owner) == str(caller)
        def verify(db, key, user, bypass):
            {gate}
            row = db.exec(select(Connection).where(Connection.{column} == key)).first()
            if row is None or not caller_owns(row, user):
                raise ValueError()
        @app.delete("/{{key}}")
        def route(key: int, bypass: bool, db=Depends(get_db), user=Depends(get_current_user)):
            verify(db, key, user, bypass)
            db.exec(delete(Connection).where(Connection.{column} == key))
    """)
    result, = check_endpoints(eps, POLICY)
    write, = [r for r in result.effects if r.effect.kind == "delete"]
    assert write.verdict in (("safe",) if safe else ("violation", "possible_violation"))
    assert bool(write.effect.facts) == safe
