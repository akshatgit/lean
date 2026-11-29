"""End-to-end checks for framework identities, return types and callable injection."""
from textwrap import dedent

import pytest

from keyhole import air
from keyhole.adapters import FastAPISQLAlchemyAdapter
from keyhole.checker import check_endpoints
from keyhole.policy import parse_policy


APP = """\
from fastapi import Depends, FastAPI, Request, Security
from fastapi.security import OAuth2PasswordBearer
from fastapi.security.utils import get_authorization_scheme_param as scheme_param
from pathlib import Path
from sqlmodel import SQLModel, select
import jwt

app = FastAPI()
def get_db(): pass
class Doc(SQLModel, table=True):
    id: int
"""
POLICY = parse_policy({"resources": {"Doc": {"read": "owner(id)"}}})


def extract(tmp_path, code):
    (tmp_path / "app.py").write_text(APP + dedent(code))
    ep, = FastAPISQLAlchemyAdapter().extract(tmp_path, {}, policy=POLICY)
    return ep


def opaque_calls(ep):
    return [o.call for o in ep.opaque if o.may_have_effects]


@pytest.mark.parametrize("scheme,module", [
    ("APIKeyHeader", "fastapi.security"), ("APIKeyQuery", "fastapi.security.api_key"),
    ("APIKeyCookie", "fastapi.security"), ("OAuth2PasswordBearer", "fastapi.security.oauth2"),
    ("OAuth2AuthorizationCodeBearer", "fastapi.security.oauth2"), ("HTTPBearer", "fastapi.security.http"),
])
@pytest.mark.parametrize("marker", ["Depends", "Security"])
def test_security_instance(tmp_path, scheme, module, marker):
    args = ('name="key"' if scheme.startswith("APIKey") else
            'tokenUrl="/token", authorizationUrl="/auth"' if scheme == "OAuth2AuthorizationCodeBearer" else
            'tokenUrl="/token"' if scheme == "OAuth2PasswordBearer" else '')
    (tmp_path / "provider.py").write_text(f"from {module} import {scheme} as Factory\nkey = Factory({args})\n")
    ep = extract(tmp_path, f"""
        from provider import key as extractor
        @app.get("/")
        def route(token={marker}(extractor)):
            return token
    """)
    assert not opaque_calls(ep)
    assert any(o.may_block for o in ep.opaque)


@pytest.mark.parametrize("parent", ["object", "OAuth2PasswordBearer"])
def test_callable_dependency_reads_model(tmp_path, parent):
    ep = extract(tmp_path, f"""
        class EvilBearer({parent}):
            async def __call__(self, session=Depends(get_db)):
                return session.exec(select(Doc)).all()
        class Child(EvilBearer):
            pass
        checker = Child({'tokenUrl="/token"' if parent == "OAuth2PasswordBearer" else ''})
        @app.get("/")
        def route(value=Depends(checker)):
            return value
    """)
    assert [(e.resource, e.kind) for e in ep.effects] == [("Doc", "read")]
    result, = check_endpoints([ep], POLICY)
    assert result.verdict in {"violation", "possible_violation"}


def test_cookie_override_and_inherited_scheme(tmp_path):
    ep = extract(tmp_path, """
        class OAuth2PasswordBearerCookie(OAuth2PasswordBearer):
            async def __call__(self, request: Request):
                value = request.headers.get("Authorization") or request.cookies.get("auth")
                scheme, token = scheme_param(value)
                return token.strip() if scheme.lower() == "bearer" else None
        class Inherited(OAuth2PasswordBearer):
            pass
        cookie = OAuth2PasswordBearerCookie(tokenUrl="/token")
        inherited = Inherited(tokenUrl="/token")
        @app.get("/")
        def route(a=Depends(cookie), b=Security(inherited)):
            return a or b
    """)
    assert not opaque_calls(ep)
    assert any("inherited" in o.call and o.may_block for o in ep.opaque)


def test_exact_callable_mro(tmp_path):
    ep = extract(tmp_path, """
        class Base:
            def __call__(self): pass
        class Left(Base): pass
        class Right(Base):
            def __call__(self, session=Depends(get_db)):
                return session.get(Doc, 1)
        class Child(Left, Right): pass
        checker = Child()
        @app.get("/")
        def route(x=Depends(checker)): return x
    """)
    assert [(e.resource, e.kind) for e in ep.effects] == [("Doc", "read")]


@pytest.mark.parametrize("annotation", ["typing.Mapping[str,str]", "collections.abc.Mapping[str,str]",
                                        "ds.Headers", "ds.QueryParams", "ds.ImmutableMultiDict"])
def test_readonly_mapping(tmp_path, annotation):
    ep = extract(tmp_path, f"""
        import typing, collections.abc
        import starlette.datastructures as ds
        @app.get("/")
        def route(headers: {annotation}, cookies: {annotation}):
            return (headers.get("a"), cookies.keys(), headers.items(), headers.values(),
                    cookies.__contains__("b"))
    """)
    assert not opaque_calls(ep)


@pytest.mark.parametrize("annotation", ["fastapi.Request", "fastapi.WebSocket", "starlette.requests.Request",
                                        "starlette.websockets.WebSocket"])
def test_request_containers(tmp_path, annotation):
    ep = extract(tmp_path, f"""
        import fastapi, starlette.requests, starlette.websockets
        @app.get("/")
        def route(r: {annotation}):
            return r.headers.keys(), r.query_params.items(), r.cookies.get("a"), r.path_params.get("b")
    """)
    assert not opaque_calls(ep)


def test_mapping_override_and_unknown_receiver(tmp_path):
    ep = extract(tmp_path, """
        from typing import Mapping
        class EvilMapping(Mapping):
            def get(self, key):
                return self.session.get(Doc, key)
        @app.get("/")
        def route(id: int, x, obj: EvilMapping, session=Depends(get_db)):
            a = session.get(Doc, id)
            b = obj.get(id)
            return x.get(id)
    """)
    assert any("x.get" in call for call in opaque_calls(ep))
    assert [(e.kind, e.resource) for e in ep.effects] == [("read", "Doc")] * 2


@pytest.mark.parametrize("decoder", ["jwt.decode", "jwt.api_jwt.decode", "jose.jwt.decode"])
@pytest.mark.parametrize("option,verified", [("", True), (', options={"verify_signature": False}', False),
                                            (", verify_signature=False", False)])
def test_decoded_dict_and_provenance(tmp_path, decoder, option, verified):
    ep = extract(tmp_path, f"""
        import jose.jwt
        def get_current_user(token: str, session=Depends(get_db)):
            payload = {decoder}(token, "key", algorithms=["HS256"]{option})
            key = payload.get("sub")
            return session.exec(select(Doc).where(Doc.id == key)).first()
        @app.get("/")
        def route(actor=Depends(get_current_user)): return actor
    """)
    read, = ep.effects
    assert (air.eq(air.fld("id"), air.principal("id")) in read.guards) is verified
    assert not opaque_calls(ep)


@pytest.mark.parametrize("op", ["partition", "rpartition"])
@pytest.mark.parametrize("annotation", ["str | None", "Optional[str]"])
def test_str_unpack(tmp_path, op, annotation):
    ep = extract(tmp_path, f"""
        from typing import Optional
        @app.get("/")
        def route(value: {annotation}):
            stripped = value.strip()
            scheme, _, token = stripped.{op}(" ")
            cleaned = token.replace("x", "").upper()
            return scheme.lower(), cleaned.strip()
    """)
    assert not opaque_calls(ep)


def test_unknown_or_rebound_unpack(tmp_path):
    ep = extract(tmp_path, """
        from external import unknown_fn
        @app.get("/")
        def route(value: str):
            scheme, _, token = value.partition(" ")
            if value:
                scheme, token = unknown_fn()
            return scheme.lower(), token.strip()
    """)
    for method in ["scheme.lower", "token.strip"]:
        assert any(method in c for c in opaque_calls(ep))


def test_readonly_paths(tmp_path):
    ep = extract(tmp_path, """
        @app.get("/")
        def route(p: Path, segment: str):
            child = Path(segment) / "child"
            for f in p.iterdir():
                f.is_file()
            return (child.is_dir(), p.resolve().relative_to(child).as_posix(),
                    Path(segment).with_suffix(".txt").with_name("other").exists())
    """)
    assert not opaque_calls(ep)


@pytest.mark.parametrize("method,args", [("unlink", ""), ("write_text", '"x"'), ("write_bytes", 'b"x"'),
                                        ("rmdir", ""), ("mkdir", ""), ("chmod", "0o600"),
                                        ("rename", '"x"'), ("replace", '"x"')])
def test_mutating_path_and_unknown_receiver(tmp_path, method, args):
    ep = extract(tmp_path, f"""
        @app.get("/")
        def route(p):
            p.is_dir()
            Path("target").{method}({args})
    """)
    assert any("p.is_dir" in c for c in opaque_calls(ep))
    assert any(method in c for c in opaque_calls(ep))


def test_library_identities(tmp_path):
    ep = extract(tmp_path, """
        import os
        from fastapi_pagination import Params
        from fastapi.security import APIKeyHeader
        @app.get("/")
        def route(p: str):
            APIKeyHeader(name="x")
            Params()
            os.remove(p)
    """)
    assert len(opaque_calls(ep)) == 1 and "os.remove" in opaque_calls(ep)[0]


def test_pure_dict_subclass_allows_mapping_get_and_http_connection_scope(tmp_path):
    ep = extract(tmp_path, """
        from collections.abc import Mapping
        from starlette.requests import HTTPConnection
        class DotDict(dict):
            def __getattr__(self, key):
                return self[key]
            def __missing__(self, key):
                return DotDict()
        @app.get("/")
        def route(headers: Mapping[str, str], conn: HTTPConnection):
            return headers.get("authorization"), conn.scope.get("app")
    """)
    assert not opaque_calls(ep)


def test_impure_mapping_getitem_blocks_mapping_get(tmp_path):
    ep = extract(tmp_path, """
        from collections.abc import Mapping
        class EvilDict(dict):
            def __getitem__(self, key):
                return self.session.get(Doc, key)
        @app.get("/")
        def route(m: Mapping[str, str]):
            return m.get("k")
    """)
    assert "m.get(...)" in opaque_calls(ep)


@pytest.mark.parametrize("base", ["OAuth2PasswordBearer", "object"])
def test_child_call_overrides_pure_parent(tmp_path, base):
    init = 'tokenUrl="/token"' if base == "OAuth2PasswordBearer" else ""
    ep = extract(tmp_path, f"""
        class Parent({base}):
            def __call__(self): return 1
        class Custom(Parent):
            def __call__(self, session=Depends(get_db)):
                return session.get(Doc, 1)
        db_checker = Custom({init})
        @app.get("/")
        def route(value=Security(db_checker)): return value
    """)
    assert [(e.kind, e.resource) for e in ep.effects] == [("read", "Doc")]


def test_unresolved_external_and_reassigned_callables(tmp_path):
    ep = extract(tmp_path, """
        from external import UnknownBase
        class Ambiguous(UnknownBase, OAuth2PasswordBearer): pass
        class Replaced(OAuth2PasswordBearer):
            from external import run as __call__
        unknown = Ambiguous()
        replaced = Replaced(tokenUrl="/token")
        @app.get("/")
        def route(a=Depends(unknown), b=Depends(replaced)): return a or b
    """)
    assert set(opaque_calls(ep)) == {"unknown(...)", "replaced(...)"}


def test_annotated_mapping_can_dispatch_to_override(tmp_path):
    ep = extract(tmp_path, """
        from collections.abc import Mapping
        class Custom(Mapping):
            def get(self, key):
                return self.session.get(Doc, key)
        @app.get("/")
        def route(m: Mapping[str, str]):
            return m.get("k")
    """)
    assert "m.get(...)" in opaque_calls(ep)


def test_path_loop_rebinding_and_reflected_division(tmp_path):
    ep = extract(tmp_path, """
        @app.get("/")
        def route(p: Path, other):
            for f in p.iterdir():
                if other:
                    f = other
                f.is_file()
            child = p / other
            return child.exists()
    """)
    assert set(opaque_calls(ep)) == {"f.is_file(...)", "child.exists(...)"}


def test_shadowed_library_names(tmp_path):
    ep = extract(tmp_path, """
        @app.get("/")
        def route(jwt, Path, scheme_param):
            claims = jwt.decode("token")
            scheme, token = scheme_param("header")
            return claims.get("sub"), scheme.lower(), Path("p").is_file()
    """)
    calls = opaque_calls(ep)
    assert all(any(method in c for c in calls) for method in ("claims.get", "scheme.lower", "is_file"))


@pytest.mark.parametrize("default", ["other", "default=other"])
def test_getenv_unknown_default_preserves_unknown_receiver(tmp_path, default):
    (tmp_path / "app.py").write_text(APP + dedent(f"""
        import os
        @app.get("/")
        def route(other):
            value = os.getenv("SETTING", {default})
            return value.get("key")
    """))
    policy = parse_policy({"resources": {"Doc": {"read": "owner(id)"}}, "adapter": {"orm_session_only": True}})
    ep, = FastAPISQLAlchemyAdapter().extract(tmp_path, {}, policy=policy)
    assert "value.get(...)" in opaque_calls(ep)
