import json
from textwrap import dedent

import pytest

from keyhole import air, report
from keyhole.adapters import FastAPISQLAlchemyAdapter
from keyhole.checker import check_endpoints, summarize_config_invariants
from keyhole.discharge import run_refuters
from keyhole.policy import parse_policy


BASE = """from fastapi import Depends, FastAPI, Request
from fastapi.security import APIKeyHeader
from sqlmodel import SQLModel, Field, select
from sqlalchemy.ext.asyncio import async_sessionmaker
from pydantic_settings import BaseSettings
import importlib
app = FastAPI()
scheme = APIKeyHeader(name="X-Api-Key")
class User(SQLModel, table=True):
    id: int = Field(primary_key=True)
    api_key: str
    role: str
class Doc(SQLModel, table=True):
    id: int = Field(primary_key=True)
    owner_id: int
class AuthSettings(BaseSettings):
    EXTERNAL_AUTH_ENABLED: bool = False
    AUTO_LOGIN: bool = False
settings = AuthSettings()
def get_db(): pass
"""
PROVIDER = """
def get_user(token=Depends(scheme), db=Depends(get_db)):
    return db.exec(select(User).where(User.api_key == token)).first()
"""
ROUTE = """
@app.get("/me")
def me(user=Depends(get_active), db=Depends(get_db)):
    return db.exec(select(Doc).where(Doc.owner_id == user.id)).first()
"""
FLAG = "app.AuthSettings.EXTERNAL_AUTH_ENABLED"


def scan(tmp_path, source, *, world=None, mode="isolate", rule="owner(owner_id)"):
    (tmp_path / "app.py").write_text(BASE + dedent(source))
    policy = parse_policy({"principal": {"dependencies": ["get_user", "get_active"]},
                           "resources": {"Doc": {"confirmed": True, "read": rule, "update": rule}}})
    adapter = FastAPISQLAlchemyAdapter()
    eps = adapter.extract(tmp_path, {}, policy=policy, world=world, auth_boundary=mode)
    return check_endpoints(eps, policy, world=world), adapter.last_index, policy


@pytest.mark.parametrize("pin,opaque", [(None, True), ("true", True), ("false", False)])
def test_dead_branch(tmp_path, pin, opaque):
    results, _, _ = scan(tmp_path, """
        @app.get("/")
        def route(name: str):
            enabled = settings.EXTERNAL_AUTH_ENABLED
            if enabled:
                importlib.import_module(name)
        """, world={FLAG: pin} if pin else {})
    r, = results
    assert bool(r.endpoint.opaque) is opaque
    if not opaque:
        assert r.verdict == "no_effects_assumed"
        assert f"config-world:{FLAG}=false" in r.provenance
        assert summarize_config_invariants(results)[0]["kind"] == "world_pruned"


def test_effectful_test(tmp_path):
    results, _, _ = scan(tmp_path, """
        @app.get("/")
        def route(name: str):
            if check_db() and settings.EXTERNAL_AUTH_ENABLED:
                importlib.import_module(name)
        """, world={FLAG: "false"})
    assert results[0].endpoint.opaque and not results[0].endpoint.world_pruned


@pytest.mark.parametrize("guard,rule,expected", [
    ("", "owner(owner_id)", "safe_assumed"),
    ('if user.role != "admin": raise ValueError()', "principal.role == 'admin'", "safe_assumed"),
    ("", "principal.role == 'admin'", "violation"),
])
def test_wrapper(tmp_path, guard, rule, expected):
    source = PROVIDER + f"\ndef get_active(user=Depends(get_user)):\n    {guard}\n    return user\n" + ROUTE
    results, index, policy = scan(tmp_path, source, rule=rule)
    assert {b.status for b in index.auth_boundaries.values()} == {"ISOLATED"}
    r, = results
    assert r.verdict == expected
    assert "auth-boundary:app.get_active" in r.provenance
    assert len(json.loads(report.stats_report(results))["auth_boundaries"]) == 2
    assert "Authentication boundaries" in report.html_report(results, policy)


@pytest.mark.parametrize("inputs,pre,status", [
    ("flow_id: int, ", "", "REFUSED"),
    ("request: Request, ", 'db.get(Doc, request.path_params["id"])', "REFUSED"),
    ("request: Request, ", 'if request.url.path != "/ok": raise ValueError()', "ISOLATED"),
    ("", "if not token: return None", "OPTIONAL"),
])
def test_inputs(tmp_path, inputs, pre, status):
    src = PROVIDER.replace("get_user(token", f"get_user({inputs}token").replace(
        "    return db", f"    {pre}\n    return db")
    rs, index, _ = scan(tmp_path, src + ROUTE.replace("get_active", "get_user"))
    assert index.auth_boundaries["app.get_user"].status == status
    assert (rs[0].verdict == "safe_assumed") == (status == "ISOLATED")


@pytest.mark.parametrize("pin,expected", [(None, "REFUSED"), ("true", "REFUSED"), ("false", "CONDITIONAL")])
def test_jit_write(tmp_path, pin, expected):
    src = PROVIDER.replace("    return db", "    if settings.EXTERNAL_AUTH_ENABLED:\n"
                           "        row = Doc()\n        db.add(row)\n    return db")
    _, idx, _ = scan(tmp_path, src + ROUTE.replace("get_active", "get_user"), world={FLAG: pin} if pin else {})
    assert idx.auth_boundaries["app.get_user"].status == expected


def test_optional_annotation_and_direct_call(tmp_path):
    source = PROVIDER.replace("Depends(get_db)):", "Depends(get_db)) -> User | None:")
    routes = ROUTE.replace("get_active", "get_user") + """
@app.get("/direct")
def direct(token: str, db=Depends(get_db)):
    return get_user(token, db)
"""
    (optional, direct), idx, _ = scan(tmp_path, source + routes)
    assert idx.auth_boundaries["app.get_user"].status == "OPTIONAL"
    assert optional.verdict == "possible_violation"
    assert direct.endpoint.effects and not direct.endpoint.auth_boundaries


def test_credential_keyed_update(tmp_path):
    src = PROVIDER.replace("    return db", "    key = db") + "    key.total_uses += 1\n    return key\n"
    _, idx, _ = scan(tmp_path, src + ROUTE.replace("get_active", "get_user"))
    boundary = idx.auth_boundaries["app.get_user"]
    assert boundary.status == "ISOLATED" and "User.total_uses" in boundary.side_effects


def test_weak_world(tmp_path):
    src = PROVIDER.replace("    return db", "    if settings.AUTO_LOGIN:\n"
                           "        return db.get(User, 1)\n    return db")
    (result,), idx, _ = scan(tmp_path, src + ROUTE.replace("get_active", "get_user"),
                             world={"AUTO_LOGIN": "true"})
    assert idx.auth_boundaries["app.get_user"].status == "WEAK"
    assert result.verdict == "possible_violation"
    assert any(key.startswith("auth-boundary-weak:") for key in result.provenance)


@pytest.mark.parametrize("scoped,expected", [(True, "safe"), (False, "violation")])
def test_session_factory(tmp_path, scoped, expected):
    suffix = ".where(Doc.owner_id == user.id)" if scoped else ""
    source = f"""
        SessionLocal = async_sessionmaker()
        @app.get("/")
        async def route(user=Depends(get_user)):
            async with SessionLocal() as handle:
                return (await handle.exec(select(Doc){suffix})).first()
    """
    (result,), _, _ = scan(tmp_path, source, mode="off")
    assert result.effects and not result.endpoint.opaque
    assert result.verdict == expected


def test_authz_coverage():
    ep = air.Endpoint("GET", "/", "app.py", 1, effects=[air.Effect("read", "Doc", True)],
                      opaque=[air.Opaque("dispatch", "external")])
    policy = parse_policy({"resources": {"Doc": {"confirmed": True, "read": True}}})
    r, = check_endpoints([ep], policy)
    assert (r.authz_status, r.coverage_status, r.verdict) == ("proved", "partial", "unknown")
    assert check_endpoints([ep], parse_policy({}))[0].authz_status == "missing_policy"


@pytest.mark.parametrize("call", ["aiohttp.ClientSession.request()", "asyncio.create_task(cb())",
                                  "subprocess.run(cmd)", "app.handle_request()", "app.get_file()"])
def test_sink_tripwire(tmp_path, call):
    _, idx, _ = scan(tmp_path, f"import aiohttp, asyncio, subprocess\ndef delegate():\n    {call}\n")
    assert any(s.startswith("R13") for s in run_refuters(idx.purity, "app.delegate", ["app.delegate"]))


@pytest.mark.parametrize("pin", [None, "false"])
def test_conditional_returned_entity_update(tmp_path, pin):
    source = """
        async def load(session, doc_id, owner):
            stmt = select(Doc).where(Doc.id == doc_id)
            if settings.AUTO_LOGIN:
                stmt = stmt.where(Doc.owner_id == owner)
            return (await session.exec(stmt)).first()
        @app.patch("/{doc_id}")
        async def edit(doc_id: int, user=Depends(get_user), session=Depends(get_db)):
            row = await load(session, doc_id, user.id)
            setattr(row, "title", "updated")
            session.add(row)
            await session.commit()
    """
    (r,), _, _ = scan(tmp_path, source, mode="off", world={"AUTO_LOGIN": pin} if pin else {})
    writes = [e for e in r.effects if e.effect.kind == "update"]
    assert writes and all(e.verdict == "violation" for e in writes)


def test_request_credential(tmp_path):
    source = PROVIDER.replace("token=Depends(scheme)", "request: Request").replace(
        "    return db", '    token = request.query_params.get("x-api-key")\n    return db')
    (r,), index, _ = scan(tmp_path, source + ROUTE.replace("get_active", "get_user"))
    assert index.auth_boundaries["app.get_user"].status == "ISOLATED"
    assert r.verdict == "safe_assumed"


def test_provider_session_dependency_has_tenant_write(tmp_path):
    source = PROVIDER.replace("get_db", "get_db_with_write")
    setup = "def get_db_with_write():\n    row = Doc()\n    db.add(row)\n    yield db\n"
    _, index, _ = scan(tmp_path, setup + source + ROUTE.replace("get_active", "get_user"))
    assert index.auth_boundaries["app.get_user"].status == "REFUSED"


def test_endpoint_sentinel_missing_effect():
    from benchmarks.eval.run_eval import obs
    gt = dict(repository="fixture", affected_release="1", affected_commit="abc")
    gold = dict(endpoint="GET /me", resource="Doc", kind="read")
    for verdict in ("safe", "safe_assumed"):
        row = obs("fixture", gt, "affected", "policy_only", gold, [], None,
                  endpoints=[{"endpoint": "GET /me", "verdict": verdict}])
        assert row["outcome"] == "FN" and row["n_gold_effects"] == 0


@pytest.mark.parametrize("token,options,status", [
    ("token", "", "ISOLATED"),
    ("query_id", "", "REFUSED"),
    ("token", ', options={"verify_signature": False}', "REFUSED"),
])
def test_claim_keys_across_helpers(tmp_path, token, options, status):
    extra = "query_id: str, " if token == "query_id" else ""
    source = f"""
        import jwt
        class Auth(SQLModel, table=True):
            id: int = Field(primary_key=True)
        class AuthSession(SQLModel, table=True):
            id: int = Field(primary_key=True)
        def decode_token(value):
            claims = jwt.decode(value, "key", algorithms=["HS256"]{options})
            return claims
        def get_auth(db, uid):
            return db.get(Auth, uid)
        def get_user({extra}token=Depends(scheme), db=Depends(get_db)):
            decoded = decode_token({token})
            session_row = db.get(AuthSession, decoded["sid"])
            return get_auth(db, decoded.get("id", ""))
    """
    (result,), idx, _ = scan(tmp_path, dedent(source) + ROUTE.replace("get_active", "get_user"))
    boundary = idx.auth_boundaries["app.get_user"]
    assert boundary.status == status, boundary
    if status == "ISOLATED":
        assert boundary.internal_effects == 2
        assert result.verdict == "safe_assumed" and "auth-boundary:app.get_user" in result.provenance
    else:
        reads = [e for e in result.endpoint.effects if e.resource in {"Auth", "AuthSession"}]
        assert len(reads) == 2 and all(getattr(e, "_key_origin", None) != ("cred",) for e in reads)


def test_hashed_credential_row_chain(tmp_path):
    source = """
        import hashlib
        class ApiKey(SQLModel, table=True):
            id: int = Field(primary_key=True)
            api_key_hash: str
            user_id: int
        class SSOUserProfile(SQLModel, table=True):
            user_id: int = Field(primary_key=True)
        def hash_api_key(raw):
            digest = hashlib.sha256(raw.encode())
            return digest.hexdigest()
        def get_user(token=Depends(scheme), db=Depends(get_db)):
            incoming_hash = hash_api_key(token)
            key = db.exec(select(ApiKey).where(ApiKey.api_key_hash == incoming_hash)).first()
            user = db.get(User, key.user_id)
            profile = db.exec(select(SSOUserProfile).where(SSOUserProfile.user_id == user.id)).first()
            return user
    """
    _, idx, _ = scan(tmp_path, dedent(source) + ROUTE.replace("get_active", "get_user"))
    boundary = idx.auth_boundaries["app.get_user"]
    assert boundary.status == "ISOLATED" and boundary.internal_effects == 3, boundary


def test_unannotated_config_receiver_cache(tmp_path):
    results, _, _ = scan(tmp_path, """
        class SettingsService:
            auth_settings: AuthSettings
        def check(service):
            if not service.auth_settings.EXTERNAL_AUTH_ENABLED:
                return False
            importlib.import_module("plugin")
        def provider() -> SettingsService:
            return SettingsService()
        @app.get("/configured")
        def configured(service: SettingsService = Depends(provider)):
            check(service)
        @app.get("/input")
        def raw(service):
            check(service)
    """, world={FLAG: "false"})
    configured, raw = results
    assert configured.endpoint.world_pruned and not configured.endpoint.opaque
    assert raw.endpoint.opaque and not raw.endpoint.world_pruned


@pytest.mark.parametrize("read,status", [
    ('req.cookies.get("app_auth")', "ISOLATED"),
    ('req.query_params.get("user_id")', "REFUSED"),
    ('req.path_params["id"]', "REFUSED"),
    ('req.json()', "REFUSED"),
])
def test_override_scheme_request_helper(tmp_path, read, status):
    source = f"""
        from fastapi.security import OAuth2PasswordBearer
        def credential(name, req):
            return {read}
        class CookieBearer(OAuth2PasswordBearer):
            async def __call__(self, request: Request):
                return request.headers.get("Authorization") or credential("cookie", request)
        bearer = CookieBearer(tokenUrl="/login")
    """
    _, idx, _ = scan(tmp_path, dedent(source) + PROVIDER.replace("Depends(scheme)", "Depends(bearer)")
                     + ROUTE.replace("get_active", "get_user"))
    assert idx.auth_boundaries["app.get_user"].status == status, idx.auth_boundaries["app.get_user"]


@pytest.mark.parametrize("operation,status", [
    ("fernet.decrypt(token)", "ISOLATED"),
    ('subprocess.run(["ls"])', "OPAQUE"),
    ('background_tasks.add_task(callback)', "OPAQUE"),
    ('aiohttp.ClientSession.request("GET", url)', "OPAQUE"),
])
def test_internal_auth_opaque(tmp_path, operation, status):
    source = "from fastapi import Response, BackgroundTasks\nimport aiohttp, subprocess\n" + PROVIDER.replace(
        "get_user(token", "get_user(request: Request, response: Response, background_tasks: BackgroundTasks, token"
    ).replace("    return db", f"    {operation}\n    return db")
    (result,), idx, _ = scan(tmp_path, source + ROUTE.replace("get_active", "get_user"))
    boundary = idx.auth_boundaries["app.get_user"]
    assert boundary.status == status and boundary.internal_opaques > 0, boundary
    assert (result.verdict == "safe_assumed") == (status == "ISOLATED")


def test_oauth_scheme_named_with_auth_and_scope_app_and_headers(tmp_path):
    source = """
        from fastapi.security import OAuth2PasswordBearer, Security
        def _extract_external(headers, cookies):
            return headers.get("x-external") or cookies.get("ext")
        def _cookie_name(base, req):
            app = req.scope.get("app")
            return f"{base}_{app}"
        class CookieBearer(OAuth2PasswordBearer):
            async def __call__(self, request: Request):
                return request.cookies.get(_cookie_name("tok", request)) or _extract_external(request.headers, request.cookies)
        oauth2_login = CookieBearer(tokenUrl="/login", auto_error=False)
        def get_user(request: Request, token=Security(oauth2_login), db=Depends(get_db)):
            _ = _extract_external(request.headers, request.cookies)
            return db.exec(select(User).where(User.api_key == token)).first()
    """
    (result,), idx, _ = scan(tmp_path, dedent(source) + ROUTE.replace("get_active", "get_user"))
    boundary = idx.auth_boundaries["app.get_user"]
    assert boundary.status == "ISOLATED", boundary
    assert result.verdict == "safe_assumed"


@pytest.mark.parametrize("key_name,status", [
    ('"x-api-key"', "ISOLATED"),
    ('"item_id"', "REFUSED"),
])
def test_api_key_query_credential_name_alias(tmp_path, key_name, status):
    source = f"""
        from fastapi import Security
        from fastapi.security import APIKeyQuery
        KEY_NAME = {key_name}
        api_key_query = APIKeyQuery(name=KEY_NAME, auto_error=False)
        api_key_header = APIKeyHeader(name="x-api-key", auto_error=False)
        def get_user(query_param=Security(api_key_query), header_param=Security(api_key_header), db=Depends(get_db)):
            key = query_param or header_param
            return db.exec(select(User).where(User.api_key == key)).first()
    """
    _, idx, _ = scan(tmp_path, dedent(source) + ROUTE.replace("get_active", "get_user"))
    assert idx.auth_boundaries["app.get_user"].status == status, idx.auth_boundaries["app.get_user"]


def test_jwt_decode_inside_warnings_catch_warnings(tmp_path):
    source = """
        import jwt, warnings
        def get_user(token=Depends(scheme), db=Depends(get_db)):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    payload = jwt.decode(token, "secret", algorithms=["HS256"])
                uid = payload.get("sub")
            except Exception as exc:
                raise HTTPException(401) from exc
            return db.get(User, uid)
    """
    (result,), idx, _ = scan(tmp_path, dedent(source) + ROUTE.replace("get_active", "get_user"))
    assert idx.auth_boundaries["app.get_user"].status == "ISOLATED", idx.auth_boundaries["app.get_user"]
    assert result.verdict == "safe_assumed"


@pytest.mark.parametrize("verified,status", [
    (True, "ISOLATED"),
    (False, "REFUSED"),
])
def test_env_secret_compare_digest_vs_unauthenticated_superuser_fallback(tmp_path, verified, status):
    check = (
        '    env_key = os.getenv("APP_API_KEY")\n'
        '    if not env_key:\n'
        '        raise HTTPException(401)\n'
        '    if not secrets.compare_digest(key.encode(), env_key.encode()):\n'
        '        raise HTTPException(401)\n'
    ) if verified else ""
    source = (
        "import os, secrets\n"
        "from fastapi import HTTPException\n"
        "class EnvAuthSettings(BaseSettings):\n"
        "    SUPERUSER: str = 'admin'\n"
        "class SettingsHolder:\n"
        "    auth_settings: EnvAuthSettings\n"
        "def get_holder() -> SettingsHolder:\n"
        "    return SettingsHolder()\n"
        "def lookup_superuser(db, holder):\n"
        "    return db.exec(select(User).where(User.id == holder.auth_settings.SUPERUSER)).first()\n"
        "def get_user(key=Depends(scheme), db=Depends(get_db)):\n"
        "    if not key:\n"
        "        raise HTTPException(401)\n"
        f"{check}"
        "    holder = get_holder()\n"
        "    return lookup_superuser(db, holder)\n"
    )
    _, idx, _ = scan(tmp_path, source + ROUTE.replace("get_active", "get_user"))
    assert idx.auth_boundaries["app.get_user"].status == status, idx.auth_boundaries["app.get_user"]


def test_http_bearer_credentials_attribute_origin(tmp_path):
    source = """
        import jwt
        from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
        bearer = HTTPBearer(auto_error=False)
        def get_user(creds: HTTPAuthorizationCredentials = Depends(bearer), db=Depends(get_db)):
            payload = jwt.decode(creds.credentials, "secret", algorithms=["HS256"])
            return db.get(User, payload["sub"])
    """
    (result,), idx, _ = scan(tmp_path, dedent(source) + ROUTE.replace("get_active", "get_user"))
    assert idx.auth_boundaries["app.get_user"].status == "ISOLATED", idx.auth_boundaries["app.get_user"]
    assert result.verdict == "safe_assumed"


def test_delegated_wrapper_role_facts_and_forwarded_principal(tmp_path):
    source = """
        from fastapi import HTTPException
        class AuthSvc:
            async def check_superuser(self, current_user: User) -> User | None:
                if not current_user.is_active or not current_user.is_superuser:
                    return None
                return current_user
        def _svc() -> AuthSvc:
            return AuthSvc()
        async def get_active(user: User = Depends(get_user)):
            result = await _svc().check_superuser(user)
            if result is None:
                raise HTTPException(403)
            return result
        @app.get("/admin/docs")
        def admin_docs(user: User = Depends(get_active), db=Depends(get_db)):
            return db.exec(select(Doc)).all()
    """
    (result,), idx, _ = scan(tmp_path, PROVIDER + dedent(source), rule="principal.is_superuser == 'true'")
    assert idx.auth_boundaries["app.get_active"].status == "ISOLATED", idx.auth_boundaries["app.get_active"]
    assert result.verdict == "safe_assumed", result.verdict


@pytest.mark.parametrize("world,status", [
    ({"app.ExtendedAuthSettings.AUTO_LOGIN": "false", "app.ExtendedAuthSettings.EXTERNAL_AUTH_ENABLED": "false"}, "CONDITIONAL"),
    ({"app.ExtendedAuthSettings.AUTO_LOGIN": "true", "app.ExtendedAuthSettings.EXTERNAL_AUTH_ENABLED": "false"}, "REFUSED"),
])
def test_world_pruned_external_helper_and_multiflag_conjunction(tmp_path, world, status):
    source = """
        from fastapi import HTTPException
        class ExtendedAuthSettings(BaseSettings):
            EXTERNAL_AUTH_ENABLED: bool = False
            AUTO_LOGIN: bool = False
            skip_auth_auto_login: bool = False
            SUPERUSER: str = "admin"
        ext_settings = ExtendedAuthSettings()
        def try_external(db):
            if not ext_settings.EXTERNAL_AUTH_ENABLED:
                return None
            return db.exec(select(User)).first()
        def get_user(token=Depends(scheme), db=Depends(get_db)):
            if token:
                return db.exec(select(User).where(User.api_key == token)).first()
            ext = try_external(db)
            if ext is not None:
                return ext
            if ext_settings.AUTO_LOGIN and ext_settings.skip_auth_auto_login:
                return db.exec(select(User).where(User.id == ext_settings.SUPERUSER)).first()
            raise HTTPException(401)
    """
    _, idx, _ = scan(tmp_path, dedent(source) + ROUTE.replace("get_active", "get_user"), world=world)
    assert idx.auth_boundaries["app.get_user"].status == status, idx.auth_boundaries["app.get_user"]
