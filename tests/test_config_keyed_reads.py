"""Reads keyed by server configuration (settings fields) are recorded precisely and
are allowed only where the policy says `config_keyed`."""
from textwrap import dedent

import pytest

from keyhole import air
from keyhole.adapters import FastAPISQLAlchemyAdapter
from keyhole.checker import check_endpoints
from keyhole.policy import PolicyError, parse_policy

HEADER = """\
from fastapi import Depends, FastAPI
from pydantic_settings import BaseSettings
from sqlmodel import Field, SQLModel, select
app = FastAPI()
def get_db(): pass
class User(SQLModel, table=True):
    id: int = Field(primary_key=True)
    username: str
class AuthSettings(BaseSettings):
    SUPERUSER: str = "admin"
    AUTO_LOGIN: bool = False
auth_settings = AuthSettings()
def get_user_by_username(db, username: str):
    return db.exec(select(User).where(User.username == username)).first()
"""
SUPER = air.config_param("app.AuthSettings.SUPERUSER")


def policy(config_keyed=True):
    user = {"read": "owner(id)"}
    if config_keyed:
        user["config_keyed"] = ["read"]
    return parse_policy({"resources": {"User": user}})


def extract(tmp_path, body, pol=None):
    (tmp_path / "app.py").write_text(HEADER + dedent(body))
    pol = pol or policy()
    eps = FastAPISQLAlchemyAdapter().extract(tmp_path, {}, policy=pol)
    return eps, pol


def user_reads(ep):
    return [e for e in ep.effects if e.resource == "User" and e.kind == "read"]


def test_module_settings_key_is_recorded_and_allowed(tmp_path):
    eps, pol = extract(tmp_path, """
        @app.get("/boot")
        def boot(db=Depends(get_db)):
            get_user_by_username(db, auth_settings.SUPERUSER)
            return 1
    """)
    read, = user_reads(eps[0])
    assert read.selector == air.eq(air.fld("username"), SUPER)
    assert eps[0].params[SUPER["param"]].attacker_controlled is False
    res, = check_endpoints(eps, pol)
    assert [e.verdict for e in res.effects] == ["safe_assumed"]
    assert res.verdict == "safe_assumed"
    assert "config-keyed:app.AuthSettings.SUPERUSER" in res.provenance


def test_property_chain_through_service(tmp_path):
    eps, pol = extract(tmp_path, """
        class SettingsService:
            def __init__(self, auth: AuthSettings):
                self.auth_settings: AuthSettings = auth
        class AuthService:
            def __init__(self, svc: SettingsService):
                self.settings_service = svc
            @property
            def settings(self) -> SettingsService:
                return self.settings_service
            def superuser(self, db):
                cfg = self.settings.auth_settings
                return get_user_by_username(db, cfg.SUPERUSER)
        service = AuthService(SettingsService(auth_settings))
        @app.get("/boot")
        def boot(db=Depends(get_db)):
            service.superuser(db)
            return 1
    """)
    reads = user_reads(eps[0])
    assert reads and all(r.selector == air.eq(air.fld("username"), SUPER) for r in reads)


def test_without_config_keyed_policy_stays_open(tmp_path):
    eps, pol = extract(tmp_path, """
        @app.get("/boot")
        def boot(db=Depends(get_db)):
            get_user_by_username(db, auth_settings.SUPERUSER)
            return 1
    """, policy(config_keyed=False))
    res, = check_endpoints(eps, pol)
    assert res.effects[0].verdict == "possible_violation"
    assert any("server configuration" in b for b in res.effects[0].blocking_calls)


def test_request_key_is_not_config_keyed(tmp_path):
    eps, pol = extract(tmp_path, """
        @app.get("/u/{name}")
        def by_name(name: str, db=Depends(get_db)):
            get_user_by_username(db, name)
            return 1
    """)
    read, = user_reads(eps[0])
    assert read.selector == air.eq(air.fld("username"), air.param("name"))
    res, = check_endpoints(eps, pol)
    assert res.effects[0].verdict not in ("safe", "safe_assumed")


@pytest.mark.parametrize("body", [
    # a request value written into the settings object anywhere in the repository
    """
    @app.post("/admin/{name}")
    def rename(name: str):
        auth_settings.SUPERUSER = name
        return 1
    """,
    # setattr by name
    """
    @app.post("/admin/{name}")
    def rename(name: str):
        setattr(auth_settings, "SUPERUSER", name)
        return 1
    """,
    # setattr with a computed field name on a settings object
    """
    @app.post("/admin/{key}/{value}")
    def update(key: str, value: str):
        setattr(auth_settings, key, value)
        return 1
    """,
    # a settings object constructed from request input
    """
    @app.post("/admin/{name}")
    def rebuild(name: str):
        return AuthSettings(SUPERUSER=name)
    """,
    """
    @app.post("/admin")
    def rebuild(data: dict):
        return AuthSettings(**data)
    """,
    """
    @app.post("/admin")
    def rebuild(data: dict):
        return auth_settings.model_copy(update=data)
    """,
])
def test_request_written_settings_field_stays_attacker_keyed(tmp_path, body):
    eps, pol = extract(tmp_path, """
        @app.get("/boot")
        def boot(db=Depends(get_db)):
            get_user_by_username(db, auth_settings.SUPERUSER)
            return 1
    """ + body)
    boot = next(ep for ep in eps if ep.path == "/boot")
    read, = user_reads(boot)
    assert not air.config_atoms(read.selector)
    res = check_endpoints([boot], pol)[0]
    assert res.effects[0].verdict not in ("safe", "safe_assumed")


@pytest.mark.parametrize("body", [
    # a settings-LOOKING plain object holding a request value
    """
    class Settings:
        SUPERUSER: str = "admin"
    @app.get("/boot/{name}")
    def boot(name: str, db=Depends(get_db)):
        s = Settings()
        s.SUPERUSER = name
        get_user_by_username(db, s.SUPERUSER)
        return 1
    """,
    # a local named like settings but bound to request data
    """
    @app.get("/boot")
    def boot(settings: dict, db=Depends(get_db)):
        get_user_by_username(db, settings.SUPERUSER)
        return 1
    """,
    # the settings local is rebound on another path
    """
    @app.get("/boot/{name}")
    def boot(name: str, flag: bool, db=Depends(get_db)):
        cfg = auth_settings
        if flag:
            cfg = AuthSettings
        get_user_by_username(db, cfg.SUPERUSER)
        return 1
    """,
    # a conditional choice between config and request value
    """
    @app.get("/boot/{name}")
    def boot(name: str, db=Depends(get_db)):
        get_user_by_username(db, auth_settings.SUPERUSER if auth_settings.AUTO_LOGIN else name)
        return 1
    """,
])
def test_settings_looking_request_values_stay_attacker_keyed(tmp_path, body):
    eps, pol = extract(tmp_path, body)
    read, = user_reads(eps[0])
    assert not air.config_atoms(read.selector)
    res, = check_endpoints(eps, pol)
    assert res.effects[0].verdict not in ("safe", "safe_assumed")


def test_method_named_like_field_is_not_config(tmp_path):
    eps, pol = extract(tmp_path, """
        class Dyn(BaseSettings):
            @property
            def SUPERUSER(self) -> str:
                return current_request_name()
        dyn = Dyn()
        @app.get("/boot")
        def boot(db=Depends(get_db)):
            get_user_by_username(db, dyn.SUPERUSER)
            return 1
    """)
    read, = user_reads(eps[0])
    assert not air.config_atoms(read.selector)


def test_config_keyed_policy_validation():
    with pytest.raises(PolicyError):
        parse_policy({"resources": {"User": {"read": "true", "config_keyed": ["frobnicate"]}}})
    pol = parse_policy({"resources": {"User": {"read": "owner(id)", "config_keyed": "read"}}})
    assert pol.allows_config_keyed("User", "read") and not pol.allows_config_keyed("User", "update")


def test_startup_copy_from_environment_keeps_config(tmp_path):
    eps, pol = extract(tmp_path, """
        import os
        def startup():
            for key, value in os.environ.items():
                name = key.replace("APP_", "")
                if hasattr(auth_settings, name):
                    setattr(auth_settings, name, value)
        @app.get("/boot")
        def boot(db=Depends(get_db)):
            get_user_by_username(db, auth_settings.SUPERUSER)
            return 1
    """)
    read, = user_reads(eps[0])
    assert read.selector == air.eq(air.fld("username"), SUPER)


def test_computed_setattr_from_request_items_poisons(tmp_path):
    eps, pol = extract(tmp_path, """
        @app.post("/admin")
        def update(data: dict):
            for key, value in data.items():
                setattr(auth_settings, key, value)
            return 1
        @app.get("/boot")
        def boot(db=Depends(get_db)):
            get_user_by_username(db, auth_settings.SUPERUSER)
            return 1
    """)
    boot = next(ep for ep in eps if ep.path == "/boot")
    read, = user_reads(boot)
    assert not air.config_atoms(read.selector)
