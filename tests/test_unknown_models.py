from textwrap import dedent

import pytest

from keyhole.adapters import FastAPISQLAlchemyAdapter
from keyhole.policy import parse_policy


def extract(tmp_path, code, *, orm_only=False):
    (tmp_path / "app.py").write_text(dedent("""
        from fastapi import FastAPI, Depends
        from sqlmodel import SQLModel
        import asyncio, functools, json, httpx
        from concurrent.futures import ThreadPoolExecutor
        from enum import Enum
        class Doc(SQLModel, table=True):
            id: int
        def get_db(): pass
        app = FastAPI()
        def write(db):
            row = Doc(id=1)
            db.add(row)
    """) + dedent(code))
    policy = parse_policy({"adapter": {"orm_session_only": orm_only}})
    ep, = FastAPISQLAlchemyAdapter().extract(tmp_path, {}, policy=policy)
    return ep


@pytest.mark.parametrize("invoke", [
    "asyncio.to_thread(write, db)", "functools.partial(write, db)",
    "asyncio.get_running_loop().run_in_executor(None, write, db)",
    "ThreadPoolExecutor().submit(write, db)", "asyncio.create_task(worker(db))",
    "asyncio.get_running_loop().run_until_complete(worker(db))",
])
def test_schedulers_preserve_callback_write(tmp_path, invoke):
    ep = extract(tmp_path, f"""
        async def worker(db):
            write(db)
        @app.get("/")
        async def route(db=Depends(get_db)):
            return {invoke}
    """)
    assert [(e.kind, e.resource) for e in ep.effects] == [("create", "Doc")]


def test_update_unknown_row(tmp_path):
    ep = extract(tmp_path, """
        @app.get("/")
        def route(db=Depends(get_db)):
            row = db.get(Doc, 1)
            row.update(id=3)
    """)
    assert any("row.update" in o.call and o.may_have_effects for o in ep.opaque)


@pytest.mark.parametrize("enabled", [False, True])
def test_network_premise(tmp_path, enabled):
    ep = extract(tmp_path, """
        def fetch():
            return httpx.get("https://example.invalid")
        @app.get("/")
        def route():
            return fetch()
    """, orm_only=enabled)
    assert bool(ep.opaque) != enabled
    assert ("DB is reached only via the ORM session" in ep.assumptions.values()) == enabled


@pytest.mark.parametrize("custom", [True, False])
def test_json_result(tmp_path, custom):
    kwargs = ", object_hook=f" if custom else ""
    ep = extract(tmp_path, f"""
        @app.get("/")
        def route(data, f):
            value = json.loads(data{kwargs})
            return value.get("key")
    """)
    assert any("value.get" in o.call and o.may_have_effects for o in ep.opaque) == custom


REGISTRY = """
class Keys(Enum):
    A = "worker"
class Reader:
    def act(self, db):
        return db.get(Doc, 1)
class Writer:
    def act(self, db):
        write(db)
class Manager:
    def __init__(self):
        self.factories = {}
    def register(self, key, cls):
        self.factories[key] = cls
    def get(self, key):
        return self.factories[key]()
manager = Manager()
manager.register(Keys.A, Reader)
manager.register(Keys.A, Writer)
def locate(key):
    return manager.get(key)
"""


@pytest.mark.parametrize(("key", "extra", "resolved"), [
    ("Keys.A", "", True), ("name", "", False),
    ("Keys.A", "manager.factories.update(config)", False),
    ("Keys.A", "manager.factories = {}", False),
    ("Keys.A", "manager.register(config, Reader)", False),
])
def test_registry_union_and_fallback(tmp_path, key, extra, resolved):
    ep = extract(tmp_path, REGISTRY + extra + "\n" + dedent(f"""
        @app.get("/")
        def route(name, db=Depends(get_db)):
            service = locate({key})
            return service.act(db)
    """))
    assert any(k.startswith("registry:") for k in ep.assumptions) == resolved
    if resolved:
        assert sorted(e.kind for e in ep.effects) == ["create", "read"]
        assert not any(o.may_have_effects for o in ep.opaque)
    else:
        assert any(o.may_have_effects for o in ep.opaque)


@pytest.mark.parametrize("source, resolved", [('"plugins"', True), ('module_name', False)])
def test_reflective_registry(tmp_path, source, resolved):
    (tmp_path / "base.py").write_text('class Base:\n    key = "base"\n')
    (tmp_path / "plugins.py").write_text(dedent("""
        from base import Base
        class Plugin(Base):
            key = "worker"
            def act(self, db):
                from app import write
                write(db)
    """))
    explicit = REGISTRY[:REGISTRY.index("manager.register(Keys.A, Reader)")]
    ep = extract(tmp_path, explicit + dedent(f"""
        import importlib, inspect
        from base import Base
        manager.register("worker", Reader)
        def discover(module_name):
            module = importlib.import_module({source})
            for _, candidate in inspect.getmembers(module, inspect.isclass):
                if issubclass(candidate, Base):
                    manager.register(candidate.key, candidate)
        @app.get("/")
        def route(db=Depends(get_db)):
            return manager.get("worker").act(db)
    """))
    assert any(k.startswith("registry:") for k in ep.assumptions) == resolved
    if resolved:
        assert sorted(e.kind for e in ep.effects) == ["create", "read"]
    else:
        assert any(o.may_have_effects for o in ep.opaque)


def test_network_callback_stays_opaque_with_premise(tmp_path):
    ep = extract(tmp_path, """
        @app.get("/")
        def route(auth):
            return httpx.get("https://example.invalid", auth=auth)
    """, orm_only=True)
    assert any(o.may_have_effects for o in ep.opaque)
    assert "adapter:orm_session_only" not in ep.assumptions


def test_select_model_execution_is_still_a_read(tmp_path):
    ep = extract(tmp_path, """
        from sqlmodel import select
        @app.get("/")
        def route(db=Depends(get_db)):
            stmt = select(Doc)
            return db.exec(stmt).all()
    """)
    assert [(e.kind, e.resource) for e in ep.effects] == [("read", "Doc")]


def test_annotated_builtin_subclass_override(tmp_path):
    ep = extract(tmp_path, """
        class Mapping(dict):
            def update(self):
                write(get_db())
        @app.get("/")
        def route(mapping: dict):
            mapping.update()
    """)
    assert ep.effects or any(o.may_have_effects for o in ep.opaque)


def test_discovery_can_fill_map_without_register_function(tmp_path):
    (tmp_path / "base.py").write_text("class Base: pass\n")
    (tmp_path / "plugins.py").write_text(dedent("""
        from base import Base
        class Reader(Base):
            key = "read"
            def run(self, db):
                from app import Doc
                return db.get(Doc, 1)
    """))
    ep = extract(tmp_path, """
        import importlib, inspect
        from base import Base
        services = {}
        def discover():
            for _, cls in inspect.getmembers(importlib.import_module("plugins"), inspect.isclass):
                if issubclass(cls, Base) and cls is not Base:
                    services[cls.key] = cls
        def lookup(key):
            return services[key]()
        @app.get("/")
        def route(db=Depends(get_db)):
            return lookup("read").run(db)
    """)
    assert any("plugins.Reader" in key for key in ep.assumptions)
    assert [e.kind for e in ep.effects] == ["read"]


@pytest.mark.parametrize("enabled", [False, True])
def test_os_calls_require_explicit_boolean_premise(tmp_path, enabled):
    ep = extract(tmp_path, """
        import os
        @app.get("/")
        def route():
            os.path.exists("/tmp/example")
            os.getenv("SETTING")
    """, orm_only=enabled)
    assert any(o.may_have_effects for o in ep.opaque) != enabled
    assert ("adapter:orm_session_only" in ep.assumptions) == enabled
