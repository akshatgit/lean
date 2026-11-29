import ast
import sys
from textwrap import dedent

import pytest
import yaml

from keyhole.adapters import FastAPISQLAlchemyAdapter
from keyhole.cli import main
from keyhole.policy import parse_policy


SOURCE = '''
class A:
    def action(self, db): pass
class B:
    def action(self, db): pass
class Outside:
    def action(self, db): pass
class Manager:
    def __init__(self):
        self.registry = {}
    def register(self, key, cls):
        self.registry[key] = cls
    def get(self, key):
        return self.registry[key]()
manager = Manager()
manager.register("a", A)
manager.register("a", B)
def initialize():
    return manager
'''


def test_snapshot_fingerprints_and_candidate_scope(tmp_path):
    source = tmp_path / "app.py"
    source.write_text(dedent(SOURCE))
    bindings = tmp_path / "bindings.yaml"
    assert main(["snapshot", str(tmp_path), "--profile", "test", "--entrypoint", "app:initialize",
                 "--python", sys.executable, "--out", str(bindings)]) == 0
    data = yaml.safe_load(bindings.read_text())
    row, = [r for r in data["locators"] if r["locator"] == "app.Manager.get"]
    assert row["bound"]["name"] == "app.B"
    (tmp_path / "routes.py").write_text(dedent('''
        from fastapi import FastAPI
        from app import manager
        api = FastAPI()
        @api.get("/")
        def handler(db):
            return manager.get("a").action(db)
    '''))
    def assumptions():
        ep, = FastAPISQLAlchemyAdapter().extract(tmp_path, {}, bindings=bindings)
        return ep.assumptions
    assert "binding:test:a -> app.B" in assumptions()
    row["bound"]["name"] = "app.Outside"
    bindings.write_text(yaml.safe_dump(data))
    assert not any(k.startswith("binding:") for k in assumptions())
    row["bound"]["name"] = "app.B"
    bindings.write_text(yaml.safe_dump(data))
    source.write_text(source.read_text() + "\n# changed\n")
    assert not any(k.startswith("binding:") for k in assumptions())


def test_pyright_mutator_on_attached_collection(tmp_path, monkeypatch):
    from keyhole.adapters import receiver_types
    source = tmp_path / "app.py"
    source.write_text(dedent('''
        from fastapi import FastAPI, Depends
        from sqlmodel import SQLModel
        class Doc(SQLModel, table=True):
            items: list[str]
        def get_db(): pass
        app = FastAPI()
        @app.get("/")
        def handler(db=Depends(get_db)):
            row = db.get(Doc, 1)
            items = row.items
            items.append("a")
    '''))
    def infer(index, endpoints, executable, python):
        tree = index.modules["app"][1]
        receiver, = [n.func.value for n in ast.walk(tree) if isinstance(n, ast.Call)
                     and isinstance(n.func, ast.Attribute) and n.func.attr == "append"]
        return {("app", receiver.lineno, receiver.col_offset): "list"}
    monkeypatch.setattr(receiver_types, "probe", infer)
    ep, = FastAPISQLAlchemyAdapter().extract(tmp_path, {}, policy=parse_policy({}), pyright="test")
    assert any("items.append" in o.call and o.may_have_effects for o in ep.opaque)


def test_profile_inventory_distinguishes_factory_and_class_map(tmp_path):
    source = tmp_path / "plugin.py"
    source.write_text(dedent('''
        import os
        from types import SimpleNamespace
        class Implementation: pass
        def factory():
            return Implementation()
        class Container:
            registry = {"key": Implementation}
        configured = {"key": factory}
        class Builder:
            def __init__(self): self.product = Implementation
            def create(self): return self.product()
        builders = {"key": Builder()}
        state = SimpleNamespace(selected={"key": Implementation})
        class Slots:
            __slots__ = ("selected",)
        store = Slots()
        store.selected = {"key": Implementation}
        def init():
            os.getenv("KEYHOLE_TEST_SETTING")
    '''))
    out = tmp_path / "snapshot.yaml"
    main(["snapshot", str(tmp_path), "--profile", "custom", "--entrypoint", "plugin:init",
          "--env", "KEYHOLE_TEST_SETTING=disposable", "--out", str(out)])
    data = yaml.safe_load(out.read_text())
    assert "disposable" not in out.read_text()
    assert data["env_sha256"]["KEYHOLE_TEST_SETTING"]
    rows = {r["registry"]: r for r in data["registries"] if r["key"] == "key"}
    assert rows["plugin.Container.registry"]["bound"]["name"] == "plugin.Implementation"
    assert rows["plugin.state.selected"]["bound"]["name"] == "plugin.Implementation"
    assert rows["plugin.Slots.selected"]["bound"]["name"] == "plugin.Implementation"
    assert rows["plugin.builders"]["kind"] == "factory"
    assert rows["plugin.builders"]["bound"]["name"] == "plugin.Implementation"
    assert rows["plugin.configured"]["kind"] == "factory"
    assert rows["plugin.configured"]["bound"]["name"] == "plugin.Implementation"


def test_pyright_cli_and_provenance(tmp_path):
    import os
    import shutil
    executable = os.environ.get("KEYHOLE_TEST_PYRIGHT") or shutil.which("basedpyright")
    if not executable:
        pytest.skip("optional Pyright executable is unavailable")
    (tmp_path / "app.py").write_text(dedent('''
        from fastapi import FastAPI
        app = FastAPI()
        @app.get("/")
        def handler(values: list[dict[str, str]]):
            for item in values:
                item.get("x")
    '''))
    adapter = FastAPISQLAlchemyAdapter()
    before, = adapter.extract(tmp_path, {})
    assert any("item.get" in o.call for o in before.opaque)
    after, = adapter.extract(tmp_path, {}, pyright=executable)
    assert "type:pyright" in after.assumptions
    assert not any("item.get" in o.call for o in after.opaque)


def test_override_profile_cannot_narrow_dispatch(tmp_path):
    (tmp_path / "app.py").write_text(dedent(SOURCE + '''
class Config:
    def __init__(self):
        self.dependency_overrides = {initialize: initialize}
config = Config()
'''))
    bindings = tmp_path / "bindings.yaml"
    main(["snapshot", str(tmp_path), "--profile", "test", "--entrypoint", "app:initialize",
          "--out", str(bindings)])
    overrides = yaml.safe_load(bindings.read_text())["dependency_overrides"]
    assert any({"dependency": "app.initialize", "override": "app.initialize"} in rows
               for rows in overrides.values())
    adapter = FastAPISQLAlchemyAdapter()
    adapter.extract(tmp_path, {}, bindings=bindings)
    assert not adapter.last_index.registry.bindings


def test_open_map_selects_exact_class_and_preserves_write(tmp_path):
    (tmp_path / "app.py").write_text(dedent('''
        from sqlmodel import SQLModel
        class Doc(SQLModel, table=True):
            id: int
        class Writer:
            def save(self, db):
                row = Doc(id=1)
                db.add(row)
        class Unused(Writer):
            def save(self, db):
                return db.get(Doc, 2)
        registry = {}
        registry.update({"selected": Writer})
        def lookup(key):
            return registry[key]()
    '''))
    # The startup fixture needs only its runtime base class.
    (tmp_path / "sqlmodel.py").write_text(
        "class SQLModel:\n    def __init_subclass__(cls, **kwargs): pass\n")
    (tmp_path / "routes.py").write_text(dedent('''
        from fastapi import FastAPI, Depends
        from app import lookup
        app = FastAPI()
        def get_db(): pass
        @app.get("/")
        def handler(db=Depends(get_db)):
            return lookup("selected").save(db)
    '''))
    bindings = tmp_path / "profile.yaml"
    main(["snapshot", str(tmp_path), "--entrypoint", "app", "--profile", "open",
          "--out", str(bindings)])
    ep, = FastAPISQLAlchemyAdapter().extract(tmp_path, {}, bindings=bindings)
    assert list(ep.assumptions) == ["binding:open:selected -> app.Writer"]
    assert [(e.kind, e.resource) for e in ep.effects] == [("create", "Doc")]
