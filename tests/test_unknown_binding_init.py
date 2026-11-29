"""binding-init: a locator resolved by a startup binding whose service was already
initialized is modeled as a lookup of that instance.  Its registration and creation
code is startup work, so it contributes neither opaques nor effects to the request."""
import sys
from textwrap import dedent

import yaml

from keyhole.adapters import FastAPISQLAlchemyAdapter
from keyhole.cli import main


APP = '''
import importlib
from sqlmodel import SQLModel


class Doc(SQLModel, table=True):
    id: int


class Reader:
    def fetch(self, db):
        return db.get(Doc, 1)


class Manager:
    def __init__(self):
        self.services = {}
        self.registered = False

    def is_registered(self):
        return self.registered

    def register(self):
        importlib.import_module("json")
        self.registered = True

    def _create(self, key):
        importlib.import_module("json")
        self.services[key] = Reader()

    def get(self, key, default=None):
        if key not in self.services:
            self._create(key)
        return self.services[key]


_manager = Manager()


def get_manager() -> Manager:
    return _manager


def get_service(key, default=None):
    manager = get_manager()
    if not manager.is_registered():
        manager.register()
    return manager.get(key, default)


def get_reader():
    return get_service("reader")


def initialize():
    get_reader()
    return _manager
'''

ROUTES = '''
from fastapi import FastAPI, Depends
from app import get_reader, get_service
app = FastAPI()
def get_db(): pass
@app.get("/")
def handler(db=Depends(get_db)):
    return get_reader().fetch(db)
'''


def _project(tmp_path, routes=ROUTES, app=APP):
    (tmp_path / "app.py").write_text(dedent(app))
    # The startup fixture needs only its runtime base class.
    (tmp_path / "sqlmodel.py").write_text(
        "class SQLModel:\n    def __init_subclass__(cls, **kwargs): pass\n")
    bindings = tmp_path / "bindings.yaml"
    assert main(["snapshot", str(tmp_path), "--profile", "test", "--entrypoint", "app:initialize",
                 "--python", sys.executable, "--out", str(bindings)]) == 0
    (tmp_path / "routes.py").write_text(dedent(routes))
    return bindings


def _extract(tmp_path, bindings):
    eps = FastAPISQLAlchemyAdapter().extract(tmp_path, {}, bindings=bindings)
    ep, = eps
    return ep


def _capable(ep):
    return [o for o in ep.opaque if o.may_have_effects]


def test_snapshot_records_initialized_instance(tmp_path):
    bindings = _project(tmp_path)
    row, = [r for r in yaml.safe_load(bindings.read_text())["locators"] if r["key"] == "reader"]
    assert row["locator"] == "app.Manager.get"
    assert row["bound"]["name"] == "app.Reader"
    assert row["initialized"] is True


def test_initialized_binding_discharges_locator_internals(tmp_path):
    ep = _extract(tmp_path, _project(tmp_path))
    assert "binding:test:reader -> app.Reader" in ep.assumptions
    assert "binding-init:reader" in ep.assumptions
    reason = ep.assumptions["binding-init:reader"]
    assert "app.get_reader -> app.get_service -> app.Manager.get" in reason
    # No registration or creation opaque leaks into the request ...
    assert _capable(ep) == []
    # ... and the dispatched method's effect is still modeled.
    assert [(e.kind, e.resource) for e in ep.effects] == [("read", "Doc")]


def test_uninitialized_binding_keeps_locator_walk(tmp_path):
    bindings = _project(tmp_path)
    data = yaml.safe_load(bindings.read_text())
    for row in data["locators"]:
        row.pop("initialized", None)
    bindings.write_text(yaml.safe_dump(data))
    ep = _extract(tmp_path, bindings)
    assert "binding:test:reader -> app.Reader" in ep.assumptions
    assert not any(k.startswith("binding-init:") for k in ep.assumptions)
    assert any("import_module" in o.call for o in _capable(ep))


def test_initialized_false_is_not_initialized(tmp_path):
    bindings = _project(tmp_path)
    data = yaml.safe_load(bindings.read_text())
    for row in data["locators"]:
        row["initialized"] = "yes"   # only the literal True counts
    bindings.write_text(yaml.safe_dump(data))
    ep = _extract(tmp_path, bindings)
    assert not any(k.startswith("binding-init:") for k in ep.assumptions)


def test_stale_fingerprint_keeps_todays_behaviour(tmp_path):
    bindings = _project(tmp_path)
    app = tmp_path / "app.py"
    app.write_text(app.read_text() + "\n# changed after capture\n")
    ep = _extract(tmp_path, bindings)
    assert not any(k.startswith(("binding:", "binding-init:")) for k in ep.assumptions)
    assert any("import_module" in o.call for o in _capable(ep))


def test_stale_bound_class_fingerprint(tmp_path):
    bindings = _project(tmp_path)
    data = yaml.safe_load(bindings.read_text())
    for row in data["locators"]:
        row["bound"]["sha256"] = "0" * 64
    bindings.write_text(yaml.safe_dump(data))
    ep = _extract(tmp_path, bindings)
    assert not any(k.startswith(("binding:", "binding-init:")) for k in ep.assumptions)


def test_wrapper_with_foreign_effect_is_not_discharged(tmp_path):
    # A wrapper that does something besides locator bookkeeping keeps that work:
    # the premise stops at the wrapper, which is then analyzed normally.
    app = APP.replace('''def get_reader():
    return get_service("reader")''', '''def audit():
    importlib.import_module("json")


def get_reader():
    audit()
    return get_service("reader")''')
    ep = _extract(tmp_path, _project(tmp_path, app=app))
    assert "binding-init:reader" in ep.assumptions
    assert "app.get_reader" not in ep.assumptions["binding-init:reader"]
    assert any("import_module" in o.call and "audit" in " ".join(o.via or []) for o in _capable(ep))
    assert [(e.kind, e.resource) for e in ep.effects] == [("read", "Doc")]


def test_forwarded_argument_still_runs(tmp_path):
    # A default factory is built on every request even when the instance exists.
    app = APP.replace('''def get_reader():
    return get_service("reader")''', '''class Factory:
    def __init__(self):
        importlib.import_module("json")


def get_reader():
    return get_service("reader", Factory())''')
    ep = _extract(tmp_path, _project(tmp_path, app=app))
    assert "binding-init:reader" in ep.assumptions
    assert any("Factory" in o.call for o in _capable(ep))
    assert not any(("_create" in o.call or "register" in o.call
                    or any("Manager" in v for v in (o.via or []))) for o in _capable(ep))
