"""Branches decided by an initialized binding.  A locator wrapper of the shape
`service = <locator>; if <test on service>: return service; <swap/recreate>` is a
forward of the stored instance when the binding-init premise decides <test> from the
bound class (isinstance / type checks, possibly through a small helper).  The other
path is pruned and the pruning is recorded in `binding-init:<key>`.  An undecidable
test is never pruned."""
import sys
from textwrap import dedent

import yaml

from keyhole.adapters import FastAPISQLAlchemyAdapter
from keyhole.cli import main

from test_unknown_binding_init import APP as BASE_APP


GUARDED = '''


class Stub:
    def fetch(self, db):
        importlib.import_module("json")


def _is_stub(service) -> bool:
    module = sys.modules.get("app")
    return module is not None and isinstance(service, module.Stub)


def get_guarded():
    service = get_service("reader")
    if not _is_stub(service):
        return service
    importlib.import_module("swap")
    get_manager().services.pop("reader")
    return get_service("reader")
'''

ROUTES = '''
from fastapi import FastAPI, Depends
from app import get_guarded
app = FastAPI()
def get_db(): pass
@app.get("/")
def handler(db=Depends(get_db)):
    return get_guarded().fetch(db)
'''


def _app(test="not _is_stub(service)", extra=""):
    app = "import sys\n" + BASE_APP + GUARDED.replace("not _is_stub(service)", test) + extra
    return app


def _extract(tmp_path, app, *, initialized=True):
    (tmp_path / "app.py").write_text(dedent(app))
    (tmp_path / "sqlmodel.py").write_text(
        "class SQLModel:\n    def __init_subclass__(cls, **kwargs): pass\n")
    bindings = tmp_path / "bindings.yaml"
    assert main(["snapshot", str(tmp_path), "--profile", "test", "--entrypoint", "app:initialize",
                 "--python", sys.executable, "--out", str(bindings)]) == 0
    if not initialized:
        data = yaml.safe_load(bindings.read_text())
        for row in data["locators"]:
            row.pop("initialized", None)
        bindings.write_text(yaml.safe_dump(data))
    (tmp_path / "routes.py").write_text(dedent(ROUTES))
    ep, = FastAPISQLAlchemyAdapter().extract(tmp_path, {}, bindings=bindings)
    return ep


def _capable(ep):
    return [o for o in ep.opaque if o.may_have_effects]


def _swap_survives(ep):
    return any("import_module" in o.call or "pop" in o.call or "_is_stub" in (o.target or o.call)
               for o in _capable(ep))


def test_decided_stub_branch_is_pruned_and_recorded(tmp_path):
    ep = _extract(tmp_path, _app())
    reason = ep.assumptions["binding-init:reader"]
    assert "is True because service is the stored app.Reader instance" in reason
    assert "pruned" in reason
    assert not _swap_survives(ep)
    # The stored instance's method is dispatched and its effect kept.
    assert [(e.kind, e.resource) for e in ep.effects] == [("read", "Doc")]
    assert "binding:test:reader -> app.Reader" in ep.assumptions


def test_direct_isinstance_is_decided(tmp_path):
    ep = _extract(tmp_path, _app("not isinstance(service, Stub)"))
    assert "pruned" in ep.assumptions["binding-init:reader"]
    assert not _swap_survives(ep)


def test_undecidable_branch_is_not_pruned(tmp_path):
    # The condition reads runtime state the binding says nothing about.
    ep = _extract(tmp_path, _app("not service.fetch is None and len(sys.argv) > 3"))
    assert "pruned" not in ep.assumptions.get("binding-init:reader", "")
    assert _swap_survives(ep)


def test_effectful_condition_is_not_pruned(tmp_path):
    app = _app("not _is_stub(service)").replace('''    module = sys.modules.get("app")''', '''    importlib.import_module("json")
    module = sys.modules.get("app")''')
    ep = _extract(tmp_path, app)
    assert "pruned" not in ep.assumptions.get("binding-init:reader", "")
    assert _swap_survives(ep)


def test_virtual_subclass_registration_is_not_decided(tmp_path):
    # Stub is an ABC with Reader registered as a virtual subclass: isinstance may
    # be True, so the stub test cannot be decided from Reader's nominal MRO.
    app = _app().replace("class Stub:", "import abc\n\n\nclass Stub(abc.ABC):") + \
        "\n\nStub.register(Reader)\n"
    ep = _extract(tmp_path, app)
    assert "pruned" not in ep.assumptions.get("binding-init:reader", "")
    assert _swap_survives(ep)


def test_uninitialized_binding_does_not_prune(tmp_path):
    ep = _extract(tmp_path, _app(), initialized=False)
    assert not any(k.startswith("binding-init:") for k in ep.assumptions)
    assert _swap_survives(ep)


def test_single_dispatch_target_binds_returned_row(tmp_path):
    # The stored instance's method is the only target, so its returned row is the
    # call's value: a later delete of it is a modeled delete, not an untracked one.
    app = _app().replace('''    def fetch(self, db):
        return db.get(Doc, 1)''', '''    def fetch(self, db):
        row = db.get(Doc, 1)
        return row''')
    global ROUTES
    saved = ROUTES
    ROUTES = ROUTES.replace("    return get_guarded().fetch(db)",
                            "    doc = get_guarded().fetch(db)\n    db.delete(doc)")
    try:
        ep = _extract(tmp_path, app)
    finally:
        ROUTES = saved
    assert ("delete", "Doc") in [(e.kind, e.resource) for e in ep.effects]
