"""Abstract method dispatch: an abstract declaration that can never run normally is
not a dispatch target when a concrete override resolves on the receiver's MRO.  A
receiver known only as the abstract base dispatches to the repository's concrete
subclasses, unless that set is open."""
from textwrap import dedent

from keyhole.adapters import FastAPISQLAlchemyAdapter


HEADER = '''
import abc
import importlib
from typing import Protocol
from fastapi import FastAPI, Depends
from sqlmodel import SQLModel

app = FastAPI()


class Doc(SQLModel, table=True):
    id: int


def get_db():
    pass
'''


def _extract(tmp_path, body):
    (tmp_path / "app.py").write_text(dedent(HEADER) + dedent(body))
    ep, = FastAPISQLAlchemyAdapter().extract(tmp_path, {})
    return ep


def _kinds(ep):
    return sorted((e.kind, e.resource) for e in ep.effects)


def _opaque_on(ep, attr):
    return [o for o in ep.opaque if o.may_have_effects and attr in (o.target or o.call)]


ABSTRACT_SELF = '''
class Base(abc.ABC):
    def run(self, db):
        return self.fetch(db)

    @abc.abstractmethod
    def fetch(self, db):
        ...


class Impl(Base):
    def fetch(self, db):
        return db.get(Doc, 1)


@app.get("/")
def handler(db=Depends(get_db)):
    return Impl().run(db)
'''


def test_self_call_dispatches_past_abstract_declaration(tmp_path):
    ep = _extract(tmp_path, ABSTRACT_SELF)
    assert _kinds(ep) == [("read", "Doc")]
    assert _opaque_on(ep, "fetch") == []


def test_dispatched_concrete_write_is_still_counted(tmp_path):
    ep = _extract(tmp_path, ABSTRACT_SELF.replace(
        "return db.get(Doc, 1)", "doc = Doc(id=1)\n        db.add(doc)"))
    assert ("create", "Doc") in _kinds(ep)
    assert _opaque_on(ep, "fetch") == []


BASE_ONLY = '''
class Base(abc.ABC):
    @abc.abstractmethod
    def fetch(self, db):
        raise NotImplementedError


class Impl(Base):
    def fetch(self, db):
        doc = db.get(Doc, 1)
        db.delete(doc)


def get_store() -> Base:
    return Impl()


@app.get("/")
def handler(db=Depends(get_db)):
    return get_store().fetch(db)
'''


def test_base_only_receiver_dispatches_to_closed_concrete_set(tmp_path):
    ep = _extract(tmp_path, BASE_ONLY)
    assert ("delete", "Doc") in _kinds(ep)
    assert _opaque_on(ep, "fetch") == []


def test_open_subclass_set_dynamic_type_stays_opaque(tmp_path):
    ep = _extract(tmp_path, BASE_ONLY + '''
Dynamic = type("Dynamic", (Base,), {"fetch": lambda self, db: None})
''')
    assert _opaque_on(ep, "fetch")
    assert ("delete", "Doc") not in _kinds(ep)


def test_open_subclass_set_plugin_load_stays_opaque(tmp_path):
    ep = _extract(tmp_path, BASE_ONLY + '''
def load_plugin(name):
    cls = getattr(importlib.import_module(name), "Store")
    if issubclass(cls, Base):
        return cls()
''')
    assert _opaque_on(ep, "fetch")


def test_open_subclass_set_virtual_registration_stays_opaque(tmp_path):
    ep = _extract(tmp_path, BASE_ONLY + '''
class Other:
    def fetch(self, db):
        return None


Base.register(Other)
''')
    assert _opaque_on(ep, "fetch")


def test_abstract_method_without_concrete_override_stays_opaque(tmp_path):
    ep = _extract(tmp_path, '''
class Base(abc.ABC):
    @abc.abstractmethod
    def fetch(self, db):
        ...


class StillAbstract(Base):
    pass


def get_store() -> Base:
    return None


@app.get("/")
def handler(db=Depends(get_db)):
    return get_store().fetch(db)
''')
    assert _opaque_on(ep, "fetch")


def test_raise_not_implemented_without_override_stays_opaque(tmp_path):
    ep = _extract(tmp_path, '''
class Base:
    def fetch(self, db):
        raise NotImplementedError("subclass")


def get_store() -> Base:
    return Base()


@app.get("/")
def handler(db=Depends(get_db)):
    return get_store().fetch(db)
''')
    assert _opaque_on(ep, "fetch")


def test_stub_in_instantiable_class_is_kept(tmp_path):
    # `Plain()` can be constructed, so its `...` body (returning None) may run:
    # the call has two targets and is not narrowed to the subclass override.
    ep = _extract(tmp_path, '''
class Plain:
    def fetch(self, db):
        ...


class Impl(Plain):
    def fetch(self, db):
        db.delete(db.get(Doc, 1))


def get_store() -> Plain:
    return Plain()


@app.get("/")
def handler(db=Depends(get_db)):
    return get_store().fetch(db)
''')
    assert _opaque_on(ep, "fetch")


def test_protocol_receiver_stays_opaque(tmp_path):
    # Structural typing: an implementer need not subclass the Protocol.
    ep = _extract(tmp_path, '''
class Store(Protocol):
    def fetch(self, db):
        ...


class Impl(Store):
    def fetch(self, db):
        db.delete(db.get(Doc, 1))


def get_store() -> Store:
    return Impl()


@app.get("/")
def handler(db=Depends(get_db)):
    return get_store().fetch(db)
''')
    assert _opaque_on(ep, "fetch")


def test_decorated_stub_is_not_treated_as_abstract(tmp_path):
    ep = _extract(tmp_path, '''
def wrap(fn):
    return fn


class Base(abc.ABC):
    @abc.abstractmethod
    def other(self):
        ...

    def run(self, db):
        return self.fetch(db)

    @wrap
    def fetch(self, db):
        ...


class Impl(Base):
    def other(self):
        return 1

    def fetch(self, db):
        return db.get(Doc, 1)


@app.get("/")
def handler(db=Depends(get_db)):
    return Impl().run(db)
''')
    assert _opaque_on(ep, "fetch")
