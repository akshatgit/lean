"""Proof boundaries for frozen fields, framework scope and startup forwarding."""
import ast
from textwrap import dedent

import pytest
import yaml

from keyhole.adapters.fastapi_sqla import _RepoIndex
from test_m1_framework_models import extract, opaque_calls
from test_unknown_binding_init import APP, _capable, _extract, _project


FROZEN = '''
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

def freeze(v):
    if isinstance(v, Mapping):
        return MappingProxyType({k: freeze(w) for k, w in v.items()})
    return v

@dataclass(frozen=True)
class Record:
    attrs: Mapping = field(default_factory=dict)
    def __post_init__(self):
        object.__setattr__(self, "attrs", freeze(self.attrs))

@app.get("/")
def endpoint():
    return Record()
'''


def test_frozen_mapping(tmp_path):
    ep = extract(tmp_path, FROZEN)
    assert not opaque_calls(ep)
    assert not ep.effects


def test_impure_field_value(tmp_path):
    source = FROZEN.replace("freeze(self.attrs)", "evil(self.attrs)")
    ep = extract(tmp_path, source + "\ndef evil(attrs): return db.get(Doc, 1)\n")
    assert ("read", "Doc") in [(e.kind, e.resource) for e in ep.effects]


def purity(tmp_path, source):
    path = tmp_path / "module.py"
    path.write_text(dedent(source))
    return _RepoIndex(tmp_path, [(path, ast.parse(path.read_text()))], set()).purity


@pytest.mark.parametrize("edit", [
    ('attrs: Mapping = field(default_factory=dict)', 'attrs: Mapping = Descriptor()'),
    ('def __post_init__', '@property\n    def attrs(self): return 1\n    def __post_init__'),
    ('class Record:', 'class Record(Base):'),
    ('attrs: Mapping', 'attrs: ClassVar[Mapping]'),
    ('"attrs", freeze', '"missing", freeze'),
])
def test_unproven_dataclass_store(tmp_path, edit):
    model = purity(tmp_path, "from typing import ClassVar\nclass Base: pass\nclass Descriptor: pass\n"
                   + FROZEN.replace(*edit))
    assert not model.class_ctor_free("module.Record")


@pytest.mark.parametrize("code", [
    "v = other\n        return v.items()",
    "return v.items()\n    else:\n        return v.items()",
    "pass\n    return v.items()",
    "for v in data: pass\n        return v.items()",
    "with resource as v: pass\n        return v.items()",
    "try: pass\n        except Exception as v: pass\n        return v.items()",
    "del v\n        return v.items()",
    "v += other\n        return v.items()",
])
def test_mapping_refinement_does_not_escape(tmp_path, code):
    model = purity(tmp_path, "from typing import Mapping\ndef f(v, other):\n"
                   "    if isinstance(v, Mapping):\n        " + code)
    assert not model.function_free(*model.toplevel_funcs["module.f"])


def test_shadowed_isinstance(tmp_path):
    model = purity(tmp_path, """
        from typing import Mapping
        def f(v, isinstance):
            if isinstance(v, Mapping):
                return v.items()
    """)
    module, fn = model.toplevel_funcs["module.f"]
    assert not model.call_free(model.ctx_for(module, fn), fn.body[0].body[0].value)


@pytest.mark.parametrize("base", ["", "FastAPI", "Starlette"])
@pytest.mark.parametrize("args", ['"app"', '"app", None', '"app", default=None'])
def test_asgi_root_path(tmp_path, base, args):
    source = "from starlette.applications import Starlette\n"
    if base:
        source += f"class Custom({base}):\n    @property\n    def root_path(self): return db.get(Doc, 1)\n"
    ep = extract(tmp_path, source + f'@app.get("/")\ndef route(conn: Request):\n'
                 f'    return conn.scope.get({args}).root_path.strip().rstrip("/")\n')
    assert bool(opaque_calls(ep)) == bool(base)


EXTRAS = '''
from enum import Enum
class ServiceType(Enum):
    STORAGE = "reader"
class PureFactory: pass
class Audit(SQLModel, table=True): pass
class EvilDBFactory:
    def __init__(self): db.get(Audit, 1)
def audit(): return db.get(Audit, 1)
'''


def forwarded(tmp_path, wrapper, *, app=APP, initialized=True):
    routes = """
        from fastapi import FastAPI, Depends
        from app import wrapped
        app = FastAPI()
        def get_db(): pass
        @app.get("/")
        def route(db=Depends(get_db)): return wrapped().fetch(db)
    """
    bindings = _project(tmp_path, routes=routes, app=app + EXTRAS + dedent(wrapper))
    if not initialized:
        data = yaml.safe_load(bindings.read_text())
        for row in data["locators"]:
            row["initialized"] = False
        bindings.write_text(yaml.safe_dump(data))
    return _extract(tmp_path, bindings)


@pytest.mark.parametrize("factory", ["PureFactory", "EvilDBFactory"])
def test_keyword_forwarding(tmp_path, factory):
    ep = forwarded(tmp_path, f"""
        def relay(*, kind, default):
            return get_service(default=default, key=kind)
        def wrapped():
            return relay(kind=ServiceType.STORAGE, default={factory}())
    """)
    # The key is the locator's first parameter. The relay itself takes the key first.
    if factory == "PureFactory":
        assert not _capable(ep)
        assert "app.wrapped" in ep.assumptions["binding-init:reader"]
    else:
        assert ("read", "Audit") in [(e.kind, e.resource) for e in ep.effects]


@pytest.mark.parametrize("initialized", [True, False])
def test_try_handler(tmp_path, initialized):
    app = APP.replace("    return manager.get(key, default)", """    try:
        copy = default
        return manager.get(key, default=copy)
    except Exception:
        audit()
        return None""")
    ep = forwarded(tmp_path, 'def wrapped(): return get_service("reader")', app=app, initialized=initialized)
    reason = ep.assumptions.get("binding-init:reader", "")
    if initialized:
        assert "pruned except handler in app.get_service (app.py:" in reason
        assert not _capable(ep)
    assert ("Audit" in [e.resource for e in ep.effects]) != initialized


@pytest.mark.parametrize("condition", ["x is None", "unknown_flag()"])
def test_fallback(tmp_path, condition):
    ep = forwarded(tmp_path, f"""
        def wrapped():
            x = get_service("reader")
            if {condition}: return audit()
            return x
    """)
    decided = condition == "x is None"
    assert ("is False because x" in ep.assumptions["binding-init:reader"]) == decided
    assert ("Audit" in [e.resource for e in ep.effects]) != decided


@pytest.mark.parametrize("getter,body", [
    ("self._ready", 'message = "unavailable"'), ("audit()", 'message = "unavailable"'),
    ("self._ready", "message = audit()"),
])
def test_raise_only_guard(tmp_path, getter, body):
    app = APP.replace("class Reader:", f"""class Base:
    @property
    def ready(self): return {getter}
class Reader(Base):
    _ready = True""")
    ep = forwarded(tmp_path, f"""
        def wrapped():
            x = get_service("reader")
            if not isinstance(x, Base) or not x.ready:
                {body}
                raise TypeError(message)
            return x
    """, app=app)
    reason = ep.assumptions["binding-init:reader"]
    accepted = "audit()" not in (getter + body)
    assert ("app.wrapped" in reason) == accepted
    assert "pruned" not in reason
    if accepted:
        assert not _capable(ep)
        assert [e.resource for e in ep.effects] == ["Doc"]
    else:
        assert "Audit" in [e.resource for e in ep.effects]


@pytest.mark.parametrize("kind,expr", [
    ("str", "v.strip()"), ("bytes", "v.hex()"), ("dict", 'v.get("k")'),
    ("list", "v.count(0)"), ("tuple", "v.index(0)"), ("set", "v.issubset(data)"),
    ("frozenset", "v.union(data)"), ("Path", "v.exists()"),
])
def test_single_value_type_narrowing(tmp_path, kind, expr):
    model = purity(tmp_path, f"""
        from pathlib import Path
        def f(v, data):
            if isinstance(v, {kind}):
                return {expr}
    """)
    assert model.function_free(*model.toplevel_funcs["module.f"])


@pytest.mark.parametrize("expr", ["MappingProxyType(**v)", "MappingProxyType(v, default=callback)"])
def test_proxy_keyword_guards(tmp_path, expr):
    model = purity(tmp_path, "from types import MappingProxyType\ndef f(v, callback): return " + expr)
    assert not model.function_free(*model.toplevel_funcs["module.f"])


@pytest.mark.parametrize("arg", ['"other"', '"app", fallback', '"app", **fallback'])
def test_unknown_scope_value(tmp_path, arg):
    ep = extract(tmp_path, f'@app.get("/")\ndef route(conn: Request, fallback):\n'
                 f'    return conn.scope.get({arg}).root_path.strip()')
    assert opaque_calls(ep)


@pytest.mark.parametrize("protected", [
    "bad = 1 / 0\n        return manager.get(key, default)",
    "return manager.get(key, default=int('invalid'))",
])
def test_effect_free_expression_can_still_reach_handler(tmp_path, protected):
    # initialize() in the snapshot must use the ordinary getter.
    app = APP + '\ndef protected_lookup(key, default=None):\n    manager = get_manager()\n    try:\n        '
    app += protected + '\n    except Exception:\n        return audit()\n'
    ep = forwarded(tmp_path, 'def wrapped(): return protected_lookup("reader")', app=app)
    assert "Audit" in [e.resource for e in ep.effects]
    assert "pruned except" not in ep.assumptions.get("binding-init:reader", "")


def test_manager_family_prefix(tmp_path):
    app = APP.replace("    def is_registered(self):", """
    @classmethod
    def factories(cls):
        return importlib.import_module("json")
    def register_factory(self, *, factory): pass
    def is_registered(self):""")
    ep = forwarded(tmp_path, """
        def wrapped():
            manager = get_manager()
            if not manager.is_registered():
                manager.register_factory(factory=manager.factories())
            if ServiceType.STORAGE not in manager.services:
                manager.register_factory(factory=PureFactory())
            try:
                return manager.get("reader")
            except Exception:
                return audit()
    """, app=app)
    assert not _capable(ep)
    assert [e.resource for e in ep.effects] == ["Doc"]
    assert "pruned except handler in app.wrapped" in ep.assumptions["binding-init:reader"]


@pytest.mark.parametrize("args", ['"reader", key="reader"', '**{"key": "reader"}',
                                   '*["reader"]', 'wrong="reader"'])
def test_invalid_or_unbound_argument_list(tmp_path, args):
    ep = forwarded(tmp_path, f'def wrapped(): return get_service({args})')
    assert "app.wrapped" not in ep.assumptions.get("binding-init:reader", "")


def test_raise_only_guard_cannot_prune_outer_handler(tmp_path):
    ep = forwarded(tmp_path, """
        def maybe():
            x = get_service("reader")
            if x.fail: raise TypeError("failed")
            return x

        def wrapped():
            try:
                return maybe()
            except Exception:
                return audit()
    """)
    assert "Audit" in [e.resource for e in ep.effects]
    assert "pruned except" not in ep.assumptions["binding-init:reader"]


@pytest.mark.parametrize("fallback", ["return audit()", 'raise TypeError("no service")'])
def test_uninitialized_guard_never_forwards(tmp_path, fallback):
    ep = forwarded(tmp_path, f"""
        def wrapped():
            x = get_service("reader")
            if x is None: {fallback}
            return x
    """, initialized=False)
    assert "binding-init:reader" not in ep.assumptions
    assert _capable(ep)


@pytest.mark.parametrize("member,test", [
    ("def check(self): return audit()", "x.check()"),
    ("def __getattr__(self, key): return audit()", "x.ready"),
    ("def __bool__(self): return audit()", "x"),
])
def test_guard_with_implicit_or_explicit_hook(tmp_path, member, test):
    app = APP.replace("class Reader:", "class Reader:\n    " + member)
    ep = forwarded(tmp_path, f"""
        def wrapped():
            x = get_service("reader")
            if {test}: raise TypeError("unavailable")
            return x
    """, app=app)
    assert "app.wrapped" not in ep.assumptions["binding-init:reader"]
    assert _capable(ep) or "Audit" in [e.resource for e in ep.effects]
    if test == "x.check()":
        assert "Audit" in [e.resource for e in ep.effects]


def test_decisive_boolean_operand_does_not_hide_truth_hook(tmp_path):
    app = APP.replace("class Reader:", "class Reader:\n    def __bool__(self): return audit()")
    ep = forwarded(tmp_path, """
        def wrapped():
            x = get_service("reader")
            if x and False: return audit()
            return x
    """, app=app)
    assert "pruned" not in ep.assumptions["binding-init:reader"]
    assert "app.wrapped" not in ep.assumptions["binding-init:reader"]


@pytest.mark.parametrize("condition", ['getattr(x, "ready")', "probe(x)"])
def test_indirect_descriptor_read_cannot_discharge_guard(tmp_path, condition):
    app = APP.replace("class Reader:", """class Reader:
    @property
    def ready(self): return audit()""")
    ep = forwarded(tmp_path, f"""
        def probe(service): return service.ready
        def wrapped():
            x = get_service("reader")
            if {condition}: raise TypeError("unavailable")
            return x
    """, app=app)
    assert "app.wrapped" not in ep.assumptions["binding-init:reader"]
    assert any(o.reason == "unresolved_guard_effects" for o in _capable(ep))
