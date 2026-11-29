import sys
import types
from textwrap import indent

import pytest
import yaml

from keyhole import air, snapshot
from keyhole.adapters import FastAPISQLAlchemyAdapter
from keyhole.checker import check_endpoints, summarize_config_invariants
from keyhole.guard_verify import checked_when, verify_helper_guard
from keyhole.guard_summaries import source_for
from keyhole.policy import Policy
from test_unknown_binding_init import _project
from test_unknown_dispatch_binding import _app, ROUTES, _capable
from test_v2_config_conditioned_safety import BASE, CHECK, GUARD, POLICY, ROUTE
from test_v2_hub_certificates import proposal

FLAG = 'env.BYPASS_ADMIN_ACCESS_CONTROL'
CONFIG = '''import os
BYPASS_ADMIN_ACCESS_CONTROL = os.environ.get("BYPASS_ADMIN_ACCESS_CONTROL", "False").lower() == "true"
WEBUI_AUTH = os.environ["AUTH"].strip() != "false"
ENABLE_SIGNUP = False if not WEBUI_AUTH else os.getenv("ENABLE_SIGNUP", "True").lower() == "true"
'''
TEST = 'user.role == "admin" and BYPASS'


def route(tmp_path, body, extra=""):
    (tmp_path / 'env.py').write_text(CONFIG + extra)
    (tmp_path / 'config.py').write_text('import env\nBYPASS = env.BYPASS_ADMIN_ACCESS_CONTROL\n')
    (tmp_path / 'app.py').write_text(BASE + 'from config import BYPASS\nfrom sqlmodel import select\n'
                                     + ROUTE + indent(body, '    '))
    adapter = FastAPISQLAlchemyAdapter()
    eps = adapter.extract(tmp_path, {}, policy=POLICY)
    return eps, adapter.last_index


@pytest.mark.parametrize('alias', [False, True])
def test_imported_bypass_guard(tmp_path, alias):
    guard = 'bypass' if alias else f'({TEST})'
    body = (f'bypass = {TEST}\n' if alias else '') + (
        f'doc = db.get(Doc, doc_id)\nif not {guard} and doc.user_id != user.id: raise ValueError()\nreturn doc')
    eps, index = route(tmp_path, body)
    param = eps[0].params['config:' + FLAG]
    assert param.source == 'config' and not param.attacker_controlled
    assert checked_when(index, air.eq(air.config(FLAG), air.const(False))).boolean('env.ENABLE_SIGNUP')
    assert_flip(eps)


def assert_flip(eps):
    for pin in (False, True):
        results = check_endpoints(eps, POLICY, world={FLAG: pin})
        effects = results[0].effects
        assert all(e.verdict == 'safe_assumed' or e.verdict == 'safe' for e in effects) == (not pin)
        invariant, = summarize_config_invariants(results)
        assert invariant['status'] == ('misconfigured' if pin else 'ok')
        assert any(f.flag == FLAG and f.unsafe_value == 'true' for e in effects for f in e.config_flips)
        if pin:
            assert any(e.witness for e in effects)
        else:
            assert any(e.verdict == 'safe_assumed' for e in effects)


@pytest.mark.parametrize('checked', [True, False])
def test_ternary_filter(tmp_path, checked):
    query = 'stmt = stmt.where(Doc.user_id == user_id)'
    body = ('if not user.id: raise ValueError()\n' if checked else '') + (
        f'user_id = None if ({TEST}) else user.id\nstmt = select(Doc)\n'
        + ('if user_id: ' if checked else '') + query + '\nreturn db.exec(stmt).all()')
    eps, _ = route(tmp_path, body)
    assert_flip(eps)


@pytest.mark.parametrize('mutation', [
    'def change(v):\n    global BYPASS_ADMIN_ACCESS_CONTROL\n    BYPASS_ADMIN_ACCESS_CONTROL = v',
    'import env as cfg\ndef change(v): cfg.BYPASS_ADMIN_ACCESS_CONTROL = v',
    'import env as cfg\ndef change(v): setattr(cfg, "BYPASS_ADMIN_ACCESS_CONTROL", v)',
    'import env as cfg\ndef change(): del cfg.BYPASS_ADMIN_ACCESS_CONTROL',
    'import env as cfg\ndef change(v): vars(cfg)["BYPASS_ADMIN_ACCESS_CONTROL"] = v',
])
def test_poison(tmp_path, mutation):
    (tmp_path / 'other.py').write_text(mutation if 'global' not in mutation else '')
    eps, index = route(tmp_path, 'if BYPASS: return db.get(Doc, doc_id)', mutation if 'global' in mutation else '')
    assert FLAG in index._config_index.poisoned_module_flags
    assert 'config:' + FLAG not in eps[0].params


def test_inline_getenv(tmp_path):
    eps, _ = route(tmp_path, 'import os\nif os.getenv("BYPASS"): return db.get(Doc, doc_id)')
    assert not any(p.startswith('config:') for p in eps[0].params)
    assert any('getenv' in op.call for op in eps[0].opaque)


def test_snapshot_flags(tmp_path, monkeypatch):
    mod = types.ModuleType('env')
    vars(mod).update(__file__=str(tmp_path / 'env.py'), FLAG=True, _PRIVATE=False, lower=True,
                     STRING='hidden', SECRET_KEY=True, API_KEY=False)
    monkeypatch.setitem(sys.modules, 'env', mod)
    values = {}
    snapshot.collect(tmp_path, [], values)
    assert values == {'env.FLAG': 'true'}


FACTORIES = '''
class BaseFactory:
    def __init__(self, service): pass
class AuthFactory(BaseFactory):
    def __init__(self): super().__init__(Reader)
class DirtyFactory(BaseFactory):
    def __init__(self): session.commit()
'''


@pytest.mark.parametrize('hybrid', [False, True])
def test_super_targets(tmp_path, hybrid):
    source = 'class Reader: pass\n' + FACTORIES
    if hybrid:
        source += 'class Hybrid(AuthFactory, DirtyFactory): pass\n'
    (tmp_path / 'app.py').write_text(source)
    adapter = FastAPISQLAlchemyAdapter()
    adapter.extract(tmp_path, {})
    p = adapter.last_index.purity
    assert p.class_ctor_free('app.AuthFactory') == (not hybrid)
    assert not p.class_ctor_free('app.DirtyFactory')
    closure, _ = p.symbol_holes('app.AuthFactory.__init__')
    assert ('app.DirtyFactory.__init__' in closure) == hybrid


@pytest.mark.parametrize('stub', [False, True])
def test_certified_factory_binding(tmp_path, stub):
    app = _app().replace('def get_guarded():', FACTORIES.replace(
        'def __init__(self, service): pass', 'def __init__(self, service): service.configure()')
        + '\ndef get_guarded():').replace('service = get_service("reader")',
                                          'service = get_service("reader", AuthFactory())')
    if stub:
        app = app.replace('self.services[key] = Reader()', 'self.services[key] = Stub()')
    app = app.replace("class Reader:", "class Reader:\n    @staticmethod\n    def configure(): pass")
    bindings = _project(tmp_path, ROUTES, app)
    adapter = FastAPISQLAlchemyAdapter()
    adapter.extract(tmp_path, {}, bindings=bindings)
    cert = proposal(adapter.last_index.purity, 'app.BaseFactory.__init__')
    cert_dir = tmp_path / '.keyhole/certs'
    cert_dir.mkdir(parents=True, exist_ok=True)
    (cert_dir / 'H-0001.yaml').write_text(yaml.safe_dump(cert))
    ep, = adapter.extract(tmp_path, {}, bindings=bindings)
    assert adapter.last_index.certificates[0].status == "RESIDUAL", adapter.last_index.certificates[0].objections
    if stub:
        assert _capable(ep)
    else:
        assert not _capable(ep)
        assert 'assume:H-0001' in ep.assumptions
        assert 'pruned' in ep.assumptions['binding-init:reader']
        assert [(e.kind, e.resource) for e in ep.effects] == [('read', 'Doc')]
        policy = Policy(rules={('Doc', 'read'): True}, confirmed={'Doc': True})
        assert check_endpoints([ep], policy)[0].effects[0].verdict == 'safe_assumed'


def test_falsy_principal_id_keeps_unfiltered_path(tmp_path):
    eps, _ = route(tmp_path, f'user_id = None if ({TEST}) else user.id\nstmt = select(Doc)\n'
                   'if user_id: stmt = stmt.where(Doc.user_id == user_id)\nreturn db.exec(stmt).all()')
    result, = check_endpoints(eps, POLICY, world={FLAG: False})
    assert any(effect.verdict in ('violation', 'possible_violation') for effect in result.effects)

def test_guard_summary_module_flag(tmp_path):
    route(tmp_path, 'return db.get(Doc, doc_id)')
    path = tmp_path / 'app.py'
    source = path.read_text() + ('\ndef check(doc, user):\n    if BYPASS: return\n'
                                 '    if doc.user_id != user.id:\n        raise ValueError()\n')
    claim = dict(kind='guard', call='app.check', mode='raises', status='verified', guard=GUARD,
                 args=['doc', 'user'], evidence=[CHECK], when=air.eq(air.config(FLAG), air.const(False)),
                 drafted_by=dict(backend='fixture', model='test', at='2026-01-01'))
    for shadowed in (False, True):
        path.write_text(source + ('    BYPASS = user.role\n' if shadowed else ''))
        claim['source'] = dict(file='app.py', sha256=source_for(tmp_path, 'app.py', 'app.check').sha256)
        adapter = FastAPISQLAlchemyAdapter()
        adapter.extract(tmp_path, {}, policy=POLICY)
        index = adapter.last_index
        verdict = verify_helper_guard(tmp_path, index, index.functions['app.check'], claim)
        assert (verdict.status == 'VERIFIED') == (not shadowed)


@pytest.mark.parametrize('mutates', [False, True])
def test_identity_class_decorator_in_binding_decide(tmp_path, mutates):
    dec = (
        'def register(tag):\n'
        '    def decorator(cls):\n'
        + ('        cls.__instancecheck__ = lambda self, x: True\n' if mutates else '        _ = tag\n')
        + '        return cls\n'
        '    return decorator\n'
        '@register("stub")\n'
        'class Stub:'
    )
    app = _app().replace('def get_guarded():', FACTORIES.replace(
        'def __init__(self, service): pass', 'def __init__(self, service): service.configure()')
        + '\ndef get_guarded():').replace('service = get_service("reader")',
                                          'service = get_service("reader", AuthFactory())').replace(
        'class Stub:', dec).replace(
        'class Reader:', 'class Reader:\n    @staticmethod\n    def configure(): pass')
    bindings = _project(tmp_path, ROUTES, app)
    adapter = FastAPISQLAlchemyAdapter()
    adapter.extract(tmp_path, {}, bindings=bindings)
    cert = proposal(adapter.last_index.purity, 'app.BaseFactory.__init__')
    cert_dir = tmp_path / '.keyhole/certs'
    cert_dir.mkdir(parents=True, exist_ok=True)
    (cert_dir / 'H-0001.yaml').write_text(yaml.safe_dump(cert))
    ep, = adapter.extract(tmp_path, {}, bindings=bindings)
    if mutates:
        assert _capable(ep)
    else:
        assert not _capable(ep)
        assert 'pruned' in ep.assumptions['binding-init:reader']
        assert [(e.kind, e.resource) for e in ep.effects] == [('read', 'Doc')]

