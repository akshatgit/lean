"""Regression tests for bounded helper and dependency expansion."""
from collections import Counter
from textwrap import dedent

import pytest

from keyhole.adapters import FastAPISQLAlchemyAdapter, fastapi_sqla
from keyhole.checker import check_endpoints
from keyhole.policy import parse_policy


APP = """from fastapi import FastAPI, Depends
from sqlmodel import SQLModel, Field
from external import inspect_value
app = FastAPI()
class Doc(SQLModel, table=True):
    id: int = Field(primary_key=True)
def get_db(): pass
"""
POLICY = parse_policy({"resources": {"Doc": {"confirmed": True, "read": "owner(id)"}}})


def extract(tmp_path, code):
    (tmp_path / "app.py").write_text(APP + dedent(code))
    return FastAPISQLAlchemyAdapter().extract(tmp_path, {}, policy=POLICY)


def cut(ep):
    return [o for o in ep.opaque if o.reason == "recursion_or_depth_limit"]


def verdict(ep):
    result, = check_endpoints([ep], POLICY)
    return result.verdict


def reads(ep):
    return [(e.kind, e.resource) for e in ep.effects]


def test_deep_acyclic_dependency(tmp_path):
    helpers = "".join(f"def h{i}(db): h{i + 1}(db)\n" for i in range(1, 8))
    ep, = extract(tmp_path, helpers + dedent("""
        def h8(db): db.get(Doc, 1)
        def dep(db=Depends(get_db)): h1(db)
        @app.get("/")
        def route(x=Depends(dep)): pass
    """))
    assert not cut(ep)
    assert reads(ep) == [("read", "Doc")]
    assert verdict(ep) == "violation"


@pytest.mark.parametrize("dependency", [False, True])
def test_deep_then_shallow(tmp_path, monkeypatch, dependency):
    monkeypatch.setattr(fastapi_sqla, "MAX_HELPER_DEPTH", 3)
    if dependency:
        code = """
            def shared(db=Depends(get_db)): leaf(db)
            def middle(x=Depends(shared)): pass
            def outer(x=Depends(middle)): pass
            @app.get("/deep")
            def first(x=Depends(outer)): pass
            @app.get("/shallow")
            def second(x=Depends(shared)): pass
        """
    else:
        code = """
            def shared(db): leaf(db)
            def middle(db): shared(db)
            def outer(db): middle(db)
            @app.get("/deep")
            def first(db=Depends(get_db)): outer(db)
            @app.get("/shallow")
            def second(db=Depends(get_db)): shared(db)
        """
    deep, shallow = extract(tmp_path, "def leaf(db): db.get(Doc, 1)\n" + dedent(code))
    assert cut(deep)
    assert not cut(shallow)
    assert reads(shallow) == [("read", "Doc")]


@pytest.mark.parametrize("callee", ["f", "g"])
def test_recursive_analysis_is_never_cached(tmp_path, monkeypatch, callee):
    indexes = []
    init = fastapi_sqla._RepoIndex.__init__

    def capture(index, *args, **kwargs):
        init(index, *args, **kwargs)
        indexes.append(index)

    monkeypatch.setattr(fastapi_sqla._RepoIndex, "__init__", capture)
    recursive, independent = extract(tmp_path, f"""
        def leaf(db): db.get(Doc, 1)
        def f(db):
            leaf(db)
            {callee}(db)
        def g(db): f(db)
        @app.get("/recursive")
        def recursive(db=Depends(get_db)): f(db)
        @app.get("/leaf")
        def independent(db=Depends(get_db)): leaf(db)
    """)
    assert cut(recursive)
    assert verdict(recursive) == "possible_violation"
    assert not cut(independent)
    assert verdict(independent) == "violation"
    assert {k[0] for k in indexes[-1].summary_cache} == {"app.leaf"}


def test_diamond_deduplication(tmp_path):
    branches = "".join(f"def d{i}(db):\n    d{i + 1}(db)\n    d{i + 1}(db)\n" for i in range(1, 4))
    ep, = extract(tmp_path, branches + dedent("""
        def d4(db):
            if inspect_value():
                raise ValueError()
            db.get(Doc, 1)
        @app.get("/")
        def route(db=Depends(get_db)): d1(db)
    """))
    assert len([o for o in ep.opaque if "inspect_value" in o.call]) == 1
    assert len([c for c in ep.unmodeled_checks if "inspect_value" in c.expression]) == 1
    assert reads(ep) == [("read", "Doc")]
    assert verdict(ep) == "possible_violation"


def test_distinct_origins_survive_rebasing(tmp_path):
    ep, = extract(tmp_path, """
        def read_twice(db):
            db.get(Doc, 1)
            db.get(Doc, 1)
        @app.get("/")
        def route(db=Depends(get_db)): read_twice(db)
    """)
    assert reads(ep) == [("read", "Doc")] * 2
    assert verdict(ep) == "violation"


def test_dependency_memoization_isolation(tmp_path, monkeypatch):
    calls = Counter()
    analyze = fastapi_sqla._FunctionAnalyzer._analyze_body

    def counted(analyzer):
        calls[analyzer.fn.name] += 1
        return analyze(analyzer)

    monkeypatch.setattr(fastapi_sqla._FunctionAnalyzer, "_analyze_body", counted)
    guarded, plain = extract(tmp_path, """
        def get_current_user(db=Depends(get_db)):
            db.get(Doc, 1)
        def load(uid: int, db=Depends(get_db)):
            doc = db.get(Doc, uid)
            return doc
        @app.get("/guarded")
        def guarded(user=Depends(get_current_user), doc=Depends(load)):
            if doc.id != user.id: raise ValueError()
            return doc
        @app.get("/plain")
        def plain(user=Depends(get_current_user), doc=Depends(load)): return doc
    """)
    assert calls["get_current_user"] == calls["load"] == 1
    assert reads(guarded) == reads(plain) == [("read", "Doc")] * 2
    assert all(a is not b for a, b in zip(guarded.effects, plain.effects))
    assert guarded.effects[-1].guards
    assert not plain.effects[-1].guards


def test_guard_on_returned_duplicate_leaves_sibling_read_unguarded(tmp_path):
    ep, = extract(tmp_path, """
        def get_current_user(): pass
        def fetch(db, uid):
            doc = db.get(Doc, uid)
            return doc
        def load(db, uid):
            fetch(db, uid)
            return fetch(db, uid)
        @app.get("/")
        def route(uid: int, db=Depends(get_db), user=Depends(get_current_user)):
            doc = load(db, uid)
            if doc.id != user.id: raise ValueError()
            return doc
    """)
    assert reads(ep) == [("read", "Doc")] * 2
    assert not ep.effects[0].guards
    assert ep.effects[1].guards
    result, = check_endpoints([ep], POLICY)
    assert [r.verdict for r in result.effects] == ["violation", "safe"]


def test_direct_call_sites_survive_diamond_compaction(tmp_path):
    ep, = extract(tmp_path, """
        def leaf(db):
            inspect_value()
            db.get(Doc, 1)
        @app.get("/")
        def route(db=Depends(get_db)):
            leaf(db)
            leaf(db)
    """)
    assert reads(ep) == [("read", "Doc")] * 2
    sites = {e.helper_site for e in ep.effects}
    assert len(sites) == 2
    assert {o.helper_site for o in ep.opaque if "inspect_value" in o.call} == sites


def test_shallow_cache_hit_cannot_bypass_deep_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(fastapi_sqla, "MAX_HELPER_DEPTH", 2)
    shallow, deep = extract(tmp_path, """
        def leaf(db): db.get(Doc, 1)
        def shared(db): leaf(db)
        def outer(db): shared(db)
        @app.get("/shallow")
        def first(db=Depends(get_db)): shared(db)
        @app.get("/deep")
        def second(db=Depends(get_db)): outer(db)
    """)
    assert not cut(shallow)
    assert reads(shallow) == [("read", "Doc")]
    assert cut(deep)
    assert not deep.effects


def test_forwarded_query_builder(tmp_path):
    ep, = extract(tmp_path, """
        from sqlmodel import select
        def statement():
            return select(Doc)
        def forwarded(uid):
            stmt = statement()
            filtered = stmt.where(Doc.id == uid)
            return filtered
        @app.get("/")
        def route(uid: int, db=Depends(get_db)):
            return db.exec(forwarded(uid)).all()
    """)
    assert not ep.opaque
    assert reads(ep) == [("read", "Doc")]
    assert ep.effects[0].selector == {"eq": [{"field": "id"}, {"param": "uid"}]}


@pytest.mark.parametrize("callee", ["f", "g"])
def test_effect_free_recursion_still_blocks_a_definite_violation(tmp_path, callee):
    ep, = extract(tmp_path, f"""
        def f(): return {callee}()
        def g(): return f()
        @app.get("/")
        def route(db=Depends(get_db)):
            f()
            db.get(Doc, 1)
    """)
    note, = cut(ep)
    assert note.may_block and not note.may_have_effects
    assert verdict(ep) == "possible_violation"
