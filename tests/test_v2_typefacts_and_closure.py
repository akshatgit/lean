"""Regression tests for bounded summaries, receiver evidence and external source proofs."""
import ast
from collections import Counter
import os
import shutil
from textwrap import dedent

import pytest
import yaml

from keyhole.adapters import FastAPISQLAlchemyAdapter, fastapi_sqla, receiver_types
from keyhole.adapters.typefacts import TypeFact, TypeMember, parse_fact
from keyhole.checker import check_endpoints
from keyhole.cli import main
from keyhole.closure import derive_symbol
from keyhole.policy import parse_policy


APP = """from fastapi import Depends, FastAPI
from sqlmodel import SQLModel
api = FastAPI()
class Doc(SQLModel, table=True):
    id: int
def get_db(): pass
"""


def scan(repo, code, **options):
    (repo / "app.py").write_text(APP + dedent(code))
    adapter = FastAPISQLAlchemyAdapter()
    endpoints = adapter.extract(repo, {}, **options)
    return endpoints, adapter.last_index


def test_cache_hits_preserve_depth_and_cycle_cuts(tmp_path, monkeypatch):
    monkeypatch.setattr(fastapi_sqla, "MAX_HELPER_DEPTH", 3)
    counts = Counter()
    original = fastapi_sqla._FunctionAnalyzer._analyze_body

    def count(analyzer):
        counts[analyzer.fn.name, analyzer.depth] += 1
        return original(analyzer)

    monkeypatch.setattr(fastapi_sqla._FunctionAnalyzer, "_analyze_body", count)
    code = ("def leaf(db): db.get(Doc, 1)\ndef shared(db): leaf(db)\ndef middle(db): shared(db)\n"
            "def outer(db):\n" + "    middle(db)\n" * 10 + dedent("""
            def cyclic(db):
                leaf(db)
                cyclic(db)
            @api.get("/deep")
            def deep(db=Depends(get_db)): outer(db)
            @api.get("/shallow")
            def shallow(db=Depends(get_db)): shared(db)
            @api.get("/cycle")
            def recursive(db=Depends(get_db)):
                cyclic(db)
                cyclic(db)
            """))
    (deep, shallow, recursive), index = scan(tmp_path, code)
    assert counts["middle", 2] == counts["cyclic", 1] == 1
    assert not deep.effects and deep.opaque
    assert len(shallow.effects) == 1 and not shallow.opaque
    assert index.depth_truncated_summary_cache
    assert all(s.hit_depth_limit and not s.hit_cycle for s in index.depth_truncated_summary_cache.values())
    assert recursive.opaque
    assert all("app.cyclic" in s.cycle_cut_targets for s in index.cycle_truncated_summary_cache.values())
    assert index.cycle_truncated_summary_cache
    assert all(not s.hit_depth_limit and not s.hit_cycle for s in index.summary_cache.values())


def test_type_resolution(tmp_path):
    _, index = scan(tmp_path, """
        from pathlib import Path
        from typing import Mapping
        from pydantic import SecretStr
        from sqlalchemy.ext.asyncio import AsyncSession
    """)
    def parse(s):
        return parse_fact(index.purity, "app", 1, 0, 1, s)
    assert parse("Mapping[str, Any]").members == (TypeMember("mapping", "typing.Mapping"),)
    assert parse("Optional[Literal['x', 'y']]") == TypeFact(
        "app", 1, 0, 1, (TypeMember("builtin", "str"),), True)
    assert parse("Union[Path, SecretStr, None]").members == (
        TypeMember("val", "pathlib.Path"), TypeMember("extinst", "pydantic.SecretStr"))
    for invalid in ["str | Any", "Unknown", "object", "Never", "type[str]", "Callable[..., str]",
                    "Doc", "AsyncSession", "UnknownExternal", "Literal[1, 'a']", "Literal[None]"]:
        assert parse(invalid) is None


@pytest.mark.parametrize(("revealed", "method", "extra", "name", "cleared"), [
    ("dict", "get", "class Friendly(dict): pass", "item", True),
    ("dict", "get", "class EvilDict(dict):\n    def __getitem__(self, k): return db.get(Doc, k)", "item", False),
    ("str | None", "partition", "", "item", True),
    ("Mapping[str, str]", "get", "from typing import Mapping", "item", True),
    ("Path", "exists", "from pathlib import Path", "item", True),
    ("SecretStr", "get_secret_value", "from pydantic import SecretStr", "item", True),
    ("DbClient", "query", "from weird_pkg import DbClient", "item", False),
    ("str | DbClient", "strip", "from weird_pkg import DbClient", "item", False),
    ("dict", "get", "", "session", False),
    ("str | Any", "strip", "", "item", False),
])
def test_receiver_fallback(tmp_path, monkeypatch, revealed, method, extra, name, cleared):
    def infer(index, endpoints, executable, python):
        assert endpoints == []
        tree = index.modules["app"][1]
        receiver, = [n.func.value for n in ast.walk(tree.body[-1].body[0]) if isinstance(n, ast.Call)
                     and isinstance(n.func, ast.Attribute) and n.func.attr == method]
        span = ("app", receiver.lineno, receiver.col_offset, receiver.end_col_offset)
        return {span[:3]: parse_fact(index.purity, *span, revealed)}
    monkeypatch.setattr(receiver_types, "probe", infer)
    code = extra + f'\n@api.get("/")\ndef handler({name}): return {name}.{method}()\n'
    (ep,), _ = scan(tmp_path, code, pyright="synthetic")
    assert (not any(o.may_have_effects for o in ep.opaque)) == cleared
    if cleared:
        assert "type:pyright" in ep.assumptions


@pytest.mark.parametrize("binding, comment", [
    ("x = cast(dict, mystery)", ""), ("x = mystery  # type: ignore", ""),
    ("x = mystery", "  # type: ignore[union-attr]"),
])
def test_author_override(tmp_path, monkeypatch, binding, comment):
    def infer(index, *_):
        tree = index.modules["app"][1]
        node, = [n.func.value for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name)
                 and n.func.value.id == "x"]
        return {("app", node.lineno, node.col_offset): "dict"}
    monkeypatch.setattr(receiver_types, "probe", infer)
    (ep,), _ = scan(tmp_path, f'from typing import cast\n@api.get("/")\ndef handler(mystery):\n'
                              f'    {binding}\n    return x.get("k"){comment}\n', pyright="test")
    assert any(o.may_have_effects and "x.get" in o.call for o in ep.opaque)


def test_live_one_pass_probe_and_private_mutator(tmp_path, monkeypatch):
    pyright = os.getenv("KEYHOLE_TEST_PYRIGHT") or shutil.which("basedpyright") or shutil.which("pyright")
    if not pyright:
        pytest.skip("requires a Pyright executable")
    calls = []
    original = FastAPISQLAlchemyAdapter._extract_routes

    def extract(adapter, *args):
        calls.append(1)
        return original(adapter, *args)

    monkeypatch.setattr(FastAPISQLAlchemyAdapter, "_extract_routes", extract)
    (ep,), _ = scan(tmp_path, """
        class Friendly(dict): pass
        @api.get("/")
        def handler(records: list[dict[str, str]], words: list[str]):
            pending: list = list()
            for record in records:
                pending.append(record.get("x"))
            for word in words:
                word.partition("x")
            return pending
    """, pyright=pyright)
    assert calls == [1]
    assert "type:pyright" in ep.assumptions
    assert not [o.call for o in ep.opaque if o.may_have_effects]


@pytest.fixture
def library(tmp_path, monkeypatch):
    root = tmp_path / "libs"
    pkg = root / "samplelib"
    pkg.mkdir(parents=True)
    monkeypatch.syspath_prepend(str(root))
    (pkg / "__init__.py").write_text("from .a import good, bad, run, wrapper\n")
    (pkg / "a.py").write_text(dedent("""
        from .b import middle
        import sqlalchemy
        def good(x): return x + 1
        def bad(): return middle()
        def run(fn, x): return fn(x)
        def wrapper(task, x): return run(task, x)
        class Store:
            def read(self): return sqlalchemy.select(1)
        def dynamic():
            import importlib
            return importlib.import_module("thing")
        def evaluate(): return eval("1")
        def network():
            import httpx
            return httpx.get("https://example.com")
    """))
    (pkg / "b.py").write_text("from .c import leaf\ndef middle(): return leaf()\n")
    (pkg / "c.py").write_text("import sqlalchemy\ndef leaf(): return sqlalchemy.select(1)\n")
    (pkg / "native.so").touch()
    return pkg


def test_function_closure_and_fingerprints(library):
    def derive(s):
        return derive_symbol("samplelib." + s)
    assert derive("good").status == "derived"
    assert derive("a.Store.read").status == derive("bad").status == "db_or_repository"
    assert derive("native.fn").status == "compiled_extension"
    assert derive("a.evaluate").status == derive("a.dynamic").status == "dynamic_escape"
    net = derive("a.network")
    assert (net.status, net.effect) == ("derived", "orm_only")
    assert derive("wrapper").callbacks == ["task"]
    (library / "c.py").write_text("def leaf(): return 2\n")
    pure = derive("bad")
    assert (pure.status, pure.effect) == ("derived", "none")
    (library / "c.py").write_text("def leaf(): return 3\n")
    assert pure.closure_sha256 != derive("bad").closure_sha256


def test_stubs_verify_callbacks_hash_and_effect(tmp_path, library):
    repo = tmp_path / "application"
    repo.mkdir()
    code = """
        from samplelib import wrapper
        from samplelib.a import network
        def evil(): return db.get(Doc, 1)
        @api.get("/good")
        def good(): wrapper(str, 1)
        @api.get("/bad")
        def bad(): wrapper(evil, 1)
        @api.get("/net")
        def net(): network()
    """
    scan(repo, code)
    assert main(["derive-stubs", str(repo)]) == 0
    (good, bad, net), _ = scan(repo, code)
    assert not good.opaque and bad.opaque and net.opaque
    (_, _, net), _ = scan(repo, code, policy=parse_policy({"adapter": {"orm_session_only": True}}))
    assert "adapter:orm_session_only" in net.assumptions
    path = repo / ".keyhole/neutral.d/samplelib.yaml"
    rows = yaml.safe_load(path.read_text())
    next(r for r in rows["symbols"] if r["symbol"].endswith(".wrapper"))["callbacks"] = []
    path.write_text(yaml.safe_dump(rows))
    (good, bad, _), _ = scan(repo, code)
    assert good.opaque and bad.opaque
    assert main(["derive-stubs", str(repo), "--symbols", "samplelib.wrapper"]) == 0
    with (library / "a.py").open("a") as stream:
        stream.write("\ndef wrapper(task, x): return x\n")
    (good, _, _), _ = scan(repo, code)
    assert good.opaque


def test_drafted_contract_provenance(tmp_path):
    directory = tmp_path / ".keyhole" / "neutral.d"
    directory.mkdir(parents=True)
    (directory / "sample.yaml").write_text(yaml.safe_dump({"schema": 1, "dist": "sample",
        "provenance": "drafted", "symbols": [{"symbol": "sample.check", "kind": "function",
        "effect": "none", "callbacks": []}]}))
    (ep,), _ = scan(tmp_path, """
        from sample import check
        @api.get("/")
        def route(): check()
    """)
    assert not ep.opaque and "stub-drafted:sample.check" in ep.assumptions
    assert check_endpoints([ep], parse_policy({}))[0].verdict == "no_effects_assumed"


def test_dependency_cache_replays_truncation(tmp_path, monkeypatch):
    monkeypatch.setattr(fastapi_sqla, "MAX_HELPER_DEPTH", 2)
    calls = Counter()
    original = fastapi_sqla._FunctionAnalyzer._dependency_summary

    def count(analyzer, ref, *args):
        calls[ref.node.name, analyzer.depth] += 1
        return original(analyzer, ref, *args)

    monkeypatch.setattr(fastapi_sqla._FunctionAnalyzer, "_dependency_summary", count)
    (first, second, shallow), index = scan(tmp_path, """
        def read(db=Depends(get_db)): db.get(Doc, 1)
        def middle(x=Depends(read)): pass
        def outer(x=Depends(middle)): pass
        @api.get("/one")
        def one(x=Depends(outer)): pass
        @api.get("/two")
        def two(x=Depends(outer)): pass
        @api.get("/short")
        def short(x=Depends(read)): pass
    """)
    assert calls["outer", 0] == 1
    assert index.depth_truncated_dep_cache
    assert all(d.hit_depth_limit for d in index.depth_truncated_dep_cache.values())
    assert all(any(o.reason == "recursion_or_depth_limit" for o in e.opaque) for e in (first, second))
    assert not first.effects and not second.effects
    assert len(shallow.effects) == 1 and not shallow.opaque


def test_no_cross_stack_cycle_reuse(tmp_path):
    (left, right), index = scan(tmp_path, """
        def a(db):
            db.get(Doc, 1)
            shared(db)
        def shared(db): a(db)
        def b(db): shared(db)
        @api.get("/left")
        def left(db=Depends(get_db)): a(db)
        @api.get("/right")
        def right(db=Depends(get_db)): b(db)
    """)
    entries = [value for (key, depth, _), value in index.cycle_truncated_summary_cache.items()
               if key[0] == "app.shared" and depth == 1]
    assert {s.cycle_cut_targets for s in entries} == {frozenset({"app.a"}), frozenset({"app.shared"})}
    assert left.effects and right.effects


def test_disagreeing_native_type_wins(tmp_path, monkeypatch):
    def infer(index, *_):
        receiver = index.modules["app"][1].body[-1].body[0].value.func.value
        span = ("app", receiver.lineno, receiver.col_offset, receiver.end_col_offset)
        return {span[:3]: TypeFact(*span, (TypeMember("extinst", "weird_pkg.DbClient"),))}
    monkeypatch.setattr(receiver_types, "probe", infer)
    (ep,), _ = scan(tmp_path, """
        @api.get("/")
        def route(value: str): value.strip()
    """, pyright="test")
    assert not ep.opaque and "type:pyright" not in ep.assumptions


def test_ambiguous_classes_and_external_writes(tmp_path):
    for module in ["first", "second"]:
        (tmp_path / (module + ".py")).write_text("class Ambiguous: pass\n")
    _, index = scan(tmp_path, """
        from weird_pkg import DbClient
        def writer(client): client.body = 1
    """)
    purity = index.purity
    assert parse_fact(purity, "app", 1, 0, 1, "Ambiguous") is None
    fn = index.modules["app"][1].body[-1]
    target = fn.body[0].targets[0]
    receiver = target.value
    span = ("app", receiver.lineno, receiver.col_offset, receiver.end_col_offset)
    purity.receiver_types = {span[:3]: parse_fact(purity, *span, "DbClient")}
    assert not purity.store_free(purity.ctx_for("app", fn), target)


def test_reachable_callback_alias_and_constructor(library):
    path = library / "extra.py"
    path.write_text(dedent("""
        class Box:
            def __init__(self, data): self.data = data
        def run(fn, x):
            local = fn
            return local(x)
        def dyn(obj, name):
            return getattr(obj, name)()
        def broken():
            import sqlite3
        def primitive():
            from .native import run
            return run()
    """))
    for symbol, status in [("Box", "derived"), ("dyn", "dynamic_escape"), ("broken", "db_or_repository"),
                           ("primitive", "compiled_extension")]:
        assert derive_symbol("samplelib.extra." + symbol).status == status
    assert derive_symbol("samplelib.extra.run").callbacks == ["fn"]
    assert derive_symbol("samplelib.extra.run", repo_packages={"samplelib"}).status != "derived"


def test_drafted_row_caps_safe_effect(tmp_path):
    directory = tmp_path / ".keyhole/neutral.d"
    directory.mkdir(parents=True)
    (directory / "sample.yaml").write_text(yaml.safe_dump({"schema": 1, "provenance": "drafted",
        "symbols": [{"symbol": "sample.check", "kind": "function", "effect": "none"}]}))
    policy = parse_policy({"resources": {"Doc": {"confirmed": True, "read": "owner(id)"}}})
    (ep,), _ = scan(tmp_path, """
        from sample import check
        def get_current_user(): pass
        @api.get("/{uid}")
        def route(uid: int, db=Depends(get_db), user=Depends(get_current_user)):
            check()
            doc = db.get(Doc, uid)
            if doc.id != user.id: raise ValueError()
            return doc
    """, policy=policy)
    result, = check_endpoints([ep], policy)
    assert result.verdict == result.effects[0].verdict == "safe_assumed"
    assert "stub-drafted:sample.check" in result.provenance


def test_alternate_interpreter_never_runs_library_or_startup_hooks(tmp_path, monkeypatch):
    import sys
    exe = tmp_path / "python"
    exe.symlink_to(sys.executable)
    marker = tmp_path / "executed"
    (tmp_path / "sitecustomize.py").write_text(f"open({str(marker)!r}, 'w').close()\n")
    (tmp_path / "sidefx.py").write_text(f"open({str(marker)!r}, 'w').close()\ndef pure(): return 1\n")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    assert derive_symbol("sidefx.pure", python_exe=exe).status == "derived"
    assert not marker.exists()


def test_local_import_checks_initializer(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "local_fn.py").write_text("def clean():\n    from helper_lib import read\n    return read()\n")
    helper = tmp_path / "helper_lib.py"
    helper.write_text("def read(): return 1\n")
    assert derive_symbol("local_fn.clean").status == "derived"
    helper.write_text("import sqlite3\nsqlite3.connect('sample')\ndef read(): return 1\n")
    assert derive_symbol("local_fn.clean").status != "derived"
