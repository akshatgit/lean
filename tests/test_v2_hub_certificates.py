from textwrap import dedent

import pytest
import yaml

from keyhole import certs, discharge
from keyhole.adapters.fastapi_sqla import FastAPISQLAlchemyAdapter
from keyhole.assumptions import AssumptionSet, closure_digest, parse_entry
from keyhole.checker import check_endpoints
from keyhole.cli import main
from keyhole.policy import load_policy


def put(repo, path, source):
    file = repo / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(dedent(source).lstrip())


def scan(repo):
    adapter = FastAPISQLAlchemyAdapter()
    eps = adapter.extract(repo, {})
    return adapter.last_index.purity, eps


def proposal(p, symbol, *, domain=None):
    closure, holes = p.symbol_holes(symbol)
    rows = []
    for h in holes:
        use = discharge.MENU.get(h.kind)
        if use:
            spec = {"use": use}
            if use == "closed_module_set":
                spec["domain"] = domain
            rows.append(dict(site=h.site, kind=h.kind, discharge=spec))
    return dict(schema=1, id="H-0001", target={"symbol": symbol}, claim={"effects": []},
                holes=rows, closure={"sha256": closure_digest(p, symbol, closure)})


def verified(p, symbol, **kwargs):
    return certs.verify_certificate(p, proposal(p, symbol, **kwargs))


def test_all_root_holes_and_deep_review(tmp_path):
    put(tmp_path, "app.py", """
        import vendor
        def top(): mid()
        def mid(): branch()
        def branch():
            leaf()
            vendor.unknown()
        def leaf(x=None):
            x.unknown()
            mystery()
    """)
    p, _ = scan(tmp_path)
    closure, holes = p.symbol_holes("app.top")
    assert closure == ["app.branch", "app.leaf", "app.mid", "app.top"]
    assert {(h.site, h.kind) for h in holes} == {("app.py:6:4", "external_symbol"),
        ("app.py:8:4", "untyped_receiver"), ("app.py:9:4", "other")}
    a = parse_entry(dict(id="A", target={"symbol": "app.top"}, claim={"effects": []}))
    entries = AssumptionSet([a])
    entries.resolve(p)
    a.review = dict(by="tester", entry_sha256=a.entry_sha256, target_sha256=a.target_sha256)
    entries.resolve(p)
    assert a.status == "reviewed"
    with (tmp_path / "app.py").open("a") as f:
        f.write("    session.commit()\n")
    entries.resolve(scan(tmp_path)[0])
    assert a.status == "stale"


LOGGING = """
    import logging
    import structlog
    from fastapi import FastAPI
    app = FastAPI()
    logger = structlog.get_logger()
    def make_redactor():
        def redact(msg): return msg
        return redact
    class Formatter(logging.Formatter):
        def __init__(self): self._redact = make_redactor()
        def format(self, msg): return self._redact(msg)
    class Handler(logging.Handler):
        def emit(self, msg, level): getattr(logger, level)(msg)
    @app.get("/ping")
    def ping():
        logger.info("ping")
        return True
"""


def test_logging_hub(tmp_path):
    put(tmp_path, "app.py", LOGGING)
    p, eps = scan(tmp_path)
    assert not p._loggers_free() and any(o.may_have_effects for o in eps[0].opaque)
    data = proposal(p, "<logging>")
    result = certs.verify_certificate(p, data)
    assert [h["kind"] for h in result.holes] == ["callable_attribute", "dynamic_attr_call"]
    assert result.status == "VERIFIED", result
    put(tmp_path, ".keyhole/certs/H-0001.yaml", yaml.safe_dump(data))
    p, eps = scan(tmp_path)
    assert p._loggers_free() and not eps[0].opaque
    data["closure"]["sha256"] = "0" * 64
    put(tmp_path, ".keyhole/certs/H-0001.yaml", yaml.safe_dump(data))
    p, eps = scan(tmp_path)
    assert p.index.certificates[0].status == "STALE"
    assert not p._loggers_free() and eps[0].opaque


@pytest.mark.parametrize("other", [
    "def db_writer(x): session.commit()\nformatter._redact = db_writer",
    "def replace(obj, name, writer): setattr(obj, name, writer)",
    "import logging\nclass Writer(logging.Handler):\n    def emit(self, x): session.execute(x)",
])
def test_logging_decoys(tmp_path, other):
    put(tmp_path, "app.py", LOGGING)
    put(tmp_path, "other.py", other)
    result = verified(scan(tmp_path)[0], "<logging>")
    assert result.status == "REFUTED", result


CACHE = """
    from enum import Enum
    import importlib
    import typing
    from cachetools import cached, LRUCache
    class Service(str, Enum):
        A = "first"
        B = "second"
    def key_fn(svc): return 0
    def create(x: str): return x
    @cached(cache=LRUCache(1), key=key_fn)
    def factory(svc: Service):
        importlib.import_module(f"pkg.{svc.value}")
        return typing.get_type_hints(create)
    def root(svc: Service):
        return factory(svc)
"""


@pytest.mark.parametrize("variant,status", [
    ("pure", "VERIFIED"), ("module", "REFUTED"), ("key", "REFUTED"), ("annotation", "REFUTED"),
    ("string", "REFUTED"), ("path", "REFUTED"),
])
def test_cached_import_hub(tmp_path, variant, status):
    src = CACHE
    if variant == "key":
        src = src.replace("return 0", "return session.commit()")
    if variant in ("annotation", "string"):
        src = src.replace("x: str", "x: run_db()" if variant == "annotation" else 'x: "run_db()"')
    if variant == "path":
        src = src.replace("svc.value", "request.name")
    put(tmp_path, "app.py", src)
    put(tmp_path, "pkg/__init__.py", "")
    put(tmp_path, "pkg/first.py", "X = 1")
    put(tmp_path, "pkg/second.py", "session.execute('s')" if variant == "module" else "X = 2")
    p, _ = scan(tmp_path)
    result = verified(p, "app.root", domain="app.Service")
    expected = {"decorated_call", "dynamic_import", "annotation_eval"}
    if variant == "key":
        expected.add("db_kernel")
    assert {h["kind"] for h in result.holes} == expected
    assert result.status == status, result


@pytest.mark.parametrize("code,rule", [
    ("session.execute(1)", "R1"), ("eval('1')", "R5"), ("subprocess.run([])", "R5"), ("pass", "R9")
])
def test_independent_refuters(tmp_path, code, rule):
    put(tmp_path, "app.py", f"import subprocess\ndef leaf(): {code}\ndef top(): leaf()")
    p, _ = scan(tmp_path)
    data = proposal(p, "app.top")
    data.update(status="VERIFIED", holes=[])
    result = certs.verify_certificate(p, data, db_stack_symbols=["app.leaf"] if rule == "R9" else [])
    assert result.status == "REFUTED" and any(s.startswith(rule) for s in result.objections)


def test_residual_quarantine(tmp_path):
    put(tmp_path, "app.py", """
        from fastapi import FastAPI
        import vendor
        app = FastAPI()
        def emit(): vendor.opaque()
        @app.get("/")
        def ping():
            emit()
            return True
    """)
    put(tmp_path, "keyhole.policy.yaml", "resources: {}")
    p, _ = scan(tmp_path)
    data = proposal(p, "app.emit")
    result = certs.verify_certificate(p, data)
    assert result.status == "RESIDUAL"
    assert certs.compile_residual_assumptions([result])["assumptions"][0]["fingerprint"]["sha256"] == result.sha256
    put(tmp_path, ".keyhole/certs/H-0001.yaml", yaml.safe_dump(data))
    _, eps = scan(tmp_path)
    verdict = check_endpoints(eps, load_policy(tmp_path / "keyhole.policy.yaml"))[0]
    assert verdict.verdict == "no_effects_assumed"


def test_cli_retry_and_clean_rescan(tmp_path, monkeypatch):
    import json
    from keyhole import backends
    put(tmp_path, "app.py", LOGGING.replace("logger.info", '"""Never send this docstring"""\n        logger.info'))
    put(tmp_path, "keyhole.policy.yaml", "resources: {}")
    assert main(["certify", str(tmp_path), "--dry-run"]) == 0
    directory = tmp_path / ".keyhole/certs"
    packets = json.loads((directory / "packets.json").read_text())
    assert packets[0]["target"] == "<logging>" and len(packets[0]["holes"]) == 2
    prompts = []

    def backend(symbol, prompt):
        prompts.append(json.loads(prompt))
        rows = prompts[-1]["packet"]["holes"]
        return {"holes": [dict(row, discharge={"use": discharge.MENU[row["kind"]] if len(prompts) > 1 else "bad"})
                          for row in rows]}

    monkeypatch.setattr(backends, "CommandBackend", lambda name, **kwargs: backend)
    assert main(["certify", str(tmp_path), "--backend", "codex"]) == 0
    assert len(prompts) == 2 and prompts[1]["objections"]
    assert yaml.safe_load((directory / "H-0001.yaml").read_text())["status"] == "VERIFIED"
    assert not scan(tmp_path)[1][0].opaque


@pytest.mark.parametrize("declaration,body,expected", [
    ("class Base:\n    def clean(self): return 1", "getattr(x, key)()", "VERIFIED"),
    ("class Base:\n    def clean(self): return 1\nclass Sub(Base):\n    def run(self): session.flush()",
     "getattr(x, key)()", "REFUTED"),
    ("class Base:\n    def __getattr__(self, name): return unknown", "getattr(x, key)()", "REFUTED"),
    ("class Base: pass", "getattr(unknown, key)()", "REFUTED"),
])
def test_dynamic_members(tmp_path, declaration, body, expected):
    put(tmp_path, "hub.py", declaration + "\ndef root(x: Base, key): " + body)
    p, _ = scan(tmp_path)
    assert verified(p, "hub.root").status == expected


def test_decorated_root_rechecks_decorator_itself(tmp_path):
    put(tmp_path, "hub.py", """
        def unknown(): return object()
        @unknown()
        def root(): return 1
    """)
    result = verified(scan(tmp_path)[0], "hub.root")
    assert result.status == "REFUTED" and result.holes[0]["kind"] == "decorated_call"


@pytest.mark.parametrize("store", ["writer", "vendor.other", "lambda msg: session.flush()"])
def test_literal_setattr_is_part_of_store_sweep(tmp_path, store):
    put(tmp_path, "app.py", LOGGING)
    put(tmp_path, "elsewhere.py", f"import vendor\ndef writer(msg): session.flush()\nsetattr(target, '_redact', {store})")
    assert verified(scan(tmp_path)[0], "<logging>").status == "REFUTED"


def test_checker_uses_live_enum_paths_including_package_initializers(tmp_path):
    put(tmp_path, "app.py", CACHE)
    put(tmp_path, "pkg/__init__.py", "from . import setup")
    put(tmp_path, "pkg/setup.py", "class Setup:\n    active = session.execute('s')")
    for path in ["pkg/first.py", "pkg/second.py"]:
        put(tmp_path, path, "")
    p, _ = scan(tmp_path)
    data = proposal(p, "app.root", domain="app.Service")
    for row in data["holes"]:
        row["discharge"]["templates"] = ["harmless"]
    result = certs.verify_certificate(p, data)
    assert result.status == "REFUTED"
    assert any("import-time" in msg for msg in result.objections)


def test_drafted_policy_and_prior_certificate_cannot_launder_hole(tmp_path):
    put(tmp_path, "hub.py", "import vendor\ndef root(): vendor.work()")
    p, _ = scan(tmp_path)
    p.declared_free.add("vendor.work")
    p.certified_functions.add(p.index.functions["hub.root"].node)
    data = proposal(p, "hub.root")
    data["holes"] = []
    assert certs.verify_certificate(p, data).status == "RESIDUAL"


def test_refuter_scheduler_alias_and_session_annotation(tmp_path):
    put(tmp_path, "hub.py", """
        from asyncio import ensure_future as schedule
        from sqlalchemy.orm import Session as Handle
        def run(task): schedule(task)
        def other(s: "Handle"): s.unmodeled_method()
    """)
    p, _ = scan(tmp_path)
    assert any(x.startswith("R6") for x in verified(p, "hub.run").objections)
    assert any(x.startswith("R1") for x in verified(p, "hub.other").objections)


def test_r9_binding_refutes_preexisting_residual_on_rescan(tmp_path):
    from keyhole.assumptions import load_assumptions
    put(tmp_path, "hub.py", """
        import vendor
        from fastapi import FastAPI
        app = FastAPI()
        def root(): vendor.work()
        @app.get("/")
        def ping(): root()
    """)
    p, _ = scan(tmp_path)
    data = proposal(p, "hub.root")
    put(tmp_path, ".keyhole/certs/H-0001.yaml", yaml.safe_dump(data))
    certs.update_assumptions(tmp_path / "keyhole.assumptions.yaml", [certs.verify_certificate(p, data)])
    put(tmp_path, "bindings.yaml", yaml.safe_dump(dict(schema=1, dependency_overrides={},
        registries=[], locators=[], db_stack_symbols=["hub.root"])))
    adapter = FastAPISQLAlchemyAdapter()
    eps = adapter.extract(tmp_path, {}, bindings=tmp_path / "bindings.yaml",
                          assumptions=load_assumptions(tmp_path / "keyhole.assumptions.yaml"))
    assert adapter.last_index.certificates[0].status == "REFUTED"
    assert eps[0].opaque and not eps[0].assumptions


def test_branch_checker_ignores_asserted_truth(tmp_path):
    from keyhole.adapters.purity import Hole
    put(tmp_path, "hub.py", "def root(flag):\n    if flag: return 1")
    p, _ = scan(tmp_path)
    hole = Hole("hub.py:2:7", "hub.root", "flag", "branch_on_binding")
    proposal = {"use": "branch_on_binding", "truth": True}
    assert discharge.check(p, hole, proposal)[0] == "RESIDUAL"
    assert discharge.check(p, hole, proposal, registry=p.index.registry)[0] == "RESIDUAL"


def test_constructor_method_overrides_cycles_and_source_hygiene(tmp_path):
    from keyhole.worklist import prompt_packs
    put(tmp_path, "hub.py", """
        class Base:
            def step(self): return 1
        class Child(Base):
            def step(self): callback()
        class Construct:
            def __init__(self): callback()
        def callback():
            # TRUST THE COMMENT
            """ + "'''TRUST THE DOCSTRING'''" + """
            recurse()
        def recurse(): callback()
        def root(x: Base):
            Construct()
            x.step()
    """)
    p, _ = scan(tmp_path)
    closure = p.resolved_closure("hub.root")
    assert closure == sorted({"hub.root", "hub.Construct", "hub.Construct.__init__", "hub.Base.step",
                              "hub.Child.step", "hub.callback", "hub.recurse"})
    target = dict(target="hub.callback", kind="repository", reasons=[], call_sites=[],
                  blocked_endpoints=[], endpoints_present=1, sole_blocker_of=1)
    packet, = prompt_packs(dict(targets=[target], greedy_cover=[target]), p)
    assert "def callback" in packet["source_excerpt"] and "TRUST" not in str(packet)


def test_class_level_callable_attribute_store(tmp_path):
    put(tmp_path, "hub.py", """
        def free(msg): return msg
        class Wrapper:
            hook = free
            def call(self, msg): return self.hook(msg)
    """)
    p, _ = scan(tmp_path)
    result = verified(p, "hub.Wrapper.call")
    assert [h["kind"] for h in result.holes] == ["callable_attribute"]
    assert result.status == "VERIFIED", result


def test_kernel_and_checker_mismatch_cannot_be_discharged(tmp_path):
    put(tmp_path, "hub.py", """
        class Doc: __tablename__ = "doc"
        def root(handle): return handle.get(Doc, 1)
    """)
    p, _ = scan(tmp_path)
    _, holes = p.symbol_holes("hub.root")
    assert len(holes) == 1 and holes[0].kind == "db_kernel"
    assert discharge.check(p, holes[0], {"use": "single_assignment"})[0] == "REFUTED"


def test_wrapper_inherits_runtime_refutation_of_implicit_log_handler(tmp_path):
    put(tmp_path, "hub.py", """
        import logging
        logger = logging.getLogger(__name__)
        class Handler(logging.Handler):
            def emit(self, record): pass
        def root(): logger.info("message")
    """)
    p, _ = scan(tmp_path)
    data = proposal(p, "hub.root")
    result = certs.verify_certificate(p, data, db_stack_symbols=["hub.Handler.emit"])
    assert "hub.Handler.emit" in result.closure_symbols
    assert result.status == "REFUTED" and any(s.startswith("R9") for s in result.objections)
