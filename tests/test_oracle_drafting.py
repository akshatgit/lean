import json
import subprocess
from textwrap import dedent

import pytest
import yaml

from keyhole.cli import main
from keyhole.oracle import summarize
from keyhole.summaries import load_summaries


@pytest.fixture
def app(tmp_path):
    pkg = tmp_path / "auth"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("from .checks import Child\n")
    (pkg / "checks.py").write_text(dedent("""\
        def role_check(user):
            return user.is_staff

        class Base:
            def allowed(self, user):
                return role_check(user)

        class Child(Base):
            pass
    """))
    (tmp_path / "api.py").write_text(dedent("""\
        from fastapi import FastAPI, Depends
        from auth import Child
        app = FastAPI()
        gate = Child()
        def get_current_user(): pass

        @app.get("/role")
        def handler(user=Depends(get_current_user)):
            if gate.allowed(user):
                return True
            return False
    """))
    return tmp_path


CALL = "auth.checks.Base.allowed"
ANSWER = {"mode": "bool", "args": ["user"],
          "evidence": ["return role_check(user)"],
          "guard": {"eq": [{"arg_field": ["user", "is_staff"]}, True]}}


def test_inherited_method_reexport_and_direct_callee_prompt(app, capsys):
    prompts = []

    def backend(call, prompt):
        assert call == CALL
        prompts.append(prompt)
        if len(prompts) == 1:
            raise subprocess.TimeoutExpired("test", 1)
        return ANSWER

    assert summarize(app, "fake", backend, only=CALL) == 0
    assert "written" in capsys.readouterr().out
    assert len(prompts) == 2
    assert "auth.checks.role_check" in prompts[0]
    assert "return user.is_staff" in prompts[0]
    assert CALL in load_summaries(app).guards


def test_cli_fake_dry_run_and_limit(app, monkeypatch, capsys):
    monkeypatch.setenv("KEYHOLE_FAKE_RESPONSES", json.dumps({CALL: ANSWER}))
    args = ["summarize", str(app), "--backend", "fake", "--only", CALL]
    assert main([*args, "--limit", "0"]) == 0
    assert CALL not in capsys.readouterr().out
    assert main([*args, "--dry-run"]) == 0
    assert "validated" in capsys.readouterr().out
    assert not (app / ".keyhole").exists()
    assert main(args) == 0
    path = app / ".keyhole" / "summaries" / f"{CALL}.yaml"
    doc = yaml.safe_load(path.read_text())
    assert doc["status"] == "assumed"
    assert doc["source"]["file"] == "auth/checks.py"
    assert doc["drafted_by"]["backend"] == "fake"


def test_per_target_failure_retried_once(app, capsys):
    calls = []

    def unavailable(call, prompt):
        calls.append(call)
        raise FileNotFoundError("backend unavailable")

    summarize(app, "fake", unavailable, only=CALL)
    assert calls == [CALL, CALL]
    assert "error\tbackend unavailable" in capsys.readouterr().out
    assert not (app / ".keyhole").exists()


@pytest.mark.parametrize("backend_name,stdout", [
    ("claude-cli", json.dumps({"result": json.dumps(ANSWER)})),
    ("codex", json.dumps(ANSWER)),
])
def test_command_backends_use_stdin_timeout_and_json(monkeypatch, backend_name, stdout):
    from keyhole.oracle import CommandBackend

    def run(command, **options):
        assert command[0] == ("claude" if backend_name == "claude-cli" else "codex")
        assert options["input"] == "prompt"
        assert options["timeout"] > 0
        assert options["check"]
        return subprocess.CompletedProcess(command, 0, stdout=stdout)

    monkeypatch.setattr(subprocess, "run", run)
    assert CommandBackend(backend_name)(CALL, "prompt") == ANSWER


def test_no_source_is_reported_without_backend(app, capsys):
    endpoint = app / "api.py"
    endpoint.write_text("from vendor import gate_check\n" +
                        endpoint.read_text().replace("gate.allowed(user)", "gate_check(user)"))
    summarize(app, "fake", lambda *_: pytest.fail("missing source reached backend"),
              only="vendor.gate_check")
    assert "vendor.gate_check\tno-source\tno source" in capsys.readouterr().out
