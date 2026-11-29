"""Capture application startup in a disposable subprocess."""
import ast
import asyncio
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from functools import lru_cache
from textwrap import dedent
from datetime import datetime, timezone
from enum import Enum


def digest(data):
    return hashlib.sha256(data).hexdigest()


@lru_cache(maxsize=None)
def describe(obj, repo, external=False):
    try:
        path = Path(inspect.getfile(obj)).resolve()
        if not external and not path.is_relative_to(repo):
            return None
        rel = path.relative_to(repo) if path.is_relative_to(repo) else path
    except (TypeError, ValueError, OSError):
        if external:
            return {"name": f"{obj.__module__}.{obj.__qualname__}", "file": None, "sha256": None}
        return None
    return {"name": f"{obj.__module__}.{obj.__qualname__}", "file": str(rel),
            "sha256": digest(path.read_bytes())}


def registry_value(value, repo):
    """Keep declared factory outputs distinct from observed service instances."""
    if inspect.isclass(value):
        return {"kind": "class", "bound": describe(value, repo, True)}
    if inspect.isfunction(value):
        annotation = inspect.get_annotations(value, eval_str=False).get("return")
        if isinstance(annotation, str):
            annotation = value.__globals__.get(annotation)
        if annotation is None:
            try:
                body = ast.parse(dedent(inspect.getsource(value))).body[0]
                returns = [n.value for n in ast.walk(body) if isinstance(n, ast.Return)]
                if len(returns) == 1 and isinstance(returns[0], ast.Call) and isinstance(returns[0].func, ast.Name):
                    annotation = value.__globals__.get(returns[0].func.id)
            except (SyntaxError, OSError, TypeError):
                pass
        return {"kind": "factory", "factory": describe(value, repo, True),
                "bound": describe(annotation, repo, True) if inspect.isclass(annotation) else None}
    fields = getattr(value, "__dict__", {})
    if callable(value) or inspect.getattr_static(type(value), "create", None) is not None:
        targets = {field for field in fields.values() if inspect.isclass(field)}
        if len(targets) == 1:
            return {"kind": "factory", "factory": describe(type(value), repo, True),
                    "bound": describe(targets.pop(), repo, True)}
    cls = describe(type(value), repo)
    if cls:
        return {"kind": "instance", "bound": cls}
    return None


def callable_name(obj):
    if not hasattr(obj, "__qualname__"):
        obj = type(obj)
    return f"{obj.__module__}.{obj.__qualname__}"


_SENSITIVE_FIELD = re.compile(
    r"secret|key|token|password|passwd|pwd|cred|auth_header|dsn|url|uri|private|cert|salt|hash|cookie|jwt|fernet",
    re.IGNORECASE,
)


def settings_values(obj):
    cls = type(obj)
    if not any(base.__module__ in {"pydantic_settings.main", "pydantic.env_settings", "pydantic.v1.env_settings"}
               and base is vars(sys.modules[base.__module__]).get("BaseSettings")
               for base in cls.__mro__ if base.__module__ in sys.modules):
        return {}
    declared = getattr(cls, "model_fields", None)
    if declared is None:
        declared = getattr(cls, "__fields__", {})
    values = {}
    for name in declared:
        if _SENSITIVE_FIELD.search(name):
            continue
        value = vars(obj).get(name)
        if isinstance(value, Enum):
            value = value.value
            if type(value) not in (bool, int, str) or len(str(value)) > 32:
                continue
            if isinstance(value, str) and "://" in value:
                continue
        elif type(value) is not bool:
            continue
        values[f"{cls.__module__}.{cls.__qualname__}.{name}"] = (
            str(value).lower() if isinstance(value, bool) else str(value))
    return values


def collect(repo, seeds, config_values=None):
    """Inspect stored values without executing registry lookups or constructors."""
    import types
    modules = []
    for module in list(sys.modules.values()):
        file = getattr(module, "__file__", None)
        if file and Path(file).resolve().is_relative_to(repo):
            modules.append(module)
            if config_values is not None:
                for name, value in vars(module).items():
                    if (type(value) is bool and name.isupper() and not name.startswith("_")
                            and not _SENSITIVE_FIELD.search(name)):
                        config_values[f"{module.__name__}.{name}"] = str(value).lower()
    pending = [(m.__name__, vars(m), None) for m in modules]
    pending.extend(("entrypoint", x, None) for x in seeds)
    seen, rows, overrides = set(), [], {}
    conflicts = set()
    while pending:
        name, obj, owner = pending.pop()
        if isinstance(obj, dict):
            # Aliased maps can have different owners.
            for key, value in obj.items():
                key = key.value if isinstance(key, Enum) else key
                if type(key) not in (str, int) or (isinstance(key, str) and key.startswith("__") and key.endswith("__")):
                    continue
                if owner:
                    info = registry_value(value, repo)
                    if info:
                        rows.append(dict(registry=name, owner=owner, key=key, **info))
                if id(obj) not in seen:
                    pending.append((f"{name}.{key}", value, name))
            seen.add(id(obj))
            continue
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        if isinstance(obj, type):
            cls = describe(obj, repo)
            if cls:
                pending.extend((f"{cls['name']}.{k}", v, cls["name"]) for k, v in vars(obj).items()
                               if not k.startswith("__"))
            continue
        if isinstance(obj, types.ModuleType) or inspect.isroutine(obj):
            continue
        if isinstance(obj, (tuple, list, set, frozenset)):
            pending.extend((name, x, None) for x in obj)
            continue
        if config_values is not None:
            for key, value in settings_values(obj).items():
                if key in config_values and config_values[key] != value:
                    conflicts.add(key)
                if key not in conflicts:
                    config_values[key] = value
                else:
                    config_values.pop(key, None)
        fields = getattr(obj, "__dict__", {})
        if "dependency_overrides" in fields and isinstance(fields["dependency_overrides"], dict):
            overrides.setdefault(name, []).extend(
                {"dependency": callable_name(k), "override": callable_name(v)}
                for k, v in fields["dependency_overrides"].items())
        cls = describe(type(obj), repo)
        # Framework containers (for example, application.state) can own a
        # repository registry even though their own class lives in site-packages.
        namespace = cls["name"] if cls else name
        pending.extend((f"{namespace}.{field}", val, namespace) for field, val in fields.items()
                       if not field.startswith("__"))
        if cls:
            for base in type(obj).__mro__:
                for field, descriptor in vars(base).items():
                    if isinstance(descriptor, types.MemberDescriptorType):
                        try:
                            val = descriptor.__get__(obj)
                        except AttributeError:
                            continue
                        pending.append((f"{namespace}.{field}", val, namespace))
    return rows, overrides


@lru_cache(maxsize=None)
def _frame_names(path):
    names = {}
    def visit(node, prefix):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            prefix = (*prefix, node.name)
            line = min([node.lineno, *(d.lineno for d in node.decorator_list)])
            names[line] = ".".join(prefix)
        for child in ast.iter_child_nodes(node):
            visit(child, prefix)
    visit(ast.parse(path.read_bytes()), ())
    return names


async def worker(config):
    repo = Path(config["repo"])
    sys.path[:0] = config["roots"]
    settings = {}
    def audit(event, args):
        if event == "open" and isinstance(args[0], str):
            path = Path(args[0])
            if path.suffix.lower() in {".env", ".toml", ".ini", ".json", ".yaml", ".yml", ".cfg"} or path.name == ".env":
                if args[1] in {"r", "rb"}:
                    settings[str(path.absolute())] = None
    sys.addaudithook(audit)
    reads = {}
    original = type(os.environ).__getitem__

    def track(env, key):
        try:
            val = original(env, key)
        except KeyError:
            reads[str(key)] = None
            raise
        reads[str(key)] = digest(os.fsencode(val))
        return val

    type(os.environ).__getitem__ = track
    module, _, attr = config["entry"].partition(":")
    db_stack_symbols = set()
    try:
        from sqlalchemy import event
        from sqlalchemy.engine import Engine
    except ImportError:
        pass
    else:
        @event.listens_for(Engine, "before_cursor_execute")
        def record_sql(*_args):
            for frame in inspect.stack(context=0):
                path = Path(frame.filename).resolve()
                module = config["modules"].get(str(path))
                if module:
                    code = frame.frame.f_code
                    name = getattr(code, "co_qualname", None) or _frame_names(path).get(code.co_firstlineno)
                    if name:
                        db_stack_symbols.add(f"{module}.{name.split('.<locals>.')[0]}")

    target = importlib.import_module(module)
    if attr:
        target = getattr(target, attr)
    if callable(target) and not hasattr(target, "router"):
        target = target()
    if inspect.isawaitable(target):
        target = await target
    config_values = {}
    if hasattr(target, "router") and hasattr(target.router, "lifespan_context"):
        async with target.router.lifespan_context(target):
            rows, overrides = collect(repo, [target], config_values)
    else:
        rows, overrides = collect(repo, [target], config_values)
    for file in list(settings):
        try:
            settings[file] = digest(Path(file).read_bytes())
        except OSError:
            pass
    result = dict(config_values=config_values, settings_sha256=settings, schema=1, profile=config["profile"], entrypoint=config["entry"],
                  timestamp=datetime.now(timezone.utc).isoformat(), python=platform.python_version(),
                  dependencies={d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
                  db_stack_symbols=sorted(db_stack_symbols), env_sha256=reads, dependency_overrides=overrides, registries=rows)
    Path(config["result"]).write_text(json.dumps(result))


def capture(args):
    import yaml
    from .adapters.fastapi_sqla import _python_files, _module_name
    repo = Path(args.repo).resolve()
    roots = {repo}
    entries = []
    modules = {}
    for p in _python_files(repo):
        module = _module_name(repo, p)
        modules[str(p.resolve())] = module
        depth = len(module.split(".")) - int(p.name != "__init__.py")
        if depth or (args.entrypoint and module == args.entrypoint.partition(":")[0]):
            roots.add(p.parents[depth])
        if not args.entrypoint and "FastAPI(" in p.read_text(errors="replace"):
            for node in ast.parse(p.read_bytes()).body:
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) and ast.unparse(node.value.func).endswith("FastAPI"):
                    entries.extend(f"{module}:{t.id}" for t in node.targets if isinstance(t, ast.Name))
    entry = args.entrypoint or (entries[0] if len(entries) == 1 else None)
    if not entry:
        raise ValueError("select a startup object or initializer with --entrypoint MODULE:NAME")
    with tempfile.TemporaryDirectory(prefix="keyhole-startup-") as tmp:
        base = Path(tmp)
        result = base / "result.json"
        config = dict(repo=str(repo), entry=entry, modules=modules, roots=sorted(map(str, roots)), result=str(result), profile=args.profile)
        env = dict(PATH=os.defpath, HOME=tmp, TMPDIR=tmp, XDG_CACHE_HOME=tmp,
                   DATABASE_URL=f"sqlite:///{tmp}/snapshot.db", PYTHONDONTWRITEBYTECODE="1",
                   HTTP_PROXY="http://127.0.0.1:9", HTTPS_PROXY="http://127.0.0.1:9",
                   ALL_PROXY="http://127.0.0.1:9")
        for pair in args.env:
            key, sep, value = pair.partition("=")
            if not key or not sep:
                raise ValueError("--env expects KEY=VALUE")
            env[key] = value
        cmd = [shutil.which(args.python) or os.path.abspath(args.python), "-B", str(Path(__file__).resolve()), json.dumps(config)]
        sandbox = shutil.which("bwrap")
        if sandbox and subprocess.run([sandbox, "--ro-bind", "/", "/", "--unshare-net", "true"],
                                      capture_output=True).returncode == 0:
            cmd = [sandbox, "--die-with-parent", "--ro-bind", "/", "/", "--dev", "/dev",
                   "--proc", "/proc", "--bind", tmp, tmp, "--unshare-net", *cmd]
        subprocess.run(cmd, cwd=tmp, env=env, timeout=300, check=True)
        data = json.loads(result.read_text())
    data["isolation"] = "read-only filesystem and network namespace" if cmd[0] == sandbox else "temporary HOME and closed proxies"
    # Tie every locator to the same source tree as the runtime observation.
    from .adapters.registry import snapshot_locators
    data["locators"] = snapshot_locators(repo, data["registries"])
    Path(args.out).write_text(yaml.safe_dump(data, sort_keys=False))
    if any(data["dependency_overrides"].values()):
        print("WARNING: startup installed FastAPI dependency overrides", file=sys.stderr)
    return 0


if __name__ == "__main__":
    asyncio.run(worker(json.loads(sys.argv[1])))
