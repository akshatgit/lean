"""Shared JSON-response backends for drafting commands."""
import json
import subprocess
import tempfile


class FakeBackend:
    def __init__(self, responses):
        if not isinstance(responses, dict):
            raise ValueError("expected a fake response mapping by call name")
        self.responses = responses

    def __call__(self, call, prompt):
        value = self.responses.get(call, {"decline": "no fake response"})
        return json.loads(value) if isinstance(value, str) else value


class CommandBackend:
    def __init__(self, name, *, purpose=None):
        self.name = name
        self.purpose = purpose

    def __call__(self, call, prompt):
        command = (["claude", "-p", "--output-format", "json", "--tools", ""]
                   if self.name == "claude-cli" else
                   ["codex", "exec", "--skip-git-repo-check", "--sandbox", "read-only", "-"])
        if call in {"policy", "refine"} or self.purpose == "certify":
            if self.name == "claude-cli":
                command.extend(["--strict-mcp-config", "--setting-sources", "", "--no-session-persistence"])
            else:
                command[2:2] = ["--ephemeral", "--ignore-user-config", "--disable", "shell_tool",
                                "--disable", "unified_exec", "--disable", "apps", "--disable", "plugins",
                                "-c", 'web_search="disabled"']
        with tempfile.TemporaryDirectory() as cwd:
            result = subprocess.run(command, input=prompt, cwd=cwd, capture_output=True,
                                    text=True, timeout=240, check=True)
        answer = result.stdout
        if self.name == "claude-cli":
            envelope = json.loads(answer)
            if not isinstance(envelope, dict) or not isinstance(envelope.get("result"), str):
                raise ValueError("Claude response requires a JSON string in result")
            answer = envelope["result"]
        try:
            return _first_json_object(answer)
        except ValueError:
            if self.purpose != "certify":
                raise
            import yaml
            return yaml.safe_load(answer.strip().removeprefix("```yaml").removesuffix("```"))


def _first_json_object(text):
    """LLMs often wrap the requested JSON in a ```json fence or add a sentence after it.
    Take the first complete JSON object; the validator still checks every field."""
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch == "{":
            try:
                value, _end = decoder.raw_decode(text, i)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                return value
    raise ValueError("no JSON object in backend response")
