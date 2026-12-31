#!/usr/bin/env python3
"""Claude Code PreToolUse hook: stop gateway bypasses and secrets before they are written.

Wired to Write|Edit|MultiEdit|NotebookEdit|Bash. Reads the tool call on stdin and
answers with a permission decision:
  deny  - new content imports a provider SDK / hits a provider endpoint (ban mode),
          or contains a high-confidence secret; a Bash command calls a provider endpoint
  ask   - a recursive rm (so the cleanup agent goes through dsguard apply-cleanup)
Anything else passes silently. An internal error (broken config, failed import) also
passes, because a broken hook must not stop work, but it tells the user that nothing
is being checked.
"""

from __future__ import annotations  # so an older python3 still gets as far as the warning

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

RECURSIVE_RM = re.compile(r"(^|[;&|]\s*|\s)(sudo\s+)?rm\s+(-[a-zA-Z]*[rR][a-zA-Z]*|--recursive)\b")
# File contents a shell command writes: heredoc bodies and `python -c` programs.
HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1[^\n]*\n(.*?)\n\s*\2\s*(?:\n|$)", re.S)
PYTHON_C = re.compile(r"\bpython[\d.]*\s+(?:-\w+\s+)*-c\s+(['\"])(.*?)(?<!\\)\1", re.S)
WRITES = re.compile(r">|\btee\b|\bsed\b[^|;&]*\s-i|\b(?:mv|cp|rm|ln|truncate|perl|python[\d.]*|awk)\b")
SETTINGS_ASK = ("dsguard: this changes dsguard's settings for the project, which can switch checks off; "
                "a person approves it")


def _settings_edit(rel: str, content: str) -> bool:
    """A write to dsguard's own config: dsguard.toml, or pyproject.toml's [tool.dsguard]."""
    name = Path(rel).name
    return name == "dsguard.toml" or (name == "pyproject.toml" and "dsguard" in content)


def _shell_payloads(command: str) -> str:
    return "\n".join([m.group(3) for m in HEREDOC.finditer(command)] + [m.group(2) for m in PYTHON_C.finditer(command)])


def decide(payload: dict) -> tuple[str, str] | None:
    # Imported here so that main() can report a toolkit that doesn't even load.
    from dsguard import gateway, secrets
    from dsguard.core import find_root, load_config, match_any, parse

    tool = payload.get("tool_name", "")
    data = payload.get("tool_input", {}) or {}
    root = find_root(Path(payload.get("cwd") or "."))
    config = load_config(root)
    gw = config["llm_gateway"]

    if tool == "Bash":
        command = data.get("command", "")
        hosts = [h for h in gateway.URL_RE.findall(command) if gateway.host_status(h, gw) == "banned"]
        if hosts:
            return "deny", f"dsguard: '{hosts[0]}' is a direct LLM provider endpoint; go through the LLM gateway."
        # Code written by the shell gets the same checks as code written with Write/Edit.
        payload = _shell_payloads(command)
        problems = [f"line {line}: {msg}" for _, sev, line, msg in gateway.scan_python_fragment(payload, gw)
                    if sev == "block"] if payload else []
        problems += [f"{rule} {detail}" for rule, sev, _, detail in secrets.scan_text(command) if sev == "block"]
        if problems:
            return "deny", "dsguard blocked this command:\n- " + "\n- ".join(problems[:10])
        if ("dsguard.toml" in command or "tool.dsguard" in command) and WRITES.search(command):
            return "ask", SETTINGS_ASK
        if config["hooks"]["ask_on_recursive_rm"] and RECURSIVE_RM.search(command):
            return "ask", "dsguard: recursive delete. Cleanup should go through `dsguard apply-cleanup` (reversible)."
        return None

    path = data.get("file_path") or data.get("notebook_path") or ""
    if tool == "Write":
        content = data.get("content", "")
    elif tool == "Edit":
        content = data.get("new_string", "")
    elif tool == "MultiEdit":
        content = "\n".join(e.get("new_string", "") for e in data.get("edits", []))
    elif tool == "NotebookEdit":
        content = data.get("new_source", "")
    else:
        return None
    try:
        rel = Path(path).resolve().relative_to(root).as_posix()
    except ValueError:
        rel = path

    problems = []
    if not match_any(rel, gw["exempt_paths"]):
        if rel.endswith((".py", ".ipynb")) or tool == "NotebookEdit":
            tree = parse(content)
            hits = gateway.scan_python_tree(tree, gw) if tree else gateway.scan_python_fragment(content, gw)
        else:
            hits = gateway.scan_text(content, gw, is_doc=rel.endswith(gateway.DOC_EXTS))
        problems += [f"line {line}: {msg}" for _, sev, line, msg in hits if sev == "block"]
    if not match_any(rel, config["secrets"]["allow_paths"]):
        problems += [f"line {line}: {rule} {detail}" for rule, sev, line, detail in secrets.scan_text(content)
                     if sev == "block"]
        if secrets.is_secret_file(rel):
            problems.append("this is a credential file; keep it out of the project and load secrets from the environment")
    if problems:
        return "deny", "dsguard blocked this edit:\n- " + "\n- ".join(problems[:10])
    if _settings_edit(rel, content):
        return "ask", SETTINGS_ASK
    return None


def main() -> int:
    try:
        decision = decide(json.load(sys.stdin))
    except Exception as exc:  # fail open, but say so: systemMessage is shown to the user
        error = f"{type(exc).__name__}: {exc}"
        print(json.dumps({"systemMessage": (
            f"dsguard is NOT checking edits or commands ({error}). Everything is being allowed. "
            "Check ~/.claude/dsguard.toml and the project's dsguard.toml."
        )}))
        print(f"dsguard hook error (allowed): {error}", file=sys.stderr)
        return 0
    if decision:
        verdict, reason = decision
        print(json.dumps({"hookSpecificOutput": {
            "hookEventName": "PreToolUse", "permissionDecision": verdict, "permissionDecisionReason": reason,
        }}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
