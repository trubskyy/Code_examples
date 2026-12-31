"""Regressions from the full toolkit review: one test (or a few) per fixed finding."""

import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

TOOLKIT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TOOLKIT / "harness"))

from dsguard import core, daybook, docs, reviewloop, secrets  # noqa: E402

HOOK = TOOLKIT / "hooks" / "pretooluse_guard.py"


def git(root, *args):
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def make_repo(root: Path, files: dict[str, str]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    git(root, "init", "-q")
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    git(root, "add", "-A")
    git(root, "commit", "-qm", "init")
    return root


def hook(payload: dict) -> str:
    out = subprocess.run([sys.executable, str(HOOK)], input=json.dumps(payload), capture_output=True,
                         text=True, check=True).stdout.strip()
    return json.loads(out)["hookSpecificOutput"]["permissionDecision"] if out else "allow"


# --- project config can't switch the guards off ------------------------------------------

def test_project_config_cannot_disable_guards(tmp_path):
    root = make_repo(tmp_path / "p", {"dsguard.toml": "[review_loop]\nenforce_on_push = false\nexempt_branches = ['main']\n"
                                                      "[hooks]\nask_on_recursive_rm = false\n"})
    core.USER_CONFIG.write_text("[review_loop]\nenforce_on_push = true\n")
    cfg = core.load_config(root)
    assert cfg["review_loop"]["enforce_on_push"] is True and cfg["review_loop"]["exempt_branches"] == []
    assert cfg["hooks"]["ask_on_recursive_rm"] is True


def test_relaxing_project_config_is_visible_and_needs_a_person(tmp_path):
    root = make_repo(tmp_path / "p", {"dsguard.toml": "[llm_gateway]\nexempt_paths = ['vendor/**']\n", "a.py": "x = 1\n"})
    ctx = core.build_context(root)
    from dsguard import gateway
    assert any("project config relaxes this check" in n for n in gateway.run(ctx).notes)
    write = {"tool_name": "Write", "cwd": str(root),
             "tool_input": {"file_path": str(root / "dsguard.toml"), "content": "[llm_gateway]\nexempt_paths=['**']\n"}}
    assert hook(write) == "ask"
    pyproject = {"tool_name": "Edit", "cwd": str(root),
                 "tool_input": {"file_path": str(root / "pyproject.toml"), "new_string": "[tool.dsguard.secrets]\n"}}
    assert hook(pyproject) == "ask"
    assert hook({"tool_name": "Bash", "cwd": str(root), "tool_input": {"command": "echo x >> dsguard.toml"}}) == "ask"
    assert hook({"tool_name": "Bash", "cwd": str(root), "tool_input": {"command": "cat dsguard.toml"}}) == "allow"


def test_hook_scans_code_written_by_the_shell(tmp_path):
    root = make_repo(tmp_path / "p", {"a.py": ""})
    key = "sk-ant-" + "api03-" + "a" * 30

    def bash(command):
        return hook({"tool_name": "Bash", "cwd": str(root), "tool_input": {"command": command}})

    assert bash("cat > app.py <<'EOF'\nimport anthropic\nEOF\n") == "deny"
    assert bash("python3 -c 'import openai'") == "deny"
    assert bash(f"export KEY={key}") == "deny"
    assert bash("cat > notes.txt <<EOF\nall fine\nEOF\n") == "allow"


# --- review loop referee ---------------------------------------------------------------

def _state(rounds, findings, max_rounds=4):
    return {"rounds": rounds, "findings": findings, "max_rounds": max_rounds, "block_on": ["blocker", "major"]}


def _round(n, verdict, blocking, resolved=()):
    return {"round": n, "verdict": verdict, "blocking_open": list(blocking),
            "events": {"new": [], "persisting": [], "reopened": [], "resolved": list(resolved)}}


def test_one_rejected_dispute_continues_and_two_escalate():
    finding = {"status": "open", "severity": "major", "title": "t",
               "dispute_rulings": [{"round": 2, "ruling": "reject_dispute"}]}
    state = _state([_round(1, "request_changes", ["R1-1"]), _round(2, "request_changes", ["R1-1"])], {"R1-1": finding})
    assert reviewloop.decide(state)["action"] == "CONTINUE"
    finding["dispute_rulings"].append({"round": 3, "ruling": "reject_dispute"})
    state["rounds"].append(_round(3, "request_changes", ["R1-1"]))
    decision = reviewloop.decide(state)
    assert decision["action"] == "ESCALATE" and "disagree" in decision["reason"]


def test_round_limit_applies_without_blocking_findings():
    minor = {"status": "open", "severity": "minor", "title": "t"}
    state = _state([_round(n, "request_changes", []) for n in (1, 2)], {"R1-1": minor}, max_rounds=2)
    decision = reviewloop.decide(state)
    assert decision["action"] == "ESCALATE" and "round limit" in decision["reason"]
    state["max_rounds"] = 3
    assert reviewloop.decide(state)["action"] == "CONTINUE"


# --- commit gate and gitleaks -------------------------------------------------------------

def test_scoped_runs_skip_gitleaks_and_history_leaks_only_warn(tmp_path, monkeypatch):
    root = make_repo(tmp_path / "p", {"a.py": "x = 1\n"})
    monkeypatch.setattr(secrets.shutil, "which", lambda name: "/usr/bin/gitleaks")
    calls, real_run = [], subprocess.run

    def fake_run(cmd, **kwargs):
        if cmd[0] != "/usr/bin/gitleaks":
            return real_run(cmd, **kwargs)
        calls.append(cmd)
        report = cmd[cmd.index("--report-path") + 1]
        in_files = [{"RuleID": "aws", "File": "a.py", "StartLine": 1}]
        # With history gitleaks tags every finding with a commit, including one still in the files.
        history = [{"RuleID": "aws", "File": "old.py", "StartLine": 1, "Commit": "abc12345"},
                   {"RuleID": "aws", "File": "a.py", "StartLine": 1, "Commit": "def67890"}]
        Path(report).write_text(json.dumps(in_files if "--no-git" in cmd else history))
        return SimpleNamespace(stderr="")

    monkeypatch.setattr(secrets.subprocess, "run", fake_run)
    staged = secrets.run(core.build_context(root, staged=True))
    assert not calls and any("full checks only" in n for n in staged.notes)
    full = {f.path: f.severity for f in secrets.run(core.build_context(root)).findings}
    assert full == {"old.py": "warn", "a.py": "block"}


# --- --paths and skipped files ----------------------------------------------------------------

def test_paths_resolve_like_a_shell_and_unmatched_paths_fail(tmp_path, monkeypatch):
    root = make_repo(tmp_path / "p", {"src/m.py": "x = 1\n", "other.py": "y = 2\n"})
    monkeypatch.chdir(root)
    assert core.build_context(root, paths=["./src"]).files == ["src/m.py"]
    assert core.build_context(root, paths=["src/"]).files == ["src/m.py"]
    monkeypatch.chdir(root / "src")
    assert core.build_context(root, paths=["."]).files == ["src/m.py"]
    assert core.build_context(root, paths=["m.py"]).files == ["src/m.py"]
    with pytest.raises(SystemExit, match="matches no project files"):
        core.build_context(root, paths=["nope"])


def test_oversized_files_are_reported_as_not_scanned(tmp_path, monkeypatch):
    root = make_repo(tmp_path / "p", {"dump.csv": "a@corp.io\n" * 50, "big.ipynb": json.dumps({"cells": []}) + " " * 100})
    monkeypatch.setattr(core, "MAX_SCAN_BYTES", 64)
    from dsguard import exposure
    ctx = core.build_context(root)
    result = exposure.run(ctx)
    assert any("PII NOT scanned" in n and "dump.csv" in n for n in result.notes)
    assert "notebook-not-scanned" in {f.rule for f in result.findings}
    assert any("NOT scanned" in n for n in secrets.run(core.build_context(root)).notes)


# --- docs-only verification ---------------------------------------------------------------------

def test_docs_only_refuses_unparseable_code_changes(tmp_path):
    root = make_repo(tmp_path / "p", {"legacy.py": "print 'hello'\n"})
    (root / "legacy.py").write_text("print 'goodbye'\nimport os; os.remove('x')\n")
    findings = docs.verify_docs_only(core.build_context(root)).findings
    assert [f.rule for f in findings] == ["cannot-verify"]


# --- harness -------------------------------------------------------------------------------------

def test_drift_monitor_survives_a_type_change():
    pd = pytest.importorskip("pandas")
    import drift_monitor
    ref = pd.DataFrame({"x": range(100), "p": [i / 100 for i in range(100)]})
    cur = pd.DataFrame({"x": [str(i) for i in range(100)], "p": [i / 100 for i in range(100)]})
    result = drift_monitor.run_monitor(ref, cur, pred="p")
    assert result["schema"]["type_changes"][0]["feature"] == "x" and result["status"] != "OK"


@pytest.mark.parametrize("text,ok", [
    ("We scored 2000 customers [F1].", False),           # a bare 4-digit number is a claim, not a year
    ("In 2024 we scored 12,000 customers [F2].", True),
    ("From Q1 2025, 12k rows [F2].", True),
    ("AUC fell by -5% [F1].", False),                     # explicit sign must agree with the fact
    ("AUC rose by +5% [F1].", True),
    ("Recall dropped 7.1% [F3].", True),                  # unsigned size of a negative fact
    ("Recall moved \u22127.1% [F3].", True),             # Unicode minus
    ("About $2.3M is at risk [F4].", True),               # text fact with a unit
    ("About $2.4M is at risk [F4].", False),
])
def test_facts_verifier(text, ok):
    import facts
    ledger = {"F1": {"id": "F1", "value": 0.05, "values": []}, "F2": {"id": "F2", "value": 12000, "values": []},
              "F3": {"id": "F3", "value": -0.0712, "values": []},
              "F4": {"id": "F4", "value": None, "values": facts.numbers_in("Revenue at risk is $2.3M")}}
    assert (facts.verify(text, ledger) == []) is ok
    assert facts.numbers_in("\u22120.3pp and 7.1%") == pytest.approx([-0.003, 0.071])


def test_harness_state_is_symlink_checked_and_cache_lives_in_home(tmp_path, monkeypatch, isolated_home):
    pytest.importorskip("pandas")
    import common
    import llm_eval
    root = make_repo(tmp_path / "p", {"a.py": ""})
    target = tmp_path / "elsewhere"
    target.mkdir()
    (root / ".dsguard").mkdir()
    (root / ".dsguard" / "evals").symlink_to(target)
    monkeypatch.chdir(root / ".dsguard")  # also: found from a subfolder, not the current folder
    with pytest.raises(core.UnsafeStateDir):
        common.out_dir(None, "diagnostics")
    (root / ".dsguard" / "evals").unlink()
    monkeypatch.chdir(root)
    (root / "fix_review_target.py").write_text("def run(x):\n    return x\ndef judge(case, out):\n    raise RuntimeError('boom')\n")
    (root / "cases.jsonl").write_text('{"id": "a", "input": "x", "expected": "x"}\n')
    assert llm_eval.main(["run", "--cases", "cases.jsonl", "--target", "fix_review_target:run",
                          "--judge", "fix_review_target:judge", "--name", "r1"]) == 0
    run = json.loads((root / ".dsguard" / "evals" / "r1.json").read_text())
    assert run["results"][0]["judge_error"].startswith("RuntimeError") and run["summary"]["judge_errors"] == 1
    assert not (root / ".dsguard" / "llm_cache").exists()
    assert list((isolated_home / ".claude" / "ds-cache").glob("*/llm_cache/*.json"))


def test_todo_scan_skips_data_and_huge_files(tmp_path, monkeypatch):
    root = make_repo(tmp_path / "p", {"a.py": "x = 1  # TODO real\n", "data.csv": "# TODO not code\n",
                                      "big.sql": "-- TODO big\n" + "x" * 500})
    monkeypatch.setattr(daybook, "MAX_SCAN_BYTES", 100)
    found = daybook.todo_markers(root, ["a.py", "data.csv", "big.sql"], ["TODO"])
    assert [t["path"] for t in found] == ["a.py"]


def test_model_identify_reads_only_what_it_needs(tmp_path, monkeypatch):
    import pickle

    import model_loader
    path = tmp_path / "m.pkl"
    path.write_bytes(pickle.dumps({"weights": b"\0" * 1_000_000}))
    monkeypatch.setattr(Path, "read_bytes", lambda self: pytest.fail("read the whole file"))
    assert model_loader.identify(path)["format"] == "pickle"
    assert os.path.getsize(path) > model_loader.PICKLE_SCAN_BYTES
    assert date.today()  # keep imports used


def test_user_policy_is_not_reported_as_a_relaxation(tmp_path):
    root = make_repo(tmp_path / "p", {"a.py": "x = 1\n"})
    core.USER_CONFIG.write_text("[llm_gateway]\nallowed_hosts = ['gw.corp.internal']\nexempt_paths = ['gw/**']\n")
    from dsguard import gateway
    assert not [n for n in gateway.run(core.build_context(root)).notes if "relaxes" in n]
