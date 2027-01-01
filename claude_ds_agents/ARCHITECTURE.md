# Architecture

How the DS agent toolkit is put together, why it is shaped this way, and how to extend it.
For what it does and how to use it, see [README.md](README.md).

## 1. Purpose

A personal automation layer for a data-science lead who works on tabular, text and LLM
projects. It runs in Claude Code on the lead's own machine and covers six jobs:

| Job | Examples |
|---|---|
| **Guard** | Nothing bypasses the LLM gateway, no secrets or customer data leak, no license surprises |
| **Review** | Code, SQL, leakage, refactoring opportunities, before merge or on demand; an author/reviewer loop in which a stronger model reviews every push until the findings are resolved |
| **Analyze** | Model diagnostics, data leakage checks, LLM evaluations |
| **Monitor** | Scheduled drift checks on deployed models |
| **Communicate** | Stakeholder summaries whose numbers are machine-verified |
| **Maintain** | Documentation and repository cleanup, done safely |
| **Daily rhythm** | Start-of-day plan sized to your time; end-of-day commit, docs, story and next plan; Friday comment pass |

**Scope: every project on the machine.** Nothing is installed per repository. Agents,
commands, skills, the Claude hook, the CLAUDE.md block, the policy file and (opt-in) the
global git hooks all live in `~/.claude` or the user's git config. They act on whatever project
Claude Code or git is running in. Projects contribute only an optional `dsguard.toml`, a
self-ignoring `.dsguard/` folder, and their journal.

## 2. Design principles

1. **Deterministic first.** If a regex, AST walk, metric or metadata lookup can decide something,
   a script decides it. Scripts give the same answer every run, can gate a commit, and can't be
   persuaded. Agents (LLM reasoning) handle only what needs judgement.
2. **Agents run the script before they reason.** Every agent's first step is a `dsguard` or
   `harness/` command. Agents can't overrule a `block`, and every report has a
   "Not covered" section.
3. **Skipped is never passed.** A missing external tool (gitleaks, pip-audit, sqlfluff, bandit)
   is reported as skipped or not covered, never as clean.
4. **Least privilege by default.** Five of the twelve agents are strictly read-only (the four
   reviewers and `pr-reviewer`). The rest
   write only to docs, `.dsguard/` scratch and reports, eval files or monitoring config, never to
   pipeline or model code. Where they write, their output is verified (documenter →
   `verify-docs-only`, stakeholder-writer → `facts.py verify`, cleanup → your approval and a
   reversible apply).
5. **Reversible actions.** Cleanup moves files to a timestamped trash, with a restore command.
   Nothing is deleted outright, and the hook asks before any `rm -r`.
6. **Nothing company-specific is hardcoded.** Gateway hosts, SQL tables and license policy live
   in config, filled in on the work machine by `/ds-setup`.
7. **Few dependencies.** `dsguard`, the hooks, `llm_eval.py` and `facts.py` need only the Python
   3.11+ standard library. The data scripts need only numpy and pandas; sklearn, LightGBM,
   XGBoost, PyTorch, matplotlib and pyarrow are optional.

## 3. System overview

```mermaid
flowchart TB
    subgraph Triggers
        U[You in Claude Code] --> CMD["/ds-premerge · /ds-audit · /ds-setup<br/>or 'use the X agent'"]
        CRON[cron / scheduler] --> MON[bin/ds-monitor]
        GIT[git commit] --> PC[git-hooks/pre-commit]
    end

    subgraph Guardrails["Layer 1: Guardrails (always on)"]
        HOOK[hooks/pretooluse_guard.py<br/>before every Write/Edit/Bash]
        PC
    end

    subgraph Agents["Layer 4: Agents (judgement)"]
        A1[security-auditor]:::ro
        A2[code-reviewer]:::ro
        A3[sql-reviewer]:::ro
        A4[refactor-advisor]:::ro
        A5[leakage-auditor]
        A6[model-diagnostics]
        A7[llm-evaluator]
        A8[drift-monitor]
        A9[documenter]
        A10[cleanup-agent]
        A11[stakeholder-writer]
        A12[pr-reviewer<br/>stronger model]:::ro
    end

    subgraph Engine["Layer 2: dsguard (deterministic, stdlib)"]
        CHK[checks: gateway · secrets · exposure · pysec · licenses · vulns<br/>sql · code · leakage · docs · cleanup]
        TOOLS[verify-docs-only · apply/restore-cleanup · suggest-gateway<br/>day / projects · loop referee]
    end

    subgraph Harness["Layer 3: harness/ (deterministic, numpy+pandas)"]
        H1[model_loader]
        H2[model_diagnostics]
        H3[leakage_check]
        H4[llm_eval]
        H5[drift_monitor]
        H6[facts]
    end

    CFG[(dsguard.toml<br/>user + project)]
    STATE[(.dsguard/<br/>reports · diagnostics · evals · drift · trash)]
    GW[[Company LLM gateway]]

    CMD --> Agents
    Agents -->|first step| Engine
    Agents -->|first step| Harness
    HOOK --> CHK
    PC --> CHK
    MON --> H5
    MON -->|only on ALERT, read-only| A8
    Engine --> STATE
    Harness --> STATE
    CFG --> Engine
    CFG --> HOOK
    H4 -->|calls your function, which uses| GW
    classDef ro fill:#eef,stroke:#88a
```

The same picture as text:

```
 Triggers            Layer 1 guardrails        Layer 4 agents            Layers 2-3 deterministic
 ─────────           ──────────────────        ──────────────            ────────────────────────
 Claude edit/run ──▶ PreToolUse hook ────────────────────────────────▶  dsguard gateway+secrets
 git commit      ──▶ pre-commit ─────────────────────────────────────▶  dsguard run commit
 /ds-premerge    ──────────────────────────▶  reviewers (parallel) ──▶  dsguard run all --changed-since
 /ds-audit       ──────────────────────────▶  all reviewers         ──▶  dsguard + harness
 "use agent X"   ──────────────────────────▶  any agent             ──▶  its script first
 cron            ──▶ bin/ds-monitor ─────────────────────────────────▶  harness/drift_monitor
                        └─ on ALERT ───────▶  drift-monitor (read-only)
                                                       │
                                     results ──▶ .dsguard/ (git-ignored) ◀── scripts write JSON + MD
```

## 4. Components

### Layer 1: Guardrails

| Component | Trigger | Decision |
|---|---|---|
| `hooks/pretooluse_guard.py` | Claude Code `PreToolUse` on `Write\|Edit\|MultiEdit\|NotebookEdit\|Bash` | **deny**: new content imports a provider SDK, references a provider host, or contains a high-confidence secret; the same for code a Bash command writes (heredoc bodies, `python -c`), a literal secret in a command, or a call to a provider host. **ask**: recursive `rm`, and any change to dsguard's own settings. Otherwise silent. |
| `git-hooks/global/` (opt-in, `install.py --git-hooks`) | any git hook in **any repo**, via global `core.hooksPath` | `_dispatch`: on pre-commit, `dsguard run commit --staged` (only exit code 10, a real block, fails the commit; a missing or broken toolkit warns); on pre-push, `dsguard loop check-push --refs-stdin` (judges every ref being pushed; blocks only when `enforce_on_push` is on); then it **always runs the repo's own `.git/hooks/<name>`**, so pre-commit framework, Git LFS and custom hooks keep working. Opt-outs: `git config ds.guard false`, `DSGUARD_SKIP=1`. Server hooks are forwarded too; without a repo hook, `push-to-checkout` reproduces git's default and `proc-receive` fails. Never installed over a `core.hooksPath` from system or global config or their includes. |
| `git-hooks/pre-commit` | `git commit` in a repo it's linked into | Same gate, per repo, for machines where the global setting is taken |
| `claude/CLAUDE-block.md` | every Claude Code session | Installed as a marked block in `~/.claude/CLAUDE.md`: tells Claude in any project that the toolkit exists, which agent fits which job, to gate commits, and to read the project's story |

The hook **fails open**: an internal error lets the edit through, and shows you a warning
(`systemMessage`) that nothing is being checked. A broken hook must not stop work. The pre-commit hook and `/ds-premerge` run the same rules as
the backstop. Both use the same functions as the full checks
(`gateway.scan_python_tree`, `secrets.scan_text`), so the rules can't diverge.

### Layer 2: `dsguard` (deterministic engine)

```
dsguard/
  core.py      config loading and merging, file discovery (git-aware), Finding/CheckResult,
               Context (cached reads), Python and notebook source iteration, AST helpers
  cli.py       `run` / `verify-docs-only` / `suggest-gateway` / `day` / `projects` / `loop` / `apply-cleanup` / `restore-cleanup`
  gateway.py   provider imports, hosts, key env vars, client base_url (ban or require mode)
  secrets.py   token patterns, entropy-checked assignments, credential files, gitleaks (full
               runs only; a leak found only in history is a warning: rotate it, it can't block a commit)
  exposure.py  data/model files in git, notebook outputs, PII (email/SSN/Luhn cards), network binds
  pysec.py     unsafe deserialization, eval, shell injection, TLS off, trust_remote_code; bandit
  licenses.py  installed-package licenses → always-free vs potential-issues by family
  vulns.py     pip-audit
  sql.py       comment/string-aware SQL rules, T-SQL rules, Python-embedded SQL, %%sql cells; sqlfluff
  code.py      metrics, rename-insensitive duplicate functions, pandas/sklearn pitfalls; ruff
  leakage.py   fit/resample before split, fit on holdout, future shift, backfill
  docs.py      docstring coverage, stale params, README; verify_docs_only (docstring-free AST diff)
  cleanup.py   junk, suspect names, orphan modules; reversible apply/restore
  onboard.py   reads a prewritten gateway client and drafts [llm_gateway] config
  reviewloop.py the review-loop referee: gate, reviewer-JSON validation, cross-round finding
               tracking, CONTINUE/DONE/ESCALATE decisions, report, pre-push check
  daybook.py   facts for the daily skills, in any project: workdays and next workday, open plan
               items, TODO comments, next-step sections, today's and this week's changed files
               (git, or file times without git), Markdown link check, test-command detection;
               per-project journal location (repo or private home) and the cross-project registry
```

**Check contract.** Each check is `run(ctx: Context) -> CheckResult`, registered in
`cli.CHECKS`. Groups: `security`, `quality`, `commit`, `all`.

```text
CheckResult { name, status: ok|findings|skipped|error, findings: [Finding], notes: [str] }
Finding     { rule, severity: block|warn|info, path, message, line?, cell? }
```

| Severity | Meaning | Who may override |
|---|---|---|
| `block` | Policy violation or leak; exit code 1 (10 with `--hook`, for git hooks) | Nobody in-session. Fix it, or change config deliberately. |
| `warn` | Likely problem | Agent judgement, with a reason |
| `info` | Context or a lead | Agent judgement |

A crash in one check is caught and reported as that check's `error`; the other checks still run.

### Layer 3: `harness/` (deterministic analysis)

| Script | Input | Output (under `.dsguard/`) | Exit code |
|---|---|---|---|
| `model_loader.py` | model files or a factory function | `scan` listing / `inspect` JSON; library `load_model()` | 0 |
| `model_diagnostics.py` | eval table (target, prediction, features, segments, time) ± model | `diagnostics/<ts>/diagnostics.{json,md}`, plots | 0 |
| `leakage_check.py` | train/test tables | `leakage/<ts>/leakage.{json,md}` | 1 on HIGH |
| `llm_eval.py` | golden JSONL + `module:function` | `evals/<name>.{json,md}`, `evals/last.json`; response cache in `~/.claude/ds-cache/<project>/llm_cache` (a repo can't ship one) | 1 on any pass→fail regression |
| `drift_monitor.py` | reference + current tables, or `monitor.toml` | `drift/<ts>/drift.{json,md}`, `drift/history.jsonl` | 1 on ALERT |
| `facts.py` | report JSONs → ledger; summary MD → verify/render | `summaries/facts.{json,md}`, final summary | 1 if unverified |

`common.py` holds the shared metrics (AUC via Mann-Whitney, average precision, log-loss,
calibration/ECE, PSI, Spearman, out-of-fold target encoding) and report writers. They're
implemented directly, so sklearn isn't required.

**Model access.** Models are either defined in code or stored as binaries. `model_loader`
gives both one interface:

```
scan      file signatures, pickle opcodes (pickletools) and torch zip contents. Never executes.
load      LightGBM text → Booster        XGBoost json/ubj → Booster
          sklearn/joblib pickle → needs --trust-pickle
          torch state_dict / Lightning ckpt → --model-class module:Class (weights_only=True)
          torch pickled module → needs --trust-pickle
          code-defined model → --factory module:function
predict   LoadedModel.predict(frame) → P(class 1) for binary, else values;
          columns ordered by the model's own feature names
```

### Layer 4: Agents (`agents/*.md`)

Claude Code subagents with YAML frontmatter (`name`, `description`, `tools`). All follow the
same template: **run the script → judgement checklist → standard report**.

| Agent | Tools | May write | Deterministic dependency |
|---|---|---|---|
| security-auditor | Bash, Read, Grep, Glob | nothing | `dsguard run security` |
| code-reviewer | Bash, Read, Grep, Glob | nothing | `dsguard run code` |
| sql-reviewer | Bash, Read, Grep, Glob | nothing | `dsguard run sql`; optional estimated plan |
| refactor-advisor | Bash, Read, Grep, Glob | nothing | `dsguard run code` metrics and duplicates |
| documenter | + Edit, Write | docstrings, comments, docs | `dsguard run docs`, then `verify-docs-only` must pass |
| cleanup-agent | + Write | `.dsguard/cleanup-plan.json` | `dsguard run cleanup exposure`, `apply-cleanup` after approval |
| leakage-auditor | + Write | `.dsguard/scratch/` | `dsguard run leakage code`, `leakage_check.py` |
| model-diagnostics | + Write | `.dsguard/scratch/` | `model_loader.py`, `model_diagnostics.py` |
| llm-evaluator | + Edit, Write | eval sets and adapters | `dsguard run gateway`, `llm_eval.py` |
| drift-monitor | + Write | `monitor.toml`, `monitoring/*.sql` | `drift_monitor.py` |
| stakeholder-writer | + Write | `.dsguard/summaries/` | `facts.py collect/verify/render` |
| pr-reviewer | Bash, Read, Grep, Glob (stronger model, set per run) | nothing | `dsguard loop brief`; its JSON is validated by `dsguard loop record-review` |

**Report contract** (so orchestrators can merge reports): a `## <agent>` header, a
`Verdict:` line, a findings table with severity and location, then "Needs verification" or
"Assumptions", then "Not covered".

### Layer 5: Orchestration

| Entry point | Flow |
|---|---|
| `/ds-premerge [base]` | `dsguard run all --changed-since base` → choose reviewers from the diff (security always; code if .py/.ipynb changed; sql if SQL; leakage if training code; llm-evaluator only against an existing baseline) → run them in parallel → merge into `.dsguard/reports/premerge-*.md`. Verdict: any block = BLOCKED, any high = FIX BEFORE MERGE, else READY. |
| `/ds-audit [path]` | `dsguard run all` → all read-only reviewers + leakage + cleanup (plan only) in parallel → `audit-*.md` with suggested next agents |
| `/ds-review-loop [base]` | `dsguard loop start` → per round: `loop gate` (dsguard + tests) → `pr-reviewer` subagent on the reviewer model (`fable` by default) with only `loop brief` → `loop record-review` (validates, tracks findings, decides) → CONTINUE: the author fixes or disputes each blocking finding and runs `loop record-response` (no push yet) → DONE: push, open or update the PR, post `loop report` → ESCALATE: stop and hand the decision to the user |
| `/ds-setup [gateway path]` | install check → `suggest-gateway` → validate on a real project and hook dry run → SQL Server tables via read-only `sys.*` queries → license split → model scan → per-repo pre-commit |
| `/ds-start-day` (skill, any project) | `dsguard day status` (outside a project: the cross-project list → pick one; first time in a project: choose repo or private journal) → show what's left → **ask available time** → plan to fit (20 % buffer, review time counted) in three buckets: needs you / Claude in session / unattended → `docs/journal/plans/<today>.md` → offer to start the non-you work |
| `/ds-end-day` (skill, any project) | `dsguard day status` → commit remaining work (one confirmation, `dsguard run commit --staged`) → **if Friday**: documenter comment pass on `week-files` → `verify-docs-only` → commit → `mark-review` → update Markdown files from the diff and fix broken links → tick plan, append story entry → draft next-workday plan → commit the journal to the project (repo mode) or to `~/.claude/journal` (home mode); push only if configured |
| `bin/ds-monitor <project>` | `drift_monitor.py --config monitor.toml`; on exit 1 runs `claude -p` with Read/Grep/Glob only and saves a triage note |
| Headless | `claude -p "/ds-premerge origin/main"`; or the scripts alone in CI |

## 5. Key flows

**Edit-time guard**

```mermaid
sequenceDiagram
    participant C as Claude
    participant H as pretooluse_guard
    participant G as dsguard.gateway / secrets
    C->>H: Write x.py ("from openai import OpenAI")
    H->>G: scan new content with merged config
    G-->>H: direct-llm-import (block)
    H-->>C: permissionDecision = deny + reason
    Note over C: Claude rewrites using the gateway client
```

**Pre-merge gate**

```mermaid
sequenceDiagram
    participant U as You
    participant O as /ds-premerge
    participant D as dsguard
    participant R as reviewers (parallel)
    U->>O: /ds-premerge origin/main
    O->>D: run all --changed-since origin/main
    D-->>O: findings (blocks are final)
    O->>R: scope + file list
    R->>D: their own scoped checks first
    R-->>O: standard reports
    O-->>U: merged report, verdict, not-covered list
```

**Verified stakeholder summary**

```
reports (*.json) ──facts.py collect──▶ ledger F1..Fn ──▶ agent writes draft with [F#] citations
                                                             │
                     ┌──── fix problems ◀── UNVERIFIED ◀─────┤ facts.py verify
                     └──────────────────────────────────────▶┘
                                                VERIFIED ──▶ facts.py render ──▶ final summary
```

`verify` checks each sentence that contains a number: it must cite at least one fact, every
cited fact must exist, and each number must match a cited fact at the precision written (with
%, pp, k/M and sign handled). Dates and versions are exempt.

**Drift alert**

```
cron ─▶ ds-monitor ─▶ drift_monitor.py ─▶ OK/WATCH: exit 0, history line
                                       └▶ ALERT: exit 1 ─▶ claude -p (read-only) ─▶ triage note
                                                            cause: pipeline break | population shift | expected | noise
```

**Daily rhythm**

```
morning  dsguard day status ─▶ remaining work ─▶ "how much time today?" ─▶ plan sized to it
                                                      plans/<today>.md: needs you | Claude | unattended
evening  commit work (gate) ─▶ [Fri: comment pass ─▶ verify-docs-only ─▶ commit ─▶ mark-review]
         ─▶ Markdown run-through ─▶ STORY.md entry ─▶ plans/<next workday>.md ─▶ commit
```

**Review loop (author ↔ stronger reviewer, refereed by a script)**

```mermaid
sequenceDiagram
    participant A as Author (session model)
    participant G as dsguard loop (referee)
    participant R as pr-reviewer (stronger model, fresh context)
    A->>G: start --base main
    loop until DONE or ESCALATE
        A->>G: gate (clean tree, dsguard + tests green)
        A->>G: brief
        G-->>A: diff range, prior findings, author responses
        A->>R: brief only (no author reasoning)
        R-->>A: JSON findings / resolved_prior / dispute rulings
        A->>G: record-review
        G-->>A: CONTINUE · DONE · ESCALATE (+ reason)
        A->>A: fix (commit + test) or dispute with reason
        A->>G: record-response (every blocking finding answered)
    end
    A->>A: push, PR comment with loop report
```

Referee rules, all deterministic:
- A blocker or major needs a failure scenario.
- The reviewer must account for every open blocking finding and rule on every dispute.
- The author must answer every blocking finding.
- Findings are matched across rounds by id, or by a fingerprint (category, file and title
  words, ignoring line numbers).
- A brief and an approval both need a green gate on that exact commit; a review is refused if
  HEAD moved since the brief.
- Deferred findings stay deferred, and an escalated loop is only replaced by `loop restart`.
- **DONE** means no blocking finding is open and the reviewer approves.
- **ESCALATE** on any of: the round limit, no progress, a finding reopened twice, a dispute
  rejected twice, the blocking count rising two rounds running, or deferred items.

State lives in `.dsguard/loop/<branch>.json`. With `enforce_on_push`, the pre-push dispatcher
calls `dsguard loop check-push --refs-stdin`, which allows a branch only at the commit the loop
approved. Deletions are allowed, and tags only on approved or already published commits.

**Reversible cleanup**

```
dsguard run cleanup ─▶ agent verifies each candidate (grep for references) ─▶ cleanup-plan.json
   ─▶ STOP: you approve ─▶ dsguard apply-cleanup ─▶ .dsguard/trash/<ts>/ + manifest
   ─▶ dsguard restore-cleanup <ts> to undo
```

## 6. Configuration

Merged in order (later wins, keys deep-merge):

```
dsguard/core.py DEFAULTS  <  ~/.claude/dsguard.toml  <  [tool.dsguard] in pyproject.toml  <  ./dsguard.toml
   (generic)                 (your company policy)       (project)                           (project)
```

| Section | Holds | Filled by |
|---|---|---|
| `[llm_gateway]` | mode (`ban` / `require_gateway_base_url`), allowed and banned hosts, banned imports, exempt paths, key env vars | `/ds-setup` + `suggest-gateway` |
| `[secrets]`, `[exposure]` | allow-lists, data paths, PII domains | defaults |
| `[licenses]` | `block_families` (empty = report only), `exceptions`, interpreter (user config only) | your policy when known |
| `[sql]` | `dialect = "tsql"`, `partitioned_tables` (table → filter column) | `/ds-setup` |
| `[code]`, `[docs]`, `[cleanup]`, `[hooks]` | thresholds and toggles | defaults |

**Settings a project can't change.** A project's config arrives with whatever repository was
cloned, and the model being guarded can edit it. So only `~/.claude/dsguard.toml` sets the keys in
`core.USER_ONLY`:
- the license interpreter and `block_families`;
- the journal home;
- `secrets.scan_history` and `hooks.ask_on_recursive_rm`;
- the review loop's reviewer model, round limit, blocking severities, push enforcement and exempt branches.

Projects may still relax some checks, since a repo can hold its own gateway client:
`llm_gateway.exempt_paths` / `allowed_hosts`, `secrets.allow_paths`, `exposure.allowed_data_paths`
and `licenses.exceptions` (`core.RELAXING`). Two things keep that visible:
- every check that is relaxed says so in its notes;
- the edit hook **asks a person** before any write to `dsguard.toml` or pyproject's `[tool.dsguard]`,
  whether by a file tool or the shell.

The review loop pins its test command when it starts, so a mid-loop config edit can't swap the tests.

`drift_monitor.py` has its own per-model `monitor.toml` (data paths, columns, thresholds).

## 7. State and files

```
~/.claude/
  ds-toolkit -> <repo>/claude_ds_agents     symlink: `git pull` updates everything
  agents/*.md, commands/*.md, skills/<name>/ -> symlinks
  settings.json                              PreToolUse hook entry (backed up on change)
  CLAUDE.md                                  your text + the toolkit's marked block (backed up on change)
  dsguard.toml                               your policy (copied once, then yours)
~/.gitconfig  core.hooksPath                 opt-in: git-hooks/global for every repo

<project>/docs/journal/                      journal, "repo" mode: committed with the project
  STORY.md                                   continuous story, one entry per working day
  plans/YYYY-MM-DD.md                        daily plans (drafted at end of day, refined at start)
  .last-comment-review                       commit where the last Friday comment pass ended

~/.claude/journal/                           private journals, "home" mode (its own git repo)
  projects.json                              registry of every project the toolkit touched (last dsguard
                                             verdict, journal location, last seen); `dsguard projects`
  <project>-<id>/                            same layout as above, one folder per project

<project>/.dsguard/                          self-ignoring (contains .gitignore "*")
  reports/      dsguard runs, premerge/audit reports
  diagnostics/  leakage/  drift/ (+ history.jsonl)  evals/ (+ last.json)
  summaries/    facts ledger, drafts, final summaries
  scratch/      agent helper scripts and extracts
  trash/<ts>/   reversible cleanup
```

## 8. Trust and safety model

| Risk | Control |
|---|---|
| LLM calls bypass the gateway | Hook deny at edit time, pre-commit block, security-auditor for indirect bypasses; `llm_eval` only calls your own function |
| Secrets leak into code or reports | Hook deny; pattern scan; values masked in every report (`sk-a…(39 chars)`) |
| Customer data in the repo or in summaries | exposure check; stakeholder-writer is told not to include rows, PII or hostnames |
| Unpickling runs arbitrary code | `scan` never loads; loading a pickle needs explicit `--trust-pickle`; torch weights use `weights_only=True` |
| Destructive actions | Read-only agents by default; cleanup via approved plan and trash; hook asks on `rm -r`; SQL agents limited to read-only and estimated plans |
| Invented numbers | `facts.py verify` must pass before `render` |
| A reviewer that rubber-stamps, or an author that games the reviewer | The reviewer runs in a fresh context on a stronger model and sees only the code and the replies; a script, not either model, decides DONE; ping-pong, stalemates and repeated disputes escalate to a person; merging stays a human decision |
| Documentation edits change behavior | `verify-docs-only` compares docstring-free ASTs |
| A missing tool looks like a pass | `skipped` status and "Not covered" sections; files over 2 MB are listed as "NOT scanned", and an oversized notebook is reported |
| The guarded model relaxes its own guards | Guard-off keys are user-config only; relaxing keys are noted in every report, and the hook asks a person before dsguard's settings change |
| Checking an untrusted repo runs its code | `dsguard run` executes nothing from the project: venv metadata is read, pip-audit gets only pins, sqlfluff gets no project config or templating; `licenses.python` and `daybook.home_dir` are user-config only; state is never written through symlinks, by dsguard or the harness scripts |
| A broken hook blocks work | Fails open with a visible warning that nothing is being checked |

## 9. Testing

`tests/` has 408 tests (404 run here; the 4 framework tests need the libraries). The model-loader framework tests pass with sklearn, LightGBM and
XGBoost installed and skip without them; the PyTorch test skips without torch. They cover:
- every dsguard check, using planted positives and clean negatives;
- verify-docs-only and the cleanup apply/restore round trip;
- harness scripts on synthetic data with known planted problems (leaks, a weak segment, a missed non-linearity, drift, a volume drop);
- real-framework round trips for the model loader;
- the review-loop referee: convergence to DONE, every escalation rule, input validation for both models, the gate, push enforcement through the real pre-push hook;
- machine-wide use: the git hook dispatcher in throwaway repos (blocks secrets, chains the repo's own hooks, honours opt-outs, never blocks when the toolkit is missing), installer round trips for the CLAUDE.md block and global hooks (never overriding an existing `core.hooksPath`), the cross-project registry;
- the daybook: workday rollover, plan checkboxes, comment-only TODOs, next-step sections, link checks, the weekly-review marker, repo vs private journals, the cross-project registry, non-git projects, test detection for pytest/npm/make/R;
- a pickle built to run code when loaded, which `scan` must leave inert;
- the facts verifier accepting rounded and percent forms and rejecting invented, uncited or dangling numbers.

Run with `python -m pytest -q claude_ds_agents/tests`. Framework tests skip when the library
isn't installed.

## 10. Extending

- **New dsguard check**: add `dsguard/<name>.py` with `run(ctx) -> CheckResult`. Use
  `ctx.files` (scoped), `python_sources(ctx)` (.py files and notebook cells) and `ctx.read()`.
  Register it in `cli.CHECKS` and a group, add defaults to `core.DEFAULTS`, and add positive
  and negative tests.
- **New harness script**: put it in `harness/`. Reuse `common.py`, write JSON + MD through
  `write_report`, use exit codes a scheduler can act on, and test on synthetic data with a
  planted problem.
- **New agent**: `agents/<name>.md` with frontmatter. Its first step is a script command;
  give it a judgement checklist and the standard report format, and the smallest tool list
  that works. `install.py` links it automatically.
- **New orchestrated step**: add a row to the reviewer table in `commands/ds-premerge.md` or
  `ds-audit.md`, with the condition for running it.

## 11. Known limitations

- **Unverified paths.** The PyTorch loading path is implemented but untested here (PyTorch
  downloads were blocked). No agent, command or skill has yet been run end to end inside a
  live Claude Code session. That includes a full review loop with a live reviewer model; the
  referee itself is tested.
- **Review loop matching.** When the reviewer rewords a finding without linking its earlier
  id, it is matched by a fingerprint of category, file and title words. A heavily reworded
  finding can come back as "new", which can delay an ESCALATE for "no progress" by a round.
- **Heuristics.** SQL rules are text heuristics, not a parser; the sql-reviewer agent and
  sqlfluff cover semantics. Static leakage rules follow variable names and call order, not
  data flow.
- **Pre-commit scope.** The pre-commit hook scans the working-tree copy of staged files, not
  the staged blob.
- **Platform.** Developed and tested on Linux. On Windows: use `python` if `python3` isn't on
  PATH, enable symlinks (Developer Mode) or copy the files, and use Task Scheduler instead of
  cron (`bin/ds-monitor` is a POSIX shell script).
- **Dependencies.** License classification depends on package metadata; packages with missing
  metadata are reported as `unknown`.
