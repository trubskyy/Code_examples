# Project story

A running narrative of this project: what was built, why, what was tried and dropped, and
what comes next. One entry per working day, newest at the bottom. Written at end of day by
the `ds-end-day` skill from commits, the day's plan and the conversation; edit freely.

## Story so far

_Last refreshed 2026-11-22._

The repo began as a single runnable example comparing LLM fact extraction with vector search.
It is now mainly home to **`claude_ds_agents/`**, a personal Claude Code toolkit for a
data-science lead. It's installed once per machine and applies to every project. It has 12
agents, 4 commands (setup, pre-merge, audit, review loop), 2 daily-rhythm skills, a
deterministic engine (`dsguard`), and harness scripts for models, leakage, LLM evals, drift
and verified summaries.

Its organising rule: **scripts decide whatever a script can decide; agents only judge.**

Built and tested so far:
- security and gateway guardrails at edit, commit and push time;
- code, SQL (SQL Server), leakage and refactor reviews;
- an author/reviewer loop with a stronger reviewer model and a script as referee;
- model diagnostics for sklearn, LightGBM, XGBoost and PyTorch;
- LLM evals, drift monitoring and stakeholder summaries;
- docs and cleanup maintenance;
- start-of-day and end-of-day routines with this journal, and one view across all projects.

Still open:
- adopting the gateway and SQL Server tables on the work machine;
- choosing the reviewer model the gateway offers;
- a Windows-ready installer;
- a company license policy;
- verifying the PyTorch loader;
- a first live run of the agents and the review loop;
- merging the four latest commits;
- the `stats-reviewer` and `team-pr-reviewer` agents.

## 2026-10-18 (Sun)

The repository started with `llm_extraction_vs_vector_search/`. It is a small, offline-runnable
demo showing where vector search fails: negations ("compatible" vs "never compatible"),
near-identical IDs (`A4-99x` vs `A4-99y`), and facts that depend on section headings. It
contrasts that with structured LLM fact extraction and a hybrid of the two. It was written as
a reference example and calls the Anthropic API directly by design.

**Next:** turn day-to-day data-science chores into reusable agents.

## 2026-10-20 (Tue)

The question was which agents a data-science lead should have: someone who leads people,
works on tabular, text and LLM projects, and must keep LLM calls behind a company gateway. A
first list of six (data, code, refactoring, docs, cleanup, security) grew to cover what was
missing: leakage, LLM evaluation, model diagnostics, drift, stakeholder communication,
statistics and team review.

The defining decision came early: **make everything deterministic that can be**. Gateway
violations, secrets, license families, SQL anti-patterns and leakage signals became a
standard-library-only engine, `dsguard`. Agents run it first and can't overrule its blocks.
Two guardrails followed: a PreToolUse hook that denies gateway bypasses and secrets before
Claude writes them, and a git pre-commit gate. A missing external tool is always reported as
*skipped*, never as passed.

The day was built in four commits:
1. `dsguard` with six reviewer agents.
2. Leakage, model-diagnostics and LLM-eval harnesses with their agents.
3. Drift monitoring and fact-checked stakeholder summaries.
4. Adjustments for the work machine.

The tests caught real bugs along the way:
- creating a `KFold` object was being counted as "the split happened", hiding scalers fitted
  on all the data;
- `X_te` wasn't recognised as test data;
- a half-finished week raised false volume alarms on every drift run;
- nested-dict writes were flagged as pandas chained assignment.

The answers about the work environment shaped the last commit:
- **Gateway:** prewritten code, adopted on the work machine. So nothing company-specific was
  hardcoded; `dsguard suggest-gateway` and `/ds-setup` were added to read the gateway code and
  draft the config there.
- **SQL:** SQL Server, so T-SQL became the default, with rules for `NOLOCK`, cursors, INT
  division and `AVG(int)`.
- **Licenses:** no known policy, so packages are reported in two buckets, *always free* and
  *potential issues*, with plain-English obligations and no blocking.
- **Models:** sklearn, LightGBM/XGBoost and PyTorch, defined in code or stored as binaries.
  Hence `model_loader.py`, which identifies model files without executing them.

PyTorch downloads were blocked in the build environment, so the torch path is written but
unverified. PR #1 merged the toolkit.

**Next:** document what exists.

## 2026-10-22 (Thu)

Documentation caught up with the code:
- the toolkit README was rewritten into one coherent document (what it is, what it does by
  job, an honest status table);
- `ARCHITECTURE.md` was added, covering layers, contracts, flows, the trust model and known
  limitations;
- a root README now indexes the repository.

Writing the docs exposed a miscount: there are 11 agents, not 12, and four are strictly
read-only. Restarting the branch after PR #1 needed a force-push, which was blocked. Since
GitHub diffs a PR from the common commit, a plain follow-up PR worked instead. PR #2 merged
the docs.

**Next:** a daily working rhythm.

## 2026-10-23 (Fri)

Added the daily rhythm:
- **`ds-start-day`** reads what's open (yesterday's plan, TODOs, next-step sections, uncommitted
  work, open PRs). It asks how much time the user has, then builds a plan that fits that
  budget. The plan is split into what needs the user, what Claude can do in session, and what
  can run unattended.
- **`ds-end-day`** commits the day's work through the dsguard gate, brings the Markdown files
  in line with the diff, writes the day's entry in this story, drafts the next workday's
  plan, and commits.
- **Fridays** add a comment pass over every code file changed that week. It is proven not to
  change behavior by `dsguard verify-docs-only`, and a marker file records where the last
  review ended.

As before, the facts are deterministic: `dsguard day` computes workdays, open items, files
changed this week and broken Markdown links. Two of its first heuristics were fixed straight
away:
- a `# TODO` inside a Python string counted as a TODO, so Python now uses real comment tokens;
- Markdown table headers were listed as next-step items.

This file is the continuous story the user asked for, seeded from the git history. The PR #2
branch was fast-forwarded onto the merged default branch instead of being rewritten.

Later the same day, the user pointed out that this read as a setup for this one repo, when they
want the skills in every project. The skills were already installed per user, but several
choices assumed this repo. Four were fixed:
- **Journal location.** Each project now chooses once where its journal lives: in the repo, or
  privately in `~/.claude/journal/` (its own git repo). That matters for shared work repos,
  where a personal journal doesn't belong.
- **One registry.** `~/.claude/journal/projects.json` records every project, and
  `dsguard day projects` shows them all, so starting the day outside a project asks which one
  to pick up.
- **Tests.** Test detection covers pytest, npm, make and R, with an override setting.
- **Projects without git.** These fall back to file modification times.

This repo keeps its in-repo journal (repo mode). A throwaway R project without git was used
to try the private mode end to end.

Then the larger point landed: not just the daily skills, **the whole toolkit** is meant to be
one set of skills over all the user's projects. Most of it was already user-level, but three
gaps kept it tied to individual repos:
- **The commit gate had to be linked into each repo.** An opt-in machine-wide git hook
  dispatcher now runs the gate in every repo. It always hands over to the repo's own hooks, so
  pre-commit and Git LFS keep working, and a missing toolkit never blocks a commit.
- **Claude in another project didn't know the toolkit existed.** A short managed block in
  `~/.claude/CLAUDE.md` now tells it, in every session.
- **The project list only knew about the daily skills.** Every `dsguard` run now registers its
  project with the last verdict, so `dsguard projects` gives one view across all of them.

The installer stays reversible: it keeps the user's own CLAUDE.md text, backs files up, and
refuses to override a global hooks setting that something else owns.

An open question for the user: whether the toolkit should move out of `Code_examples` into a
repository of its own, since it is now infrastructure rather than an example.

**Next:** run `/ds-end-day` at the end of the session, Friday edition, to exercise the full
loop. Then install on the work machine (`install.py --git-hooks`, then `/ds-setup`).

## 2026-11-21 (Sat)

After the Windows install question (still open: the toolkit was never tested on Windows,
and `python3`, links and cron need adapting), the user asked for an agentic review loop:
every push reviewed by a better model, problems sent back to the original model, and the
cycle repeated until they're solved.

It was built in the toolkit's usual shape. The current session is the **author**, a fresh
`pr-reviewer` subagent on a stronger model (Claude Fable by default) is the **reviewer**,
and a script, `dsguard loop`, is the **referee**.

The design avoids the obvious failure modes of letting two models talk:
- **Independence.** The reviewer never sees the author's reasoning, only the code and the
  author's replies, so it can't be talked into agreeing.
- **Concrete findings.** Every blocker or major must have a failure scenario.
- **Nothing dropped.** Each side must answer everything the other raised: the reviewer every
  open finding and dispute, the author every blocking finding.
- **The script decides when it's over.** It escalates to a person on stalemate, ping-pong
  fixes, a dispute rejected twice, growing problem counts or the round limit.

Running it inside Claude Code keeps it behind the company LLM gateway, and works in every
project. An optional pre-push check makes "every push goes through review" enforceable
rather than a habit.

The tests found a real bug: a round with nothing blocking produced an empty answer list,
which the referee read as "the author hasn't answered", so the loop would have stalled.

**Next:** run `/ds-review-loop` on a real branch to tune the reviewer prompt; decide between
Fable and Opus as the reviewer depending on what the work gateway offers; make the installer
Windows-ready.


## 2026-12-31 (Thu)

A full review of the toolkit turned up 17 problems that mattered, and all are fixed with a
regression test each. The most serious: a project's own `dsguard.toml`, which a cloned repo
or the guarded model itself can write, could switch the guards off. Keys that disable a guard
are now user-config only, a relaxed check says so in every report, and the edit hook asks a
person before dsguard's settings change. The hook also checks code written through the shell
now (heredocs, `python -c`).

The review-loop referee had two rule bugs:
- **One rejected dispute escalated** as "no progress", so the documented "rejected twice" rule
  never got a chance. It no longer does.
- **The round limit was skipped** when only minor findings remained, so the loop could run
  forever.

The loop now also pins its test command when it starts.

Elsewhere:
- **Commit gate.** It no longer scans the whole git history on every commit; an old leak is a
  warning to rotate the key.
- **`--paths ./src`.** Such a path, or one given from a subfolder, used to check zero files and
  report OK.
- **Large files.** Files over 2 MB are now reported as not scanned instead of silently skipped.
- **`verify-docs-only`.** It refuses changes to files it can't parse.
- **Drift monitor.** It no longer crashes when a column changes type.
- **Facts verifier.** It now catches invented four-digit counts and wrong signs, and accepts
  facts written with units.
- **Harness scripts.** Their output goes through the symlink-checked `.dsguard`, and the LLM
  cache moved to `~/.claude` so a repo can't ship fake cached answers.
- **Large-file reads.** `day status` and the model scanner no longer read multi-GB files.

**Next:** a cleanup pass for smaller efficiency and duplication issues if wanted; then the
Windows-ready installer.
