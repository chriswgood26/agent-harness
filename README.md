# agent-harness

A small agent harness written from scratch in Python on the Claude Messages API, two agents built on it, and an eval for each that scores the agent against decisions a person already made by hand. The point is to own every moving part of an agent loop (request, tool dispatch, result append, stop reasons, iteration cap, trace log, cost accounting) and to have a number that goes up or down when the harness changes.

The ground truth is my own job-search notes (a folder of markdown files, called the vault below), because that data already had labels: every posting had been screened by hand and every weekly scorecard counted by hand. The real data is not in this repo. The committed fixtures and synthetic cases use invented companies.

- **Scorecard agent:** reads the vault and proposes the weekly scorecard row (applications, conversations, follow-ups and so on).
- **Screener agent:** reads one harvested job posting and returns apply, stretch or exclude with a reason, after checking the vault for prior history and duplicate-submission risk.

Both agents are read-only. The scorecard agent prints a row and a person pastes it. This is not a tracker or dashboard.

## The loop in ten lines

`harness/loop.py`, `run_agent()`. Each iteration:

1. Send one `messages.create` request: system prompt as a block with `cache_control` ephemeral, the tool list, `tool_choice` auto, `output_config={"effort": ...}`, and no `thinking` parameter (adaptive is the default). An `anthropic.APIError` here ends the run with status `error` instead of raising, and the spend from earlier iterations stays on the result. The exceptions are `AuthenticationError`, `PermissionDeniedError` and `NotFoundError`, which would fail every later call too, so they propagate.
2. Add the usage to the running `Spend`, and write request, response and usage to the trace.
3. Append `response.content` to the history whole, as the assistant turn, so thinking blocks go back untouched.
4. Stop on `stop_reason` `refusal` (status `refusal`) or `max_tokens` (status `max_tokens`). On `pause_turn` the assistant turn is appended to the history and the loop continues.
5. No `tool_use` blocks means the model quit without answering: status `no_submit`.
6. Check the calls for the strict terminal `submit_*` tool. A call that validates against its schema ends the run as `submitted` before any sibling tool runs, whatever the order.
7. A terminal call that fails validation does not end the run. It comes back as an `is_error` result.
8. Run every other `tool_use` block. Unknown tools, bad input and exceptions all become `is_error` tool results, never exceptions out of the loop.
9. Send all results back in one user message, then loop.
10. After `max_iterations` (default 20), stop with status `max_iterations`.

End statuses: `submitted`, `no_submit`, `max_tokens`, `refusal`, `max_iterations`, `error`. The trace also gets a `user` record with the first message and a `finish` record with the status, iterations and the four token counts.

## Layout

| Path | What is there |
|------|---------------|
| `harness/` | The loop, tool registry and validation, sandboxed read-only file tools, JSONL trace, cost accounting, client builder and `FakeClient` |
| `agents/scorecard/` | Scorecard agent, submit schema, CLI |
| `agents/screener/` | Screener agent, submit schema, CLI |
| `evals/scorecard/` | Eval runner, committed synthetic cases, real-case builder, stripping of answer rows |
| `evals/screener/` | Dataset builder, label extraction, regex baseline, metrics, vault snapshots, eval runner |
| `evals/data/` | Real vault-derived data. Gitignored |
| `tests/` | Offline tests against `FakeClient` |
| `scripts/check.sh` | The gate. Its em-dash scan skips `evals/data` and `traces` |
| `traces/` | One JSONL file per run, written to the current directory. Gitignored |

## Setup

- Venv: `~/.venvs/agent-harness` (Python 3.14, anthropic 2.6.0, jsonschema, pytest).
- API key: `~/.config/anthropic-api/agent-harness.key` (read inside Python), or `ANTHROPIC_API_KEY` in the environment.
- Tests need no key. Every test runs against `FakeClient`.

## Commands

`PY` is `~/.venvs/agent-harness/bin/python`. Run from the repo root.

```
# Gate: em-dash grep, then pytest -W error. Prints CHECK OK.
scripts/check.sh

# Scorecard agent
$PY -m agents.scorecard --week 2026-11-02 [--vault ~/notes/job-search] [--model M] [--effort low|medium|high|max]

# Screener agent: one posting file, or every posting in a sweep run folder
$PY -m agents.screener <posting.json | --run-dir DIR> [--vault ~/notes/job-search] \
    [--criteria ~/notes/job-search/prompt-job-matching.md] [--model M] [--effort E]

# Scorecard eval: synthetic cases plus any under evals/data/scorecard/
$PY -m evals.scorecard.run [--cases DIR ...] [--model M] [--effort E]

# Real scorecard case: strips Scorecard rows from pipeline.md and scorecard
# statements from log.md, prints rows and log lines removed
$PY -m evals.scorecard.build_real_case --week 2026-11-02 --expected '<answer row JSON>' [--vault ~/notes/job-search]

# Screener dataset (--pair RUN_DIR SHORTLIST, repeatable)
$PY -m evals.screener.build_dataset \
    --pair <sweep run dir> <shortlist.md> \
    --pair <another run dir> <another shortlist.md>

# Screener eval: --limit is stratified over apply, stretch, exclude
$PY -m evals.screener.run [--limit N] [--split dev|test|all] [--model M] [--effort E] [--vault DIR] [--notes-repo ~/notes] [--criteria PATH]
```

Models are `claude-opus-5-5` (default), `claude-sonnet-5-5`, `claude-haiku-5-5` and `claude-fable-5-1`. Every run prints its actual spend. The batch commands (screener CLI, both eval runners) merge every run's usage, error rows included, into one run-level total and end with a `spend:` line: input, output, cache-read and cache-write tokens, then the dollar estimate. Results rows keep their own per-row `dollars`. A bad key, a denied key or an unknown model stops a batch after the first row with exit 1, instead of failing once per row.

**First run:** start small with `$PY -m evals.screener.run --limit 9 --model claude-haiku-5-5`, check the output and the trace, then go larger.

**Cost:** a full 212-row run measured $0.19 on Haiku 5.5 and $2.75 on Sonnet 5.5 (two turns per posting). Opus 5.5 is estimated at about twice Sonnet and has not been run.

## What the evals measure

**Scorecard eval:** per-field exact match on the nine count fields of the Friday row (blocks kept, applications, conversations started, follow-ups sent and due, mock interviews, active conversations, late stage, floor met). Cases are two committed synthetic ones plus one real case (week of 2026-11-02) under `evals/data/scorecard/`.

**Screener eval:** the agent's apply, stretch or exclude against the label the posting got when it was screened by hand. Each report is a confusion matrix, accuracy, and apply precision and recall. A run prints three:

- `agent vs labels (all verdicts)`: every row where the agent submitted a verdict. This is the agent's own number.
- `agent vs labels (ids with a baseline label)`: only the rows the regex screen also labeled.
- `regex baseline vs labels (ids with a baseline label)`: the regex screen on those same rows.

The second and third reports share one set of ids, so the head-to-head is like for like. Two count lines come first: `no verdict` (rows where the agent never submitted) and `no baseline label` (verdicts with no regex label, left out of the second and third reports).

Dataset as of 2026-11-08: 212 rows (apply 124, stretch 49, exclude 39) from sweeps on 2026-10-30 (38 rows), 2026-11-02 (102) and 2026-11-04 (72). 9 labels come from pipeline "applied" rows.

### Baseline

The regex screen from the sweep (its existing `*_screened.json` output), over the 197 rows that have a baseline label:

```
expected \ actual    apply  stretch  exclude
apply                  112        0        0
stretch                 44        0        2
exclude                 37        0        2
accuracy 0.58, apply precision 0.58, apply recall 1.00
```

The regex screen never says stretch. It passes 37 of 39 excludes through as apply and catches only 2. Its recall is perfect because it says apply to nearly everything, so precision is the number to beat.

### Results so far

All 212 rows, medium effort, every row submitted a verdict. Dev and test are the two sides of the fixed split (`split_of` in `evals/screener/run.py`, a hash of the posting id; 112 dev rows, 100 test rows).

| | Cost | Accuracy, dev | Accuracy, test | Apply precision | Apply recall | Excludes caught | Excludes passed as apply |
|---|---|---|---|---|---|---|---|
| Regex baseline (197 rows) | | 0.56 | 0.60 | 0.58 | 1.00 | 2 of 39 | 37 of 39 |
| Haiku 5.5, run 1 (2026-11-30) | $0.20 | 0.31 | 0.33 | 0.81 | 0.14 | 12 of 39 | 0 of 39 |
| Haiku 5.5, run 2 (2026-11-30) | $0.19 | 0.38 | 0.45 | 0.77 | 0.29 | 23 of 39 | 1 of 39 |
| Sonnet 5.5, run 3 (2026-12-01) | $2.75 | 0.53 | 0.55 | 0.71 | 0.64 | 20 of 39 | 6 of 39 |

The last four columns are over all rows the row's screen labeled. Runs 2 and 3 use the same prompt.

The agent does not beat the baseline on three-way accuracy yet. The baseline says apply to nearly everything and 58% of the labels are apply, so its accuracy is the majority-class rate. On the two-way question the screen exists to answer (apply or not), Sonnet is right on 135 of 212 (0.64) and the regex on 116 of 197 (0.59). Where the agent is clearly ahead is the part the regex cannot do: it keeps excludes off the apply list.

What run 1 showed: the agent labeled 165 of 212 postings stretch. Of the 99 apply postings it demoted, 76 carried a `stack_gap` flag for secondary tools, and it read "Easy Apply" in the stretch definition as a reason to hold a posting back. The held-back section of the hand-made shortlists partly reflects a weekly submission cap, which is not a property of a posting, so that part of the label cannot be recovered from the posting text.

What changed for run 2: the three label definitions in the screener prompt were rewritten from how the shortlists use them (secondary tools and unlisted pay do not demote, a main-stack mismatch is an exclude, Easy Apply is never a reason). That revision was made after reading run 1's errors across all 212 rows, before the split existed, so the test column is not held out for this prompt. It is held out for every change after run 3.

What run 3 showed: the model matters more than the prompt did (0.45 to 0.55 on test with no prompt change), and stretch is the label nobody recovers (Sonnet gets 15 of 49). The next step is a label audit on the dev disagreements, not another prompt change: several apply rows the agent excluded cite an on-site or time-zone requirement in the posting body that the hand label missed.

The scorecard agent has not been run against the real case yet.

### Known softness

- **Scorecard real case, conversations field:** `log.md` keeps in-day running tallies that never say "scorecard" (for example "seven for the week"), so the conversations field is easier than a cold count. Kept on purpose: a real Friday run sees the same text.
- **Scorecard real case, applications:** log and pipeline disagreed that week (10 vs 12). The answer key uses 12, the pipeline Active table count.

### Screener eval: point-in-time vault

The screener's tools read the vault, and the vault now contains the applications that produced the labels. So without `--vault`, each row runs against a snapshot of `job-search/pipeline.md` and `job-search/companies/` from the last `~/notes` commit before the sweep date, built by `evals/screener/vault_snapshot.py` with read-only git. The agent never sees the application that labeled the row.

Snapshots are stale in two known ways:

- The 2026-10-30 snapshot has no company notes, because that folder did not exist yet.
- The vault had no job-search commit between 2026-10-30 12:38 and 2026-11-06, so the 2026-11-02 and 2026-11-04 snapshots both show the vault as of 2026-10-30 noon. A measured check found at most 3 of 212 rows whose company appears in pipeline rows the snapshot misses.

Every run prints each snapshot's SHA and commit date, so the gap is visible. A date-filtered current `pipeline.md` was rejected: current rows and company notes carry later edits that would leak labels. `--vault DIR` overrides all of this with one vault for every row.

## Deliberate omissions

- **Tool Runner (SDK beta helper):** the loop is hand-written to learn it. Switch when the loop stops being the point.
- **Refusal fallbacks:** a refusal ends the run with status `refusal`. Add a fallback model when refusals show up in eval results.
- **Compaction and context editing:** each run is a few turns. Add when a run approaches the context window.
- **Memory:** agents are stateless per run. Add when an agent needs to carry state across runs.
