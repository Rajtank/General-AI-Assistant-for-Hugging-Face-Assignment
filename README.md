---
title: Template Final Assignment
emoji: 🕵🏻‍♂️
colorFrom: indigo
colorTo: indigo
sdk: gradio
sdk_version: 5.25.2
app_file: app.py
pinned: false
hf_oauth: true
hf_oauth_expiration_minutes: 480
---

# GAIA Agent — Final Assignment

A `smolagents` CodeAgent built to answer GAIA Level 1 questions for the HF
Agents course final assignment. Uses HF Inference Providers for the LLM and a
small toolset for browsing, files, audio, and images. Self-consistency +
verifier pass on top to maximize exact-match score.

## Where things live

| File          | Purpose                                                  |
| ------------- | -------------------------------------------------------- |
| `app.py`      | Gradio UI + run-and-submit pipeline                      |
| `agent.py`    | `GaiaAgent` class — self-consistency + verifier          |
| `tools.py`    | 8 tools (search, browse, wiki, YT, file, table, ASR, VLM)|
| `config.py`   | **All non-secret settings** (model IDs, knobs)           |
| `requirements.txt` | Python deps                                         |

## Secrets (Space → Settings → Variables and secrets)

| Secret           | Purpose                                                  |
| ---------------- | -------------------------------------------------------- |
| `HF_TOKEN`       | HF Inference Providers (uses your Pro quota)             |
| `SERPER_API_KEY` | Web search via serper.dev                                |

That's it. No model IDs in secrets — edit `config.py` for those.

## Tuning

Open `config.py` and change values directly:

- `AGENT_MODEL_ID` — the LLM brain. Default DeepSeek-V3.
- `SELF_CONSISTENCY_N` — independent attempts per question. 3 = balanced, 5 = max.
- `MAX_STEPS` — agent reasoning steps per attempt.
- `VLM_MODEL_ID` — vision model for image questions.

Any of the constants in `config.py` can also be overridden by a Space env var
of the same name, but that's optional.

## Results

Submitted run on the GAIA Level 1 leaderboard:

| Metric           | Value                                       |
| ---------------- | ------------------------------------------- |
| Overall score    | **75.0%**                                   |
| Correct answers  | **15 / 20**                                 |
| User             | `rajtank22`                                 |
| Outcome          | High score updated on leaderboard           |

The Hugging Face course pass threshold is 30%, so 75% comfortably clears the
bar and lands well above the median for an open-source-LLM agent on GAIA L1.

## Observability & Evaluation

The agent is built so every question's reasoning trace is inspectable, and a
handful of signals are surfaced per run. The metrics below are the ones that
actually matter for this class of agent — exact-match scoring leaves no room
for "almost right".

### Latency per response

End-to-end wall-clock for the full 20-question benchmark falls in the
**10–20 minute** window, i.e. roughly **30–60 s per question** averaged
across the run. Each per-question budget splits across:

- `SELF_CONSISTENCY_N` independent CodeAgent runs (default **3**)
- Up to `MAX_STEPS=15` reasoning + tool-call steps per run
- One final verifier LLM call to pick and reformat the answer

The dominant cost inside any single attempt is the LLM round-trips (one per
planning / tool-decision step), plus whatever the called tool itself takes —
large pages fetched by `read_webpage`, audio handled by `transcribe_audio`,
and image queries via `analyze_image` are the slowest individual tool calls.
Pure reasoning / Wikipedia questions finish near the low end of the range;
attachment-heavy tasks (Excel + audio + image) finish near the high end.

### Quality signals tracked per question

| Signal                     | What it tells you                                                                 | Where to find it                                |
| -------------------------- | --------------------------------------------------------------------------------- | ----------------------------------------------- |
| Exact-match score          | The GAIA-official metric — 1 if normalized output equals gold, else 0.            | Submission API response                          |
| Self-consistency agreement | How many of N attempts agreed on the normalized answer; high agreement = high confidence. | Stdout `attempt i: '...'` lines                  |
| Verifier override          | Whether the verifier LLM kept the majority vote or picked / reformatted a different candidate. | Diff between voted and final printed answer      |
| Hard-fail rate              | Tasks where all N attempts errored (`AGENT ERROR: all 3 attempts failed`).        | Final answer string for that task                |
| Step utilization            | Reasoning steps consumed vs `MAX_STEPS=15`. Consistently hitting the cap = budget too low. | smolagents per-step trace                        |
| Tool-call mix               | Which of the 8 tools fired for each task — sanity-checks the playbook.             | smolagents per-step trace                        |

### What gets logged per question

For each task the runner emits, in order:

```
=== [i/20] task <task_id> ===
  attempt 1: '<normalized answer>'
  attempt 2: '<normalized answer>'
  attempt 3: '<normalized answer>'
  -> '<final verified answer>'
```

Combined with the smolagents step traces (every tool call, every code block,
every model response), this is enough to reconstruct *why* the agent chose
any answer and exactly where it went wrong on the questions it missed.

### Cost & token usage

The agent runs entirely on HF Inference Providers, billed against the user's
HF Pro quota. Token usage scales roughly linearly with
`SELF_CONSISTENCY_N × (avg steps per attempt) × tokens per step`. With the
defaults (`N=3`, `MAX_STEPS=15`), one full 20-question benchmark consumes a
few hundred thousand tokens depending on how chatty the called tools are
(`read_webpage` output dominates).

### Intentional next steps for observability

These were left out of this run on purpose but are the obvious next layer:

- Per-tool latency / failure breakdown — wrap each tool with a timing + try/except shim.
- Per-question token counts — capture `usage` from each `InferenceClient` response.
- Difficulty-bucketed accuracy — the GAIA scoring API does not expose per-task difficulty, so this needs the public GAIA dataset for cross-reference.
- Trace export — pipe the smolagents step trace to a structured log (JSONL) so runs are diff-able across config changes.
