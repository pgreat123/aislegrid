# AisleGrid

My warehouse robots gridlocked the aisle. Every Sentry trace was green.

AisleGrid is a dispatcher agent for a fleet of simulated warehouse
robots. Orders arrive over time, some urgent. The agent assigns robots,
plans routes through narrow aisles, manages battery and charging, and
reprioritises when a robot goes offline. A deterministic simulator moves
the robots and counts what actually happened: deliveries, late and
undelivered orders, collisions, deadlocks, distance and idle time. The
model proposes; the simulator disposes.

All data is synthetic. No real warehouse, robot, customer or order data
is used anywhere in this project.

## The two dispatchers

**v1, the honest baseline.** Each assignment is planned independently
with no aisle reservations, so two robots enter a narrow aisle from
opposite ends and gridlock. It resends the full warehouse map on every
fleet-state read, checks battery only when a robot is nearly dead,
queues urgent orders behind normal ones, retries blindly when a robot
goes offline, and plans from last epoch's stale snapshot.

**v2, the trace-driven fix.** Aisle reservations with time windows (a
route that cannot reserve its aisle waits before entering), compact
fleet summaries instead of the full map, a battery gate that refuses
routes a robot cannot finish, priority/deadline ordering, offline
reassignment, and a fresh-state version check on every assignment.

## Measured results so far

Flagship gridlock scenario, deterministic policy adapter (test-only,
see Honest limits):

| | v1 | v2 |
|---|---|---|
| Delivered | 0/2 | 2/2 |
| Deadlock episodes | 1 | 0 |
| Deadlock ticks | 72 | 0 |
| Ticks to finish | 80 (timed out) | 26 |

30 dev scenarios, same seeds for both versions, 158 orders:

| Metric | v1 | v2 |
|---|---|---|
| Delivered | 106 | 144 |
| Undelivered | 52 | 14 |
| Scenarios fully delivered | 10/30 | 22/30 |
| Deadlock ticks | 2,305 | 9 |
| Collision events | 1,825 | 10 |
| Tool calls | 23,299 | 7,122 |
| Tool errors | 2,167 | 0 |

Full per-scenario numbers: `results/eval_dev.json`.

## Run it

Python 3.10+, standard library only. No dependencies to install.

```bash
python3 scripts/generate_scenarios.py   # 30 dev + 10 holdout, hash-sealed
python3 scripts/run_eval.py             # v1 vs v2 on dev scenarios
python3 scripts/record_demo.py          # rebuild demo/index.html
python3 -m unittest discover -s tests   # 16 tests
```

Open `demo/index.html` in a browser for the animated replay: pick a
scenario, play/pause/scrub, v1 and v2 side by side with a metrics
ledger. Gridlocking robots are ringed in red.

## Sentry Agent Tracing

Instrumentation is optional and off by default. To enable it with your
own Sentry project:

```bash
pip install sentry-sdk
SENTRY_DSN=<your DSN> python3 scripts/run_eval.py
```

Each dispatch run becomes one trace: a `gen_ai.invoke_agent` root span,
a `gen_ai.chat` span per model call (model, provider, input/output
tokens when the provider returns them), and a `gen_ai.execute_tool`
span per tool call (tool name, arguments, result size, error). A
conversation ID groups each scenario's order thread. Without a DSN, the
same span records are written to `traces/<scenario>-<policy>.jsonl` so
the waterfall can be inspected offline.

## Real model adapter

`OpenAICompatibleAdapter` talks to Groq or any OpenAI-compatible chat
API with tool calling. The key is read only from the environment
(`MODEL_API_KEY` or `GROQ_API_KEY`; optional `MODEL_BASE_URL`,
`MODEL_NAME`) and is never printed or logged. The deterministic policy
adapter exists only so simulator behaviour can be tested without a
model; it is labelled test-only wherever its numbers appear and is
never presented as model evaluation. Token counts are reported only
when a real provider returns them, never estimated.

## Scenarios and the holdout seal

40 seeded scenarios: flagship gridlock, urgent arrival, offline robot,
low-battery start, larger fleet, plus generated layouts. 30 dev
scenarios live in `scenarios/dev/`. 10 holdout scenarios live in
`scenarios/holdout/`, sealed by the SHA-256 manifest in
`scenarios/holdout_manifest.json`; v2 was not tuned against them.

## Layout

- `aislegrid/sim.py` — grid simulator, A*, movement, verifier metrics
- `aislegrid/tools.py` — dispatcher tools with structured results
- `aislegrid/policies.py` — v1 baseline and v2 fix
- `aislegrid/agent.py` — agent loop and model adapters
- `aislegrid/tracing.py` — Sentry spans with local JSONL fallback
- `aislegrid/scenarios.py` — seeded scenario generation
- `scripts/` — generate scenarios, run evaluation, record demo
- `demo/` — animated replay (single static HTML file)
- `tests/` — unit tests

## Honest limits

- The numbers above come from the deterministic policy adapter running
  the v1/v2 logic directly. They measure simulator and policy
  behaviour, not a language model. Real-model runs, with real token and
  cost numbers from Sentry, are the next phase.
- The simulator is a grid with one-cell robots and tick movement. It
  models aisle contention, battery and order deadlines; it does not
  model acceleration, sensor noise or human traffic.
- v2 still leaves 14 of 158 dev orders undelivered, mostly where an
  offline robot physically blocks the only aisle. That is reported, not
  hidden.
- Sentry screenshots and dashboard numbers require a Sentry account;
  the local JSONL traces show the same span structure offline.

## Disclosure

Built with AI assistance, as the challenge rules allow. The design,
experiments and debugging are documented in the submission post; all
measurements are from real simulator runs and are reproducible with the
commands above.

## Holdout publication

Holdout files are included now that the single sealed run is done, so
the manifest hash can be verified against the files. Results:
`results/eval_holdout.json`.
