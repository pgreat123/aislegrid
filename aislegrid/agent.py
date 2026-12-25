"""Agent loop and model adapters.

The loop is model-agnostic: each epoch it reads orders and fleet state
through tools, asks the adapter for tool calls, executes them through
tools, then advances the simulator one tick. Every model call and tool
call is recorded and traced.

Adapters:
- DeterministicPolicyAdapter: TEST ONLY. Runs the v1/v2 policy logic
  directly so simulator behaviour can be tested without a model. Its
  numbers are never submission evaluation.
- OpenAICompatibleAdapter: real model over HTTP (Groq by default). The
  key is read only from the environment and never printed or logged.
"""
from __future__ import annotations

import copy
import json
import os
import statistics
import time
import urllib.request
from dataclasses import dataclass, field

from .policies import POLICIES
from .sim import Simulator
from .tools import Tools, result_size
from .tracing import Tracer


@dataclass
class ModelTurn:
    tool_calls: list[dict]
    model: str
    provider: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: float = 0.0


class DeterministicPolicyAdapter:
    """Test-only adapter. Clearly labelled wherever its numbers appear."""

    label = "deterministic-policy-test-only"

    def __init__(self, policy: str, grid: list[str]):
        self.policy = POLICIES[policy](grid)

    def decide(self, obs: dict, schemas: list[dict]) -> ModelTurn:
        started = time.perf_counter()
        calls = self.policy.decide(obs)
        return ModelTurn(
            tool_calls=calls, model=self.label, provider="local-test",
            latency_ms=(time.perf_counter() - started) * 1000)


class OpenAICompatibleAdapter:
    """Real model adapter for Groq / OpenAI-compatible chat APIs.

    Environment: MODEL_API_KEY or GROQ_API_KEY (required),
    MODEL_BASE_URL (default https://api.groq.com/openai/v1),
    MODEL_NAME (default openai/gpt-oss-120b).
    """

    def __init__(self, grid: list[str], transport=None):
        self.grid = grid
        self.base_url = os.environ.get(
            "MODEL_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
        self.model = os.environ.get("MODEL_NAME", "openai/gpt-oss-120b")
        self._key = os.environ.get("MODEL_API_KEY") \
            or os.environ.get("GROQ_API_KEY")
        self._transport = transport or self._http_transport

    def _http_transport(self, payload: dict) -> dict:
        if not self._key:
            raise RuntimeError(
                "Set MODEL_API_KEY or GROQ_API_KEY in the environment")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self._key}"},
            method="POST")
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read())

    def decide(self, obs: dict, schemas: list[dict]) -> ModelTurn:
        system = (
            "You dispatch warehouse robots. Grid (# shelf, A narrow aisle, "
            "P packing, C charger):\n" + "\n".join(self.grid) +
            "\nAssign idle robots to pending orders, reserve narrow aisles "
            "before entering them, send low-battery robots to chargers, "
            "and reassign orders whose robot is offline. Reply only with "
            "tool calls.")
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(obs)},
            ],
            "tools": schemas,
            "tool_choice": "auto",
        }
        started = time.perf_counter()
        response = self._transport(payload)
        latency = (time.perf_counter() - started) * 1000
        message = response["choices"][0]["message"]
        calls = []
        for tc in message.get("tool_calls") or []:
            fn = tc["function"]
            args = fn.get("arguments") or "{}"
            calls.append({"name": fn["name"],
                          "args": json.loads(args)
                          if isinstance(args, str) else args})
        usage = response.get("usage") or {}
        return ModelTurn(
            tool_calls=calls, model=self.model, provider="openai-compatible",
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
            latency_ms=latency)


@dataclass
class RunResult:
    metrics: dict
    frames: list[dict] = field(default_factory=list)
    grid: list[str] = field(default_factory=list)


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1,
                max(0, round(pct / 100 * len(ordered)) - 1))
    return round(ordered[index], 3)


def run_scenario(scenario: dict, policy: str, adapter=None,
                 tracer: Tracer | None = None,
                 record_frames: bool = False) -> RunResult:
    sim = Simulator(copy.deepcopy(scenario))
    tools = Tools(sim, policy)
    adapter = adapter or DeterministicPolicyAdapter(policy, sim.grid)
    tracer = tracer or Tracer(
        conversation_id=f"{scenario['name']}-{policy}")
    schemas = Tools.schemas()
    counts = {"model_calls": 0, "tool_calls": 0, "tool_errors": 0,
              "input_tokens": 0, "output_tokens": 0, "tokens_known": False}
    latencies: list[float] = []
    frames: list[dict] = [sim.frame()] if record_frames else []
    stale_obs: dict | None = None

    def execute(name: str, args: dict) -> dict:
        counts["tool_calls"] += 1
        with tracer.span(f"execute_tool {name}", "gen_ai.execute_tool", {
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": name,
                "gen_ai.tool.call.arguments": json.dumps(args)[:500],
        }) as span:
            result = tools.call(name, args)
            span["attributes"]["tool.result_size_bytes"] = \
                result_size(result)
            if "error" in result:
                counts["tool_errors"] += 1
                span["attributes"]["error"] = result["error"]
            return result

    with tracer.span("invoke_agent AisleGrid Dispatcher",
                     "gen_ai.invoke_agent", {
                         "gen_ai.operation.name": "invoke_agent",
                         "gen_ai.agent.name": "AisleGrid Dispatcher",
                         "aislegrid.policy": policy,
                         "aislegrid.scenario": scenario["name"],
                     }):
        while sim.tick < sim.max_ticks and not sim.all_delivered():
            sim.arrive_orders()
            sim.apply_events()
            orders = execute("get_orders", {})
            fleet = execute("get_fleet_state", {})
            obs = {"tick": sim.tick, "policy": policy,
                   "orders": orders, "fleet": fleet}
            # v1 plans from last epoch's snapshot; v2 uses fresh state.
            decision_obs = stale_obs if (policy == "v1"
                                         and stale_obs) else obs
            stale_obs = obs
            with tracer.span(f"chat {adapter.__class__.__name__}",
                             "gen_ai.chat", {
                                 "gen_ai.operation.name": "chat",
                                 "aislegrid.tick": sim.tick,
                             }) as span:
                turn = adapter.decide(decision_obs, schemas)
                span["name"] = f"chat {turn.model}"
                span["attributes"].update({
                    "gen_ai.request.model": turn.model,
                    "gen_ai.provider.name": turn.provider,
                    "gen_ai.usage.input_tokens": turn.input_tokens,
                    "gen_ai.usage.output_tokens": turn.output_tokens,
                })
            counts["model_calls"] += 1
            latencies.append(turn.latency_ms)
            if turn.input_tokens is not None:
                counts["tokens_known"] = True
                counts["input_tokens"] += turn.input_tokens
                counts["output_tokens"] += turn.output_tokens or 0
            for call in turn.tool_calls:
                execute(call["name"], call.get("args") or {})
            sim.step()
            if record_frames:
                frames.append(sim.frame())

    metrics = sim.metrics()
    metrics.update({
        "policy": policy,
        "adapter": getattr(adapter, "label", adapter.__class__.__name__),
        "model_calls": counts["model_calls"],
        "tool_calls": counts["tool_calls"],
        "tool_errors": counts["tool_errors"],
        "input_tokens": counts["input_tokens"]
        if counts["tokens_known"] else None,
        "output_tokens": counts["output_tokens"]
        if counts["tokens_known"] else None,
        "dispatch_latency_p50_ms": _percentile(latencies, 50),
        "dispatch_latency_p95_ms": _percentile(latencies, 95),
        "trace_backend": tracer.backend,
        "conversation_id": tracer.conversation_id,
    })
    tracer.flush()
    return RunResult(metrics=metrics, frames=frames, grid=sim.grid)
