#!/usr/bin/env python3
"""Real-model AisleGrid eval on Groq, event-driven decisions.

The model is called at decision points only (new order, idle robot,
delivery, deadlock), not every tick. v1 gets full-map fleet state and
no aisle reservations; v2 gets compact state and reserve_aisle.
Usage tokens and latency come from the provider response.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
from dynamic_credentials import add_surrogate_to_request, read_json_response

from aislegrid.sim import Simulator
from aislegrid.tools import Tools
from aislegrid.tracing import Tracer

import os
MODEL = os.environ.get("AISLEGRID_MODEL", "openai/gpt-oss-120b")
MAX_DECISIONS = 25
ADVANCE_TICKS = 5


class RateLimitExhausted(Exception):
    """Daily request quota exhausted; abort the run cleanly instead of
    counting 429s as tool errors or retrying for hours on a trickle."""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise RuntimeError("redirect refused")


def call_model(messages: list, tools: list) -> tuple[dict, float]:
    payload = json.dumps({
        "model": MODEL, "messages": messages, "tools": tools,
        "tool_choice": "auto", "max_tokens": 1200,
        "reasoning_effort": "low", "temperature": 0,
    }).encode()
    last = None
    for attempt in range(3):
        request = urllib.request.Request(
            "https://api.groq.com/openai/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json",
                     "User-Agent": "aislegrid/0.1"},
            method="POST")
        add_surrogate_to_request(request, "custom.groq",
                                 allowed_hosts=["api.groq.com"])
        t0 = time.time()
        try:
            with urllib.request.build_opener(NoRedirect()).open(
                    request, timeout=120) as response:
                return read_json_response(response), time.time() - t0
        except Exception as exc:  # timeout through proxy is common
            last = exc
            detail = ""
            if hasattr(exc, "read"):
                try:
                    detail = exc.read().decode()[:300]
                except Exception:
                    pass
            if getattr(exc, "code", None) == 429 and "per day" in detail:
                raise RateLimitExhausted(detail) from exc
            if getattr(exc, "code", None) == 429:
                print("  rate limited, backing off 70s", flush=True)
                time.sleep(70)
            print(f"  model call attempt {attempt + 1} failed: "
                  f"{type(exc).__name__} {detail}", flush=True)
    raise last


SYSTEM = """You are the AisleGrid dispatcher for a warehouse robot fleet.
Goal: deliver every order before its deadline, avoid aisle gridlock.
At each decision point you receive orders and fleet state. Use tools:
- assign_robot(robot_id, order_id) sends a robot to pick up then deliver.
- hold_robot(robot_id, held) pauses or releases a robot.
- send_to_charger(robot_id) for low battery robots with no order.
{reserve_line}
Rules: assign ALL idle robots to pending orders in the same reply,
urgent first. Aisle cells are marked A in the grid / aisle_segments.
{protocol}
If robots are deadlocked or nose to nose, hold one robot, let the
other pass or finish, then release the held robot (held=false).
When an order status becomes picked, call assign_robot again with
the same robot and order to send it to the dropoff, reserving the
aisle for the return crossing first. A robot with an order and
path_len 0 is waiting for that call.
Be economical: plan each route once, then reserve and assign in
the next reply. Do not re-plan a route you already planned.
Reply with tool calls only. If nothing needs doing, reply DONE."""


def run(scenario: dict, policy: str, conversation_id: str) -> dict:
    sim = Simulator(scenario)
    tools = Tools(sim, policy)
    tracer = Tracer(
        local_path=ROOT / "traces" / f"model-{conversation_id}.jsonl",
        conversation_id=conversation_id)
    schemas = Tools.schemas()
    if policy == "v1":
        schemas = [s for s in schemas
                   if s["function"]["name"] != "reserve_aisle"]
        reserve_line = "You have no aisle reservation tool."
    else:
        reserve_line = ("- reserve_aisle(segment, robot_id, start_tick, "
                        "end_tick) books a narrow aisle window before "
                        "sending a robot through it.")
    protocol = (
        "Protocol: for each assignment whose route crosses an aisle, "
        "first call plan_route, then reserve_aisle for every aisle "
        "segment on that route with a window covering the crossing, "
        "then assign_robot, all in the same reply. If a reservation "
        "fails because another robot holds the segment, hold_robot "
        "the second robot instead of assigning it into the aisle."
        if policy == "v2" else
        "Never assign two robots into the same narrow aisle from "
        "opposite ends at once; hold one back with hold_robot until "
        "the other has crossed, then assign and release it.")
    system = SYSTEM.format(reserve_line=reserve_line, protocol=protocol)
    totals = {"input_tokens": 0, "output_tokens": 0, "model_calls": 0,
              "tool_calls": 0, "tool_errors": 0, "latency_s": 0.0}
    decisions = []
    with tracer.span("invoke_agent AisleGrid Dispatcher",
                     "gen_ai.invoke_agent",
                     {"gen_ai.operation.name": "invoke_agent",
                      "gen_ai.agent.name": "AisleGrid Dispatcher",
                      "aislegrid.policy": policy,
                      "aislegrid.scenario": scenario.get("name"),
                      "aislegrid.driver": "groq-model"}) as root:
        for decision in range(MAX_DECISIONS):
            if sim.all_delivered() or sim.tick >= sim.max_ticks:
                break
            sim.arrive_orders()
            sim.apply_events()
            orders_now = tools.get_orders()["orders"]
            fleet_now = tools.get_fleet_state()["robots"]
            actionable = bool(sim._deadlocked_pairs) or any(
                o["status"] == "pending" for o in orders_now) or any(
                o["status"] == "picked" and any(
                    r["id"] == o["assigned_robot"] and r["path_len"] == 0
                    for r in fleet_now) for o in orders_now)
            if not actionable:
                for _ in range(ADVANCE_TICKS):
                    if sim.all_delivered() or sim.tick >= sim.max_ticks:
                        break
                    sim.arrive_orders(); sim.apply_events(); sim.step()
                continue
            obs = {"orders": tools.get_orders(),
                   "fleet": tools.get_fleet_state(),
                   "deadlocked_pairs":
                   [sorted(p) for p in sim._deadlocked_pairs]}
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content":
                 f"Decision {decision + 1}, tick {sim.tick}. "
                 f"State:\n{json.dumps(obs)}"}]
            executed = []
            usage = {}
            latency = 0.0
            for round_no in range(5):
                try:
                    with tracer.span(f"chat {MODEL}", "gen_ai.chat",
                                 {"gen_ai.operation.name": "chat",
                                  "gen_ai.provider.name": "groq",
                                  "gen_ai.request.model": MODEL}) as span:
                        data, latency = call_model(messages, schemas)
                        usage = data.get("usage", {})
                        span["attributes"]["gen_ai.usage.input_tokens"] = \
                            usage.get("prompt_tokens")
                        span["attributes"]["gen_ai.usage.output_tokens"] = \
                            usage.get("completion_tokens")
                        span["attributes"]["aislegrid.latency_s"] = \
                            round(latency, 2)
                except RateLimitExhausted:
                    tracer.flush()
                    raise
                except Exception as exc:
                    totals["tool_errors"] += 1
                    totals["model_calls"] += 1
                    print(f"  broken tool call recovered: {exc}",
                          flush=True)
                    messages.append({"role": "user", "content":
                        "Your last tool call had invalid JSON arguments "
                        "and was rejected. Retry with valid JSON only, "
                        "integers without punctuation."})
                    time.sleep(10)
                    continue
                totals["model_calls"] += 1
                totals["input_tokens"] += usage.get("prompt_tokens", 0)
                totals["output_tokens"] += \
                    usage.get("completion_tokens", 0)
                totals["latency_s"] += latency
                message = data["choices"][0]["message"]
                calls = message.get("tool_calls") or []
                if not calls:
                    break
                messages.append({"role": "assistant",
                                 "content": message.get("content"),
                                 "tool_calls": calls})
                for call in calls:
                    name = call["function"]["name"]
                    try:
                        args = json.loads(
                            call["function"]["arguments"] or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    with tracer.span(f"execute_tool {name}",
                                     "gen_ai.execute_tool",
                                     {"gen_ai.operation.name":
                                      "execute_tool",
                                      "gen_ai.tool.name": name,
                                      "gen_ai.tool.call.arguments":
                                      json.dumps(args)}) as tspan:
                        result = tools.call(name, args)
                        tspan["attributes"]["gen_ai.tool.call.result"] = \
                            json.dumps(result)[:2000]
                        if "error" in result:
                            tspan["attributes"]["error"] = result["error"]
                    totals["tool_calls"] += 1
                    totals["tool_errors"] += int("error" in result)
                    executed.append({"tool": name, "args": args,
                                     "result": result})
                    messages.append({
                        "role": "tool",
                        "tool_call_id": call.get("id", name),
                        "content": json.dumps(result)[:3000]})
                time.sleep(20)  # pace under Groq free-tier TPM
            decisions.append({"tick": sim.tick, "calls": executed,
                              "usage": usage, "latency_s": round(latency, 2)})
            print(f"[{policy}] decision {decision + 1} tick {sim.tick} "
                  f"tools={[e['tool'] for e in executed]} "
                  f"tokens={usage.get('total_tokens')} "
                  f"latency={latency:.1f}s", flush=True)
            time.sleep(20)  # stay under Groq free-tier TPM
            for _ in range(ADVANCE_TICKS):
                if sim.all_delivered() or sim.tick >= sim.max_ticks:
                    break
                sim.arrive_orders()
                sim.apply_events()
                sim.step()
        root["attributes"]["gen_ai.usage.input_tokens"] = \
            totals["input_tokens"]
        root["attributes"]["gen_ai.usage.output_tokens"] = \
            totals["output_tokens"]
    tracer.flush()
    metrics = sim.metrics()
    return {"policy": policy, "scenario": scenario.get("name"),
            "conversation_id": conversation_id, "metrics": metrics,
            "totals": totals, "decisions": decisions,
            "backend": tracer.backend}


if __name__ == "__main__":
    scenario_name = sys.argv[1] if len(sys.argv) > 1 else "flagship-gridlock"
    policies = sys.argv[2].split(",") if len(sys.argv) > 2 else ["v2", "v1"]
    scenario = json.loads(
        (ROOT / "scenarios" / "dev" / f"{scenario_name}.json").read_text())
    results = []
    for policy in policies:
        try:
            result = run(scenario, policy,
                         f"model-{scenario_name}-{policy}-"
                         f"{time.strftime('%H%M%S')}")
        except RateLimitExhausted as exc:
            print(f"ABORTED {scenario_name} {policy}: daily Groq quota "
                  f"exhausted, no result file written. {exc}",
                  flush=True)
            sys.exit(2)
        results.append(result)
        m, t = result["metrics"], result["totals"]
        print(f"{policy}: delivered {m['delivered']}/{m['orders']} "
              f"deadlock_ticks={m['deadlock_ticks']} ticks={m['ticks']} "
              f"model_calls={t['model_calls']} "
              f"tokens={t['input_tokens']}+{t['output_tokens']} "
              f"tool_errors={t['tool_errors']} backend={result['backend']}",
              flush=True)
    out = ROOT / "results" / f"model_eval_{scenario_name}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"wrote {out}")
