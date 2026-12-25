import hashlib
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from aislegrid.agent import OpenAICompatibleAdapter, run_scenario  # noqa: E402
from aislegrid.scenarios import flagship  # noqa: E402
from aislegrid.sim import Simulator, astar  # noqa: E402
from aislegrid.tools import Tools  # noqa: E402
from aislegrid.tracing import Tracer  # noqa: E402


class TestAstar(unittest.TestCase):
    def test_shortest_path_around_shelves(self):
        grid = flagship()["grid"]
        path = astar(grid, (3, 3), (11, 3))
        self.assertEqual(len(path), 8)
        self.assertTrue(all(grid[y][x] == "A" for x, y in path[1:-1]))

    def test_no_route_through_wall(self):
        self.assertIsNone(astar(["###", "#.#", "###"], (1, 1), (0, 0)))

    def test_deterministic(self):
        grid = flagship()["grid"]
        self.assertEqual(astar(grid, (1, 1), (13, 5)),
                         astar(grid, (1, 1), (13, 5)))


class TestFlagship(unittest.TestCase):
    def test_v1_gridlocks(self):
        result = run_scenario(flagship(), "v1")
        self.assertEqual(result.metrics["delivered"], 0)
        self.assertGreaterEqual(result.metrics["deadlock_episodes"], 1)
        self.assertGreater(result.metrics["deadlock_ticks"], 20)

    def test_v2_completes(self):
        result = run_scenario(flagship(), "v2")
        self.assertEqual(result.metrics["delivered"], 2)
        self.assertEqual(result.metrics["deadlock_episodes"], 0)
        self.assertEqual(result.metrics["collision_events"], 0)


class TestTools(unittest.TestCase):
    def setUp(self):
        self.sim = Simulator(flagship())
        self.tools = Tools(self.sim, "v2")

    def test_reservation_conflict(self):
        first = self.tools.reserve_aisle("A1", "R1", 0, 10)
        self.assertIn("reserved", first)
        second = self.tools.reserve_aisle("A1", "R2", 2, 8)
        self.assertEqual(second["error"], "aisle_reserved")
        self.assertEqual(second["held_by"], "R1")

    def test_stale_state_rejected(self):
        self.sim.arrive_orders()
        result = self.tools.assign_robot("R1", "O2", expected_version=999)
        self.assertEqual(result["error"], "stale_state")

    def test_compact_fleet_state_smaller_than_full_map(self):
        full = Tools(Simulator(flagship()), "v1").get_fleet_state()
        compact = self.tools.get_fleet_state()
        self.assertIn("grid", full)
        self.assertNotIn("grid", compact)
        self.assertLess(len(json.dumps(compact)), len(json.dumps(full)))

    def test_unknown_tool_is_error_value(self):
        self.assertEqual(self.tools.call("nope", {})["error"],
                         "unknown_tool")


class TestPolicies(unittest.TestCase):
    def _scenario(self, name):
        return json.loads(
            (ROOT / "scenarios" / "dev" / f"{name}.json").read_text())

    def test_offline_reassignment_v2(self):
        result = run_scenario(self._scenario("offline-robot"), "v2")
        self.assertEqual(result.metrics["undelivered"], 0)
        self.assertGreaterEqual(result.metrics["broken_tool_events"], 1)

    def test_battery_gate_v2_beats_v1_low_battery(self):
        scenario = self._scenario("low-battery-start")
        v1 = run_scenario(scenario, "v1").metrics
        v2 = run_scenario(scenario, "v2").metrics
        self.assertGreater(v2["delivered"], v1["delivered"])

    def test_verifier_counts_deliveries(self):
        result = run_scenario(flagship(), "v2")
        m = result.metrics
        self.assertEqual(m["delivered"] + m["undelivered"], m["orders"])
        self.assertEqual(m["delivered_on_time"] + m["delivered_late"],
                         m["delivered"])


class TestTracingAndAdapter(unittest.TestCase):
    def test_local_jsonl_spans(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            tracer = Tracer(local_path=path, conversation_id="test-conv")
            run_scenario(flagship(), "v2", tracer=tracer)
            spans = [json.loads(line)
                     for line in path.read_text().splitlines()]
        ops = {s["op"] for s in spans}
        self.assertIn("gen_ai.invoke_agent", ops)
        self.assertIn("gen_ai.chat", ops)
        self.assertIn("gen_ai.execute_tool", ops)
        self.assertTrue(all(s["conversation_id"] == "test-conv"
                            for s in spans))

    def test_model_adapter_parses_tool_calls_and_usage(self):
        def fake_transport(payload):
            self.assertIn("tools", payload)
            return {"choices": [{"message": {"tool_calls": [
                {"function": {"name": "get_orders", "arguments": "{}"}}]}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 15}}
        adapter = OpenAICompatibleAdapter(flagship()["grid"],
                                          transport=fake_transport)
        turn = adapter.decide({"tick": 0}, Tools.schemas())
        self.assertEqual(turn.tool_calls[0]["name"], "get_orders")
        self.assertEqual(turn.input_tokens, 120)
        self.assertEqual(turn.output_tokens, 15)


class TestHoldoutSeal(unittest.TestCase):
    def test_manifest_matches_files(self):
        manifest = json.loads(
            (ROOT / "scenarios" / "holdout_manifest.json").read_text())
        self.assertEqual(len(manifest["files"]), 10)
        for name, digest in manifest["files"].items():
            text = (ROOT / "scenarios" / "holdout"
                    / f"{name}.json").read_text()
            self.assertEqual(hashlib.sha256(text.encode()).hexdigest(),
                             digest)
        combined = hashlib.sha256(
            "".join(manifest["files"][k]
                    for k in sorted(manifest["files"])).encode()).hexdigest()
        self.assertEqual(combined, manifest["combined"])

    def test_scenario_counts(self):
        self.assertEqual(
            len(list((ROOT / "scenarios" / "dev").glob("*.json"))), 30)
        self.assertEqual(
            len(list((ROOT / "scenarios" / "holdout").glob("*.json"))), 10)


if __name__ == "__main__":
    unittest.main()
