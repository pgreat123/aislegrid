"""Callable dispatcher tools over the simulator.

Every tool returns a structured dict. Errors are values, not exceptions,
so a broken tool call shows up in the trace exactly as the agent saw it.
"""
from __future__ import annotations

import json

from .sim import Simulator, astar


class Tools:
    def __init__(self, sim: Simulator, policy: str):
        self.sim = sim
        self.policy = policy  # "v1" full-map state, "v2" compact state

    # -- reads -------------------------------------------------------------
    def get_orders(self) -> dict:
        orders = [o for o in self.sim.orders.values()
                  if o.status in ("pending", "assigned", "picked")]
        return {"tick": self.sim.tick, "orders": [
            {"id": o.id, "pickup": list(o.pickup),
             "dropoff": list(o.dropoff), "priority": o.priority,
             "deadline": o.deadline, "arrival_tick": o.arrival_tick,
             "status": o.status, "assigned_robot": o.assigned_robot}
            for o in orders]}

    def get_fleet_state(self) -> dict:
        sim = self.sim
        robots = [{"id": r.id, "pos": list(r.pos), "battery": r.battery,
                   "state": r.state, "order": r.order_id, "held": r.held,
                   "wait_ticks": r.wait_ticks, "path_len": len(r.path)}
                  for r in sim.robots.values()]
        if self.policy == "v1":
            # The honest baseline resends the whole warehouse every call.
            return {"tick": sim.tick, "version": sim.version,
                    "grid": sim.grid, "robots": robots,
                    "packing": [list(p) for p in sim.packing],
                    "chargers": [list(c) for c in sim.chargers],
                    "aisle_segments": {f"{x},{y}": s for (x, y), s
                                       in sim.aisle_segment.items()}}
        reservations = [{"segment": r.segment, "robot": r.robot_id,
                         "window": [r.start_tick, r.end_tick]}
                        for r in sim.reservations]
        return {"tick": sim.tick, "version": sim.version, "robots": robots,
                "reservations": reservations}

    def _blocked_cells(self) -> frozenset:
        return frozenset(r.pos for r in self.sim.robots.values()
                         if r.state in ("offline", "dead"))

    # -- actions -----------------------------------------------------------
    def plan_route(self, robot_id: str, goal: list) -> dict:
        robot = self.sim.robots.get(robot_id)
        if robot is None:
            return {"error": "unknown_robot", "robot": robot_id}
        if robot.state in ("offline", "dead"):
            return {"error": "robot_unavailable", "robot": robot_id,
                    "state": robot.state}
        path = astar(self.sim.grid, robot.pos, tuple(goal),
                     blocked=self._blocked_cells() - {robot.pos})
        if path is None:
            return {"error": "no_route", "robot": robot_id, "goal": goal}
        segments = sorted({self.sim.aisle_segment[p] for p in path
                           if p in self.sim.aisle_segment})
        return {"robot": robot_id, "goal": goal, "path": [list(p) for p in path],
                "length": len(path), "aisle_segments": segments}

    def reserve_aisle(self, segment: str, robot_id: str,
                      start_tick: int, end_tick: int) -> dict:
        ok, holder = self.sim.reserve(segment, robot_id, start_tick, end_tick)
        if not ok:
            return {"error": "aisle_reserved", "segment": segment,
                    "held_by": holder}
        return {"reserved": segment, "robot": robot_id,
                "window": [start_tick, end_tick]}

    def assign_robot(self, robot_id: str, order_id: str,
                     expected_version: int | None = None) -> dict:
        sim = self.sim
        robot, order = sim.robots.get(robot_id), sim.orders.get(order_id)
        if robot is None or order is None:
            return {"error": "unknown_robot_or_order"}
        if expected_version is not None and expected_version != sim.version:
            return {"error": "stale_state", "expected": expected_version,
                    "current": sim.version}
        if robot.state in ("offline", "dead"):
            return {"error": "robot_unavailable", "robot": robot_id,
                    "state": robot.state}
        if robot.order_id and robot.order_id != order_id and robot.state in ("to_pickup", "to_packing"):
            return {"error": "robot_busy", "robot": robot_id,
                    "current_order": robot.order_id}
        if order.status not in ("pending", "assigned", "picked"):
            return {"error": "order_not_assignable", "order": order_id,
                    "status": order.status}
        goal = order.pickup if order.status != "picked" else order.dropoff
        path = astar(sim.grid, robot.pos, goal,
                     blocked=self._blocked_cells() - {robot.pos})
        if path is None:
            return {"error": "no_route", "robot": robot_id}
        if order.assigned_robot and order.assigned_robot != robot_id:
            previous = sim.robots[order.assigned_robot]
            previous.order_id = None
            if previous.state not in ("offline", "dead"):
                previous.state = "idle"
                previous.path = []
        order.assigned_robot = robot_id
        order.status = "picked" if order.status == "picked" else "assigned"
        robot.order_id = order_id
        robot.path = path
        robot.held = False
        robot.state = "to_packing" if order.status == "picked" else "to_pickup"
        return {"assigned": order_id, "robot": robot_id, "goal": list(goal),
                "path_len": len(path)}

    def hold_robot(self, robot_id: str, held: bool = True) -> dict:
        robot = self.sim.robots.get(robot_id)
        if robot is None:
            return {"error": "unknown_robot", "robot": robot_id}
        robot.held = held
        return {"robot": robot_id, "held": held}

    def send_to_charger(self, robot_id: str) -> dict:
        sim = self.sim
        robot = sim.robots.get(robot_id)
        if robot is None:
            return {"error": "unknown_robot", "robot": robot_id}
        if robot.state in ("offline", "dead"):
            return {"error": "robot_unavailable", "robot": robot_id,
                    "state": robot.state}
        routes = [(len(p), p) for c in sim.chargers
                  if (p := astar(sim.grid, robot.pos, c,
                               blocked=self._blocked_cells()
                               - {robot.pos})) is not None]
        if not routes:
            return {"error": "no_route_to_charger", "robot": robot_id}
        _, path = min(routes)
        robot.path = path
        robot.held = False
        robot.state = "to_charger" if path else "charging"
        return {"robot": robot_id, "charger_path_len": len(path)}

    def reprioritise(self, order_id: str, priority: str = "urgent") -> dict:
        order = self.sim.orders.get(order_id)
        if order is None:
            return {"error": "unknown_order", "order": order_id}
        order.priority = priority
        return {"order": order_id, "priority": priority}

    def report_status(self, order_id: str) -> dict:
        order = self.sim.orders.get(order_id)
        if order is None:
            return {"error": "unknown_order", "order": order_id}
        return {"order": order_id, "status": order.status,
                "assigned_robot": order.assigned_robot,
                "deadline": order.deadline, "tick": self.sim.tick}

    # -- dispatch ----------------------------------------------------------
    def call(self, name: str, args: dict) -> dict:
        fn = getattr(self, name, None)
        if fn is None or name.startswith("_") or name in ("call", "schemas"):
            return {"error": "unknown_tool", "tool": name}
        try:
            return fn(**args)
        except TypeError as exc:
            return {"error": "bad_arguments", "tool": name,
                    "detail": str(exc)}

    @staticmethod
    def schemas() -> list[dict]:
        """OpenAI-compatible tool schemas for the model adapter."""
        def tool(name, description, properties, required):
            return {"type": "function", "function": {
                "name": name, "description": description,
                "parameters": {"type": "object", "properties": properties,
                               "required": required}}}
        text = {"type": "string"}
        integer = {"type": "integer"}
        point = {"type": "array", "items": integer, "minItems": 2,
                 "maxItems": 2}
        return [
            tool("get_orders", "Pending and active orders", {}, []),
            tool("get_fleet_state", "Robot positions, battery and state", {}, []),
            tool("plan_route", "A* route for a robot to a goal cell",
                 {"robot_id": text, "goal": point}, ["robot_id", "goal"]),
            tool("reserve_aisle", "Reserve a narrow aisle segment window",
                 {"segment": text, "robot_id": text,
                  "start_tick": integer, "end_tick": integer},
                 ["segment", "robot_id", "start_tick", "end_tick"]),
            tool("assign_robot", "Assign a robot to an order",
                 {"robot_id": text, "order_id": text,
                  "expected_version": integer},
                 ["robot_id", "order_id"]),
            tool("hold_robot", "Hold or release a robot's departure",
                 {"robot_id": text, "held": {"type": "boolean"}},
                 ["robot_id"]),
            tool("send_to_charger", "Send a robot to the nearest charger",
                 {"robot_id": text}, ["robot_id"]),
            tool("reprioritise", "Change an order's priority",
                 {"order_id": text, "priority": text}, ["order_id"]),
            tool("report_status", "Structured status for one order",
                 {"order_id": text}, ["order_id"]),
        ]


def result_size(result: dict) -> int:
    return len(json.dumps(result, separators=(",", ":")))
