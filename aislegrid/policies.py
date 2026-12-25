"""The two dispatcher policies behind one interface.

v1 is the honest baseline: independent planning, no aisle reservations,
battery checked late, urgent orders queue normally, blind retries on an
offline robot, and decisions made from a stale snapshot (the agent loop
feeds it last epoch's reads).

v2 is the trace-driven fix: aisle reservations with time windows, a
battery gate, priority/deadline ordering, offline reassignment, compact
fleet state and a fresh-state version check on every assignment.

Both return tool calls; neither touches the simulator directly.
"""
from __future__ import annotations

from .sim import AISLE, astar

Call = dict  # {"name": str, "args": dict}


def _call(name: str, **args) -> Call:
    return {"name": name, "args": args}


class _Base:
    def __init__(self, grid: list[str]):
        self.grid = grid
        self.chargers = [(x, y) for y, row in enumerate(grid)
                         for x, c in enumerate(row) if c == "C"]
        self.aisle_cells = {(x, y) for y, row in enumerate(grid)
                            for x, c in enumerate(row) if c == AISLE}

    blocked: frozenset = frozenset()

    def route_len(self, start, goal) -> int | None:
        path = astar(self.grid, tuple(start), tuple(goal),
                     blocked=self.blocked - {tuple(start)})
        return None if path is None else len(path)

    def route(self, start, goal):
        return astar(self.grid, tuple(start), tuple(goal),
                     blocked=self.blocked - {tuple(start)})


class V1Policy(_Base):
    """Baseline dispatcher. Every flaw here is deliberate and documented."""

    def decide(self, obs: dict) -> list[Call]:
        calls: list[Call] = []
        robots = {r["id"]: r for r in obs["fleet"]["robots"]}
        orders = sorted(obs["orders"]["orders"],
                        key=lambda o: (o["arrival_tick"], o["id"]))
        used: set[str] = set()
        for order in orders:
            goal = order["dropoff"] if order["status"] == "picked" \
                else order["pickup"]
            if order["status"] in ("assigned", "picked"):
                robot = robots.get(order["assigned_robot"])
                if robot is None:
                    continue
                used.add(robot["id"])
                # Repeated replans while blocked, and blind retries when
                # the robot is offline: the trace shows both.
                calls.append(_call("plan_route", robot_id=robot["id"],
                                   goal=goal))
                if robot["state"] in ("offline", "dead") \
                        or robot["path_len"] == 0:
                    calls.append(_call("assign_robot",
                                       robot_id=robot["id"],
                                       order_id=order["id"]))
                continue
            # Pending: nearest idle robot, battery ignored, FIFO queue.
            idle = [r for r in robots.values()
                    if r["state"] == "idle" and r["id"] not in used]
            if not idle:
                continue
            robot = min(idle, key=lambda r: abs(r["pos"][0] - goal[0])
                        + abs(r["pos"][1] - goal[1]))
            used.add(robot["id"])
            calls.append(_call("plan_route", robot_id=robot["id"], goal=goal))
            calls.append(_call("assign_robot", robot_id=robot["id"],
                               order_id=order["id"]))
        for robot in robots.values():
            if robot["state"] == "idle" and robot["id"] not in used \
                    and robot["battery"] <= 5:
                calls.append(_call("send_to_charger", robot_id=robot["id"]))
        return calls


class V2Policy(_Base):
    BATTERY_MARGIN = 10
    CHARGE_BELOW = 35

    def _segments_on(self, path) -> list[tuple[str, int, int]]:
        """(segment placeholder, first index, last index) per aisle run.

        Segment names come from the reservation table in the observation;
        here we only need contiguous aisle runs and their timing. The
        caller maps runs to segment names via the fleet reservations and
        the grid, using the same connected-component naming as the sim.
        """
        runs = []
        start = None
        for i, cell in enumerate(path):
            if cell in self.aisle_cells and start is None:
                start = i
            if cell not in self.aisle_cells and start is not None:
                runs.append((start, i - 1))
                start = None
        if start is not None:
            runs.append((start, len(path) - 1))
        return runs

    def _segment_names(self) -> dict[tuple[int, int], str]:
        names: dict[tuple[int, int], str] = {}
        count = 0
        for y, row in enumerate(self.grid):
            for x, c in enumerate(row):
                if c != AISLE or (x, y) in names:
                    continue
                count += 1
                stack = [(x, y)]
                while stack:
                    cur = stack.pop()
                    if cur in names:
                        continue
                    names[cur] = f"A{count}"
                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nxt = (cur[0] + dx, cur[1] + dy)
                        if nxt in self.aisle_cells:
                            stack.append(nxt)
        return names

    def _battery_ok(self, robot: dict, order: dict) -> bool:
        legs = [self.route_len(robot["pos"], order["pickup"]),
                self.route_len(order["pickup"], order["dropoff"])]
        charger_routes = [n for c in self.chargers
                          if (n := self.route_len(order["dropoff"], c))
                          is not None]
        charger = min(charger_routes, default=None)
        if None in legs or charger is None:
            return False
        return robot["battery"] >= sum(legs) + charger + self.BATTERY_MARGIN

    def decide(self, obs: dict) -> list[Call]:
        calls: list[Call] = []
        tick = obs["tick"]
        version = obs["fleet"]["version"]
        robots = {r["id"]: r for r in obs["fleet"]["robots"]}
        self.blocked = frozenset(
            tuple(r["pos"]) for r in robots.values()
            if r["state"] in ("offline", "dead"))
        reservations = obs["fleet"].get("reservations", [])
        segment_names = self._segment_names()
        orders = sorted(
            obs["orders"]["orders"],
            key=lambda o: (0 if o["priority"] == "urgent" else 1,
                           o["deadline"], o["arrival_tick"], o["id"]))
        used: set[str] = set()
        local_reservations: list[dict] = []

        def aisle_blocked(robot: dict, goal) -> tuple[bool, list[Call]]:
            """Reservation calls needed, or blocked=True if another robot
            holds an aisle segment on this route."""
            path = self.route(robot["pos"], goal)
            if path is None:
                return True, []
            needed: list[Call] = []
            for first, last in self._segments_on(path):
                segment = segment_names[path[first]]
                holder = next((r for r in reservations + local_reservations
                               if r["segment"] == segment
                               and r["robot"] != robot["id"]), None)
                if holder is not None:
                    return True, []
                needed.append(_call(
                    "reserve_aisle", segment=segment, robot_id=robot["id"],
                    start_tick=tick + first, end_tick=tick + last + 2))
                local_reservations.append(
                    {"segment": segment, "robot": robot["id"]})
            return False, needed

        for order in orders:
            goal = order["dropoff"] if order["status"] == "picked" \
                else order["pickup"]
            robot = robots.get(order["assigned_robot"] or "")
            if order["status"] in ("assigned", "picked") and robot \
                    and robot["state"] not in ("offline", "dead"):
                used.add(robot["id"])
                if robot["path_len"] == 0:
                    blocked, reserve_calls = aisle_blocked(robot, goal)
                    if blocked:
                        if not robot.get("held"):
                            calls.append(_call("hold_robot",
                                               robot_id=robot["id"],
                                               held=True))
                        continue
                    calls.extend(reserve_calls)
                    calls.append(_call("assign_robot", robot_id=robot["id"],
                                       order_id=order["id"],
                                       expected_version=version))
                continue
            # Pending, or assigned to an offline/dead robot: (re)assign.
            candidates = [r for r in robots.values()
                          if r["state"] == "idle" and r["id"] not in used
                          and self._battery_ok(r, order)]
            if not candidates:
                continue
            robot = min(candidates,
                        key=lambda r: self.route_len(r["pos"], goal) or 999)
            blocked, reserve_calls = aisle_blocked(robot, goal)
            if blocked:
                continue  # wait for the aisle; try again next epoch
            used.add(robot["id"])
            calls.extend(reserve_calls)
            calls.append(_call("assign_robot", robot_id=robot["id"],
                               order_id=order["id"],
                               expected_version=version))

        for robot in robots.values():
            if robot["state"] == "idle" and robot["id"] not in used \
                    and robot["battery"] < self.CHARGE_BELOW:
                charger = min(self.chargers,
                              key=lambda c: self.route_len(robot["pos"], c)
                              or 999)
                blocked, reserve_calls = aisle_blocked(robot, list(charger))
                if blocked:
                    continue
                calls.extend(reserve_calls)
                calls.append(_call("send_to_charger", robot_id=robot["id"]))
        return calls


POLICIES = {"v1": V1Policy, "v2": V2Policy}
