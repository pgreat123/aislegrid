"""Deterministic grid warehouse simulator and independent verifier.

The simulator owns ground truth: robot positions, battery, order state and
every metric reported by the evaluation. Dispatchers only propose tool
calls; this module decides what actually happened.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Optional

Pos = tuple[int, int]
WALL = "#"
AISLE = "A"
PACKING = "P"
CHARGER = "C"


def astar(grid: list[str], start: Pos, goal: Pos,
          blocked: frozenset[Pos] = frozenset()) -> Optional[list[Pos]]:
    """Shortest 4-connected path from start to goal, excluding start.

    Deterministic: neighbours are expanded in a fixed order and heap ties
    break on insertion order, so the same inputs always give the same path.
    """
    height, width = len(grid), len(grid[0])

    def walkable(p: Pos) -> bool:
        x, y = p
        return (0 <= x < width and 0 <= y < height
                and grid[y][x] != WALL and p not in blocked)

    if not walkable(goal):
        return None
    if start == goal:
        return []
    open_heap: list[tuple[int, int, Pos]] = []
    counter = 0
    heapq.heappush(open_heap, (0, counter, start))
    came_from: dict[Pos, Optional[Pos]] = {start: None}
    cost: dict[Pos, int] = {start: 0}
    while open_heap:
        _, _, current = heapq.heappop(open_heap)
        if current == goal:
            path = []
            node: Optional[Pos] = current
            while node is not None and node != start:
                path.append(node)
                node = came_from[node]
            return list(reversed(path))
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nxt = (current[0] + dx, current[1] + dy)
            if not walkable(nxt):
                continue
            new_cost = cost[current] + 1
            if nxt not in cost or new_cost < cost[nxt]:
                cost[nxt] = new_cost
                came_from[nxt] = current
                counter += 1
                heuristic = abs(nxt[0] - goal[0]) + abs(nxt[1] - goal[1])
                heapq.heappush(open_heap, (new_cost + heuristic, counter, nxt))
    return None


@dataclass
class Robot:
    id: str
    pos: Pos
    battery: int = 100
    state: str = "idle"  # idle|to_pickup|to_packing|to_charger|charging|offline|dead
    path: list[Pos] = field(default_factory=list)
    order_id: Optional[str] = None
    distance: int = 0
    idle_ticks: int = 0
    wait_ticks: int = 0
    held: bool = False  # dispatcher is holding departure (e.g. aisle reserved)


@dataclass
class Order:
    id: str
    pickup: Pos
    dropoff: Pos
    arrival_tick: int = 0
    deadline: int = 999
    priority: str = "normal"  # normal|urgent
    status: str = "scheduled"  # scheduled|pending|assigned|picked|delivered
    assigned_robot: Optional[str] = None
    delivered_tick: Optional[int] = None


@dataclass
class Reservation:
    segment: str
    robot_id: str
    start_tick: int
    end_tick: int  # estimated, extended while the robot is inside


class Simulator:
    def __init__(self, scenario: dict):
        self.name = scenario["name"]
        self.seed = scenario.get("seed")
        self.grid: list[str] = scenario["grid"]
        self.max_ticks: int = scenario.get("max_ticks", 200)
        self.tick = 0
        self.version = 0  # state version, bumped on every mutation/tick
        self.robots: dict[str, Robot] = {
            r["id"]: Robot(r["id"], tuple(r["pos"]), r.get("battery", 100))
            for r in scenario["robots"]
        }
        self.orders: dict[str, Order] = {
            o["id"]: Order(
                o["id"], tuple(o["pickup"]), tuple(o["dropoff"]),
                o.get("arrival_tick", 0), o.get("deadline", 999),
                o.get("priority", "normal"),
            )
            for o in scenario["orders"]
        }
        self.events: list[dict] = scenario.get("events", [])
        self.reservations: list[Reservation] = []
        self.packing = self._cells(PACKING)
        self.chargers = self._cells(CHARGER)
        self.aisle_segment = self._aisle_segments()
        # Verifier counters, written only here.
        self.collision_events = 0
        self.deadlock_episodes = 0
        self.deadlock_ticks = 0
        self._deadlocked_pairs: set[frozenset[str]] = set()
        self.broken_tool_events = 0

    def _cells(self, char: str) -> list[Pos]:
        return [(x, y) for y, row in enumerate(self.grid)
                for x, c in enumerate(row) if c == char]

    def _aisle_segments(self) -> dict[Pos, str]:
        """Connected components of narrow-aisle cells, named A1, A2, ..."""
        segments: dict[Pos, str] = {}
        count = 0
        for cell in self._cells(AISLE):
            if cell in segments:
                continue
            count += 1
            name = f"A{count}"
            stack = [cell]
            while stack:
                cur = stack.pop()
                if cur in segments:
                    continue
                segments[cur] = name
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nxt = (cur[0] + dx, cur[1] + dy)
                    if (0 <= nxt[1] < len(self.grid)
                            and 0 <= nxt[0] < len(self.grid[0])
                            and self.grid[nxt[1]][nxt[0]] == AISLE):
                        stack.append(nxt)
        return segments

    # -- state helpers -----------------------------------------------------
    def robot_at(self, pos: Pos) -> Optional[Robot]:
        for robot in self.robots.values():
            if robot.pos == pos:
                return robot
        return None

    def arrive_orders(self) -> list[Order]:
        arrived = []
        for order in self.orders.values():
            if order.status == "scheduled" and order.arrival_tick <= self.tick:
                order.status = "pending"
                arrived.append(order)
        return arrived

    def apply_events(self) -> list[dict]:
        fired = []
        for event in self.events:
            if event["tick"] == self.tick and not event.get("_fired"):
                event["_fired"] = True
                if event["type"] == "robot_offline":
                    robot = self.robots[event["robot"]]
                    robot.state = "offline"
                    robot.path = []
                    self.broken_tool_events += 1
                fired.append(event)
        return fired

    def all_delivered(self) -> bool:
        return all(o.status == "delivered" for o in self.orders.values())

    # -- reservations ------------------------------------------------------
    def reserve(self, segment: str, robot_id: str,
                start: int, end: int) -> tuple[bool, Optional[str]]:
        for res in self.reservations:
            if (res.segment == segment and res.robot_id != robot_id
                    and start <= res.end_tick and res.start_tick <= end):
                return False, res.robot_id
        self.reservations = [r for r in self.reservations
                             if not (r.segment == segment
                                     and r.robot_id == robot_id)]
        self.reservations.append(Reservation(segment, robot_id, start, end))
        return True, None

    def _release_reservations(self) -> None:
        kept = []
        for res in self.reservations:
            robot = self.robots[res.robot_id]
            inside = self.aisle_segment.get(robot.pos) == res.segment
            if inside:
                res.end_tick = max(res.end_tick, self.tick + 1)
                kept.append(res)
            elif robot.path and any(
                    self.aisle_segment.get(p) == res.segment
                    for p in robot.path):
                res.end_tick = max(res.end_tick, self.tick + len(robot.path))
                kept.append(res)  # still approaching its reserved aisle
        self.reservations = kept

    # -- movement ----------------------------------------------------------
    def step(self) -> dict:
        """Advance one tick with simultaneous movement."""
        self.tick += 1
        self.version += 1
        intended: dict[str, Pos] = {}
        for robot in self.robots.values():
            if robot.state in ("offline", "dead", "charging") or robot.held:
                continue
            if robot.path:
                intended[robot.id] = robot.path[0]

        # Idle or held robots yield: step aside so an active robot can
        # pass or reach its station. Active robots never yield here.
        for rid, target in list(intended.items()):
            occupant = self.robot_at(target)
            if occupant is None or occupant.id == rid:
                continue
            if occupant.state != "idle" and not occupant.held:
                continue
            if occupant.state in ("offline", "dead", "charging"):
                continue
            candidates = [(occupant.pos[0] + dx, occupant.pos[1] + dy)
                          for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0))]
            candidates.sort(key=lambda c: c in self.aisle_segment)
            for aside in candidates:
                if aside == self.robots[rid].pos:
                    continue
                if not (0 <= aside[1] < len(self.grid)
                        and 0 <= aside[0] < len(self.grid[0])):
                    continue
                if self.grid[aside[1]][aside[0]] == WALL:
                    continue
                if aside in self.aisle_segment:
                    continue
                if self.robot_at(aside) is not None:
                    continue
                if aside in intended.values():
                    continue
                occupant.pos = aside
                occupant.distance += 1
                occupant.battery = max(0, occupant.battery - 1)
                break

        # Same-cell conflicts: one robot proceeds, the rest wait. The
        # exception is a head-on contest for the middle cell of a narrow
        # aisle, where neither can proceed: that is the gridlock.
        targets: dict[Pos, list[str]] = {}
        for rid, target in intended.items():
            targets.setdefault(target, []).append(rid)
        blocked: set[str] = set()
        for target, rids in targets.items():
            if len(rids) > 1:
                self.collision_events += 1
                head_on = len(rids) == 2 and target in self.aisle_segment and (
                    abs(self.robots[rids[0]].pos[0]
                        - self.robots[rids[1]].pos[0])
                    + abs(self.robots[rids[0]].pos[1]
                          - self.robots[rids[1]].pos[1]) == 2)
                if head_on:
                    blocked.update(rids)
                else:
                    blocked.update(sorted(rids)[1:])

        # Head-on swaps inside one narrow aisle are the gridlock: each
        # robot wants the other's cell and neither can step aside.
        # Outside an aisle, one robot yields sideways instead.
        swap_pairs: set[frozenset[str]] = set()
        seen_swaps: set[frozenset[str]] = set()
        for rid, target in list(intended.items()):
            other = self.robot_at(target)
            if not other or intended.get(other.id) != self.robots[rid].pos:
                continue
            pair = frozenset((rid, other.id))
            if pair in seen_swaps:
                continue
            seen_swaps.add(pair)
            seg_a = self.aisle_segment.get(self.robots[rid].pos)
            seg_b = self.aisle_segment.get(other.pos)
            if seg_a is not None and seg_a == seg_b:
                swap_pairs.add(pair)
                blocked.add(rid)
                blocked.add(other.id)
                continue
            yielder = other if seg_a is not None else self.robots[rid]
            if seg_a is None and seg_b is None:
                yielder = max((self.robots[rid], other), key=lambda r: r.id)
            for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                aside = (yielder.pos[0] + dx, yielder.pos[1] + dy)
                if not (0 <= aside[1] < len(self.grid)
                        and 0 <= aside[0] < len(self.grid[0])):
                    continue
                if self.grid[aside[1]][aside[0]] == WALL:
                    continue
                if aside in self.aisle_segment:
                    continue
                if self.robot_at(aside) is not None:
                    continue
                if aside in intended.values():
                    continue
                yielder.pos = aside
                yielder.distance += 1
                yielder.battery = max(0, yielder.battery - 1)
                intended.pop(yielder.id, None)
                break
            else:
                swap_pairs.add(pair)
                blocked.add(rid)
                blocked.add(other.id)
        # Head-on over one contested cell is the same gridlock: both
        # robots intend the same next cell from opposite sides.
        for target, rids in targets.items():
            if len(rids) == 2:
                a, b = (self.robots[r] for r in rids)
                if abs(a.pos[0] - b.pos[0]) + abs(a.pos[1] - b.pos[1]) == 2:
                    swap_pairs.add(frozenset(rids))
        for pair in swap_pairs:
            if pair not in self._deadlocked_pairs:
                self.deadlock_episodes += 1
        if swap_pairs:
            self.deadlock_ticks += 1
        self._deadlocked_pairs = swap_pairs

        # A robot may move if its target is empty, or vacated by a robot
        # that is itself moving (chains), but never into a blocked robot.
        moving: set[str] = set()
        changed = True
        while changed:
            changed = False
            for rid, target in intended.items():
                if rid in blocked or rid in moving:
                    continue
                occupant = self.robot_at(target)
                if occupant is None or occupant.id in moving:
                    moving.add(rid)
                    changed = True
        for rid in intended:
            if rid not in moving:
                blocked.add(rid)

        for rid in moving:
            robot = self.robots[rid]
            robot.pos = robot.path.pop(0)
            robot.distance += 1
            robot.battery = max(0, robot.battery - 1)
            if robot.battery == 0 and robot.state not in ("charging",):
                robot.state = "dead"
                robot.path = []

        for robot in self.robots.values():
            if robot.id in blocked and robot.state not in ("offline", "dead"):
                robot.wait_ticks += 1
            if robot.state == "idle":
                robot.idle_ticks += 1
            if robot.state == "charging":
                robot.battery = min(100, robot.battery + 10)
                if robot.battery >= 100:
                    robot.state = "idle"
            elif robot.state == "to_charger" and robot.pos in self.chargers \
                    and not robot.path:
                robot.state = "charging"

        self._update_orders()
        self._release_reservations()
        return {"tick": self.tick, "moved": sorted(moving),
                "blocked": sorted(blocked),
                "deadlocked": [sorted(p) for p in swap_pairs]}

    def _update_orders(self) -> None:
        for order in self.orders.values():
            if order.assigned_robot is None:
                continue
            robot = self.robots[order.assigned_robot]
            if order.status == "assigned" and robot.pos == order.pickup \
                    and not robot.path:
                order.status = "picked"
                robot.state = "to_packing"
            elif order.status == "picked" and robot.pos == order.dropoff \
                    and not robot.path:
                order.status = "delivered"
                order.delivered_tick = self.tick
                robot.state = "idle"
                robot.order_id = None
                order.assigned_robot = None

    # -- verifier ----------------------------------------------------------
    def metrics(self) -> dict:
        delivered = [o for o in self.orders.values()
                     if o.status == "delivered"]
        on_time = [o for o in delivered
                   if (o.delivered_tick or 0) <= o.deadline]
        return {
            "scenario": self.name,
            "ticks": self.tick,
            "orders": len(self.orders),
            "delivered": len(delivered),
            "delivered_on_time": len(on_time),
            "delivered_late": len(delivered) - len(on_time),
            "undelivered": len(self.orders) - len(delivered),
            "deadlock_episodes": self.deadlock_episodes,
            "deadlock_ticks": self.deadlock_ticks,
            "collision_events": self.collision_events,
            "distance": sum(r.distance for r in self.robots.values()),
            "idle_ticks": sum(r.idle_ticks for r in self.robots.values()),
            "wait_ticks": sum(r.wait_ticks for r in self.robots.values()),
            "broken_tool_events": self.broken_tool_events,
        }

    def frame(self) -> dict:
        return {
            "tick": self.tick,
            "robots": [{"id": r.id, "pos": list(r.pos),
                        "battery": r.battery, "state": r.state,
                        "order": r.order_id, "held": r.held}
                       for r in self.robots.values()],
            "orders": [{"id": o.id, "status": o.status,
                        "priority": o.priority,
                        "pickup": list(o.pickup),
                        "dropoff": list(o.dropoff)}
                       for o in self.orders.values()],
            "deadlocked": [sorted(p) for p in self._deadlocked_pairs],
            "delivered": sum(1 for o in self.orders.values()
                             if o.status == "delivered"),
        }
