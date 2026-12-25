"""Seeded scenario generation: 30 dev, 10 holdout.

Holdout scenarios are generated from the same distribution, written to a
separate directory, and sealed with a SHA-256 manifest. Nothing in the
v2 policy was tuned against them.
"""
from __future__ import annotations

import random


def build_grid(width: int, height: int, wall_blocks: list[tuple[int, int]],
               aisle_rows: list[int]) -> list[str]:
    rows = []
    for y in range(height):
        row = []
        for x in range(width):
            if x in (0, width - 1) or y in (0, height - 1):
                row.append("#")
            elif any(a <= x <= b for a, b in wall_blocks):
                row.append("A" if y in aisle_rows else "#")
            else:
                row.append(".")
        rows.append(row)
    rows[1][1] = "P"
    rows[1][width - 2] = "P"
    rows[height - 2][1] = "C"
    rows[height - 2][width - 2] = "C"
    return ["".join(r) for r in rows]


LAYOUTS = {
    "flagship": build_grid(15, 7, [(4, 10)], [3]),
    "wide": build_grid(19, 9, [(6, 12)], [4]),
    "twin": build_grid(21, 9, [(5, 7), (13, 15)], [2, 6]),
    "large": build_grid(25, 11, [(6, 8), (16, 18)], [3, 7]),
}


def flagship() -> dict:
    return {
        "name": "flagship-gridlock", "seed": 1,
        "grid": LAYOUTS["flagship"], "max_ticks": 80,
        "robots": [{"id": "R1", "pos": [3, 3], "battery": 100},
                   {"id": "R2", "pos": [11, 3], "battery": 100}],
        "orders": [
            {"id": "O1", "pickup": [12, 2], "dropoff": [1, 1],
             "arrival_tick": 0, "deadline": 60, "priority": "normal"},
            {"id": "O2", "pickup": [2, 2], "dropoff": [13, 1],
             "arrival_tick": 0, "deadline": 60, "priority": "normal"},
        ],
        "events": [],
    }


def _floor_cells(grid: list[str]) -> list[tuple[int, int]]:
    return [(x, y) for y, row in enumerate(grid)
            for x, c in enumerate(row) if c == "."]


def _generated(name: str, seed: int, layout: str, n_robots: int,
               n_orders: int, battery=(70, 100), offline=False,
               urgent_share=0.2, max_ticks=220) -> dict:
    rng = random.Random(seed)
    grid = LAYOUTS[layout]
    floors = _floor_cells(grid)
    starts = rng.sample(floors, n_robots)
    packing = [(1, 1), (len(grid[0]) - 2, 1)]
    orders = []
    for i in range(n_orders):
        arrival = rng.choice([0, 0, 0, 5, 10, 15])
        orders.append({
            "id": f"O{i + 1}",
            "pickup": list(rng.choice(floors)),
            "dropoff": list(rng.choice(packing)),
            "arrival_tick": arrival,
            "deadline": arrival + rng.randint(70, 140),
            "priority": "urgent" if rng.random() < urgent_share else "normal",
        })
    events = ([{"tick": 4, "type": "robot_offline", "robot": "R1"}]
              if offline else [])
    return {
        "name": name, "seed": seed, "grid": grid, "max_ticks": max_ticks,
        "robots": [{"id": f"R{i + 1}", "pos": list(pos),
                    "battery": rng.randint(*battery)}
                   for i, pos in enumerate(starts)],
        "orders": orders, "events": events,
    }


def handcrafted() -> list[dict]:
    urgent = flagship()
    urgent["name"] = "urgent-arrival"
    urgent["orders"] = urgent["orders"] + [{
        "id": "O3", "pickup": [2, 4], "dropoff": [1, 1],
        "arrival_tick": 6, "deadline": 30, "priority": "urgent"}]
    offline = _generated("offline-robot", 42, "wide", 3, 4, offline=True)
    low_battery = _generated("low-battery-start", 43, "wide", 3, 4,
                             battery=(15, 30))
    larger = _generated("larger-fleet", 44, "large", 6, 10, max_ticks=300)
    return [flagship(), urgent, offline, low_battery, larger]


def build_all() -> dict[str, list[dict]]:
    dev = handcrafted()
    layouts = ["flagship", "wide", "twin", "large"]
    for i in range(25):
        dev.append(_generated(
            f"dev-{i + 6:02d}", seed=100 + i, layout=layouts[i % 4],
            n_robots=2 + (i % 4), n_orders=3 + (i % 6),
            battery=(45, 100) if i % 5 == 4 else (70, 100),
            offline=(i % 6 == 5),
            max_ticks=300 if layouts[i % 4] == "large" else 220))
    holdout = []
    for i in range(10):
        holdout.append(_generated(
            f"holdout-{i + 1:02d}", seed=900 + i, layout=layouts[(i + 1) % 4],
            n_robots=2 + (i % 4), n_orders=3 + (i % 6),
            battery=(45, 100) if i % 4 == 3 else (70, 100),
            offline=(i % 5 == 4),
            max_ticks=300 if layouts[(i + 1) % 4] == "large" else 220))
    return {"dev": dev, "holdout": holdout}
