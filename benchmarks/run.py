"""Compare supersolver with published optimal values. Each instance gets a 20 s budget.

    python benchmarks/run.py                 all instances
    python benchmarks/run.py berlin52 ft10   selected instances (run groups in parallel shells)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import supersolver as s  # noqa: E402

BERLIN52 = """565 575 25 185 345 750 945 685 845 655 880 660 25 230 525 1000 580 1175 650 1130 1605 620 1220 580 1465 200 1530 5 845 680 725 370 145 665
415 635 510 875 560 365 300 465 520 585 480 415 835 625 975 580 1215 245 1320 315 1250 400 660 180 410 250 420 555 575 665 1150 1160 700 580 685 595
685 610 770 610 795 645 720 635 760 650 475 960 95 260 875 920 700 500 555 815 830 485 1170 65 830 610 605 625 595 360 1340 725 1740 245"""
FT10 = """0 29 1 78 2 9 3 36 4 49 5 11 6 62 7 56 8 44 9 21|0 43 2 90 4 75 9 11 3 69 1 28 6 46 5 46 7 72 8 30|1 91 0 85 3 39 2 74 8 90 5 10 7 12 6 89 9 45 4 33
1 81 2 95 0 71 4 99 6 9 8 52 7 85 3 98 9 22 5 43|2 14 0 6 1 22 5 61 3 26 4 69 8 21 7 49 9 72 6 53|2 84 1 2 5 52 3 95 8 48 9 72 0 47 6 65 4 6 7 25
1 46 0 37 3 61 2 13 6 32 5 21 9 32 8 89 7 30 4 55|2 31 0 86 1 46 5 74 4 32 6 88 8 19 9 48 7 36 3 79|0 76 1 69 3 76 5 51 2 85 9 11 6 40 7 89 4 26 8 74
1 85 0 13 2 61 6 7 8 64 9 76 5 47 3 52 4 90 7 45"""
NUG12 = """0 5 2 4 1 0 0 6 2 1 1 1 5 0 3 0 2 2 2 0 4 5 0 0 2 3 0 0 0 0 0 5 5 2 2 2 4 0 0 0 5 2 2 10 0 0 5 5 1 2 0 5 0 10 0 0 0 5 1 1 0 2 0 2 10 0 5 1 1 5 4 0
0 2 0 2 0 5 0 10 5 2 3 3 6 0 5 10 0 1 10 0 0 0 5 0 2 4 5 0 0 1 5 0 0 0 10 10 1 5 2 0 5 5 2 0 0 0 5 0 1 0 2 5 1 4 3 5 10 5 0 2 1 0 2 5 1 0 3 0 10 0 2 0"""
AIR = """112 118 132 129 121 135 148 148 136 119 104 118 115 126 141 135 125 149 170 170 158 133 114 140 145 150 178 163 172 178 199 199 184 162 146 166 171 180 193 181
183 218 230 242 209 191 172 194 196 196 236 235 229 243 264 272 237 211 180 201 204 188 235 227 234 264 302 293 259 229 203 229 242 233 267 269 270 315 364 347 312 274
237 278 284 277 317 313 318 374 413 405 355 306 271 306 315 301 356 348 355 422 465 467 404 347 305 336 340 318 362 348 363 435 491 505 404 359 310 337 360 342 406 396
420 472 548 559 463 407 362 405 417 391 419 461 472 535 622 606 508 461 390 432"""


def numbers(text):
    return np.array(text.replace("|", " ").split(), float)


def taillard(n, m, seed):
    """Taillard's published random generator, which defines the flow shop instances."""
    out = np.zeros((m, n))
    for i in range(m):
        for j in range(n):
            seed = 16807 * (seed % 127773) - 2836 * (seed // 127773)
            seed += 2147483647 if seed < 0 else 0
            out[i, j] = 1 + int(seed / 2147483647 * 99)
    return out.T.tolist()


def grid(rows, cols):
    p = [(r, c) for r in range(rows) for c in range(cols)]
    return [[abs(a - c) + abs(b - d) for c, d in p] for a, b in p]


A32 = """82 76|96 44|50 5|49 8|13 7|29 89|58 30|84 39|14 24|2 39|3 82|5 10|98 52|84 25|61 59|1 65|88 51|91 2|19 32|93 3|50 93|98 14|5 42|42 9|61 62|9 97|80 55|57 69|23 15|20 70|85 60|98 5"""
A32_DEMAND = "0 19 21 6 19 7 12 16 6 16 8 14 21 16 3 22 18 19 1 24 8 12 4 8 24 24 2 20 15 2 14 9"
HEFT = """14 16 9|13 19 18|11 13 19|13 8 17|12 13 10|13 16 9|7 15 11|5 11 14|18 12 20|21 7 16"""
HEFT_EDGES = "1 2 18|1 3 12|1 4 9|1 5 11|1 6 14|2 8 19|2 9 16|3 7 23|4 8 27|4 9 23|5 9 13|6 8 15|7 10 17|8 10 11|9 10 13"
C1P1 = "2 12 7 12 8 6 3 6 3 5 5 5 3 12 3 7 5 7 2 6 3 2 4 2 3 4 4 4 9 2 11 2"


def rounded(text):
    xy = numbers(text).reshape(-1, 2)
    return np.floor(np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1)) + 0.5).tolist()


UC10 = """150 455 1000 16.19 .00048 4500 5 8 8|150 455 970 17.26 .00031 5000 5 8 8|20 130 700 16.6 .002 550 4 5 -5|20 130 680 16.5 .00211 560 4 5 -5|25 162 450 19.7 .00398 900 4 6 -6
20 80 370 22.26 .00712 170 2 3 -3|25 85 480 27.74 .00079 260 2 3 -3|10 55 660 25.92 .00413 30 0 1 -1|10 55 665 27.27 .00222 30 0 1 -1|10 55 670 27.79 .00173 30 0 1 -1"""


def ten_units():
    """The ten-unit system of Kazarlis et al. (1996): hot start before min_down + cold hours, cold start (twice the cost) afterwards, 10 % reserve."""
    load = [700, 750, 850, 950, 1000, 1100, 1150, 1200, 1300, 1400, 1450, 1500, 1400, 1300, 1200, 1050, 1000, 1100, 1200, 1400, 1300, 1100, 900, 800]
    units = {f"U{k + 1}": {"min": lo, "max": hi, "cost": [a, b, c], "start_cost": hot, "cold_start_cost": 2 * hot, "cold_after": int(cold + stay), "min_up": int(stay), "min_down": int(stay), "on": int(on)}
             for k, (lo, hi, a, b, c, hot, cold, stay, on) in enumerate(numbers(UC10).reshape(-1, 9))}
    return {"type": "unit_commitment", "units": units, "demand": load, "reserve": [0.1 * v for v in load]}


INSTANCES = {
    "berlin52": ("TSP, 52 cities", 7542, lambda: {"type": "tsp", "coords": numbers(BERLIN52).reshape(-1, 2).tolist(), "round": True}),
    "ft10": ("Job shop 10x10", 930, lambda: {"type": "job_shop", "jobs": [[[f"M{int(m)}", t] for m, t in row.reshape(-1, 2)] for row in numbers(FT10).reshape(10, 20)]}),
    "ta001": ("Flow shop 20x5", 1278, lambda: {"type": "flow_shop", "times": taillard(20, 5, 873654221)}),
    "ta031": ("Flow shop 50x5", 2724, lambda: {"type": "flow_shop", "times": taillard(50, 5, 1328042058)}),
    "nug12": ("Facility layout (QAP), 12 departments", 578, lambda: {"type": "qap", "flow": numbers(NUG12).reshape(12, 12).tolist(), "distance": grid(3, 4)}),
    "a-n32-k5": ("Vehicle routing, 31 customers", 784, lambda: {"type": "vrp", "distances": rounded(A32), "demands": numbers(A32_DEMAND).tolist(), "capacity": 100, "vehicles": 5}),
    "cutting": ("Cutting stock, 13 lengths, 219 pieces", 73, lambda: {"type": "cutting_stock", "stock": 5600, "lengths": [1380, 1520, 1560, 1710, 1820, 1880, 1930, 2000, 2050, 2100, 2140, 2150, 2200],
                                                                      "quantities": [22, 25, 12, 14, 18, 18, 20, 10, 12, 14, 16, 18, 20]}),
    "c1p1": ("Strip packing, 16 rectangles", 20, lambda: {"type": "packing_2d", "rectangles": numbers(C1P1).reshape(-1, 2).tolist(), "width": 20}),
    "uc10": ("Unit commitment, 10 units, 24 hours", 563938, ten_units),
    "heft": ("Task graph, 10 tasks on 3 processors (HEFT rule: 80)", None, lambda: {"type": "task_graph", "processors": ["P1", "P2", "P3"], "edges": [[f"{a:g}", f"{b:g}", c] for a, b, c in numbers(HEFT_EDGES).reshape(-1, 3)],
             "tasks": {str(i + 1): dict(zip(("P1", "P2", "P3"), row)) for i, row in enumerate(numbers(HEFT).reshape(-1, 3))}}),
    "random1000": ("TSP, 1000 random cities", None, lambda: {"type": "tsp", "coords": (np.random.default_rng(1).random((1000, 2)) * 1000).round(1).tolist()}),
}


def air_passengers(models):
    y = numbers(AIR)
    spec = {"type": "forecast", "series": y[:-24].tolist(), "horizon": 24, "season": 12, **models}
    r = s.solve(spec, time_limit=40).to_dict()
    f = np.array([p["value"] for p in r["solution"]])
    naive = np.tile(y[-36:-24], 2)
    inside = np.mean([p["low"] <= v <= p["high"] for p, v in zip(r["solution"], y[-24:])])
    print(f"| air passengers {models or ''} | chosen: {r['method']} | MAPE {np.mean(np.abs(f / y[-24:] - 1)):.1%} | seasonal naive {np.mean(np.abs(naive / y[-24:] - 1)):.1%} "
          f"| interval coverage {inside:.0%} | {r['seconds']:.0f} s |", flush=True)
    return r


def main():
    names = sys.argv[1:] or [*INSTANCES, "air"]
    for name in names:
        if name.startswith("air"):
            r = air_passengers({"timesfm": "3.0"} if name == "air-timesfm" else {})
            print("   ranking:", {k: round(v, 1) for k, v in r["details"]["backtest"]["ranking"].items()}, r["details"]["backtest"]["skipped"])
            continue
        label, best, make = INSTANCES[name]
        r = s.solve(make(), time_limit=20).to_dict()
        gap = f"{r['gap']:.2%}" if "gap" in r else "none"
        print(f"| {name} | {label} | {best or '-'} | {r['objective']:.6g} | {r['status']} | {gap} | {r['method']} | {r['seconds']:.1f} s |", flush=True)


if __name__ == "__main__":
    main()
