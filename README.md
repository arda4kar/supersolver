# SuperSolver

[Türkçe](README.tr.md)

A Claude Code plugin that solves quantitative problems with real algorithms, across industrial, computer and electrical engineering. Claude turns your question into a model, the engine
measures its size and structure, picks the algorithms, solves it, checks the answer, and tells you how sure it is.

> "I have 12 customers, 4 vans that hold 40 boxes each, and delivery windows. Plan the routes."
>
> Three vans are enough, 250.6 km in total. Proven optimal: no better plan exists for this data.

## How it decides

```mermaid
flowchart TD
    Q[Question] --> A{One or two steps?}
    A -- yes --> D[Claude answers directly]
    A -- no --> P[Model + profile: size, structure, time budget]
    P --> T1[1 Analytic: formula or polynomial algorithm]
    P --> T2[2 Exact: mathematical model]
    P --> T3[3 Hybrid: heuristic start + exact proof]
    P --> T4[4 Metaheuristic: algorithms race]
    P --> T5[5 Statistical: methods compete on unseen data]
    T1 & T2 & T3 & T4 & T5 --> V[Independent check]
    V --> R[Answer + certainty: exact, optimal, gap, or estimate]
```

Size alone is a poor guide: a linear program with 100,000 variables is easy, a job shop with 15 jobs can be out of reach. So the engine:

- **Escalates.** Cheap methods run first. Their solution feeds the expensive ones, and everything stops once optimality is proven.
- **Bounds.** When no proof is possible, a bound tells you the worst case: "at most 0.4% from the best possible".
- **Races.** For black-box problems CMA-ES, differential evolution, particle swarm, a genetic algorithm and simulated annealing compete; weak ones are
  dropped and the winner gets the time.
- **Backtests.** Forecasting methods must predict past periods they have not seen, and a complex one must beat the naive forecast.
- **Distrusts itself.** Every solution is recomputed from your data. A solver's claim of optimality is dropped if a better verified solution exists.

## Install

You need Python 3.10+ and Claude Code.

```
claude plugin marketplace add arda4kar/supersolver
claude plugin install supersolver@supersolver
```

Then ask a question, or type `/supersolver:solve` followed by your problem. On first use Claude offers to install the Python packages into a private environment
(`~/.supersolver/venv`). To do it yourself, run `python scripts/ss.py setup` in this folder.

PyVRP and Numba (`requirements-speed.txt`) make routing stronger; without them the engine falls back to OR-Tools. LightGBM, openpyxl and TimesFM are optional.

## What it solves

90 problem types. `python scripts/ss.py catalog` lists them, `find WORDS` searches them.

| Field | Types |
|---|---|
| Mathematics and probability | `math` `probability` `bayes` |
| General models | `lp` (linear, integer, mixed), `constraint` (rules and logic), `blackbox` (any function or simulation) |
| Networks and routing | `assignment` `transportation` `shortest_path` `max_flow` `spanning_tree` `critical_path` `multicommodity_flow` `tsp` `vrp` |
| Selection, packing, location, layout | `knapsack` `bin_packing` `cutting_stock` `packing_2d` `set_cover` `facility_location` `graph_coloring` `qap` |
| Scheduling and people | `job_shop` `flow_shop` `parallel_machines` `single_machine` `project_schedule` `line_balancing` `roster` |
| Production and inventory | `lot_sizing` `mrp` `inventory` `inventory_policy` `safety_stock` `newsvendor` |
| Queues and simulation | `queue` `queue_network` `simulation` |
| Quality and experiments | `control_chart` `process_capability` `acceptance_sampling` `gauge_rr` `design_experiment` `analyze_experiment` |
| Reliability and maintenance | `life_data` `system_reliability` `redundancy` `maintenance` |
| Economics, time study, ergonomics | `cash_flow` `depreciation` `risk_analysis` `work_study` `lifting` |
| IT, cloud, computer engineering | `placement` `cloud_commitment` `cache` `task_graph` `real_time` `scalability` `logic_minimize` `graph_partition` |
| Electrical, energy, control, signals | `circuit` `component_values` `filter_design` `spectrum` `ac_power` `power_flow` `unit_commitment` `battery` `pid_tuning` `control_analysis` |
| Forecasting | `forecast` |
| Decisions under uncertainty | `decision_table` `decision_tree` `stochastic_program` `robust_lp` `mdp` `reinforcement_learning` `bandit` |
| Several objectives | `pareto` `goal_programming` `ahp` `topsis` |
| Data analysis | `predict` `cluster` `anomaly` `hypothesis_test` `ab_test` `causal_effect` |

## Results on published instances

20 seconds per instance on a 16-thread PC. Reproduce with `python benchmarks/run.py`.

| Instance | Problem | Best known | Found | Status |
|---|---|---|---|---|
| berlin52 | TSP, 52 cities | 7542 | 7542 | proven optimal |
| a-n32-k5 | Vehicle routing, 31 customers | 784 | 784 | proven optimal |
| ft10 | Job shop 10x10 | 930 | 930 | proven optimal |
| ta001 | Flow shop 20x5 | 1278 | 1278 | proven optimal |
| ta031 | Flow shop 50x5 | 2724 | 2724 | within 0.44% proven |
| nug12 | Facility layout, 12 departments | 578 | 578 | within 14.7% proven (weak bound) |
| cutting | Cutting stock, 219 pieces | 73 | 73 | proven optimal |
| c1p1 | Strip packing, 16 rectangles | 20 | 20 | proven optimal |
| uc10 | Unit commitment, 10 units, 24 hours | 563,938 | 563,938 | proven optimal |
| heft | Task graph, 3 processors | 80 (HEFT rule) | 73 | proven optimal |
| random1000 | TSP, 1000 random cities | - | 23087 | within 0.96% proven |

The (s, S) inventory policy reproduces all 24 rows of Table I in Zheng and Federgruen (1991). Forecast of the last 24 months of the classic air passengers
series: 6.4% mean error, against 15.5% for the seasonal naive forecast.

## Use without Claude

```
python scripts/ss.py catalog
python scripts/ss.py describe job_shop
python scripts/ss.py solve examples/job_shop.json
```

```python
import supersolver
r = supersolver.solve({"type": "knapsack", "values": [60, 100, 120], "weights": [10, 20, 30], "capacity": 50})
print(r.status, r.objective, r.solution)
```

## Limits

- "Optimal" means optimal for the model and data you gave. A wrong model gives a precisely wrong answer.
- Large NP-hard problems get good solutions, not proofs. For `blackbox` there is no bound at all.
- Runs that hit the time limit can differ slightly between computers.
- `blackbox` and `reinforcement_learning` can run Python files you name. Use only files you trust.
- TimesFM is off by default. **Its 3.0 weights are licensed for non-commercial use only**; the 2.5 weights are Apache-2.0.
- Circuits use ideal op-amps and simple diodes, no transistor models. Load flow is balanced and steady-state. Use a specialised simulator beyond that.
- Not covered: finite elements, fluid dynamics, chip layout, electromagnetic fields.
- Results that affect safety (lifting, electrical installations, control of real plants) are calculations, not approvals.

## Development

`python -m pytest -q` runs the tests, which compare the algorithms with brute force, theory and published optima. See [CLAUDE.md](CLAUDE.md) for the
rules a new problem type must follow.

Created by [Arda Akar](https://github.com/arda4kar). [MIT licence](LICENSE).
