# Which type fits?

Run `catalog` or `find` for the full list. This page covers general optimization, decisions and data, chains across fields, disguises and what to expect.

## By question

| The user says | Type |
|---|---|
| How many of each product should we make? Which blend is cheapest? | `lp` |
| Who does which job? (one-to-one) | `assignment` |
| Ship from plants to customers | `transportation` |
| Which projects fit the budget? | `knapsack` (add `conflicts`, `requires`) |
| How many trucks or boxes? | `bin_packing`; `cutting_stock` for bars and rolls, `packing_2d` for rectangles |
| Where should we open warehouses? | `facility_location` |
| Which stations or teams cover every area? | `set_cover` |
| Exam timetable, frequencies: conflicts must differ | `graph_coloring` |
| Department layout from flows between departments | `qap` |
| One vehicle visits everyone | `tsp` |
| Several vehicles, capacities, time windows | `vrp` |
| Each job has its own machine route | `job_shop` (alternatives per operation allowed) |
| Same machine order for all jobs | `flow_shop` |
| Identical or similar machines side by side | `parallel_machines` |
| One bottleneck machine | `single_machine` |
| Project with precedence only / with limited crews | `critical_path` / `project_schedule` |
| Tune the parameters of a formula or a simulation | `blackbox` (`max_evals` when one run is slow) |
| Rules and logic: rosters, puzzles, configurations, timetables | `constraint` |
| Traffic or goods of many origin-destination pairs share the links | `multicommodity_flow` |
| Fastest or cheapest path, largest flow, cheapest network | `shortest_path` / `max_flow` / `spanning_tree` |
| Predict next month | `forecast` |
| Predict a column from other columns | `predict` |
| Order once under uncertain demand / order repeatedly | `newsvendor` / `inventory` |
| One decision with payoffs and probabilities / a sequence of them | `decision_table` / `decision_tree` |
| Decide now, adjust later | `stochastic_program` |
| Must hold even if the data is off | `robust_lp` |
| Decide repeatedly, state changes at random | `mdp` if probabilities are known, `reinforcement_learning` if only a simulator exists |
| Did the change work? | `ab_test` (randomized conversions), `hypothesis_test`, `causal_effect` (not randomized) |
| Find groups / unusual rows | `cluster` / `anomaly` |
| Learn which option is best while using it | `bandit` |
| Compare suppliers on many criteria | `topsis`; use `ahp` first if weights are unknown |
| Trade-off between two goals / several targets | `pareto` / `goal_programming` |
| Equation, integral, derivative, system / chances / update a belief | `math` / `probability` / `bayes` |

## Chains across fields

Real questions rarely stop at one type. Pass the result (and its uncertainty) of one step to the next.

| Goal | Chain |
|---|---|
| New production line | forecast, line_balancing, simulation, cash_flow |
| Stock along the supply chain | forecast, safety_stock or inventory_policy, mrp, job_shop, vrp |
| Too many defects | gauge_rr, control_chart, process_capability, design_experiment, analyze_experiment |
| Costly breakdowns | life_data, maintenance, redundancy, cash_flow |
| Cloud bill | forecast, queue, placement, cloud_commitment |
| Factory energy | ac_power, battery, risk_analysis, cash_flow |
| Unstable temperature | spectrum, pid_tuning, control_analysis |

Optimizing one step can hurt the whole. Find the bottleneck first, and check the chain once more with the final numbers.

## Disguises

- Setup times between products on one machine: `tsp` with `open: true` and setup times as distances. Point 0 is the current state.
- Balancing workload between people: `parallel_machines`.
- Choosing k representatives or hubs: `facility_location` with `open_exactly`.
- Equipment replacement: `mdp`, or `shortest_path` when nothing is random.
- Shift coverage without names: `lp` with integer variables, one per shift pattern, and one constraint per hour. With names: `roster`.
- Currency or probability chains that multiply: `shortest_path` on -log weights.

## What to expect

| Type | Proof is realistic up to about | Beyond that |
|---|---|---|
| `lp` continuous | 100,000+ variables | still exact |
| `lp` integer | depends on structure, often thousands | LNS, with a gap |
| `tsp` | 100-150 points | iterated local search and a 1-tree bound, usually 1-2 % apart |
| `vrp` | 15-25 customers | hybrid genetic search (PyVRP), no bound above 40 customers |
| `constraint`, `roster` | hundreds to thousands of variables | CP-SAT, with a gap |
| `line_balancing` | about 50-100 tasks | CP-SAT, with a gap |
| `cutting_stock`, `placement` | thousands of pieces, tens of sizes | column generation, gap often one bar or server |
| `unit_commitment` | tens of units, 24-48 hours | HiGHS, with a gap |
| `graph_partition` | 30-60 nodes | local search, weak bound |
| `job_shop` | 10 x 10 | CP-SAT, with a gap |
| `flow_shop` | 20 jobs | iterated greedy and a machine bound |
| `qap` | 8 (enumeration) | tabu search; the bound is weak (10-30%) even when the layout is optimal |
| `blackbox` | small discrete spaces, convex quadratics | no proof possible; report the agreement between algorithms |

## Reinforcement learning is not a forecaster

It learns what to *do*, not what will *happen*. For demand forecasting use `forecast`. To set prices or orders over time, forecast first, then use
`mdp` or `reinforcement_learning` for the decision.
