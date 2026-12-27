# Industrial engineering

Column 2 names the type; run `describe` on it before writing the spec.

## Queues and flow

| The user says | Type | Note |
|---|---|---|
| How long do customers wait? How many tills, agents, machines? | `queue` | exact for exponential times; other variability through the cv2 fields is an approximation |
| Patients or parts pass several stations | `queue_network` | finds the bottleneck |
| Shifts, breakdowns, limited buffers, priorities, any distribution | `simulation` | gives intervals; compare scenarios instead of reading one run |

Use the formula first and the simulation for what the formula ignores. A server near 100 % load is not "efficient": waiting explodes above about 85 %.

## Production and inventory

| The user says | Type | Note |
|---|---|---|
| How much in which period? Setups, overtime | `lot_sizing` | many items share the capacity |
| Bill of materials, lead times: what to order when | `mrp` | lists orders that should have been placed already |
| Assembly line, takt time, stations | `line_balancing` | |
| Shift plan for people | `roster` | wishes, rest rules, skills |
| Stock of one item, random demand | `inventory_policy` | (s, S) with a fixed order cost; use `inventory` for EOQ and `newsvendor` for one season |
| Where in the chain should stock sit? | `safety_stock` | several stages |
| Bars, rolls, pipes; sheets and rectangles | `cutting_stock`, `packing_2d` | |

## Quality

| The user says | Type | Note |
|---|---|---|
| Is the process stable? | `control_chart` | CUSUM and EWMA find small shifts |
| Do we meet the tolerance? Cp, Cpk | `process_capability` | only meaningful for a stable process |
| Accept or reject a delivery by sample | `acceptance_sampling` | |
| Which settings matter? Which runs to make? | `design_experiment`, then `analyze_experiment` | run in the random order given |
| Can the measurement be trusted? | `gauge_rr` | do this before blaming the process |

## Reliability and maintenance

| The user says | Type | Note |
|---|---|---|
| Failure times, survivors, warranty | `life_data` | survivors matter; do not drop them |
| Availability of a system from its parts | `system_reliability` | parallel parts are assumed independent |
| How many spares or backups in each stage? | `redundancy` | |
| When to replace before failure? | `maintenance` | pays only if the failure rate rises |

## Economics and work

| The user says | Type | Note |
|---|---|---|
| Is the investment worth it? Which project? | `cash_flow` | compare by NPV; IRR ranks projects wrongly when sizes or lives differ |
| Depreciation, loan plan, when to replace a machine | `depreciation` | |
| Uncertain inputs of a formula, "how likely is a loss?" | `risk_analysis` | |
| Standard time, number of observations, learning curve | `work_study` | |
| Is this manual lift safe? | `lifting` | NIOSH equation |
