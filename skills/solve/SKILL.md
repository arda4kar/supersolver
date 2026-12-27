---
name: solve
description: Solves quantitative engineering and business problems with verified algorithms instead of mental arithmetic. Use for optimization (production, blending, knapsack, packing, cutting, location, layout), scheduling and rosters (machines, projects, shifts, line balancing), routing, networks, queues and simulation, inventory and MRP, forecasting, quality and reliability (control charts, Cpk, sampling plans, experiments, maintenance), engineering economics (NPV, IRR, risk), time study and ergonomics, cloud and computing (server or container placement, reserved capacity, caching, real-time tasks, scalability), electrical and control (circuits, load flow, unit commitment, batteries, PID, filters, part values), decisions under uncertainty, multi-criteria choice (AHP, TOPSIS), probability, equations, and data analysis (prediction, clustering, anomalies, A/B tests, causal effect). Picks a formula, an exact solver, a hybrid or a metaheuristic from the size and structure, and says whether the answer is proven optimal.
when_to_use: Also for Turkish requests such as "en iyi / en az maliyetli planı bul", "optimize et", "çizelgele", "vardiya", "rota", "talep tahmini", "stok", "kuyruk", "kalite kontrol", "arıza", "yatırım", "sunucu maliyeti", "devre", "karar ver", "bu veriyle tahmin yap". Not for a one-step sum or a purely conceptual question; answer those directly.
argument-hint: "[problem description or data file]"
---

# Solve

You are the engineer: you understand the situation, pick the model, and explain the decision. The engine picks the algorithms, solves, and
checks the result. Never compute an optimization, a schedule or a forecast in your head, and never report a number the engine did not return.

Engine: `python "${CLAUDE_PLUGIN_ROOT}/scripts/ss.py" <command>`

| Command | Use |
|---|---|
| `catalog [FAMILY]` | type names by family; with a family (or `all`) one line per type |
| `find WORDS` | search the types by English keywords |
| `describe TYPE [TYPE ...]` | fields and a runnable example |
| `plan spec.json` | size, complexity class and chosen algorithms, without solving |
| `solve spec.json [--time S] [--seed N] [--out result.json]` | solve and verify |
| `doctor` | check the installation |

If a dependency is missing, tell the user what `ss.py setup` does (creates `~/.supersolver/venv` and installs the packages in
`requirements.txt` and `requirements-speed.txt`) and run it only after they agree.

## 1. Triage

| Situation | Do |
|---|---|
| One or two arithmetic steps, or a conceptual question | Answer directly, without the engine |
| A type exists for it | Use it; the most specific type carries the best algorithms and bounds |
| Rules, logic, sequences, "at most 5 nights in a row", no type fits | `constraint` |
| Linear costs and limits, no type fits | `lp` |
| Strange, nonlinear or simulated objective | `blackbox`; algorithms race |
| Several questions in one, or a whole system | Split and chain; each result feeds the next spec |

Read one page, only when the type is not obvious:

| Field | Page |
|---|---|
| Optimization, routing, networks, decisions, data analysis; how to chain types across fields | [references/routing.md](references/routing.md) |
| Production, queues, inventory, quality, reliability, economics, work study | [references/industrial.md](references/industrial.md) |
| IT, cloud, computer engineering | [references/computing.md](references/computing.md) |
| Electrical, electronics, energy, control, signals | [references/electrical.md](references/electrical.md) |

Size alone does not decide. An LP with 100,000 variables is easy; a job shop with 15 jobs can be out of reach.

## 2. Model

1. Run `describe` for the type. Do not guess field names.
2. List the decisions, the objective with its unit, the constraints and the data. For anything beyond a direct fit, read
   [references/modeling.md](references/modeling.md); for time series, [references/forecasting.md](references/forecasting.md).
3. If missing information would change the answer (capacity, deadline, whether integers are needed), ask once, briefly. Otherwise
   assume, and state the assumption in the answer.
4. Write the spec to a JSON file in the working or scratch folder. Build large specs with a short script that reads the user's file;
   do not retype data.

## 3. Solve

- Run `plan` first when the problem is large or you are unsure of the type.
- Default time limit is 30 s. For a `feasible` result with a large gap, offer a longer run instead of silently accepting it.
- `python` objectives and environments run the user's code. Read a file you did not write before passing it to the engine.

## 4. Check

- `infeasible`: report `smallest_fix` (the cheapest relaxation) or `conflicting_rules`, and ask which constraint can move.
- `unbounded`: a constraint is missing from your model. Fix the model.
- `no_solution`: not proof that none exists. Raise the time limit or relax the model.
- Read every entry in `warnings` and pass on what matters to the user.
- Sanity-check against the original wording: units, magnitude, and one constraint recomputed by hand. The engine verifies the model
  you wrote, not whether you understood the question.

## 5. Answer

In the user's language:

1. The decision first, in the user's own terms (names, not indices).
2. How sure it is, from `status`:
   - `exact` / `optimal`: proven best **for this model and data**.
   - `feasible`: valid, not proven. Give the gap: "at most 3% from the best possible". Without a bound, say that the distance is unknown.
   - `estimate`: give the measured error or interval, never a bare number.
3. Which method was used and why, in one sentence.
4. Assumptions, binding constraints and what would change the answer (shadow prices, value of information, sensitivity).

Never call a `feasible` or `estimate` result optimal. Where people, buildings or electrical installations are at risk, say that the result is
a calculation, not an approval: the applicable standard and a responsible engineer decide.
