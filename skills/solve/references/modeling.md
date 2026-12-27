# From words to a model

## Checklist

1. **Decisions**: what can the user change? One variable each. Integer only if fractions make no sense *and* the numbers are small; 1,203.4 tons
   needs no integer variable.
2. **Objective**: one number with a unit. Two goals: `pareto` or `goal_programming`, not an invented weighting.
3. **Constraints**: capacity, demand, balance (in = out + stock), logic. Name each one; the names appear in the shadow prices and in `smallest_fix`.
4. **Units**: same time base and currency everywhere.

`lp` variables are >= 0 unless `lb` says otherwise (`null` = free).

## Linearization

| Meaning | Linear form (b, y binary) |
|---|---|
| Fixed cost if x > 0 | `x <= M*b`, cost on b. Take M as the real upper limit, not 1e9 |
| Either A or B | `f <= M*b`, `g <= M*(1-b)` as `g + M*b <= M` |
| If b then c | `b <= c` |
| Minimize the largest | `t >= f1`, `t >= f2`, minimize t |
| Minimize \|x\| | `t >= x`, `t >= -x`, minimize t |
| Product of two binaries y = a*b | `y <= a`, `y <= b`, `y >= a + b - 1` |
| Binary times continuous y = b*x, 0 <= x <= U | `y <= U*b`, `y <= x`, `y >= x - U*(1-b)` |
| Ratio target f/g >= r, g > 0 | `f - r*g >= 0` |
| Minimum batch if used | `x >= L*b`, `x <= U*b` |

The parser accepts numbers times variables only: write `50 b`, not `M b`, and expand products of parentheses that contain variables.

## Planning over time

One variable per period: `make1`, `make2`, `stock1`, ... with balance rows `stock1 + make2 - stock2 = 120`. Generate these texts with a
script when there are more than a few periods.

## When no type fits

1. `constraint`: whole-number variables with rules in plain text (`if`/`implies`, `all_different`, `no_overlap`, `cumulative`, `circuit`, `table`, `count`), hard or
   soft with a penalty. It proves optimality or lists the rules that contradict each other. Scale decimals to integers.
2. `lp`: linear, continuous or mixed.
3. `blackbox`: anything you can only compute or simulate, with an expression or `{"python": "file.py:function"}`.
4. A short script with the installed solvers (`ortools.sat.python.cp_model`, `scipy.optimize.milp`, `supersolver.linear.Builder`).

For a script, set a time limit, read the solver status, recompute the objective and every constraint in separate code, and report the
bound or say that there is none.

## Before trusting the model

- Solve a tiny version whose answer you know.
- Push one parameter to an extreme (zero capacity, huge demand). Does the answer react as expected?
- A surprising result is a modelling error until shown otherwise.
