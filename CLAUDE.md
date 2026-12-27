# SuperSolver

Claude Code plugin: `skills/solve` tells Claude how to turn a question into a JSON spec; `supersolver/` is the Python engine that solves it.

- Run: `python scripts/ss.py solve examples/job_shop.json`
- Test: `python -m pytest -q` (or one file per shell in parallel: engine, exact, search, stats, planning, engineering, repo)
- Without the optional speed packages: `SUPERSOLVER_NO_SPEED=1 python -m pytest -q tests/test_search.py`
- Benchmark against published optima: `python benchmarks/run.py`

## Rules

- A new problem type is a `Problem` subclass with `@register`, `fields`, `example`, and `steps()` + `evaluate()` (or `solve()`). The example is tested automatically.
- `evaluate()` recomputes the objective and all constraints from the input. It must not reuse solver output.
- Never claim more than was proven. Rounding data to integers must relax the model (durations down, capacities up) so that bounds stay valid.
- User text is parsed by `expr.py` with an AST whitelist. Never call `eval` or `sympify` on it directly.
- Test new algorithms against brute force or a published optimum. Copy published numbers from the source, not from memory.
- Every type is listed in `README.md` and in one page of `skills/solve/references/`; a test checks this.
