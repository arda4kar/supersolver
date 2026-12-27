"""A small modelling language on top of CP-SAT, for problems that fit no ready-made type.

Expressions are walked by the interpreter below, never evaluated as Python. The same text is read twice:
once to build the CP-SAT model and once with plain integers to check the answer.
"""
from __future__ import annotations

import ast
import math
import operator
import re

from . import expr
from .combinatorial import cp_outcome, cp_solver
from .core import Outcome, Problem, SpecError, Step, need, register

LIMIT = 2 ** 40
COMPARE = {ast.LtE: operator.le, ast.GtE: operator.ge, ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.Gt: operator.gt}
FUNCTIONS = ("sum, min, max, abs, count, all, any, implies, iff, all_different, no_overlap, cumulative, no_overlap_2d, circuit, "
             "inverse, table, range, len")


class Num:
    """An integer expression of the model together with its bounds."""

    __slots__ = ("e", "lo", "hi")

    def __init__(self, e, lo, hi):
        self.e, self.lo, self.hi = e, lo, hi
        if max(abs(lo), abs(hi)) > LIMIT:
            raise SpecError("An expression can become too large; tighten the variable domains.")


class Rel:
    """A linear comparison that has not been posted yet: op(e, 0)."""

    __slots__ = ("e", "op")

    def __init__(self, e, op):
        self.e, self.op = e, op


def parse(text: str) -> ast.AST:
    source = re.sub(r"\*\s*(for|and|or|if|in|not)\b", r" \1", expr.normalize(text)).strip()
    try:
        return ast.parse(source, mode="eval").body
    except SyntaxError as err:
        raise SpecError(f"Cannot parse {text!r}: {err.msg}.") from err
    except (RecursionError, MemoryError) as err:
        raise SpecError("The rule is too long; write it with sum(... for i in range(n)) over a list.") from err


class Reader:
    """Interprets expressions. With a CP-SAT model it posts constraints; without one it computes plain values."""

    def __init__(self, env, cp=None, model=None):
        self.env, self.cp, self.m = env, cp, model

    # --- values ---
    def fail(self, node, why):
        raise SpecError(f"{why} in {ast.unparse(node)!r}.")

    def num(self, v, node=None) -> Num:
        if isinstance(v, Num):
            return v
        if isinstance(v, bool) or isinstance(v, int):
            return Num(int(v), int(v), int(v))
        if isinstance(v, Rel) or self.is_literal(v):
            return Num(self.literal(v), 0, 1)
        if isinstance(v, float):
            raise SpecError(f"{v} is not an integer. This type works with integers: multiply the data by 10 or 100 first.")
        raise SpecError(f"A number was expected{f' in {ast.unparse(node)!r}' if node is not None else ''}.")

    def is_literal(self, v):
        return self.m is not None and not isinstance(v, (Num, Rel, list, bool, int, float, str))

    def literal(self, v):
        """Turn a truth value into a Boolean literal, defined in both directions."""
        if isinstance(v, (bool, int)):
            return self.m.new_constant(int(bool(v)))
        if isinstance(v, Num):
            v = self.relation(v, ast.NotEq, Num(0, 0, 0)) if (v.lo, v.hi) != (0, 1) else self.relation(v, ast.Eq, Num(1, 1, 1))
        if isinstance(v, bool):
            return self.m.new_constant(int(v))
        if isinstance(v, Rel):
            b = self.m.new_bool_var("")
            self.m.add(v.op(v.e, 0)).only_enforce_if(b)
            inverse = {operator.le: operator.gt, operator.ge: operator.lt, operator.eq: operator.ne, operator.ne: operator.eq,
                       operator.lt: operator.ge, operator.gt: operator.le}[v.op]
            self.m.add(inverse(v.e, 0)).only_enforce_if(~b)
            return b
        return v

    def relation(self, a: Num, kind, b: Num):
        lo, hi, op = a.lo - b.hi, a.hi - b.lo, COMPARE[kind]
        if lo == hi:
            return op(lo, 0)
        if kind in (ast.LtE, ast.Lt, ast.GtE, ast.Gt) and op(lo, 0) == op(hi, 0):
            return op(lo, 0)
        return Rel(a.e - b.e, op)

    def fresh(self, lo, hi):
        return Num(self.m.new_int_var(lo, hi, ""), lo, hi)

    # --- expression walk ---
    def eval(self, node, env=None):
        env = self.env if env is None else env
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float, bool, str)):
                self.fail(node, "Unsupported constant")
            return node.value
        if isinstance(node, ast.Name):
            if node.id in ("true", "false"):
                return node.id == "true"
            if node.id not in env:
                raise SpecError(f"Unknown name {node.id!r}. Declare it in variables or data.")
            return env[node.id]
        if isinstance(node, (ast.List, ast.Tuple)):
            return [self.eval(n, env) for n in node.elts]
        if isinstance(node, ast.Subscript):
            return self.subscript(node, env)
        if isinstance(node, (ast.GeneratorExp, ast.ListComp)):
            return self.generate(node, env)
        if isinstance(node, ast.UnaryOp):
            v = self.eval(node.operand, env)
            if isinstance(node.op, ast.Not):
                return (not v) if self.plain(v) else ~self.literal(v)
            if isinstance(node.op, ast.USub):
                if self.plain(v):
                    return -v
                v = self.num(v, node)
                return Num(-v.e, -v.hi, -v.lo)
            return v
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, (ast.Add, ast.Sub)):  # long sums are left-deep: walk them without recursion
                parts, cur = [], node
                while isinstance(cur, ast.BinOp) and isinstance(cur.op, (ast.Add, ast.Sub)):
                    parts.append((cur.right, isinstance(cur.op, ast.Add)))
                    cur = cur.left
                total = self.eval(cur, env)
                for part, plus in reversed(parts):
                    v = self.eval(part, env)
                    if isinstance(total, list) and isinstance(v, list) and plus:
                        total = total + v
                        continue
                    if self.plain(total) and self.plain(v):
                        total = total + v if plus else total - v
                        continue
                    a, b = self.num(total, node), self.num(v, node)
                    total = Num(a.e + b.e, a.lo + b.lo, a.hi + b.hi) if plus else Num(a.e - b.e, a.lo - b.hi, a.hi - b.lo)
                return total
            return self.binary(node, self.eval(node.left, env), self.eval(node.right, env))
        if isinstance(node, ast.Compare):
            values = [self.eval(n, env) for n in [node.left, *node.comparators]]
            links = []
            for a, op, b in zip(values, node.ops, values[1:]):
                if isinstance(op, (ast.In, ast.NotIn)):
                    if not isinstance(b, list):
                        self.fail(node, "'in' needs a list")
                    found = any(a == x for x in b) if self.plain(a) and all(map(self.plain, b)) else self.either(
                        [self.relation(self.num(a), ast.Eq, self.num(x)) for x in b])
                    links.append(found if isinstance(op, ast.In) else (not found) if self.plain(found) else ~self.literal(found))
                elif type(op) not in COMPARE:
                    self.fail(node, "Unsupported comparison")
                elif self.plain(a) and self.plain(b):
                    links.append(COMPARE[type(op)](a, b))
                else:
                    links.append(self.relation(self.num(a, node), type(op), self.num(b, node)))
            return links[0] if len(links) == 1 else self.both(links)
        if isinstance(node, ast.BoolOp):
            values = [self.eval(v, env) for v in node.values]
            return self.both(values) if isinstance(node.op, ast.And) else self.either(values)
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.keywords:
                self.fail(node, "Only plain function calls are allowed")
            return self.call(node, node.func.id, [self.eval(a, env) for a in node.args])
        self.fail(node, f"{type(node).__name__} is not supported")

    @staticmethod
    def plain(v):
        return isinstance(v, (bool, int, float, str))

    def both(self, values):
        if all(map(self.plain, values)):
            return all(values)
        if any(self.plain(v) and not v for v in values):
            return False
        b, lits = self.m.new_bool_var(""), [self.literal(v) for v in values if not self.plain(v)]
        self.m.add_bool_and(lits).only_enforce_if(b)
        self.m.add_bool_or([~x for x in lits] + [b])
        return b

    def either(self, values):
        if all(map(self.plain, values)):
            return any(values)
        if any(self.plain(v) and v for v in values):
            return True
        b, lits = self.m.new_bool_var(""), [self.literal(v) for v in values if not self.plain(v)]
        self.m.add_bool_or(lits).only_enforce_if(b)
        self.m.add_bool_and([~x for x in lits]).only_enforce_if(~b)
        return b

    def subscript(self, node, env):
        base = self.eval(node.value, env)
        for item in node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]:
            if isinstance(item, ast.Slice):
                a, b = (None if x is None else self.eval(x, env) for x in (item.lower, item.upper))
                base = base[a:b]
                continue
            i = self.eval(item, env)
            if not isinstance(base, list):
                self.fail(node, "Only lists can be indexed")
            if self.plain(i):
                if not isinstance(i, int) or not 0 <= i < len(base):
                    raise SpecError(f"Index {i} is outside 0..{len(base) - 1} in {ast.unparse(node)!r}.")
                base = base[i]
            else:
                if any(isinstance(x, list) for x in base):
                    self.fail(node, "A variable index works on one-dimensional lists only")
                i, items = self.num(i), [self.num(x) for x in base]
                out = self.fresh(min(x.lo for x in items), max(x.hi for x in items))
                self.m.add_element(i.e, [x.e for x in items], out.e)
                base = out
        return base

    def generate(self, node, env):
        out = []

        def loop(k, scope):
            if k == len(node.generators):
                out.append(self.eval(node.elt, scope))
                return
            g = node.generators[k]
            items = self.eval(g.iter, scope)
            if not isinstance(items, list):
                self.fail(node, "A loop needs a list or range")
            for item in items:
                inner = dict(scope)
                if isinstance(g.target, ast.Name):
                    inner[g.target.id] = item
                elif isinstance(g.target, ast.Tuple) and isinstance(item, list) and len(item) == len(g.target.elts):
                    inner.update({t.id: v for t, v in zip(g.target.elts, item)})
                else:
                    self.fail(node, "Cannot unpack the loop variable")
                tests = [self.eval(c, inner) for c in g.ifs]
                if not all(map(self.plain, tests)):
                    self.fail(node, "A loop filter must not use decision variables")
                if all(tests):
                    loop(k + 1, inner)

        loop(0, env)
        if len(out) > 2_000_000:
            self.fail(node, "Too many terms")
        return out

    def binary(self, node, a, b):
        op = node.op
        if self.plain(a) and self.plain(b):
            if isinstance(op, ast.Pow):
                if abs(b) > 64:
                    self.fail(node, "Exponent too large")
                return a ** b
            fn = {ast.Mult: operator.mul, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Div: operator.truediv}.get(type(op))
            if fn is None:
                self.fail(node, "Unsupported operator")
            if b == 0 and fn is not operator.mul:
                self.fail(node, "Division by zero")
            v = fn(a, b)
            return int(v) if isinstance(v, float) and v.is_integer() else v
        if self.m is None:
            self.fail(node, "Unsupported operands")
        if isinstance(op, ast.Mult):
            a, b = self.num(a, node), self.num(b, node)
            ends = [x * y for x in (a.lo, a.hi) for y in (b.lo, b.hi)]
            if a.lo == a.hi or b.lo == b.hi:
                k, v = (a.lo, b) if a.lo == a.hi else (b.lo, a)
                return Num(k * v.e, min(ends), max(ends))
            out = self.fresh(min(ends), max(ends))
            self.m.add_multiplication_equality(out.e, [a.e, b.e])
            return out
        if isinstance(op, ast.Pow) and self.plain(b) and b in (1, 2, 3):
            out = a
            for _ in range(b - 1):
                out = self.binary(ast.BinOp(node.left, ast.Mult(), node.left), out, a)
            return out
        if isinstance(op, (ast.FloorDiv, ast.Mod)):
            a, b = self.num(a, node), self.num(b, node)
            if a.lo < 0 or b.lo < 1:
                self.fail(node, "// and % need a left side >= 0 and a right side >= 1")
            if isinstance(op, ast.FloorDiv):
                out = self.fresh(a.lo // b.hi, a.hi // b.lo)
                self.m.add_division_equality(out.e, a.e, b.e)
            else:
                out = self.fresh(0, min(a.hi, b.hi - 1))
                self.m.add_modulo_equality(out.e, a.e, b.e)
            return out
        self.fail(node, "Division of variables must be // (whole numbers); for ratios, multiply both sides out")

    def call(self, node, name, args):
        if name in ("sum", "min", "max", "all", "any", "all_different") and len(args) == 1 and isinstance(args[0], list):
            args = args[0]
        flat = lambda v: [y for x in v for y in (flat(x) if isinstance(x, list) else [x])]  # noqa: E731
        if name == "range":
            if not all(isinstance(a, int) for a in args) or not args:
                self.fail(node, "range needs whole numbers")
            return list(range(*args))
        if name == "len":
            return len(args[0])
        if name == "sum":
            args = flat(args)
            if all(map(self.plain, args)):
                return sum(args)
            parts = [self.num(a, node) for a in args]
            return Num(sum(p.e for p in parts), sum(p.lo for p in parts), sum(p.hi for p in parts))
        if name in ("min", "max"):
            args, pick = flat(args), min if name == "min" else max
            if not args:
                self.fail(node, "Empty list")
            if all(map(self.plain, args)):
                return pick(args)
            parts = [self.num(a, node) for a in args]
            out = self.fresh(pick(p.lo for p in parts), pick(p.hi for p in parts))
            (self.m.add_min_equality if name == "min" else self.m.add_max_equality)(out.e, [p.e for p in parts])
            return out
        if name == "abs":
            if self.plain(args[0]):
                return abs(args[0])
            v = self.num(args[0], node)
            out = self.fresh(0, max(abs(v.lo), abs(v.hi)))
            self.m.add_abs_equality(out.e, v.e)
            return out
        if name == "count":
            equal = ast.Eq
            return self.call(node, "sum", [[COMPARE[equal](x, args[1]) if self.plain(x) and self.plain(args[1])
                                            else self.relation(self.num(x), equal, self.num(args[1])) for x in args[0]]])
        if name == "all":
            return self.both(flat(args)) if args else True
        if name == "any":
            return self.either(flat(args)) if args else False
        if name in ("implies", "iff"):
            a, b = args
            if name == "implies":
                return self.either([(not a) if self.plain(a) else ~self.literal(a), b])
            if self.plain(a) and self.plain(b):
                return bool(a) == bool(b)
            return self.relation(Num(self.literal(a), 0, 1), ast.Eq, Num(self.literal(b), 0, 1))
        if name in GLOBALS:
            if self.m is None:
                return GLOBALS[name][0](*args)
            if name == "all_different":
                args = [args]
            return Global(name, args)
        raise SpecError(f"Unknown function {name!r}. Available: {FUNCTIONS}.")

    # --- posting ---
    def post(self, v, text):
        """Require v to hold."""
        if isinstance(v, list):
            for x in v:
                self.post(x, text)
        elif isinstance(v, Global):
            GLOBALS[v.name][1](self, *v.args)
        elif self.plain(v):
            if not v:
                self.m.add_bool_or([])
        elif isinstance(v, Rel):
            self.m.add(v.op(v.e, 0))
        elif isinstance(v, Num):
            raise SpecError(f"Constraint {text!r} is a number, not a condition. Add a comparison.")
        else:
            self.m.add_bool_and([v])


class Global:
    __slots__ = ("name", "args")

    def __init__(self, name, args):
        self.name, self.args = name, args


# --- global constraints: (check on plain numbers, post on the model) --------------------------

def _spans(starts, lengths, present=None):
    return [(s, s + d) for k, (s, d) in enumerate(zip(starts, lengths)) if d > 0 and (present is None or present[k])]


def _check_no_overlap(starts, lengths, present=None):
    spans = sorted(_spans(starts, lengths, present))
    return all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))


def _check_cumulative(starts, lengths, demands, capacity):
    return all(sum(q for s, d, q in zip(starts, lengths, demands) if s <= t < s + d) <= capacity for t in set(starts))


def _check_rectangles(x, w, y, h):
    n = range(len(x))
    return all(x[i] + w[i] <= x[j] or x[j] + w[j] <= x[i] or y[i] + h[i] <= y[j] or y[j] + h[j] <= y[i] for i in n for j in n if i < j)


def _check_circuit(succ):
    seen, i = set(), 0
    while i not in seen and 0 <= i < len(succ):
        seen.add(i)
        i = succ[i]
    return i == 0 and len(seen) == len(succ)


def _intervals(r, starts, lengths, present=None):
    out = []
    for k, (s, d) in enumerate(zip(starts, lengths)):
        s, d = r.num(s), r.num(d)
        if d.lo < 0:
            raise SpecError("Durations must be >= 0.")
        end = r.m.new_int_var(s.lo + d.lo, s.hi + d.hi, "")
        if present is None:
            out.append(r.m.new_interval_var(s.e, d.e, end, ""))
        else:
            out.append(r.m.new_optional_interval_var(s.e, d.e, end, r.literal(present[k]), ""))
    return out


def _post_circuit(r, succ):
    arcs = []
    for i, s in enumerate(succ):
        lits = [r.literal(r.relation(r.num(s), ast.Eq, Num(j, j, j))) if j != i else None for j in range(len(succ))]
        r.m.add_exactly_one([b for b in lits if b is not None])
        arcs += [(i, j, b) for j, b in enumerate(lits) if b is not None]
    r.m.add_circuit(arcs)


GLOBALS = {
    "all_different": (lambda *v: len(set(v)) == len(v), lambda r, v: r.m.add_all_different([r.num(x).e for x in v])),
    "no_overlap": (_check_no_overlap, lambda r, *a: r.m.add_no_overlap(_intervals(r, *a))),
    "cumulative": (_check_cumulative, lambda r, s, d, q, c: r.m.add_cumulative(_intervals(r, s, d), [r.num(x).e for x in q], r.num(c).e)),
    "no_overlap_2d": (_check_rectangles, lambda r, x, w, y, h: r.m.add_no_overlap_2d(_intervals(r, x, w), _intervals(r, y, h))),
    "circuit": (_check_circuit, _post_circuit),
    "inverse": (lambda a, b: all(0 <= v < len(b) and b[v] == i for i, v in enumerate(a)),
                lambda r, a, b: r.m.add_inverse([r.num(x).e for x in a], [r.num(x).e for x in b])),
    "table": (lambda v, rows: list(v) in [list(x) for x in rows], lambda r, v, rows: r.m.add_allowed_assignments([r.num(x).e for x in v], rows)),
}


@register
class Constraint(Problem):
    name = "constraint"
    family = "mathematical programming"
    summary = "Universal rule-based model: integers, logic, order, conflicts, soft rules (rosters, timetables, configuration, puzzles)"
    fields = {
        "variables": "{name: [low, high] | 'bool' | {values: [...]} | {size: n or [rows, cols], low, high}}; sized names are lists, indexed from 0",
        "data": "{name: number or (nested) list} usable in every expression",
        "constraints": "list of texts, or {label: text}. Operators: + - * // % ^ = != <= >= < > and or not in; loops: 'all(x[i] <= x[i+1] for i in range(4))'. "
                       "Functions: " + FUNCTIONS,
        "soft": "[[text, penalty], ...]: rules that may be broken at a price; penalties are added to a minimized objective",
        "objective": "expression (omit it if any valid solution will do)", "sense": "min | max",
    }
    example = {"type": "constraint", "comment": "3 nurses, 4 days, one shift per day and nurse: 0 off, 1 day, 2 night",
               "variables": {"s": {"size": [3, 4], "low": 0, "high": 2}},
               "constraints": {"cover": "all(count([s[n][d] for n in range(3)], k) = 1 for d in range(4) for k in [1, 2])",
                               "rest": "all(implies(s[n][d] = 2, s[n][d+1] != 1) for n in range(3) for d in range(3))"},
               "soft": [["s[0][0] = 0", 5], ["s[1][3] != 2", 2]],
               "objective": "max(sum(s[n][d] > 0 for d in range(4)) for n in range(3))", "sense": "min"}

    def load(self, spec):
        shapes = {}
        for name, v in need(spec, "variables").items():
            if not re.fullmatch(r"[A-Za-z_]\w*", name):
                raise SpecError(f'Variable name {name!r} must be a plain word. For a list use {{"size": n}}.')
            size, info = None, v
            if isinstance(v, dict):
                size = v.get("size")
                info = v["values"] if "values" in v else "bool" if v.get("kind") == "bool" else [v.get("low", 0), v.get("high")]
                if info[-1] is None:
                    raise SpecError(f'Variable {name} needs "low" and "high", or "values".')
                values = info if "values" in v else None
            else:
                values = None
            if info == "bool":
                info = [0, 1]
            if not isinstance(info, list) or not info or any(not isinstance(x, int) for x in info) or (values is None and (len(info) != 2 or info[0] > info[1])):
                raise SpecError(f"Variable {name}: give [low, high] in whole numbers, 'bool', or a dict with values or size.")
            size = [size] if isinstance(size, int) else size
            shapes[name] = {"size": size, "lo": min(info), "hi": max(info), "values": values}
        raw = spec.get("constraints") or []
        rules = list(raw.items()) if isinstance(raw, dict) else [(str(t), t) for t in raw]
        rules = [(k, t, parse(t)) for k, t in rules]
        soft = [(str(t), parse(t), w) for t, w in spec.get("soft") or []]
        if any(not isinstance(w, int) or w < 0 for *_, w in soft):
            raise SpecError("Penalties of soft rules must be whole numbers >= 0.")
        sense = spec.get("sense", "min")
        if sense not in ("min", "max"):
            raise SpecError('"sense" must be "min" or "max".')
        if set(shapes) & set(spec.get("data") or {}):
            raise SpecError("A name is used both as a variable and as data.")
        obj = spec.get("objective")
        d = {"vars": shapes, "data": spec.get("data") or {}, "rules": rules, "soft": soft, "obj": None if obj is None else parse(str(obj)), "sense": sense}
        self.build(d)  # surfaces modelling errors before any solving
        return d

    def sense_of(self, d):
        return d["sense"]

    def profile(self, d):
        cells = [math.prod(v["size"] or [1]) for v in d["vars"].values()]
        space = sum(c * math.log10(len(v["values"]) if v["values"] else v["hi"] - v["lo"] + 1) for c, v in zip(cells, d["vars"].values()))
        return {"variables": sum(cells), "constraints": len(d["rules"]), "soft_rules": len(d["soft"]), "log10_search_space": round(space, 1),
                "class": "constraint satisfaction (NP-hard in general)"}

    def build(self, d, skip=()):
        from ortools.sat.python import cp_model

        m, env, flat = cp_model.CpModel(), dict(d["data"]), {}
        for name, v in d["vars"].items():
            dom = cp_model.Domain.from_values(v["values"]) if v["values"] else cp_model.Domain(v["lo"], v["hi"])

            def make(size, label):
                if not size:
                    flat[label] = m.new_int_var_from_domain(dom, label)
                    return Num(flat[label], v["lo"], v["hi"])
                return [make(size[1:], f"{label}[{i}]") for i in range(size[0])]

            env[name] = make(v["size"], name)
        r = Reader(env, cp_model, m)
        for k, (_, text, tree) in enumerate(d["rules"]):
            if k not in skip:
                r.post(r.eval(tree), text)
        goal = r.num(r.eval(d["obj"])).e if d["obj"] is not None else 0
        sign = 1 if d["sense"] == "min" else -1
        for text, tree, w in d["soft"]:
            v = r.eval(tree)
            if isinstance(v, Global):
                raise SpecError(f"{v.name} cannot be a soft rule; write it with comparisons.")
            goal = goal + sign * w * (1 - r.literal(v))
        if d["obj"] is not None or d["soft"]:
            (m.minimize if d["sense"] == "min" else m.maximize)(goal)
        return m, flat

    def steps(self, d, budget):
        def run(ctx):
            solver, cp = cp_solver(ctx)
            m, flat = self.build(d)
            status = solver.solve(m)
            if status == cp.MODEL_INVALID:
                raise SpecError(f"CP-SAT rejected the model: {m.validate()}")
            return cp_outcome(solver, status, cp, lambda: self.nest(d, {k: solver.value(v) for k, v in flat.items()}), sense=d["sense"])

        return 2, [Step("CP-SAT", "Clause learning, linear relaxation and large neighbourhood search in one solver; proves optimality or infeasibility.", run)]

    @staticmethod
    def nest(d, flat):
        def take(size, label):
            return flat[label] if not size else [take(size[1:], f"{label}[{i}]") for i in range(size[0])]

        return {name: take(v["size"], name) for name, v in d["vars"].items()}

    def evaluate(self, d, sol):
        bad, r = [], Reader({**d["data"], **sol})
        for name, v in d["vars"].items():
            cells = sol[name]
            for _ in v["size"] or []:
                cells = [y for x in cells for y in (x if isinstance(x, list) else [x])] if isinstance(cells, list) else cells
            cells = cells if isinstance(cells, list) else [cells]
            if any(not v["lo"] <= x <= v["hi"] or (v["values"] and x not in v["values"]) for x in cells):
                bad.append(f"{name} outside its domain")

        def holds(v):
            return all(map(holds, v)) if isinstance(v, list) else bool(v)

        bad += [f"rule {label}" for label, _, tree in d["rules"] if not holds(r.eval(tree))]
        value = r.eval(d["obj"]) if d["obj"] is not None else 0
        penalty = sum(w for _, tree, w in d["soft"] if not r.eval(tree))
        return float(value + (penalty if d["sense"] == "min" else -penalty)), bad

    def finish(self, d, result):
        if result.status == "infeasible":
            result.details["conflicting_rules"] = self.conflict(d)
            result.details["conflict_meaning"] = "these rules cannot all hold together with the variable domains; dropping any one of them resolves this conflict"
        if result.solution is not None:
            if d["soft"]:
                r = Reader({**d["data"], **result.solution})
                result.details["broken_soft_rules"] = [t for t, tree, _ in d["soft"] if not r.eval(tree)]
            if d["obj"] is None and not d["soft"]:
                result.details["note"] = "No objective was given: this is one valid solution, not the best of several."

    def conflict(self, d, seconds=10.0):
        """Shrink the rules to a set where every rule is needed for the contradiction."""
        import time

        end, n = time.perf_counter() + seconds, len(d["rules"])
        dropped: set = set()
        for k in range(n):
            left = end - time.perf_counter()
            if left <= 0:
                break
            m, _ = self.build(d, dropped | {k})
            m.clear_objective()
            from ortools.sat.python import cp_model

            solver = cp_model.CpSolver()
            solver.parameters.max_time_in_seconds = min(left, 3.0)
            if solver.solve(m) == cp_model.INFEASIBLE:
                dropped.add(k)
        return [d["rules"][k][0] for k in range(n) if k not in dropped]
