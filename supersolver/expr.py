"""Safe math expressions. Text is parsed to an AST and checked against a whitelist; it is
never evaluated as arbitrary Python."""
from __future__ import annotations

import ast
import re

import numpy as np

from .core import SpecError

CONSTANTS = {"pi": np.pi, "e": np.e}
NUMPY_FUNCS = {
    "sin": np.sin, "cos": np.cos, "tan": np.tan, "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan,
    "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh, "exp": np.exp, "log": np.log, "ln": np.log,
    "log10": np.log10, "log2": np.log2, "sqrt": np.sqrt, "abs": np.abs, "floor": np.floor, "ceil": np.ceil,
    "sign": np.sign, "min": lambda *a: np.minimum.reduce(np.broadcast_arrays(*a)),
    "max": lambda *a: np.maximum.reduce(np.broadcast_arrays(*a)),
}
SYMPY_FUNCS = {"sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "exp", "log", "sqrt",
               "factorial", "binomial", "gamma", "floor", "gcd", "lcm"}
ALIASES = {"ln": "log", "comb": "binomial", "C": "binomial", "abs": "Abs", "ceil": "ceiling", "min": "Min",
           "max": "Max"}
_OPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.UAdd, ast.USub, ast.LtE, ast.GtE, ast.Eq,
        ast.Lt, ast.Gt)
_NODES = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Compare, ast.Call, ast.Name, ast.Load, ast.Constant,
          ast.Subscript, ast.Tuple) + _OPS


def normalize(text: str) -> str:
    text = str(text).replace("^", "**").replace("−", "-").replace("×", "*").replace("·", "*")
    text = text.replace("≤", "<=").replace("≥", ">=")
    text = re.sub(r"(?<![<>=!])=(?!=)", "==", text)
    # implicit multiplication after a number: 3x -> 3*x, 2(x+1) -> 2*(x+1); 1e5 stays a number
    return re.sub(r"(?<![\w.\[])(\d+\.?\d*(?:[eE][+-]?\d+)?)\s*(?![eE][+-]?\d)(?=[A-Za-z_(])", r"\1*", text)


_TOKEN = re.compile(r"(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|\w+|\s+|\*\*|//|[<>=!]=|.", re.S)


def _long_sum(source: str) -> ast.AST:
    """Parse a long sum term by term and join the terms as a balanced tree: Python limits how deeply expressions may nest."""
    pieces, ops, depth, last = [[]], [], 0, ""  # pieces of text between the operators at the outermost level
    for tok in _TOKEN.findall(source):
        depth += (tok in "([") - (tok in ")]")
        if depth == 0 and (tok in ("<=", ">=", "==", "<", ">") or (tok in ("+", "-") and last and (last[-1].isalnum() or last[-1] in "_.)]"))):
            pieces.append([])
            ops.append(tok)
        else:
            pieces[-1].append(tok)
        last = tok if tok.strip() else last
    sides, compare = [[]], []
    for op, piece in zip(["+", *ops], pieces):
        if op not in "+-":
            sides.append([])
            compare.append({"<=": ast.LtE, ">=": ast.GtE, "==": ast.Eq, "<": ast.Lt, ">": ast.Gt}[op]())
        node = ast.parse("".join(piece).strip(), mode="eval").body
        sides[-1].append(ast.UnaryOp(ast.USub(), node) if op == "-" else node)

    def join(nodes):
        while len(nodes) > 1:
            nodes = [ast.BinOp(nodes[i], ast.Add(), nodes[i + 1]) if i + 1 < len(nodes) else nodes[i] for i in range(0, len(nodes), 2)]
        return nodes[0]

    body = [join(v) for v in sides]
    return ast.fix_missing_locations(ast.Expression(ast.Compare(body[0], compare, body[1:]) if compare else body[0]))


def parse(text: str) -> ast.AST:
    source = normalize(text).strip()
    if len(source) > 200_000:
        raise SpecError("Expression too long; use the matrix form instead.")
    try:
        tree = _long_sum(source) if len(source) > 2000 else ast.parse(source, mode="eval")
    except SyntaxError as err:
        raise SpecError(f"Cannot parse expression {text!r}: {err.msg}.") from err
    except (RecursionError, MemoryError) as err:
        raise SpecError("The expression is nested too deeply; split it into parts.") from err
    for node in ast.walk(tree):
        if not isinstance(node, _NODES):
            raise SpecError(f"{type(node).__name__} is not allowed in expression {text!r}.")
        if isinstance(node, ast.Constant) and (isinstance(node.value, bool)
                                               or not isinstance(node.value, (int, float))):
            raise SpecError(f"Only numbers are allowed as constants in {text!r}.")
        if isinstance(node, ast.Call) and (not isinstance(node.func, ast.Name) or node.keywords):
            raise SpecError(f"Only plain function calls are allowed in {text!r}.")
        if isinstance(node, ast.Pow):
            continue
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            powers = [n for n in ast.walk(node.right) if isinstance(n, ast.Pow)]
            big = [n for n in ast.walk(node.right) if isinstance(n, ast.Constant) and abs(n.value) > 10_000]
            if big or (powers and not any(isinstance(n, ast.Name) for n in ast.walk(node.right))):
                raise SpecError(f"Exponent too large in {text!r}.")
    return tree


def _subscript_name(node: ast.Subscript) -> str:
    return re.sub(r"\s+", "", ast.unparse(node)).replace("(", "").replace(")", "")


# --- linear expressions ---------------------------------------------------------------------

class Lin:
    """A linear expression: constant + sum(coef * variable)."""

    __slots__ = ("terms", "const")

    def __init__(self, terms=None, const=0.0):
        self.terms, self.const = terms or {}, const

    def combine(self, other: "Lin", k: float) -> "Lin":
        terms = dict(self.terms)
        for name, coef in other.terms.items():
            terms[name] = terms.get(name, 0.0) + k * coef
        return Lin(terms, self.const + k * other.const)

    def scale(self, k: float) -> "Lin":
        return Lin({n: k * c for n, c in self.terms.items()}, k * self.const)


def _lin(node: ast.AST, params: dict, text: str) -> Lin:
    if isinstance(node, ast.Expression):
        return _lin(node.body, params, text)
    if isinstance(node, ast.Constant):
        return Lin(const=float(node.value))
    if isinstance(node, (ast.Name, ast.Subscript)):
        name = node.id if isinstance(node, ast.Name) else _subscript_name(node)
        return Lin(const=float(params[name])) if name in params else Lin({name: 1.0})
    if isinstance(node, ast.UnaryOp):
        value = _lin(node.operand, params, text)
        return value.scale(-1.0) if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp):
        # A long sum is a left-deep chain; walk it iteratively to avoid the recursion limit.
        if isinstance(node.op, (ast.Add, ast.Sub)):
            parts, cur = [], node
            while isinstance(cur, ast.BinOp) and isinstance(cur.op, (ast.Add, ast.Sub)):
                parts.append((cur.right, 1.0 if isinstance(cur.op, ast.Add) else -1.0))
                cur = cur.left
            total = _lin(cur, params, text)
            total = Lin(dict(total.terms), total.const)
            for part, k in reversed(parts):
                item = _lin(part, params, text)
                for name, coef in item.terms.items():
                    total.terms[name] = total.terms.get(name, 0.0) + k * coef
                total.const += k * item.const
            return total
        left, right = _lin(node.left, params, text), _lin(node.right, params, text)
        if isinstance(node.op, ast.Mult) and not (left.terms and right.terms):
            return right.scale(left.const) if not left.terms else left.scale(right.const)
        if isinstance(node.op, ast.Div) and not right.terms:
            if right.const == 0:
                raise SpecError(f"Division by zero in {text!r}.")
            return left.scale(1.0 / right.const)
        if isinstance(node.op, ast.Pow) and not left.terms and not right.terms:
            return Lin(const=left.const ** right.const)
    raise SpecError(f'{text!r} is not linear. Linearize it, or use the type "blackbox" for nonlinear models.')


def linear(text, params: dict | None = None) -> Lin:
    """Parse '3x + 2*y - 1' (or a {name: coef} dict) into a Lin."""
    if isinstance(text, dict):
        return Lin({str(k): float(v) for k, v in text.items()})
    return _lin(parse(text), params or {}, str(text))


def linear_constraint(text: str, params: dict | None = None) -> tuple[dict, float, float]:
    """Parse '2x + y <= 10', 'x == 3' or '1 <= x + y <= 5' into (coefs, low, high)."""
    tree = parse(text).body
    if not isinstance(tree, ast.Compare):
        raise SpecError(f"Constraint {text!r} needs <=, >= or =.")
    if any(isinstance(op, (ast.Lt, ast.Gt)) for op in tree.ops):
        raise SpecError(f"Strict < or > in {text!r} has no optimum; use <= or >= (x < 5 for integers is x <= 4).")
    params = params or {}
    parts = [_lin(node, params, text) for node in [tree.left, *tree.comparators]]
    if len(parts) == 2:
        diff = parts[0].combine(parts[1], -1.0)
        rhs = -diff.const
        op = tree.ops[0]
        low = rhs if isinstance(op, (ast.GtE, ast.Eq)) else -np.inf
        high = rhs if isinstance(op, (ast.LtE, ast.Eq)) else np.inf
        return diff.terms, low, high
    if len(parts) == 3 and not parts[0].terms and not parts[2].terms:
        a, b = parts[0].const - parts[1].const, parts[2].const - parts[1].const
        if all(isinstance(op, ast.LtE) for op in tree.ops):
            return parts[1].terms, a, b
        if all(isinstance(op, ast.GtE) for op in tree.ops):
            return parts[1].terms, b, a
    raise SpecError(f"Cannot read the chained constraint {text!r}; split it in two.")


# --- numeric functions ----------------------------------------------------------------------

def function(text: str, names: list[str]):
    """Compile an expression to f(dict of arrays) -> array, vectorized with NumPy."""
    tree = parse(text)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and node.func.id not in NUMPY_FUNCS:
            raise SpecError(f"Unknown function {node.func.id!r} in {text!r}.")
        if isinstance(node, ast.Subscript):
            raise SpecError(f"Use plain names such as x1 instead of x[1] in {text!r}.")
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    missing = used - set(names) - set(NUMPY_FUNCS) - set(CONSTANTS)
    if missing:
        raise SpecError(f"Unknown variable(s) {sorted(missing)} in {text!r}.")
    code = compile(tree, "<expr>", "eval")
    base = {"__builtins__": {}, **NUMPY_FUNCS, **CONSTANTS}
    return lambda values: eval(code, base, values)  # safe: the tree passed the whitelist above


def violation(text: str, names: list[str]):
    """Compile a constraint to f(values) -> array, <= 0 when satisfied."""
    tree = parse(text).body
    if not isinstance(tree, ast.Compare) or len(tree.ops) != 1:
        raise SpecError(f"Constraint {text!r} needs exactly one of <=, >=, =.")
    diff = function(f"({ast.unparse(tree.left)}) - ({ast.unparse(tree.comparators[0])})", names)
    if isinstance(tree.ops[0], (ast.LtE, ast.Lt)):
        return diff, "ineq"
    if isinstance(tree.ops[0], (ast.GtE, ast.Gt)):
        return (lambda v: -diff(v)), "ineq"
    return diff, "eq"


# --- symbolic expressions -------------------------------------------------------------------

def symbolic(text, assumptions: dict | None = None):
    """Convert to a SymPy expression with exact rationals. An equation becomes left - right."""
    import sympy as sp

    symbols = assumptions if assumptions is not None else {}

    def build(node):
        if isinstance(node, ast.Expression):
            return build(node.body)
        if isinstance(node, ast.Constant):
            return sp.Integer(node.value) if isinstance(node.value, int) else sp.Rational(repr(node.value))
        if isinstance(node, ast.Name):
            if node.id in ("pi", "e") and node.id not in symbols:
                return sp.pi if node.id == "pi" else sp.E
            return symbols.setdefault(node.id, sp.Symbol(node.id, real=True))
        if isinstance(node, ast.UnaryOp):
            return -build(node.operand) if isinstance(node.op, ast.USub) else build(node.operand)
        if isinstance(node, ast.BinOp):
            a, b = build(node.left), build(node.right)
            for kind, fn in ((ast.Add, lambda: a + b), (ast.Sub, lambda: a - b), (ast.Mult, lambda: a * b),
                             (ast.Div, lambda: a / b), (ast.Pow, lambda: a ** b), (ast.Mod, lambda: a % b)):
                if isinstance(node.op, kind):
                    return fn()
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq):
            return build(node.left) - build(node.comparators[0])
        if isinstance(node, ast.Call):
            args = [build(a) for a in node.args]
            if node.func.id == "perm" and len(args) == 2:
                return sp.ff(args[0], args[1])
            name = ALIASES.get(node.func.id, node.func.id)
            if name in SYMPY_FUNCS or name in ALIASES.values():
                if name in ("factorial", "binomial", "gamma") and any(a.is_number and abs(a) > 100_000 for a in args):
                    raise SpecError(f"Argument too large in {text!r}.")
                return getattr(sp, name)(*args)
            raise SpecError(f"Unknown function {node.func.id!r} in {text!r}.")
        raise SpecError(f"{type(node).__name__} is not supported in {text!r}.")

    return build(parse(text)), symbols
