"""Command line: catalog, find, describe, plan, solve, doctor."""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata as meta
import json
import sys
from pathlib import Path

CORE = {"numpy": "numpy", "scipy": "scipy", "pandas": "pandas", "ortools": "ortools", "sympy": "sympy", "networkx": "networkx",
        "scikit-learn": "sklearn", "statsmodels": "statsmodels"}
OPTIONAL = {"pyvrp": "stronger vehicle routing", "numba": "faster tours for large TSPs", "lightgbm": "stronger boosting in forecasts", "timesfm": "foundation model for forecasts", "openpyxl": "reading Excel files"}


def doctor() -> dict:
    found, missing = {}, []
    for package in (*CORE, *OPTIONAL):
        try:
            found[package] = meta.version(package)
        except meta.PackageNotFoundError:
            missing.append(package)
    core_missing = [p for p in missing if p in CORE]
    return {"ready": not core_missing, "python": sys.executable, "version": sys.version.split()[0], "installed": found, "missing_required": core_missing,
            "missing_optional": {p: OPTIONAL[p] for p in missing if p in OPTIONAL},
            **({"fix": "run: python scripts/ss.py setup   (creates a private environment; ask the user first)"} if core_missing else {})}


def shorten(value, limit):
    """Trim long lists for the terminal; --out keeps everything."""
    if isinstance(value, dict):
        items = list(value.items())
        most = max(limit, 30)  # field names must never be cut
        out = {k: shorten(v, limit) for k, v in items[:most]}
        if len(items) > most:
            out["..."] = f"{len(items) - most} more (use --out to save everything)"
        return out
    if isinstance(value, list):
        out = [shorten(v, limit) for v in value[:limit]]
        return out + [f"... {len(value) - limit} more (use --out to save everything)"] if len(value) > limit else out
    return value


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="supersolver", description="Route a problem to the right algorithm, solve it, verify the answer.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("catalog", help="problem types by family; name a family (or all) for one line per type")
    p.add_argument("family", nargs="*")
    p = sub.add_parser("find", help="search the types by English keywords")
    p.add_argument("words", nargs="+")
    p = sub.add_parser("describe", help="fields and a runnable example of a type")
    p.add_argument("type", nargs="+")
    for name, text in (("plan", "show the profile and the chosen algorithms without solving"), ("solve", "solve a spec")):
        p = sub.add_parser(name, help=text)
        p.add_argument("spec", help="JSON file, or - for standard input")
        p.add_argument("--time", type=float, help="time limit in seconds (default 30)")
        if name == "solve":
            p.add_argument("--seed", type=int)
            p.add_argument("--out", help="write the complete result to this file")
            p.add_argument("--max-items", type=int, default=60, help="longest list printed (default 60)")
    sub.add_parser("doctor", help="check the installation")
    a = ap.parse_args(argv)

    def show(obj):
        print(json.dumps(obj, ensure_ascii=False, indent=1))

    if a.cmd == "doctor":
        report = doctor()
        show(report)
        return 0 if report["ready"] else 1
    try:
        importlib.import_module("numpy")
        from . import REGISTRY, SpecError, catalog, find, load_all, plan, solve
        from .core import clean
    except ImportError as err:
        show({"error": f"Missing dependency: {err.name}", **doctor()})
        return 1
    try:
        if a.cmd == "catalog":
            types, want = catalog(), " ".join(a.family).lower()
            if want == "all":
                show(types)
            elif want:
                hits = {f: t for f, t in types.items() if want in f}
                if not hits:
                    raise SpecError(f"Unknown family {want!r}. Families: {', '.join(types)}.")
                show(hits)
            else:
                show({f: " ".join(t) for f, t in types.items()})
        elif a.cmd == "find":
            show(find(" ".join(a.words)) or {"note": "No match. Run catalog, or model it with constraint, lp or blackbox."})
        elif a.cmd == "describe":
            load_all()
            for t in a.type:
                if t not in REGISTRY:
                    raise SpecError(f"Unknown type {t!r}. Run catalog.")
                r = REGISTRY[t]
                show({"type": t, "summary": r.summary, "fields": r.fields, "common_fields": "time_limit, seed, comment", "example": clean(r.example)})
        else:
            text = sys.stdin.read() if a.spec == "-" else Path(a.spec).read_text(encoding="utf-8-sig")
            spec = json.loads(text)
            if a.cmd == "plan":
                show(plan(spec, a.time))
            else:
                full = solve(spec, a.time, a.seed).to_dict()
                if a.out:
                    Path(a.out).write_text(json.dumps(full, ensure_ascii=False, indent=1), encoding="utf-8")
                show(shorten(full, a.max_items))
        return 0
    except json.JSONDecodeError as err:
        show({"error": f"The spec is not valid JSON: {err}"})
    except (SpecError, FileNotFoundError) as err:
        show({"error": str(err)})
    except ImportError as err:
        show({"error": f"Missing dependency: {err.name}", **doctor()})
    return 2
