"""Electrical, electronics and control: circuits, power flow, unit commitment, batteries, PID tuning, stability, filters, parts selection."""
from __future__ import annotations

import itertools
import math
import re

import numpy as np

from . import expr
from .analytic import Analytic
from .core import TIERS, Outcome, Problem, Result, SpecError, Step, matrix, need, register, vector
from .data import Statistical
from .linear import Builder, LinearBacked, diagnose, highs

FAMILY = "electrical and control"
SUFFIX = {"f": 1e-15, "p": 1e-12, "n": 1e-9, "u": 1e-6, "µ": 1e-6, "m": 1e-3, "k": 1e3, "meg": 1e6, "g": 1e9, "t": 1e12}


def quantity(text) -> float:
    """'4.7k' -> 4700, '10u' -> 1e-5, '2meg' -> 2e6 (SPICE notation)."""
    if isinstance(text, (int, float)):
        return float(text)
    m = re.fullmatch(r"\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*(meg|[fpnuµmkgtMGT]?)[a-zA-ZΩ]*\s*", str(text))
    if not m:
        raise SpecError(f"Cannot read the value {text!r}; write 4.7k, 10u or 2meg.")
    unit = m.group(2)
    return float(m.group(1)) * (1e6 if unit == "M" else SUFFIX[unit.lower()] if unit else 1.0)


@register
class Circuit(Analytic):
    name = "circuit"
    family = FAMILY
    summary = "Analog circuit from a netlist: DC operating point, AC frequency response, or transient; R, L, C, sources, diodes, ideal op-amps"
    method = "modified nodal analysis"
    fields = {"netlist": "lines such as 'R1 in out 1k', 'C1 out 0 100n', 'L1 a b 10m', 'V1 in 0 5', 'I1 0 a 2m', 'D1 a k', 'E1 p n cp cn gain' (voltage controlled voltage), "
              "'G1 p n cp cn S' (voltage controlled current), 'U1 out plus minus' (ideal op-amp). Node 0 is ground; M = mega, m = milli",
              "analysis": "dc | ac | transient", "ac_source": "source with amplitude 1 (ac; default: first V or I)", "frequencies": "[f_low, f_high] or list in Hz (ac)", "output": "node or [nodes]",
              "sources": "{name: expression in t} (transient), e.g. {'V1': '5*sin(2*pi*50*t)'}", "time": "simulated seconds (transient)", "step": "time step (default time/2000)", "diode": "{is: 1e-14, n: 1}"}
    example = {"type": "circuit", "netlist": ["V1 in 0 5", "R1 in out 1k", "R2 out 0 2k", "C1 out 0 100n"], "analysis": "dc"}

    def assemble(self, data):
        rows = [ln.split() for ln in need(data, "netlist") if str(ln).strip() and not str(ln).startswith("*")]
        count = {"R": 4, "C": 4, "L": 4, "V": 4, "I": 4, "D": 3, "E": 6, "G": 6, "U": 4}
        for r in rows:
            if r[0][0].upper() not in count or len(r) < count[r[0][0].upper()]:
                raise SpecError(f"Cannot read the netlist line {' '.join(r)!r}.")
        if len({r[0] for r in rows}) < len(rows):
            raise SpecError("Every part needs its own name.")
        used = {"D": 2, "E": 4, "G": 4, "U": 3}
        nodes = list(dict.fromkeys(n for r in rows for n in r[1:1 + used.get(r[0][0].upper(), 2)] if n != "0"))
        if not any("0" in r[1:5] for r in rows):
            raise SpecError("The circuit needs a ground node called 0.")
        branch = [r[0] for r in rows if r[0][0].upper() in "VLEU"]
        N = len(nodes) + len(branch)
        at = {**{n: i for i, n in enumerate(nodes)}, "0": N}  # ground uses a spare row that is cut off below
        G, C, src, diodes = np.zeros((N + 1, N + 1)), np.zeros((N + 1, N + 1)), {}, []
        for r in rows:
            kind, a, b = r[0][0].upper(), at[r[1]], at[r[2]]
            if kind in "RC":
                v = quantity(r[3])
                if v <= 0:
                    raise SpecError(f"{r[0]} must be positive.")
                M, g = (G, 1 / v) if kind == "R" else (C, v)
                M[a, a] += g
                M[b, b] += g
                M[a, b] -= g
                M[b, a] -= g
            elif kind == "I":  # current flows from the first node through the source to the second
                src[r[0]] = ([(a, -1.0), (b, 1.0)], quantity(r[3]))
            elif kind == "D":
                diodes.append((r[0], a, b))
            elif kind == "G":
                c, d, g = at[r[3]], at[r[4]], quantity(r[5])
                G[a, c] += g
                G[a, d] -= g
                G[b, c] -= g
                G[b, d] += g
            else:
                k = len(nodes) + branch.index(r[0])
                G[a, k] += 1
                if kind == "U":  # ideal op-amp: output node, then the inputs, which are forced to the same voltage
                    G[k, at[r[2]]] += 1
                    G[k, at[r[3]]] -= 1
                    continue
                G[b, k] -= 1
                G[k, a] += 1
                G[k, b] -= 1
                if kind == "V":
                    src[r[0]] = ([(k, 1.0)], quantity(r[3]))
                elif kind == "L":
                    C[k, k] -= quantity(r[3])
                else:
                    c, d, g = at[r[3]], at[r[4]], quantity(r[5])
                    G[k, c] -= g
                    G[k, d] += g
        info = data.get("diode") or {}
        return rows, nodes, branch, G[:N, :N], C[:N, :N], src, diodes, (float(info.get("is", 1e-14)), float(info.get("n", 1)) * 0.025852), at

    @staticmethod
    def rhs(src, N, values):
        b = np.zeros(N + 1, dtype=complex if any(isinstance(v, complex) for v in values.values()) else float)
        for k, v in values.items():
            for row, sign in src[k][0]:
                b[row] += sign * v
        return b[:N]

    @staticmethod
    def newton(A, b, diodes, par, x):
        """Solve A x + diode currents = b."""
        N, (Is, Vt) = len(b), par
        if not diodes:
            return np.linalg.solve(A, b)
        crit = Vt * math.log(Vt / (math.sqrt(2) * Is))
        old = [None] * len(diodes)
        for it in range(500):
            J, r = np.zeros((N + 1, N + 1)), np.zeros(N + 1)
            J[:N, :N], r[:N] = A, b
            full = np.r_[x, 0.0]
            for k, (_, a, c) in enumerate(diodes):
                v = full[a] - full[c]
                last = old[k] if old[k] is not None else 0.0
                if v > crit and abs(v - last) > 2 * Vt:  # SPICE junction limiting keeps the exponential in range
                    v = last + Vt * math.log(1 + (v - last) / Vt) if last > 0 and v > last else (crit if last <= 0 else v)
                old[k] = v
                e = math.exp(min(v / Vt, 200))
                g, i = Is / Vt * e + 1e-12, Is * (e - 1)
                eq = i - g * v
                for p, q, s in ((a, a, g), (c, c, g), (a, c, -g), (c, a, -g)):
                    J[p, q] += s
                r[a] -= eq
                r[c] += eq
            new = np.linalg.solve(J[:N, :N], r[:N])
            full = np.r_[new, 0.0]
            if it and np.abs(new - x).max() < 1e-9 * (1 + np.abs(new).max()) and all(abs(full[a] - full[c] - v) < 1e-7 for (_, a, c), v in zip(diodes, old)):
                return new
            x = new
        raise SpecError("The operating point did not converge; check the diode directions and source values.")

    def solve(self, data, budget, seed):
        rows, nodes, branch, G, C, src, diodes, par, at = self.assemble(data)
        N, kind = len(G), data.get("analysis", "dc")
        out = data.get("output") or nodes
        out = [str(o) for o in (out if isinstance(out, list) else [out])]
        if any(o not in at for o in out):
            raise SpecError(f"Unknown output node; nodes are {', '.join(nodes)}.")
        try:
            dc_b = self.rhs(src, N, {k: v for k, (_, v) in src.items()})
            if kind == "dc":
                x = self.newton(G, dc_b, diodes, par, np.zeros(N))
                full, power, cur = np.r_[x, 0.0], {}, {}
                for r in rows:  # power balance: an independent check of the solution
                    t, v = r[0][0].upper(), full[at[r[1]]] - (full[at[r[2]]] if r[0][0].upper() != "U" else 0.0)
                    if r[0] in branch:
                        i = x[len(nodes) + branch.index(r[0])]
                    else:
                        i = {"R": lambda: v / quantity(r[3]), "C": lambda: 0.0, "I": lambda: quantity(r[3]), "D": lambda: par[0] * (math.exp(min(v / par[1], 200)) - 1),
                             "G": lambda: quantity(r[5]) * (full[at[r[3]]] - full[at[r[4]]])}[t]()
                    cur[r[0]], power[r[0]] = i, v * i
                res = self.answer({"voltages": {o: full[at[o]] for o in out}, "currents": cur}, None, method="modified nodal analysis" + (" + Newton iteration" if diodes else ""), power_absorbed=power,
                                  sign_rule="current flows from the first to the second node through the part; a source that delivers power shows a negative value")
                scale = max(1e-12, sum(abs(p) for p in power.values()))
                res.verification = {"passed": abs(sum(power.values())) < 1e-6 * scale, "how": "absorbed and delivered power recomputed part by part and compared"}
                return res
            if kind == "ac":
                f = data.get("frequencies") or [1, 1e6]
                f = np.geomspace(quantity(f[0]), quantity(f[1]), 400) if len(f) == 2 else np.array([quantity(v) for v in f])
                name = data.get("ac_source") or next((r[0] for r in rows if r[0][0].upper() in "VI"), None)
                if name not in src:
                    raise SpecError("ac_source must be a V or I source of the netlist.")
                A = G.copy()
                if diodes:
                    x = np.r_[self.newton(G, dc_b, diodes, par, np.zeros(N)), 0.0]
                    B = np.pad(A, (0, 1))
                    for _, a, c in diodes:
                        g = par[0] / par[1] * math.exp(min((x[a] - x[c]) / par[1], 200)) + 1e-12
                        for p, q, s in ((a, a, g), (c, c, g), (a, c, -g), (c, a, -g)):
                            B[p, q] += s
                    A = B[:N, :N]
                b = self.rhs(src, N, {name: 1.0})
                H = np.array([np.linalg.solve(A + 2j * math.pi * w * C, b) for w in f])
                sol, curves = {}, {}
                for o in out:
                    h = H[:, at[o]]
                    db = 20 * np.log10(np.maximum(np.abs(h), 1e-300))
                    k = int(np.argmax(db))
                    edges = [float(np.exp(np.interp(0, *zip(*sorted([(db[i] - db[k] + 3.0103, math.log(f[i])), (db[i + 1] - db[k] + 3.0103, math.log(f[i + 1]))])))))
                             for i in range(len(f) - 1) if (db[i] - db[k] + 3.0103) * (db[i + 1] - db[k] + 3.0103) < 0]
                    sol[o] = {"peak_gain_db": db[k], "peak_frequency": f[k], "minus_3db_frequencies": edges}
                    pick = np.unique(np.linspace(0, len(f) - 1, min(len(f), 25)).astype(int))
                    curves[o] = [{"f": f[i], "gain_db": db[i], "phase_deg": math.degrees(np.angle(h[i]))} for i in pick]
                return self.answer(sol, None, method="AC small-signal nodal analysis", response=curves)
            if kind != "transient":
                raise SpecError("analysis must be dc, ac or transient.")
            T = quantity(need(data, "time"))
            dt = quantity(data["step"]) if data.get("step") else T / 2000
            steps = int(round(T / dt))
            if steps > 200_000:
                raise SpecError("More than 200000 time steps; use a larger step.")
            wave = {k: expr.function(v, ["t"]) for k, v in (data.get("sources") or {}).items()}
            if set(wave) - set(src):
                raise SpecError("sources names an unknown source.")
            b_at = lambda t: self.rhs(src, N, {k: float(wave[k]({"t": t})) if k in wave else v for k, (_, v) in src.items()})  # noqa: E731
            # start from rest: capacitors empty, inductors without current
            x, ts, xs = np.zeros(N), np.arange(steps + 1) * dt, np.zeros((steps + 1, N))
            be = G + C / dt
            for n in range(1, steps + 1):
                if n <= 2:  # two implicit Euler steps damp the inconsistent start
                    x = self.newton(be, b_at(ts[n]) + C @ x / dt, diodes, par, x)
                else:  # second-order backward differences
                    x = self.newton(G + 1.5 * C / dt, b_at(ts[n]) + C @ (2 * xs[n - 1] - 0.5 * xs[n - 2]) / dt, diodes, par, x)
                xs[n] = x
        except np.linalg.LinAlgError as err:
            raise SpecError("The circuit equations have no unique solution: look for floating nodes, loops of voltage sources, or an op-amp without feedback.") from err
        tail = slice(steps // 2, None)
        sol = {o: {"final": xs[-1, at[o]], "max": xs[1:, at[o]].max(), "min": xs[1:, at[o]].min(), "mean_second_half": xs[tail, at[o]].mean(), "ripple_second_half": float(np.ptp(xs[tail, at[o]]))} for o in out}
        pick = np.unique(np.linspace(0, steps, 41).astype(int))
        return self.answer(sol, None, "estimate", "transient analysis (BDF2)", waveforms={"t": ts[pick], **{o: xs[pick, at[o]] for o in out}}, step=dt, start="capacitors empty, inductors without current",
                           note="Halve the step and compare if the accuracy matters.")


@register
class PowerFlow(Analytic):
    name = "power_flow"
    family = FAMILY
    summary = "AC load flow of a grid: bus voltages, line loading, losses, limit violations (Newton-Raphson)"
    method = "Newton-Raphson AC power flow"
    fields = {"buses": "{name: {kind: slack | pv | pq, v (per unit), p_load, q_load, p_gen, q_gen, q_min, q_max, shunt_b}}, powers in MW and Mvar", "lines": "[{from, to, r, x, b, tap, limit (MVA)}, ...] in per unit", "base_mva": "default 100"}
    example = {"type": "power_flow", "buses": {"1": {"kind": "slack", "v": 1.05}, "2": {"p_load": 256.6, "q_load": 110.2}, "3": {"p_load": 138.6, "q_load": 45.2}},
               "lines": [{"from": "1", "to": "2", "r": 0.02, "x": 0.04}, {"from": "1", "to": "3", "r": 0.01, "x": 0.03}, {"from": "2", "to": "3", "r": 0.0125, "x": 0.025}]}

    def solve(self, data, budget, seed):
        bus, base = need(data, "buses"), float(data.get("base_mva", 100))
        names, idx = list(bus), {k: i for i, k in enumerate(bus)}
        n, kind = len(names), [b.get("kind", "pq") for b in bus.values()]
        if kind.count("slack") != 1:
            raise SpecError("Exactly one bus must be of kind slack.")
        get = lambda key, default=0.0: np.array([float(b.get(key, default)) for b in bus.values()])  # noqa: E731
        Y, lines = np.diag(1j * get("shunt_b")).astype(complex), []
        for v in need(data, "lines"):
            if v["from"] not in idx or v["to"] not in idx:
                raise SpecError(f"Line {v['from']}-{v['to']} uses an unknown bus.")
            i, j, y, sh, tap = idx[v["from"]], idx[v["to"]], 1 / complex(float(v.get("r", 0)), float(v["x"])), 0.5j * float(v.get("b", 0)), float(v.get("tap") or 1)
            lines.append((i, j, y, sh, tap, v))
            Y[i, i] += (y + sh) / tap ** 2
            Y[j, j] += y + sh
            Y[i, j] -= y / tap
            Y[j, i] -= y / tap
        P, Q0 = (get("p_gen") - get("p_load")) / base, (get("q_gen") - get("q_load")) / base
        lo, hi, qd = get("q_min", -np.inf) / base, get("q_max", np.inf) / base, get("q_load") / base
        fixed, note = {}, []
        for _ in range(2 * n + 1):  # generators that hit a reactive limit become load buses
            pv = [i for i in range(n) if kind[i] == "pv" and i not in fixed]
            pq = [i for i in range(n) if kind[i] == "pq" or i in fixed]
            Q = Q0.copy()
            for i, q in fixed.items():
                Q[i] = q - qd[i]
            V = np.array([float(b.get("v", 1)) if k != "pq" and i not in fixed else 1.0 for i, (b, k) in enumerate(zip(bus.values(), kind))]).astype(complex)
            ns = sorted(pv + pq)
            for it in range(40):
                S = V * np.conj(Y @ V)
                mis = np.r_[(S.real - P)[ns], (S.imag - Q)[pq]]
                if np.abs(mis).max(initial=0) < 1e-10:
                    break
                dV, I = np.diag(V / np.abs(V)), np.diag(np.conj(Y @ V))
                dSa, dSm = 1j * np.diag(V) @ np.conj(np.diag(Y @ V) - Y @ np.diag(V)), np.diag(V) @ np.conj(Y @ dV) + I @ dV
                J = np.block([[dSa.real[np.ix_(ns, ns)], dSm.real[np.ix_(ns, pq)]], [dSa.imag[np.ix_(pq, ns)], dSm.imag[np.ix_(pq, pq)]]])
                try:
                    dx = np.linalg.solve(J, -mis)
                except np.linalg.LinAlgError:
                    dx = np.full(len(mis), np.nan)
                ang, mag = np.angle(V), np.abs(V)
                ang[ns] += dx[:len(ns)]
                mag[pq] += dx[len(ns):]
                V = mag * np.exp(1j * ang)
                if not np.isfinite(V).all() or mag.max() > 10:
                    break
            else:
                V = np.full(n, np.nan)
            if not np.isfinite(V).all() or np.abs((V * np.conj(Y @ V)).real - P)[ns].max(initial=0) > 1e-6:
                return Result(self.name, "no_solution", method=self.method, tier=TIERS[1], warnings=["No operating point was found: the grid is probably loaded beyond its voltage stability limit, or the data is wrong."])
            S = V * np.conj(Y @ V)
            qg = S.imag + qd
            bad = [i for i in pv if qg[i] > hi[i] + 1e-9 or qg[i] < lo[i] - 1e-9]
            if not bad:
                break
            for i in bad:
                fixed[i] = hi[i] if qg[i] > hi[i] else lo[i]
                note.append(f"{names[i]} reaches its reactive limit and no longer holds its voltage")
        flows, loss, warn = [], 0j, list(note)
        for i, j, y, sh, tap, v in lines:
            a = V[i] * np.conj((V[i] / tap - V[j]) * y / tap + V[i] * sh / tap ** 2)
            b = V[j] * np.conj((V[j] - V[i] / tap) * y + V[j] * sh)
            loss += a + b
            use = max(abs(a), abs(b)) * base
            flows.append({"line": f"{names[i]}-{names[j]}", "p_from": a.real * base, "q_from": a.imag * base, "loss_mw": (a + b).real * base, "mva": use, **({"loading": use / float(v["limit"])} if v.get("limit") else {})})
            if v.get("limit") and use > float(v["limit"]):
                warn.append(f"Line {names[i]}-{names[j]} is overloaded ({use / float(v['limit']):.0%}).")
        mag = np.abs(V)
        warn += [f"Voltage at {names[i]} is {mag[i]:.3f} per unit, outside 0.95-1.05." for i in range(n) if not 0.95 - 1e-9 <= mag[i] <= 1.05 + 1e-9]
        table = {k: {"v": mag[i], "angle_deg": math.degrees(np.angle(V[i])), "p_gen": (S[i].real * base + float(bus[k].get("p_load", 0))), "q_gen": S[i].imag * base + float(bus[k].get("q_load", 0))} for i, k in enumerate(names)}
        res = self.answer({"buses": table, "losses_mw": loss.real * base}, loss.real * base, "exact", iterations=it, lines=flows, objective_meaning="active power losses", warnings=warn)
        res.verification = {"passed": abs(S.real.sum() - loss.real) < 1e-7, "how": "generation minus load equals the losses summed line by line"}
        return res


@register
class UnitCommitment(Problem):
    name = "unit_commitment"
    family = FAMILY
    summary = "Which generators run and how much they produce each hour at least cost: economic dispatch, start-ups, ramps, minimum up/down times, reserve, renewables"
    fields = {"units": "{name: {min, max, cost: [fixed per hour, per MWh, per MWh^2], start_cost, cold_start_cost, cold_after (a start after more than this many hours off is cold), min_up, min_down, ramp, on (hours on before, negative = off), must_run}}", "demand": "MW, number or list per hour",
              "reserve": "spinning reserve in MW, number or list", "renewables": "{name: [available MW per hour]} (free, may be curtailed)", "shortage_cost": "price of unserved MWh (default: demand must be met)"}
    example = {"type": "unit_commitment", "units": {"coal": {"min": 150, "max": 600, "cost": [561, 7.92, 0.001562], "start_cost": 4000, "min_up": 4, "min_down": 4}, "gas": {"min": 100, "max": 400, "cost": [310, 7.85, 0.00194], "start_cost": 1500},
               "peaker": {"min": 50, "max": 200, "cost": [78, 7.97, 0.00482], "start_cost": 200}}, "demand": [450, 530, 850, 1000, 850, 600]}

    def load(self, spec):
        dem = need(spec, "demand")
        dem = vector(dem if isinstance(dem, list) else [dem], "demand", minimum=0)
        T, units = len(dem), {}
        for k, v in need(spec, "units").items():
            c = [*map(float, v.get("cost") or [0]), 0.0, 0.0][:3]
            u = {"lo": float(v.get("min", 0)), "hi": float(need({"type": self.name, **v}, "max")), "c": c, "start": float(v.get("start_cost", 0)), "cold": float(v.get("cold_start_cost", v.get("start_cost", 0))), "after": int(v.get("cold_after", 0)), "up": int(v.get("min_up", 1)), "down": int(v.get("min_down", 1)),
                 "ramp": v.get("ramp"), "on": v.get("on"), "must": bool(v.get("must_run"))}
            if not 0 <= u["lo"] <= u["hi"] or c[2] < 0 or u["cold"] < u["start"]:
                raise SpecError(f"{k}: need 0 <= min <= max, a quadratic cost term >= 0, and cold_start_cost >= start_cost.")
            units[k] = u
        r = spec.get("reserve", 0)
        ren = {k: vector(v, k, T, 0) for k, v in (spec.get("renewables") or {}).items()}
        return {"u": units, "d": dem, "T": T, "r": vector(r if isinstance(r, list) else [r] * T, "reserve", T, 0), "ren": ren, "voll": spec.get("shortage_cost")}

    def profile(self, d):
        return {"units": len(d["u"]), "hours": d["T"], "class": "MIP (NP-hard)" if d["T"] > 1 or any(u["lo"] for u in d["u"].values()) else "convex (polynomial)"}

    def model(self, d, cuts):
        """Three-binary formulation (on, start, stop) with the tight minimum up/down inequalities; quadratic costs enter as tangents from below."""
        b, T, at = Builder("min"), d["T"], {}
        for k, u in d["u"].items():
            for t in range(T):
                on = at["on", k, t] = b.var(f"on[{k},{t}]", int(u["must"]), 1, True, u["c"][0] + u["c"][1] * u["lo"])
                st, sp = at["st", k, t], at["sp", k, t] = b.var(f"start[{k},{t}]", 0, 1, True, u["start"]), b.var(f"stop[{k},{t}]", 0, 1, True)
                p = at["p", k, t] = b.var(f"p[{k},{t}]", 0, u["hi"] - u["lo"], False, u["c"][1])  # output above the minimum
                b.row([(p, 1), (on, u["lo"] - u["hi"])], hi=0)
                if u["c"][2]:
                    z = at["z", k, t] = b.var(f"z[{k},{t}]", 0, np.inf, False, u["c"][2])  # z >= output^2
                    for x in sorted({*np.linspace(u["lo"], u["hi"], 9), *cuts.get((k, t), ())}):  # z >= 2 x P - x^2 while running
                        b.row([(z, 1), (p, -2 * x), (on, x * x - 2 * x * u["lo"])], lo=0)
                before = None if u["on"] is None else int(u["on"] > 0)
                off = 10 ** 6 if u["on"] is None else max(0, -u["on"])  # hours off before the first hour
                if u["cold"] > u["start"] and (t > u["after"] or (before == 0 and off + t > u["after"]) or before is None):
                    w = b.var(f"cold[{k},{t}]", 0, 1, False, u["cold"] - u["start"])  # 1 if the unit starts and has been off for more than cold_after hours
                    b.row([(w, 1), (st, -1)] + [(at["on", k, i], 1) for i in range(max(0, t - u["after"] - 1), t)], lo=0)
                if t:
                    b.row([(on, 1), (at["on", k, t - 1], -1), (st, -1), (sp, 1)], 0, 0)
                elif before is not None:
                    b.row([(on, 1), (st, -1), (sp, 1)], before, before)
                else:
                    b.row([(st, 1), (sp, 1)], hi=0)  # state before the first hour unknown: no start is charged
                b.row([(at["st", k, i], 1) for i in range(max(0, t - u["up"] + 1), t + 1)] + [(on, -1)], hi=0)
                b.row([(at["sp", k, i], 1) for i in range(max(0, t - u["down"] + 1), t + 1)] + [(on, 1)], hi=1)
                if u["on"] is not None and ((u["on"] > 0 and t < u["up"] - u["on"]) or (u["on"] < 0 and t < u["down"] + u["on"])):
                    b.row([(on, 1)], before, before, f"{k} must keep its state in hour {t + 1}")
                if u["ramp"] is not None and t:
                    R = float(u["ramp"])
                    b.row([(p, 1), (at["p", k, t - 1], -1)], -R, R, f"ramp of {k} in hour {t + 1}")
        for t in range(T):
            supply = [(at["on", k, t], u["lo"]) for k, u in d["u"].items()] + [(at["p", k, t], 1) for k in d["u"]]
            supply += [(b.var(f"ren[{k},{t}]", 0, v[t]), 1) for k, v in d["ren"].items()]
            if d["voll"] is not None:
                supply.append((b.var(f"short[{t}]", 0, d["d"][t], False, float(d["voll"])), 1))
            b.row(supply, d["d"][t], d["d"][t], f"demand in hour {t + 1}")
            if d["r"][t]:
                b.row([(at["on", k, t], u["hi"] - u["lo"]) for k, u in d["u"].items()] + [(at["p", k, t], -1) for k in d["u"]], lo=d["r"][t], label=f"reserve in hour {t + 1}")
        return b.build()

    def steps(self, d, budget):
        def run(ctx):
            import time

            end, cuts, best, value, bound = ctx.deadline(), {}, None, math.inf, None
            for r in range(30):  # refine the tangents where the last solution sits
                model = self.model(d, cuts)
                out, x = highs(model, end - time.perf_counter(), gap=1e-6)
                if out.infeasible or x is None:
                    return out if best is None else Outcome(best, bound)
                bound = out.bound if bound is None or (out.bound is not None and out.bound > bound) else bound
                get = dict(zip(model.names, x))
                sol = {"units": {k: [float(get[f"on[{k},{t}]"] * u["lo"] + get[f"p[{k},{t}]"]) if get[f"on[{k},{t}]"] > 0.5 else None for t in range(d["T"])] for k, u in d["u"].items()},
                       "renewables": {k: [float(get[f"ren[{k},{t}]"]) for t in range(d["T"])] for k in d["ren"]}, "short": [float(get.get(f"short[{t}]", 0)) for t in range(d["T"])]}
                cost = self.evaluate(d, sol)[0]
                if cost < value:
                    best, value = sol, cost
                if time.perf_counter() > end or (bound is not None and value - bound <= 1e-7 * abs(value)):
                    break
                for k in d["u"]:
                    for t, p in enumerate(sol["units"][k]):
                        if p is not None:
                            cuts.setdefault((k, t), set()).add(round(p, 6))
            return Outcome(best, bound, note=f"{r + 1} refinement rounds")

        return 2, [Step("HiGHS on the tight three-binary model", "Quadratic costs are approximated from below by tangents and refined, so the bound stays valid.", run)]

    def evaluate(self, d, sol):
        total, bad, T, spare = 0.0, [], d["T"], np.zeros(d["T"])
        supply = np.sum([np.zeros(T), *map(np.array, sol["renewables"].values())], axis=0) + np.array(sol["short"])
        for k, u in d["u"].items():
            row, before = sol["units"][k], u["on"]
            on = [p is not None for p in row]
            state = [on[0] if before is None else before > 0] + on
            run = 10 ** 6 if before is None else abs(int(before))
            for t, p in enumerate(row):
                if state[t + 1] != state[t]:
                    if run < (u["up"] if state[t] else u["down"]):
                        bad.append(f"{k} switches too early in hour {t + 1}")
                    total, run = total + ((u["cold"] if run > u["after"] else u["start"]) if state[t + 1] else 0), 0
                run += 1
                if p is None:
                    if u["must"]:
                        bad.append(f"{k} must run")
                    continue
                if not u["lo"] - 1e-5 * (1 + u["hi"]) <= p <= u["hi"] * (1 + 1e-6) + 1e-6:
                    bad.append(f"{k} outside its limits in hour {t + 1}")
                total += u["c"][0] + u["c"][1] * p + u["c"][2] * p * p
                supply[t] += p
                spare[t] += u["hi"] - p
                if u["ramp"] is not None and t:
                    a, c = max(0, p - u["lo"]), max(0, row[t - 1] - u["lo"]) if row[t - 1] is not None else 0
                    if abs(a - c) > float(u["ramp"]) * (1 + 1e-6) + 1e-5:
                        bad.append(f"{k} ramps too fast in hour {t + 1}")
        tol = 1e-5 * (1 + d["d"])
        if (np.abs(supply - d["d"]) > tol).any():
            bad.append("supply and demand differ")
        if (spare < d["r"] - tol).any():
            bad.append("reserve too small")
        if any((np.array(v) > d["ren"][k] + 1e-6).any() for k, v in sol["renewables"].items()):
            bad.append("more renewable power than available")
        return total + float(d["voll"] or 0) * sum(sol["short"]), bad

    def finish(self, d, result):
        if result.status == "infeasible":
            result.details["smallest_fix"] = diagnose(self.model(d, {}))
        if result.solution is not None:
            result.details["objective_meaning"] = "total cost; null means the unit is off"
            price = []
            for t in range(d["T"]):  # marginal cost of a unit that can still move
                inner = [u["c"][1] + 2 * u["c"][2] * result.solution["units"][k][t] for k, u in d["u"].items() if (p := result.solution["units"][k][t]) is not None and u["lo"] + 1e-4 < p < u["hi"] - 1e-4]
                price.append(max(inner) if inner else None)
            result.details["marginal_cost"] = price


@register
class Battery(LinearBacked):
    name = "battery"
    family = FAMILY
    summary = "Battery (and solar) schedule or size at least cost: time-of-use prices, own consumption, peak charges, wear"
    fields = {"load": "kWh used per step", "solar": "kWh produced per step", "buy_price": "per kWh, number or list", "sell_price": "per kWh fed in (default 0)", "energy": "battery kWh; leave out to size it", "power": "battery kW; leave out to size it",
              "energy_cost": "sizing: cost per kWh of capacity for this horizon", "power_cost": "sizing: per kW", "max_energy": "sizing limit", "efficiency": "round trip, default 0.9", "wear_cost": "per kWh discharged", "start": "initial charge as a share, default 0.5; the end charge must not be lower",
              "peak_charge": "per kW of the highest purchase", "grid_limit": "kW", "step_hours": "default 1"}
    example = {"type": "battery", "load": [2, 2, 2, 2, 2, 3, 4, 5, 4, 3, 3, 3, 3, 3, 3, 4, 5, 7, 8, 8, 6, 4, 3, 2], "solar": [0, 0, 0, 0, 0, 0, 1, 2, 4, 6, 7, 8, 8, 7, 6, 4, 2, 1, 0, 0, 0, 0, 0, 0],
               "buy_price": [1.2] * 6 + [2.0] * 11 + [3.5] * 5 + [1.2] * 2, "sell_price": 0.8, "energy": 10, "power": 5, "efficiency": 0.9, "wear_cost": 0.1}

    def load(self, spec):
        load = vector(need(spec, "load"), "load", minimum=0)
        T = len(load)
        row = lambda key, default: vector(spec.get(key, default) if isinstance(spec.get(key, default), list) else [spec.get(key, default)] * T, key, T)  # noqa: E731
        d = {"load": load, "sun": row("solar", 0), "buy": row("buy_price", need(spec, "buy_price")), "sell": row("sell_price", 0), "T": T, "E": spec.get("energy"), "P": spec.get("power"), "ce": float(spec.get("energy_cost", 0)), "cp": float(spec.get("power_cost", 0)),
             "eta": math.sqrt(float(spec.get("efficiency", 0.9))), "wear": float(spec.get("wear_cost", 0)), "s0": float(spec.get("start", 0.5)), "peak": float(spec.get("peak_charge", 0)), "grid": spec.get("grid_limit"), "dt": float(spec.get("step_hours", 1)), "top": spec.get("max_energy")}
        if d["E"] is None and not d["ce"]:
            raise SpecError("Give energy, or energy_cost so that the size can be optimized.")
        if d["P"] is None and not d["cp"] and d["E"] is None:
            raise SpecError("Give power, or power_cost so that the size can be optimized.")
        d["logic"] = (d["sell"] > d["buy"] + 1e-12) | (d["buy"] < 0)  # hours in which buying and selling at once would pay
        return d

    def profile(self, d):
        return {"steps": d["T"], "sizing": d["E"] is None or d["P"] is None, "class": "MIP" if d["logic"].any() else "LP (polynomial)"}

    def to_model(self, d):
        b, T, inf = Builder("min"), d["T"], np.inf
        E = b.var("energy", 0 if d["E"] is None else d["E"], (inf if d["top"] is None else d["top"]) if d["E"] is None else d["E"], False, d["ce"])
        P = b.var("power", 0 if d["P"] is None else d["P"], inf if d["P"] is None else d["P"], False, d["cp"])
        top = b.var("peak", 0, inf if d["grid"] is None else float(d["grid"]), False, d["peak"])
        big = float((d["load"] + d["sun"]).max() * 2 + (d["P"] if d["P"] is not None else 10 * (d["load"].max() + d["sun"].max())) * d["dt"] * 2 + 1)
        soc = None
        for t in range(T):
            ch, dis = b.var(f"ch[{t}]"), b.var(f"dis[{t}]", cost=d["wear"])
            buy, sell, cut, s = b.var(f"buy[{t}]", cost=d["buy"][t]), b.var(f"sell[{t}]", cost=-max(0.0, d["sell"][t])), b.var(f"cut[{t}]", 0, d["sun"][t]), b.var(f"soc[{t}]")
            b.row([(buy, 1), (dis, 1), (sell, -1), (ch, -1), (cut, -1)], lo=d["load"][t] - d["sun"][t], hi=d["load"][t] - d["sun"][t])
            b.row([(ch, 1), (dis, 1), (P, -d["dt"])], hi=0)
            b.row([(s, 1), (E, -1)], hi=0)
            b.row([(s, 1), (ch, -d["eta"]), (dis, 1 / d["eta"])] + ([(soc, -1)] if soc is not None else [(E, -d["s0"])]), 0, 0)
            b.row([(buy, 1), (top, -d["dt"])], hi=0, label=f"grid limit in step {t + 1}")
            if d["logic"][t]:
                y, z = b.var(f"y[{t}]", 0, 1, True), b.var(f"q[{t}]", 0, 1, True)
                b.row([(buy, 1), (y, -big)], hi=0)
                b.row([(sell, 1), (y, big)], hi=big)
                b.row([(ch, 1), (z, -big)], hi=0)
                b.row([(dis, 1), (z, big)], hi=big)
            soc = s
        b.row([(soc, 1), (E, -d["s0"])], lo=0)
        return b.build()

    def decode(self, d, model, x):
        g = dict(zip(model.names, map(float, x)))
        both = [min(g[f"ch[{t}]"] * d["eta"] ** 2, g[f"dis[{t}]"]) if not d["logic"][t] else 0.0 for t in range(d["T"])]  # idle cycling at zero price is removed
        return {"energy": g["energy"], "power": g["power"], "charge": [g[f"ch[{t}]"] - both[t] / d["eta"] ** 2 for t in range(d["T"])], "discharge": [g[f"dis[{t}]"] - both[t] for t in range(d["T"])]}

    def flows(self, d, sol):
        c, q = np.maximum(sol["charge"], 0), np.maximum(sol["discharge"], 0)
        net = d["load"] - d["sun"] + c - q
        return c, q, np.maximum(net, 0), np.maximum(-net, 0), sol["energy"] * d["s0"] + np.cumsum(c * d["eta"] - q / d["eta"])

    def evaluate(self, d, sol):
        c, q, buy, sell, soc = self.flows(d, sol)
        tol = 1e-5 * (1 + sol["energy"] + d["load"].max())
        bad = [t for t, no in (("battery power exceeded", (c + q > sol["power"] * d["dt"] + tol).any()), ("charge outside the capacity", (soc < -tol).any() or (soc > sol["energy"] + tol).any()), ("battery ends lower than it started", soc[-1] < sol["energy"] * d["s0"] - tol),
                               ("grid limit exceeded", d["grid"] is not None and (buy > float(d["grid"]) * d["dt"] + tol).any()), ("wrong battery size", (d["E"] is not None and abs(sol["energy"] - d["E"]) > tol) or (d["P"] is not None and abs(sol["power"] - d["P"]) > tol))) if no]
        sold = np.minimum(sell, d["sun"] + q)  # surplus with a negative price is curtailed
        return float(buy @ d["buy"] - sold @ np.maximum(d["sell"], 0) + d["wear"] * q.sum() + d["peak"] * buy.max() / d["dt"] + d["ce"] * sol["energy"] + d["cp"] * sol["power"]), bad

    def finish(self, d, result):
        if result.status == "infeasible":
            result.details["smallest_fix"] = diagnose(self.to_model(d))
        if result.solution is None:
            return
        c, q, buy, sell, soc = self.flows(d, result.solution)
        idle = np.maximum(d["load"] - d["sun"], 0)
        none = float(idle @ d["buy"] - np.maximum(d["sun"] - d["load"], 0) @ np.maximum(d["sell"], 0) + d["peak"] * idle.max() / d["dt"])
        result.details.update(cost_without_battery=none, saving=none - result.objective, bought=buy.sum(), sold=sell.sum(), highest_purchase_kw=buy.max() / d["dt"], full_cycles=q.sum() / d["eta"] / result.solution["energy"] if result.solution["energy"] > 1e-9 else 0,
                              state_of_charge=soc, objective_meaning="energy cost over the horizon" + (" including battery" if d["ce"] or d["cp"] else ""), assumption="prices, load and sun are known in advance; use a forecast and re-plan every hour in practice")


# --- control ----------------------------------------------------------------------------------

def loop_shape(L, w):
    """(Ms, gain margin, phase margin in degrees, crossover) from the loop response on the grid w."""
    mag, ph = np.abs(L), np.unwrap(np.angle(L))
    ph -= 2 * math.pi * round((ph[0] + math.pi / 2) / (2 * math.pi))
    Ms = float(1 / np.abs(1 + L).min())
    gm = min((1 / math.exp(np.interp(0, [0, 1], [math.log(mag[i]), math.log(mag[i + 1])]) + (math.log(mag[i + 1]) - math.log(mag[i])) * (-math.pi * k - ph[i]) / (ph[i + 1] - ph[i]))
              for i in range(len(w) - 1) for k in (1, 3, 5) if (ph[i] + math.pi * k) * (ph[i + 1] + math.pi * k) < 0), default=math.inf)
    pm, wc = math.inf, None
    for i in range(len(w) - 1):
        if (mag[i] - 1) * (mag[i + 1] - 1) < 0:
            a = math.log(mag[i]) / (math.log(mag[i]) - math.log(mag[i + 1]))
            p = math.degrees(ph[i] + a * (ph[i + 1] - ph[i])) + 180
            if abs(p) < abs(pm):
                pm, wc = p, float(w[i] * (w[i + 1] / w[i]) ** a)
    return Ms, gm, pm, wc


@register
class PIDTuning(Problem):
    name = "pid_tuning"
    family = FAMILY
    summary = "PI or PID settings for a process with delay: smallest control error at a guaranteed robustness, compared with the SIMC rule"
    fields = {"gain": "process gain", "lags": "time constants, e.g. [10, 2]", "delay": "dead time", "integrating": "true for level-type processes (gain = slope)", "step_test": "alternative: {t: [...], y: [...], step: size of the input change}; a model is fitted",
              "controller": "pi | pid", "max_sensitivity": "robustness limit Ms, 1.4 (cautious) to 2.0 (aggressive), default 1.6", "setpoint_weight": "0 = only disturbances matter, 1 = only set-point changes, default 0.5"}
    example = {"type": "pid_tuning", "gain": 2, "lags": [10], "delay": 2, "controller": "pi"}

    def load(self, spec):
        fit = None
        if spec.get("step_test"):
            from scipy.optimize import least_squares

            t, y, u = vector(spec["step_test"]["t"], "t"), vector(spec["step_test"]["y"], "y"), float(spec["step_test"]["step"])
            y = y - y[0]
            f = lambda p: p[0] * u * -np.expm1(-np.maximum(t - p[2], 0) / p[1])  # noqa: E731
            span = t[-1] - t[0]
            r = min((least_squares(lambda p: f(p) - y, [y[-1] / u, a * span, b * span], bounds=([-np.inf, 1e-9 * span, 0], [np.inf, 20 * span, span]), x_scale=[abs(y[-1] / u) + 1e-12, span, span]) for a in (0.1, 0.3) for b in (0.01, 0.1)), key=lambda r: r.cost)
            K, lags, L = float(r.x[0]), [float(r.x[1])], float(r.x[2])
            fit = {"gain": K, "lag": lags[0], "delay": L, "r2": 1 - float(((f(r.x) - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())}
            integ = False
        else:
            K, lags, L, integ = float(need(spec, "gain")), sorted((float(v) for v in spec.get("lags") or []), reverse=True), float(spec.get("delay", 0)), bool(spec.get("integrating"))
        if K == 0 or any(v <= 0 for v in lags) or L < 0 or (not lags and not integ):
            raise SpecError("Need a gain other than 0, positive lags (or integrating: true), and a delay >= 0.")
        kind = str(spec.get("controller", "pi")).lower()
        if kind not in ("pi", "pid"):
            raise SpecError("controller must be pi or pid.")
        if L == 0 and len(lags) + integ < 3:
            L = 0.05 * (min(lags) if lags else 1.0)  # without delay the ideal gain would be infinite
        return {"K": K, "lags": lags, "L": L, "int": integ, "pid": kind == "pid", "Ms": float(spec.get("max_sensitivity", 1.6)), "w": float(spec.get("setpoint_weight", 0.5)), "fit": fit}

    def simc(self, d):
        lags, L = list(d["lags"]), d["L"]
        keep = (0 if d["int"] else 1) + int(d["pid"])
        t = lags[:keep] + [0.0] * (keep - len(lags[:keep]))
        for k, v in enumerate(lags[keep:]):  # half rule: the first neglected lag is split between delay and the last kept lag
            if k == 0 and keep:
                t[-1] += v / 2
                L += v / 2
            else:
                L += v
        L = max(L, 1e-9)
        tc = L
        if d["int"]:
            Kc, Ti, Td = 1 / d["K"] / (tc + L), 4 * (tc + L), t[0] if d["pid"] and t else 0.0
        else:
            Kc, Ti, Td = t[0] / d["K"] / (tc + L), min(t[0], 4 * (tc + L)), t[1] if d["pid"] else 0.0
        if d["pid"]:
            Td = Td if Td > 0 else L / 3  # improved SIMC for delay-dominant processes
            k = 1 + Td / Ti  # series to ideal form
            Kc, Ti, Td = Kc * k, Ti * k, Td / k
        return Kc, Ti, Td

    def frequency(self, d):
        slow, fast = max([*d["lags"], d["L"]]), max(d["L"], min(v for v in [*d["lags"], d["L"]] if v > 0) / 10)
        w = np.geomspace(0.01 / slow, 60 / fast, 3000)
        s = 1j * w
        G = d["K"] * np.exp(-d["L"] * s) / np.prod([1 + v * s for v in d["lags"]] or [np.ones_like(s)], axis=0) / (s if d["int"] else 1)
        return w, s, G

    @staticmethod
    def controller(p, s):
        Kc, Ti, Td = p
        return Kc * (1 + 1 / (Ti * s) + Td * s / (1 + Td / 10 * s))

    def simulate(self, d, p):
        """IAE after a unit input disturbance and a unit set-point step; the delay is kept exactly on the time grid."""
        from scipy.signal import cont2discrete, lfilter

        Kc, Ti, Td = p
        slow = max([*d["lags"], d["L"], Ti])
        span = 12 * slow + 20 * d["L"]
        n = max(2, min(40, int(4000 * d["L"] / span))) if d["L"] else 0
        h = d["L"] / n if n else span / 8000
        N = min(40_000, int(span / h))
        den = np.array([1.0])
        for v in d["lags"]:
            den = np.convolve(den, [v, 1])
        if d["int"]:
            den = np.convolve(den, [1, 0])
        B, A, _ = cont2discrete(([d["K"]], den), h, "zoh")
        B = np.r_[np.zeros(n), B.ravel()]
        # controller: trapezoidal integral, filtered derivative
        num, dc = np.array([1 + h / (2 * Ti), -1 + h / (2 * Ti)]), np.array([1.0, -1.0])
        if Td > 1e-9:
            Tf = Td / 10
            a = Tf / (Tf + h)
            num = np.convolve(num, [1, -a])
            extra = Td / (Tf + h) * np.convolve([1, -1], [1, -1])
            num, dc = num + np.r_[extra, np.zeros(len(num) - len(extra))], np.convolve(dc, [1, -a])
        num = Kc * num
        den = np.convolve(A, dc)
        open_ = np.convolve(B, num)
        size = max(len(den), len(open_))
        char = np.pad(den, (0, size - len(den))) + np.pad(open_, (0, size - len(open_)))
        one = np.ones(N)
        with np.errstate(all="ignore"):
            load, track = lfilter(np.convolve(B, dc), char, one), 1 - lfilter(open_, char, one)
        if not (np.isfinite(load).all() and np.isfinite(track).all()) or abs(load[-1]) > 0.5 * np.abs(load).max() + 1e-12:
            return math.inf, math.inf, None
        return float(np.abs(load).sum() * h), float(np.abs(track).sum() * h), (h, track, load)

    def plan(self, d, budget):
        return {"tier": TIERS[4], "steps": [{"method": "SIMC rule", "why": "Proven simple rule, starting point."}, {"method": "constrained IAE minimization", "why": "Smallest error while the sensitivity peak Ms stays below the limit."}]}

    def solve(self, d, budget, seed):
        from scipy.optimize import minimize

        w, s, G = self.frequency(d)
        base = self.simc(d)
        ref = self.simulate(d, base)[:2]
        if not all(map(math.isfinite, ref)):
            base = (base[0] / 3, base[1] * 2, base[2])
            ref = self.simulate(d, base)[:2]

        def cost(q):
            p = (math.copysign(math.exp(q[0]), d["K"]), math.exp(q[1]), math.exp(q[2]) if d["pid"] else 0.0)
            Ms = 1 / np.abs(1 + G * self.controller(p, s)).min()
            a, b, _ = self.simulate(d, p)
            if not math.isfinite(a):
                return 1e6
            return (1 - d["w"]) * a / ref[0] + d["w"] * b / ref[1] + 200 * max(0.0, Ms - d["Ms"]) ** 1.0

        x0 = [math.log(abs(base[0])), math.log(base[1])] + ([math.log(max(base[2], d["L"] / 10))] if d["pid"] else [])
        runs = [minimize(cost, np.array(x0) + shift, method="Nelder-Mead", options={"maxiter": 250, "xatol": 1e-4, "fatol": 1e-6}) for shift in (0.0, -0.4)]
        q = min(runs, key=lambda r: r.fun).x
        best = (math.copysign(math.exp(q[0]), d["K"]), math.exp(q[1]), math.exp(q[2]) if d["pid"] else 0.0)

        def report(p):
            Ms, gm, pm, wc = loop_shape(G * self.controller(p, s), w)
            a, b, sim = self.simulate(d, p)
            r = {"Kc": p[0], "Ti": p[1], "Td": p[2], "Ki": p[0] / p[1], "Kd": p[0] * p[2], "Ms": Ms, "gain_margin": gm, "phase_margin_deg": pm, "IAE_disturbance": a, "IAE_setpoint": b}
            if sim is not None:
                h, e, _ = sim
                out = np.flatnonzero(np.abs(e) > 0.02)
                r["overshoot"], r["settling_time"] = float(max(0.0, -e.min())), float((out[-1] + 1) * h) if len(out) else 0.0
            return r

        rb, rs = report(best), report(base)
        res = Result(self.name, "feasible", {k: rb[k] for k in ("Kc", "Ti", "Td", "Ki", "Kd")}, cost(q), method="IAE minimization with a sensitivity limit", tier=TIERS[4], sense="min",
                     details={"performance": rb, "simc_rule": rs, "model": d["fit"] or {"gain": d["K"], "lags": d["lags"], "delay": d["L"], "integrating": d["int"]}, "form": "u = Kc (e + 1/Ti * integral of e + Td * de/dt), derivative filtered with Td/10",
                              "objective_meaning": "control error relative to the SIMC settings (1 = equal)"})
        res.verification = {"passed": rb["Ms"] <= d["Ms"] * 1.01, "how": "closed loop simulated and robustness read from the frequency response"}
        if d["fit"] and d["fit"]["r2"] < 0.95:
            res.warnings.append(f"The fitted model explains only {d['fit']['r2']:.0%} of the step test; repeat the test or use a lower Ms.")
        res.warnings.append("Start on the real plant with about half of Kc and watch the actuator; valve limits and noise are not in the model.")
        return res


@register
class ControlAnalysis(Analytic):
    name = "control_analysis"
    family = FAMILY
    summary = "Stability, poles, step response, gain and phase margin of a linear system; state feedback by LQR"
    method = "linear system theory"
    fields = {"num": "numerator coefficients, highest power first", "den": "denominator coefficients", "feedback": "true: num/den is the open loop, closed with unity feedback", "A": "state matrix (alternative)", "B": "input matrix", "C": "output matrix",
              "Q": "LQR state weights (matrix or diagonal list)", "R": "LQR input weights", "dt": "sample time: the matrices are discrete"}
    example = {"type": "control_analysis", "num": [10], "den": [1, 6, 5, 0], "feedback": True}

    def solve(self, data, budget, seed):
        from scipy import linalg, signal

        warn = []
        if data.get("A") is not None:
            A, B = matrix(data["A"], "A", True), matrix(need(data, "B"), "B")
            n, dt = len(A), data.get("dt")
            if len(B) != n:
                raise SpecError("A and B need the same number of rows.")
            stable = (lambda e: bool((np.abs(e) < 1).all())) if dt else (lambda e: bool((e.real < 0).all()))
            ctrb = np.hstack([np.linalg.matrix_power(A, k) @ B for k in range(n)])
            poles = np.linalg.eigvals(A)
            sol = {"stable": stable(poles), "poles": [str(np.round(p, 6)) for p in poles], "controllable": bool(np.linalg.matrix_rank(ctrb) == n)}
            if data.get("C") is not None:
                C = matrix(data["C"], "C")
                sol["observable"] = bool(np.linalg.matrix_rank(np.vstack([C @ np.linalg.matrix_power(A, k) for k in range(n)])) == n)
            if data.get("Q") is not None:
                full = lambda v, name, k: np.diag(vector(v, name, k)) if not isinstance(v, list) or not isinstance(v[0], list) else matrix(v, name, True)  # noqa: E731
                Q, R = full(data["Q"], "Q", n), full(data.get("R", [1] * B.shape[1]), "R", B.shape[1])
                try:
                    P = (linalg.solve_discrete_are if dt else linalg.solve_continuous_are)(A, B, Q, R)
                except (np.linalg.LinAlgError, ValueError) as err:
                    raise SpecError("No stabilizing LQR solution: the system cannot be stabilized, or Q and R do not weigh enough.") from err
                K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A) if dt else np.linalg.solve(R, B.T @ P)
                e = np.linalg.eigvals(A - B @ K)
                ric = A.T @ P @ A - P - A.T @ P @ B @ K + Q if dt else A.T @ P + P @ A - P @ B @ K + Q
                sol.update(K=K, closed_loop_poles=[str(np.round(p, 6)) for p in e], closed_loop_stable=stable(e))
                res = self.answer(sol, None, "optimal", "LQR (algebraic Riccati equation)", rule="u = -K x", cost_matrix=P)
                res.verification = {"passed": bool(np.abs(ric).max() < 1e-6 * max(1, np.abs(P).max()) and stable(e)), "how": "Riccati equation and closed-loop poles recomputed"}
                return res
            return self.answer(sol)
        num, den = vector(need(data, "num"), "num"), vector(need(data, "den"), "den")
        if len(num) > len(den):
            raise SpecError("The numerator may not have a higher degree than the denominator.")
        fb = bool(data.get("feedback"))
        cn, cd = (num, np.polyadd(den, num)) if fb else (num, den)
        poles = np.roots(cd)
        ok = bool((poles.real < -1e-12).all())
        sol = {"stable": ok, "poles": [str(np.round(p, 6)) for p in poles], "zeros": [str(np.round(z, 6)) for z in np.roots(num)]}
        details = {}
        ref = np.abs(np.r_[np.roots(den), np.roots(num), poles])
        ref = ref[ref > 1e-9]
        if fb and len(ref):
            w = np.geomspace(ref.min() / 1e3, ref.max() * 1e3, 40_000)
            L = np.polyval(num, 1j * w) / np.polyval(den, 1j * w)
            Ms, gm, pm, wc = loop_shape(L, w)
            details["margins"] = {"gain_margin": gm, "gain_margin_db": 20 * math.log10(gm) if math.isfinite(gm) and gm > 0 else None, "phase_margin_deg": pm, "crossover_rad_s": wc, "sensitivity_peak": Ms if ok else None}
            if not ok:
                warn.append("The closed loop is unstable; the margins only show how far the gain must change.")
        if ok:
            slow = 1 / np.abs(poles.real).min()
            t, y = signal.step((cn, cd), T=np.linspace(0, 12 * slow, 6000))
            final = float(cn[-1] / cd[-1])
            if abs(final) > 1e-12:
                r = y / final
                over = np.flatnonzero(np.abs(r - 1) > 0.02)
                details["step"] = {"final_value": final, "overshoot": float(max(0.0, r.max() - 1)), "rise_time_10_90": float(t[np.argmax(r >= 0.9)] - t[np.argmax(r >= 0.1)]), "settling_time_2%": float(t[min(len(t) - 1, over[-1] + 1)]) if len(over) else 0.0,
                                   "peak_time": float(t[int(np.argmax(r))]) if r.max() > 1 + 1e-6 else None, "steady_state_error": 1 - final if fb else None}
            pair = [p for p in poles if p.imag > 1e-9]
            if pair:
                p = max(pair, key=lambda p: p.real)
                details["dominant_pair"] = {"natural_frequency": abs(p), "damping_ratio": -p.real / abs(p)}
        return self.answer(sol, None, warnings=warn, **details)


@register
class FilterDesign(Analytic):
    name = "filter_design"
    family = FAMILY
    summary = "Digital or analog filter from a specification: smallest order, coefficients, and a check of the achieved response"
    method = "filter design"
    fields = {"band": "lowpass | highpass | bandpass | bandstop", "pass": "pass-band edge(s) in Hz", "stop": "stop-band edge(s) in Hz", "ripple_db": "allowed pass-band ripple (default 1)", "attenuation_db": "stop-band attenuation (default 40)",
              "sample_rate": "Hz; leave out for an analog filter", "family": "auto | butter | cheby1 | cheby2 | ellip | fir", "linear_phase": "true: FIR filter without phase distortion"}
    example = {"type": "filter_design", "band": "lowpass", "pass": 1000, "stop": 1500, "ripple_db": 1, "attenuation_db": 40, "sample_rate": 8000}

    def solve(self, data, budget, seed):
        from scipy import signal

        band, rp, rs, fs = data.get("band", "lowpass"), float(data.get("ripple_db", 1)), float(data.get("attenuation_db", 40)), data.get("sample_rate")
        if band not in ("lowpass", "highpass", "bandpass", "bandstop"):
            raise SpecError("band must be lowpass, highpass, bandpass or bandstop.")
        p, s = np.atleast_1d(np.array(need(data, "pass"), float)), np.atleast_1d(np.array(need(data, "stop"), float))
        two = band in ("bandpass", "bandstop")
        if len(p) != (2 if two else 1) or len(s) != len(p):
            raise SpecError("Give one edge for lowpass and highpass, two for bandpass and bandstop.")
        order_ok = {"lowpass": lambda: p[0] < s[0], "highpass": lambda: p[0] > s[0], "bandpass": lambda: s[0] < p[0] < p[1] < s[1], "bandstop": lambda: p[0] < s[0] < s[1] < p[1]}[band]()
        if not order_ok:
            raise SpecError("Pass-band and stop-band edges are in the wrong order for this band.")
        if fs and max(p.max(), s.max()) >= fs / 2:
            raise SpecError(f"All edges must lie below half the sample rate ({fs / 2:g} Hz).")
        kind = "fir" if data.get("linear_phase") else data.get("family", "auto")
        unwrap = lambda v: v if two else float(v[0])  # noqa: E731
        orders = {}
        if kind != "fir":
            args = (unwrap(p), unwrap(s), rp, rs) if fs else (unwrap(2 * math.pi * p), unwrap(2 * math.pi * s), rp, rs)
            extra = {"fs": fs} if fs else {"analog": True}
            for name, f in (("butter", signal.buttord), ("cheby1", signal.cheb1ord), ("cheby2", signal.cheb2ord), ("ellip", signal.ellipord)):
                orders[name] = f(*args, **extra)
            kind = "ellip" if kind == "auto" else kind
            if kind not in orders:
                raise SpecError("Unknown filter family.")
            n, wn = orders[kind]
            make = {"butter": lambda **k: signal.butter(n, wn, band, **k), "cheby1": lambda **k: signal.cheby1(n, rp, wn, band, **k), "cheby2": lambda **k: signal.cheby2(n, rs, wn, band, **k), "ellip": lambda **k: signal.ellip(n, rp, rs, wn, band, **k)}[kind]
            sos = make(output="sos", **extra)
            freq = np.linspace(0, fs / 2, 20_000) if fs else np.r_[0, np.geomspace(min(p.min(), s.min()) / 100, max(p.max(), s.max()) * 100, 20_000)]
            if fs:
                _, h = signal.sosfreqz(sos, freq, fs=fs)
            else:
                h = np.prod([np.polyval(r[:3], 2j * math.pi * freq) / np.polyval(r[3:], 2j * math.pi * freq) for r in sos], axis=0)
            sol = {"family": kind, "order": int(n) * (2 if two else 1), "sos": sos}
        else:
            if not fs:
                raise SpecError("FIR filters need sample_rate.")
            width = min(abs(p - s))
            dp, ds = (10 ** (rp / 20) - 1) / (10 ** (rp / 20) + 1), 10 ** (-rs / 20)
            n = max(3, int(math.ceil((-20 * math.log10(math.sqrt(dp * ds)) - 13) / (14.6 * width / fs))) + 1)
            edges = {"lowpass": [0, p[0], s[0], fs / 2], "highpass": [0, s[0], p[0], fs / 2], "bandpass": [0, s[0], p[0], p[-1], s[-1], fs / 2], "bandstop": [0, p[0], s[0], s[-1], p[-1], fs / 2]}[band]
            gains = {"lowpass": [1, 0], "highpass": [0, 1], "bandpass": [0, 1, 0], "bandstop": [1, 0, 1]}[band]
            freq = np.linspace(0, fs / 2, 20_000)
            for n in range(n | 1, 4 * n + 200, 2):  # odd length works for every band; grow until the specification holds
                taps = signal.remez(n, edges, gains, weight=[1 / dp if g else 1 / ds for g in gains], fs=fs, maxiter=200)
                _, h = signal.freqz(taps, 1, freq, fs=fs)
                if self.check(np.abs(h), freq, band, p, s, rp, rs)[0]:
                    break
            sol = {"family": "fir (equiripple)", "order": n - 1, "taps": taps, "delay_samples": (n - 1) / 2}
        ok, ripple, att = self.check(np.abs(h), freq, band, p, s, rp, rs)
        res = self.answer(sol, sol["order"], "exact", {"ellip": "elliptic (smallest order)", "butter": "Butterworth (flat pass band)"}.get(kind, kind), achieved={"ripple_db": ripple, "attenuation_db": att}, objective_meaning="filter order",
                          order_by_family={k: int(v[0]) * (2 if two else 1) for k, v in orders.items()} or None, coefficients="second-order sections: b0 b1 b2 a0 a1 a2 per row" if kind != "fir" else "impulse response")
        res.verification = {"passed": ok, "how": "response of the finished coefficients measured on 20000 frequencies"}
        return res

    @staticmethod
    def check(mag, f, band, p, s, rp, rs):
        inside = {"lowpass": f <= p[0], "highpass": f >= p[0], "bandpass": (f >= p[0]) & (f <= p[-1]), "bandstop": (f <= p[0]) | (f >= p[-1])}[band]
        out = {"lowpass": f >= s[0], "highpass": f <= s[0], "bandpass": (f <= s[0]) | (f >= s[-1]), "bandstop": (f >= s[0]) & (f <= s[-1])}[band]
        db = 20 * np.log10(np.maximum(mag, 1e-15))
        ripple, att = float(np.ptp(db[inside])), float(-db[out].max())
        return ripple <= rp * 1.01 + 1e-6 and att >= rs - 0.05, ripple, att


SERIES = {"E6": [1.0, 1.5, 2.2, 3.3, 4.7, 6.8], "E12": [1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 3.9, 4.7, 5.6, 6.8, 8.2],
          "E24": [1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0, 3.3, 3.6, 3.9, 4.3, 4.7, 5.1, 5.6, 6.2, 6.8, 7.5, 8.2, 9.1]}
SERIES["E96"] = [round(10 ** (i / 96), 2) for i in range(96)]


@register
class ComponentValues(Problem):
    name = "component_values"
    family = FAMILY
    summary = "Best standard resistor, capacitor or inductor values (E6 to E96) for a formula, by checking every combination; with tolerance analysis"
    fields = {"parts": "{name: {series: E6 | E12 | E24 | E96, low, high, tolerance}} or {name: [allowed values]}; values may be written as 4.7k", "formula": "expression of the parts, e.g. '5*R2/(R1+R2)'", "target": "wanted value", "constants": "{name: value}",
              "limits": "extra conditions, e.g. ['R1 + R2 >= 10000']"}
    example = {"type": "component_values", "parts": {"R1": {"series": "E24", "low": "1k", "high": "100k"}, "R2": {"series": "E24", "low": "1k", "high": "100k"}}, "formula": "5*R2/(R1+R2)", "target": 3.3, "limits": ["R1 + R2 >= 10000"]}

    def load(self, spec):
        parts, tol = {}, {}
        for k, v in need(spec, "parts").items():
            if isinstance(v, list):
                parts[k], tol[k] = np.array([quantity(x) for x in v]), 0.0
                continue
            ser = v.get("series", "E24")
            if ser not in SERIES:
                raise SpecError(f"Unknown series {ser}; use {', '.join(SERIES)}.")
            lo, hi = quantity(need({"type": self.name, **v}, "low")), quantity(need({"type": self.name, **v}, "high"))
            decades = range(math.floor(math.log10(lo)) - 1, math.ceil(math.log10(hi)) + 1)
            vals = np.array([float(f"{b}e{e}") for e in decades for b in SERIES[ser]])
            parts[k], tol[k] = vals[(vals >= lo * (1 - 1e-9)) & (vals <= hi * (1 + 1e-9))], float(v.get("tolerance", {"E6": 0.2, "E12": 0.1, "E24": 0.05, "E96": 0.01}[ser]))
        size = math.prod(len(v) for v in parts.values())
        if not size or size > 30_000_000:
            raise SpecError(f"{size:,} combinations: narrow the ranges or use a coarser series.")
        const = {k: quantity(v) for k, v in (spec.get("constants") or {}).items()}
        names = [*parts, *const]
        return {"parts": parts, "tol": tol, "f": expr.function(need(spec, "formula"), names), "target": quantity(need(spec, "target")), "const": const, "lim": [expr.violation(t, names) for t in spec.get("limits") or []], "size": size}

    def profile(self, d):
        return {"parts": len(d["parts"]), "combinations": d["size"], "class": "small enough to enumerate"}

    def steps(self, d, budget):
        def run(ctx):
            names, vals = list(d["parts"]), list(d["parts"].values())
            best = (math.inf, None)
            for first in vals[0]:  # one slice at a time keeps the memory small
                grid = np.meshgrid(np.array([first]), *vals[1:], indexing="ij")
                env = {**d["const"], **{k: g.ravel() for k, g in zip(names, grid)}}
                with np.errstate(all="ignore"):
                    y = np.broadcast_to(np.abs(np.asarray(d["f"](env), float) - d["target"]), grid[0].size).copy()
                    for g, kind in d["lim"]:
                        v = np.asarray(g(env), float)
                        y[(np.abs(v) if kind == "eq" else v) > 1e-9 * (1 + abs(first))] = np.inf
                y[~np.isfinite(y)] = np.inf
                k = int(np.argmin(y))
                if y[k] < best[0] - 1e-15:
                    best = (y[k], {n: float(g.ravel()[k]) for n, g in zip(names, grid)})
            return Outcome(infeasible=True) if best[1] is None else Outcome(best[1], proven=True)

        return 2, [Step("complete enumeration", f"All {d['size']:,} combinations are checked, so the best one is certain.", run)]

    def evaluate(self, d, sol):
        env = {**d["const"], **sol}
        bad = ["a limit is broken" for g, kind in d["lim"] if (abs(float(g(env))) if kind == "eq" else float(g(env))) > 1e-6 * (1 + max(map(abs, sol.values())))]
        return abs(float(d["f"](env)) - d["target"]), bad

    def finish(self, d, result):
        if result.solution is None:
            return
        value = float(d["f"]({**d["const"], **result.solution}))
        corner = [float(d["f"]({**d["const"], **{k: v * (1 + s * d["tol"][k]) for (k, v), s in zip(result.solution.items(), signs)}})) for signs in itertools.product((-1, 1), repeat=len(result.solution))]
        rng = np.random.default_rng(0)
        mc = np.asarray(d["f"]({**d["const"], **{k: v * (1 + d["tol"][k] * rng.uniform(-1, 1, 20_000)) for k, v in result.solution.items()}}), float)
        result.details.update(value=value, error=value - d["target"], error_percent=100 * (value / d["target"] - 1) if d["target"] else None, worst_case_with_tolerance=[min(corner), max(corner)], typical_95_percent=[float(np.quantile(mc, q)) for q in (0.025, 0.975)],
                              tolerance=d["tol"], objective_meaning="distance from the target")


@register
class ACPower(Analytic):
    name = "ac_power"
    family = FAMILY
    summary = "Single or three-phase loads: total power factor, currents, capacitor for a target power factor, voltage drop on the cable"
    method = "complex power"
    fields = {"loads": "{name: {p (kW), pf, leading (true for capacitive), q (kvar, instead of pf), efficiency}}", "voltage": "V, line-to-line for three phases", "phases": "1 or 3 (default 3)", "target_pf": "size the capacitor for this power factor", "frequency": "Hz (default 50)",
              "cable": "{r, x: ohm per km, length: km}"}
    example = {"type": "ac_power", "loads": {"motor": {"p": 50, "pf": 0.8, "efficiency": 0.92}, "heater": {"p": 20, "pf": 1}}, "voltage": 400, "target_pf": 0.95, "cable": {"r": 0.32, "x": 0.08, "length": 0.1}}

    def solve(self, data, budget, seed):
        V, ph, rows, S = float(need(data, "voltage")), int(data.get("phases", 3)), {}, 0j
        if ph not in (1, 3) or V <= 0:
            raise SpecError("phases must be 1 or 3 and voltage positive.")
        k = math.sqrt(3) if ph == 3 else 1.0
        amps = lambda s: abs(s) * 1000 / (k * V)  # noqa: E731
        for name, v in need(data, "loads").items():
            p = float(v["p"]) / float(v.get("efficiency", 1))
            pf = float(v.get("pf", 1))
            if not 0 < pf <= 1:
                raise SpecError(f"{name}: pf must lie in (0, 1].")
            s = complex(p, float(v["q"]) if v.get("q") is not None else p * math.tan(math.acos(pf)) * (-1 if v.get("leading") else 1))
            rows[name] = {"p_kw": s.real, "q_kvar": s.imag, "s_kva": abs(s), "current_a": amps(s)}
            S += s
        sol = {"p_kw": S.real, "q_kvar": S.imag, "s_kva": abs(S), "power_factor": S.real / abs(S), "current_a": amps(S)}

        def drop(s):
            c = data.get("cable")
            if not c:
                return None
            r, x = float(c["r"]) * float(c["length"]), float(c.get("x", 0)) * float(c["length"])
            i = amps(s)
            f = s.real / abs(s)
            volts = (k if ph == 3 else 2) * i * (r * f + x * math.copysign(math.sqrt(1 - f * f), s.imag))
            return {"voltage_drop_v": volts, "voltage_drop_percent": 100 * volts / V, "cable_loss_kw": (3 if ph == 3 else 2) * i * i * r / 1000}

        details = {"loads": rows, "cable": drop(S)}
        if data.get("target_pf"):
            t = float(data["target_pf"])
            q = S.imag - S.real * math.tan(math.acos(t))
            if q <= 0:
                details["correction"] = "not needed: the power factor already meets the target"
            else:
                w, new = 2 * math.pi * float(data.get("frequency", 50)), complex(S.real, S.imag - q)
                sol["capacitor_kvar"] = q
                details["correction"] = {"capacitor_uF" + (" per phase in delta" if ph == 3 else ""): q * 1000 / (ph * w * V * V) * 1e6, "current_after_a": amps(new), "s_kva_after": abs(new), "cable_after": drop(new)}
        return self.answer(sol, sol["power_factor"], objective_meaning="total power factor", **details)


@register
class Spectrum(Statistical):
    name = "spectrum"
    family = FAMILY
    summary = "Frequency content of a sampled signal: dominant tones, harmonics (THD), noise (SNR), vibration or current analysis"
    fields = {"signal": "samples, equally spaced", "sample_rate": "Hz", "tones": "how many peaks to report (default 5)"}
    example = {"type": "spectrum", "signal": [round(math.sin(2 * math.pi * 50 * i / 1000) + 0.2 * math.sin(2 * math.pi * 150 * i / 1000), 6) for i in range(400)], "sample_rate": 1000}
    steps_text = (("windowed FFT", "A Blackman-Harris window keeps strong tones from hiding weak ones."),)

    def load(self, spec):
        x = vector(need(spec, "signal"), "signal")
        if len(x) < 32:
            raise SpecError("At least 32 samples are needed.")
        return {"x": x, "fs": float(need(spec, "sample_rate")), "k": int(spec.get("tones", 5))}

    def solve(self, d, budget, seed):
        from scipy.signal import windows

        fs, n = d["fs"], len(d["x"])
        w = windows.blackmanharris(n, sym=False)
        x = d["x"] - w @ d["x"] / w.sum()  # the weighted mean leaves nothing at zero frequency that could leak into the noise
        P = np.abs(np.fft.rfft(x * w)) ** 2 * 2 / (n * (w ** 2).sum())  # mean square per bin
        f, left, half, tones = np.fft.rfftfreq(n, 1 / fs), P.copy(), 5, []
        left[:half] = 0
        total = float(P[1:].sum())
        while len(tones) < max(d["k"], 12):
            i = int(np.argmax(left))
            a, b = max(0, i - half), min(len(P), i + half + 1)
            power = float(left[a:b].sum())
            if power < 1e-7 * total or left[i] < 12 * np.median(P[1:]):
                break
            tones.append({"frequency": float(f[a:b] @ left[a:b] / power), "amplitude": math.sqrt(2 * power), "power": power})
            left[a:b] = 0
        sol: dict = {"tones": [{k: v for k, v in t.items() if k != "power"} for t in tones[:d["k"]]], "rms": float(x.std()), "mean": float(d["x"].mean())}
        warn = []
        if tones:
            f0, p0 = tones[0]["frequency"], tones[0]["power"]
            harm = {h: float(P[max(0, c - half):c + half + 1].sum()) for h in range(2, 11) if (c := int(round(h * f0 * n / fs))) + half < len(P)}
            sol["thd"] = math.sqrt(sum(harm.values()) / p0) if harm else None
            noise = max(1e-300, total - p0 - sum(harm.values()))
            sol["snr_db"] = 10 * math.log10(p0 / noise)
            if f0 * n / fs < 8:
                warn.append("Fewer than 8 periods of the main tone: measure longer for reliable harmonics.")
        return self.result(sol, tones[0]["frequency"] if tones else None, "windowed FFT", warn, resolution_hz=fs / n, highest_visible_hz=fs / 2, objective_meaning="dominant frequency",
                           note="Tones above half the sample rate appear at wrong, lower frequencies (aliasing); filter before sampling.")
