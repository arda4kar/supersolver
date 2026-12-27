"""Metaheuristics that compete against each other (successive halving).

No single metaheuristic wins everywhere (no-free-lunch theorem), so instead of guessing, every
candidate gets a short slice of the budget and the weaker half is dropped each round.
All of them minimize f. Continuous ones work in the unit box with a vectorized f(X) -> values.
"""
from __future__ import annotations

import math
import time

import numpy as np


class Member:
    name = ""

    def __init__(self, f, dim, rng):
        self.f, self.d, self.rng = f, dim, rng
        self.best_x, self.best_f, self.hits, self.evals = None, math.inf, 0, 0
        self.restart()

    def score(self, X):
        F = self.f(X)
        self.evals += len(F)
        i = int(np.argmin(F))
        if F[i] < self.best_f:
            self.best_x, self.best_f = np.array(X[i], copy=True), float(F[i])
        return F

    def converged(self):
        """Called when the current run has collapsed: count agreement, then start again."""
        run = float(np.min(self.F))
        self.hits += abs(run - self.best_f) <= 1e-8 * max(1.0, abs(self.best_f))
        self.restart()

    def restart(self):
        raise NotImplementedError

    def step(self):
        raise NotImplementedError

    def inject(self, x, f):
        if f < self.best_f:
            self.best_x, self.best_f = np.array(x, copy=True), f
        k = int(np.argmax(self.F))
        self.X[k], self.F[k] = x, f


def _collapsed(F):
    return np.ptp(F) <= 1e-12 * max(1.0, abs(float(F[0])))


class DifferentialEvolution(Member):
    name = "differential evolution"

    def restart(self):
        self.n = int(np.clip(8 * self.d, 20, 120))
        self.X = self.rng.random((self.n, self.d))
        self.F = self.score(self.X)

    def step(self):
        n, d, r = self.n, self.d, self.rng
        a, b, c = (r.permutation(n) for _ in range(3))
        scale, cross = r.uniform(0.4, 0.95, (n, 1)), r.choice([0.2, 0.9], (n, 1))
        lead = self.X[np.argsort(self.F)[r.integers(0, max(2, n // 5), n)]]  # current-to-pbest
        V = self.X + scale * (lead - self.X) + scale * (self.X[a] - self.X[b])
        plain = r.random(n) < 0.5
        V[plain] = (self.X[a] + scale * (self.X[b] - self.X[c]))[plain]
        V = np.where((V < 0) | (V > 1), r.random((n, d)), V)
        mask = r.random((n, d)) < cross
        mask[np.arange(n), r.integers(0, d, n)] = True
        U = np.where(mask, V, self.X)
        FU = self.score(U)
        win = FU <= self.F
        self.X[win], self.F[win] = U[win], FU[win]
        if _collapsed(self.F):
            self.converged()


class ParticleSwarm(Member):
    name = "particle swarm"

    def restart(self):
        self.n = int(np.clip(5 * self.d, 25, 80))
        self.P = self.rng.random((self.n, self.d))
        self.V = self.rng.uniform(-0.2, 0.2, (self.n, self.d))
        self.X, self.idle = self.P.copy(), 0
        self.F = self.score(self.X)  # personal bests

    def step(self):
        r, before = self.rng, float(self.F.min())
        ring = np.stack([np.roll(self.F, s) for s in (-2, -1, 0, 1, 2)])
        lead = self.X[(np.arange(self.n) - np.array([-2, -1, 0, 1, 2])[np.argmin(ring, 0)]) % self.n]
        self.V = 0.7298 * self.V + 1.496 * (r.random(self.P.shape) * (self.X - self.P) + r.random(self.P.shape) * (lead - self.P))
        self.P = self.P + self.V
        out = (self.P < 0) | (self.P > 1)
        self.V[out] *= -0.5
        self.P = np.clip(self.P, 0, 1)
        FP = self.score(self.P)
        win = FP < self.F
        self.X[win], self.F[win] = self.P[win], FP[win]
        self.idle = 0 if self.F.min() < before else self.idle + 1
        if _collapsed(self.F) or self.idle > 200:
            self.converged()


class GeneticAlgorithm(Member):
    name = "genetic algorithm"

    def restart(self):
        self.n, self.idle = int(np.clip(6 * self.d, 40, 120)) // 2 * 2, 0
        self.X = self.rng.random((self.n, self.d))
        self.F = self.score(self.X)

    def step(self):
        n, d, r, before = self.n, self.d, self.rng, float(self.F.min())
        i, j = r.integers(0, n, (2, n))
        parents = self.X[np.where(self.F[i] < self.F[j], i, j)]
        A, B = parents[: n // 2], parents[n // 2:]
        u = r.random(A.shape)
        beta = np.where(u < 0.5, (2 * u) ** (1 / 16), (1 / (2 * (1 - u))) ** (1 / 16))  # SBX, eta = 15
        beta[r.random(A.shape) < 0.5] = 1.0
        C = np.vstack([(1 + beta) * A + (1 - beta) * B, (1 - beta) * A + (1 + beta) * B]) / 2
        mutate = r.random(C.shape) < 1.0 / d
        C = np.clip(C + mutate * r.normal(0, r.choice([0.2, 0.02, 0.002], C.shape)), 0, 1)
        X, F = np.vstack([self.X, C]), np.r_[self.F, self.score(C)]
        keep = np.argsort(F, kind="stable")[:n]
        self.X, self.F = X[keep], F[keep]
        self.idle = 0 if self.F.min() < before else self.idle + 1
        if _collapsed(self.F) or self.idle > 200:
            self.converged()


class SimulatedAnnealing(Member):
    name = "simulated annealing"

    def restart(self):
        self.n, self.k = 20, 0
        self.X = self.rng.random((self.n, self.d))
        self.F = self.score(self.X)
        ok = self.F[self.F < 1e90]
        self.T0 = float(np.ptp(ok)) if len(ok) > 1 and np.ptp(ok) > 0 else 1.0

    def step(self):
        r, cool = self.rng, self.k / 3000
        width, temp = 0.3 * 10 ** (-6 * cool), self.T0 * 10 ** (-9 * cool)
        move = r.random(self.X.shape) < max(1.0 / self.d, 0.2)
        Y = self.X + move * r.normal(0, width, self.X.shape)
        Y = np.abs(Y)
        Y = np.clip(np.where(Y > 1, 2 - Y, Y), 0, 1)
        FY = self.score(Y)
        with np.errstate(over="ignore", invalid="ignore"):
            ok = (FY <= self.F) | (r.random(self.n) < np.exp(-np.maximum(FY - self.F, 0) / temp))
        self.X[ok], self.F[ok] = Y[ok], FY[ok]
        self.k += 1
        if self.k >= 3000:
            self.converged()


class CMAES(Member):
    name = "CMA-ES"
    runs = 0

    def restart(self):
        d = self.d
        self.lam = min(200, (4 + int(3 * math.log(d))) * 2 ** min(self.runs, 4)) if d > 1 else 8
        self.runs += 1
        mu = self.lam // 2
        w = math.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
        self.w = w / w.sum()
        self.mueff = 1 / (self.w ** 2).sum()
        self.cs = (self.mueff + 2) / (d + self.mueff + 5)
        self.ds = 1 + 2 * max(0, math.sqrt((self.mueff - 1) / (d + 1)) - 1) + self.cs
        self.cc = (4 + self.mueff / d) / (d + 4 + 2 * self.mueff / d)
        self.c1 = 2 / ((d + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1, 2 * (self.mueff - 2 + 1 / self.mueff) / ((d + 2) ** 2 + self.mueff))
        self.chi = math.sqrt(d) * (1 - 1 / (4 * d) + 1 / (21 * d * d))
        self.m, self.s, self.C = self.rng.random(d), 0.3, np.eye(d)
        self.ps, self.pc, self.g = np.zeros(d), np.zeros(d), 0
        self.X = self.rng.random((self.lam, d))
        self.F = self.score(self.X)

    def step(self):
        self.g += 1
        vals, B = np.linalg.eigh(self.C)
        D = np.sqrt(np.maximum(vals, 1e-20))
        Z = self.rng.standard_normal((self.lam, self.d))
        X = np.clip(self.m + self.s * (Z * D) @ B.T, 0, 1)
        self.X, self.F = X, self.score(X)
        top = (X[np.argsort(self.F, kind="stable")[: len(self.w)]] - self.m) / self.s
        y = self.w @ top
        self.m = self.m + self.s * y
        self.ps = (1 - self.cs) * self.ps + math.sqrt(self.cs * (2 - self.cs) * self.mueff) * (B @ ((B.T @ y) / D))
        norm = float(np.linalg.norm(self.ps))
        h = norm / math.sqrt(1 - (1 - self.cs) ** (2 * self.g)) < (1.4 + 2 / (self.d + 1)) * self.chi
        self.pc = (1 - self.cc) * self.pc + h * math.sqrt(self.cc * (2 - self.cc) * self.mueff) * y
        self.C = ((1 - self.c1 - self.cmu) * self.C + self.c1 * np.outer(self.pc, self.pc) + self.cmu * (top.T * self.w) @ top)
        self.C = (self.C + self.C.T) / 2
        self.s *= math.exp(min(1.0, self.cs / self.ds * (norm / self.chi - 1)))
        if self.s * D.max() < 1e-10 or self.g > 1000 + 100 * self.d or not np.isfinite(self.C).all() or (self.g > 30 and _collapsed(self.F)):
            self.converged()

    def inject(self, x, f):
        super().inject(x, f)
        self.m = np.array(x, copy=True)


# --- permutations ---------------------------------------------------------------------------

def _neighbor(p, rng):
    q, (i, j) = p.copy(), sorted(rng.choice(len(p), 2, replace=False))
    kind = rng.integers(3)
    if kind == 0:
        q[i], q[j] = q[j], q[i]
    elif kind == 1:
        q[i:j + 1] = q[i:j + 1][::-1]
    else:
        item = q[j]
        q[i + 1:j + 1] = p[i:j]
        q[i] = item
    return q


class PermutationAnnealing(Member):
    name = "simulated annealing"

    def restart(self):
        self.X = np.array([self.rng.permutation(self.d) for _ in range(10)])
        self.F, self.k = self.score(self.X), 0
        self.X, self.F = self.X[[int(np.argmin(self.F))]], self.F[[int(np.argmin(self.F))]]
        near = np.array([_neighbor(self.X[0], self.rng) for _ in range(20)])
        self.T0 = max(1e-9, float(np.mean(np.abs(np.minimum(self.score(near), 1e90) - min(self.F[0], 1e90)))))
        self.length = 400 * self.d

    def step(self):
        for _ in range(20):
            q, temp = _neighbor(self.X[0], self.rng), self.T0 * 10 ** (-3 * self.k / self.length)
            fq = float(self.score(q[None])[0])
            if fq <= self.F[0] or self.rng.random() < math.exp(-min(700, (fq - self.F[0]) / temp)):
                self.X[0], self.F[0] = q, fq
            self.k += 1
        if self.k >= self.length:
            self.converged()


class PermutationGA(Member):
    name = "genetic algorithm (order crossover)"

    def restart(self):
        self.n, self.idle = 40, 0
        self.X = np.array([self.rng.permutation(self.d) for _ in range(self.n)])
        self.F = self.score(self.X)

    def step(self):
        r, kids, before = self.rng, [], float(self.F.min())
        for _ in range(self.n):
            a, b = (self.X[min(r.integers(0, self.n, 3), key=lambda k: self.F[k])] for _ in range(2))
            i, j = sorted(r.integers(0, self.d + 1, 2))
            middle = a[i:j]
            rest = b[~np.isin(b, middle)]
            kid = np.r_[rest[:i], middle, rest[i:]]
            kids.append(_neighbor(kid, r) if r.random() < 0.5 else kid)
        kids = np.array(kids)
        X, F = np.vstack([self.X, kids]), np.r_[self.F, self.score(kids)]
        _, first = np.unique(X, axis=0, return_index=True)
        keep = first[np.argsort(F[first], kind="stable")][: self.n]
        if len(keep) < self.n:
            keep = np.r_[keep, np.argsort(F, kind="stable")[: self.n - len(keep)]]
        self.X, self.F = X[keep], F[keep]
        self.idle = 0 if self.F.min() < before else self.idle + 1
        if self.idle > 150:
            self.converged()


class PermutationILS(Member):
    name = "iterated local search"

    def restart(self):
        self.X = self.rng.permutation(self.d)[None]
        self.F, self.idle, self.kicks = self.score(self.X), 0, 0
        self.home, self.home_f = self.X[0].copy(), float(self.F[0])

    def step(self):
        Q = np.array([_neighbor(self.X[0], self.rng) for _ in range(20)])
        FQ = self.score(Q)
        k = int(np.argmin(FQ))
        if FQ[k] < self.F[0]:
            self.X[0], self.F[0], self.idle = Q[k], FQ[k], 0
            return
        self.idle += 1
        if self.idle * 20 > 1.5 * self.d ** 2:
            if self.F[0] < self.home_f:
                self.home, self.home_f, self.kicks = self.X[0].copy(), float(self.F[0]), 0
            self.kicks, self.idle = self.kicks + 1, 0
            if self.kicks > 30:
                self.F[0] = self.home_f
                self.converged()
                return
            q = self.home
            for _ in range(4):
                q = _neighbor(q, self.rng)
            self.X[0], self.F[0] = q, self.score(q[None])[0]


CONTINUOUS = (CMAES, DifferentialEvolution, ParticleSwarm, GeneticAlgorithm, SimulatedAnnealing)
PERMUTATION = (PermutationAnnealing, PermutationILS, PermutationGA)


def race(kinds, f, dim: int, seconds: float, seed: int = 0, start=None):
    """Successive halving. Returns (best x, best f, standings, stopped_early)."""
    end = time.perf_counter() + seconds
    seeds = np.random.SeedSequence(seed).spawn(len(kinds))
    alive = [k(f, dim, np.random.default_rng(s)) for k, s in zip(kinds, seeds)]
    everyone, rounds = list(alive), max(1, math.ceil(math.log2(len(alive))) + 1)
    dropped, early = {}, False
    if start is not None:
        alive[0].inject(np.asarray(start), float(f(np.asarray(start)[None])[0]))
    for r in range(rounds):
        share = (end - time.perf_counter()) / (rounds - r) / len(alive)
        for m in alive:
            stop = time.perf_counter() + share
            while time.perf_counter() < stop and m.hits < 5:
                m.step()
        if sum(m.hits >= 3 for m in alive) >= min(2, len(alive)):
            top = min(m.best_f for m in alive)
            agree = sum(m.hits >= 3 and abs(m.best_f - top) <= 1e-7 * max(1, abs(top)) for m in alive)
            if agree >= min(2, len(alive)):
                early = True
                break
        if len(alive) > 1:
            alive.sort(key=lambda m: m.best_f)
            for m in alive[math.ceil(len(alive) / 2):]:
                dropped[m.name] = r + 1
            alive = alive[: math.ceil(len(alive) / 2)]
            for m in alive[1:]:
                m.inject(alive[0].best_x, alive[0].best_f)
        if time.perf_counter() >= end:
            break
    everyone.sort(key=lambda m: m.best_f)
    table = [{"algorithm": m.name, "best": m.best_f, "evaluations": m.evals,
              **({"dropped_in_round": dropped[m.name]} if m.name in dropped else {})} for m in everyone]
    return everyone[0].best_x, everyone[0].best_f, table, early
