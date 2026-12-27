"""Compiled kernels (Numba) for large travelling-salesman instances. Optional: callers fall back without it."""
from __future__ import annotations

import os
import time

import numpy as np

try:
    if os.environ.get("SUPERSOLVER_NO_SPEED"):  # lets the tests cover the fallback
        raise ImportError
    from numba import njit

    AVAILABLE = True
except ImportError:
    AVAILABLE = False

    def njit(*args, **kwargs):
        return args[0] if args and callable(args[0]) else (lambda f: f)


@njit(cache=True)
def _reverse(tour, pos, i, j, log, used):
    """Reverse positions i..j (cyclic) by swapping the shorter side. Repeating the call undoes it.

    Returns (used, mirrored); mirrored means the other side was swapped, so the tour now reads backwards.
    """
    n = len(tour)
    if used < len(log):
        log[used, 0], log[used, 1] = i, j
    inner = (j - i) % n + 1
    mirrored = 2 * inner > n
    if mirrored:
        i, j, inner = (j + 1) % n, (i - 1) % n, n - inner
    for _ in range(inner // 2):
        a, b = tour[i], tour[j]
        tour[i], tour[j] = b, a
        pos[b], pos[a] = i, j
        i = i + 1 if i + 1 < n else 0
        j = j - 1 if j > 0 else n - 1
    return used + 1, mirrored


@njit(cache=True)
def _flip(tour, pos, x, y, way, log, used):
    """Reverse the block that runs from city x to city y in reading direction way (+1 or -1)."""
    if way == 1:
        used, mirrored = _reverse(tour, pos, pos[x], pos[y], log, used)
    else:
        used, mirrored = _reverse(tour, pos, pos[y], pos[x], log, used)
    return used, -way if mirrored else way


@njit(cache=True)
def _improve(D, near, tour, pos, stack, top, queued, log, used):
    """2-opt and Or-opt on neighbour lists until the queued cities are locally optimal. Returns (gain, used)."""
    n, gain = len(tour), 0.0
    touched = np.empty(6, np.int64)
    while top > 0:
        top -= 1
        a = stack[top]
        queued[a] = False
        again = True
        while again:
            again = False
            for way in (1, -1):  # read the tour in this direction; b follows a
                b = tour[(pos[a] + way) % n]
                dab = D[a, b]
                for c in near[a]:
                    g = dab - D[a, c]
                    if g <= 1e-10:
                        break
                    d = tour[(pos[c] + way) % n]
                    delta = g + D[c, d] - D[b, d]
                    if delta > 1e-9 and d != a:  # 2-opt: a [b .. c] d -> a [c .. b] d
                        used, _ = _flip(tour, pos, b, c, way, log, used)
                        gain += delta
                        touched[:] = (a, b, c, d, a, a)
                        again = True
                        break
                    for size in range(1, min(3, n - 3) + 1):  # Or-opt: p [e .. a] b, move [e .. a] next to c
                        if (pos[a] - pos[c]) * way % n < size:
                            break
                        e, p = tour[(pos[a] - way * (size - 1)) % n], tour[(pos[a] - way * size) % n]
                        base = g + D[p, e] - D[p, b]
                        for t in (1, -1):
                            f = tour[(pos[c] + way * t) % n]
                            if (pos[a] - pos[f]) * way % n < size:
                                continue
                            delta = base + D[c, f] - D[e, f]
                            if delta > 1e-9:  # p [e .. a][b .. u] -> p [b .. u][segment], u is c or f
                                u = c if t == 1 else f
                                used, w = _flip(tour, pos, e, u, way, log, used)
                                used, w = _flip(tour, pos, u, b, w, log, used)
                                if t == -1:
                                    used, w = _flip(tour, pos, a, e, w, log, used)
                                gain += delta
                                touched[:] = (a, b, c, e, p, f)
                                again = True
                                break
                        if again:
                            break
                    if again:
                        break
                if again:
                    for v in touched:
                        if not queued[v] and v != a:
                            queued[v] = True
                            stack[top] = v
                            top += 1
                    break
    return gain, used


@njit(cache=True)
def _kicks(D, near, tour, rounds, seed):
    """Iterated local search: small double bridge, local repair, undo if worse. Returns the total gain."""
    np.random.seed(seed)
    n = len(tour)
    pos = np.empty(n, np.int64)
    for i in range(n):
        pos[tour[i]] = i
    stack, queued, log = tour.copy(), np.ones(n, np.bool_), np.empty((100_000, 2), np.int64)
    total, _ = _improve(D, near, tour, pos, stack, n, queued, log, len(log))
    span = min(50, max(1, n // 3))
    for _ in range(rounds):
        i = np.random.randint(n)
        l1, l2 = 1 + np.random.randint(span), 1 + np.random.randint(span)
        if l1 + l2 + 2 > n:
            continue
        x, s1, e1 = tour[i], tour[(i + 1) % n], tour[(i + l1) % n]
        s2, e2, y = tour[(i + l1 + 1) % n], tour[(i + l1 + l2) % n], tour[(i + l1 + l2 + 1) % n]
        change = D[x, s1] + D[e1, s2] + D[e2, y] - D[x, s2] - D[e2, s1] - D[e1, y]
        used, way = _flip(tour, pos, s1, e2, 1, log, 0)
        used, way = _flip(tour, pos, e2, s2, way, log, used)
        used, way = _flip(tour, pos, e1, s1, way, log, used)
        top = 0
        for v in (x, s1, e1, s2, e2, y):
            if not queued[v]:
                queued[v] = True
                stack[top] = v
                top += 1
        g, used = _improve(D, near, tour, pos, stack, top, queued, log, used)
        if change + g < -1e-9 and used <= len(log):
            for k in range(used - 1, -1, -1):
                _reverse(tour, pos, log[k, 0], log[k, 1], log, len(log))
        else:
            total += change + g
    return total


def improve_tour(D, tour, seconds: float, seed: int = 0, neighbors: int = 10):
    """Return (tour, kicks). D must be symmetric."""
    end = time.perf_counter() + seconds
    n = len(D)
    k = min(neighbors, n - 1)
    big = D + np.diag(np.full(n, np.inf))
    part = np.argpartition(big, k - 1, axis=1)[:, :k]
    near = np.take_along_axis(part, np.argsort(np.take_along_axis(big, part, 1), axis=1), 1).astype(np.int64)
    best = np.array(tour, dtype=np.int64)
    D = np.ascontiguousarray(D, dtype=np.float64)
    chunk, kicks, r = 2_000, 0, 0
    while time.perf_counter() < end or r == 0:
        t = time.perf_counter()
        _kicks(D, near, best, chunk, seed + r)
        kicks, r = kicks + chunk, r + 1
        spent = max(1e-3, time.perf_counter() - t)
        chunk = int(np.clip(chunk * min(4.0, (seconds / 20) / spent), 200, 2_000_000))
    return best.tolist(), kicks


@njit(cache=True)
def one_tree(D, pi):
    """Minimum 1-tree with node penalties: (weight, degrees)."""
    n = len(D)
    degree, near, parent, done = np.zeros(n), np.empty(n), np.ones(n, np.int64), np.zeros(n, np.bool_)
    for j in range(n):
        near[j] = D[1, j] + pi[1] + pi[j]
    done[0] = done[1] = True
    total = 0.0
    for _ in range(n - 2):
        v, low = -1, np.inf
        for j in range(n):
            if not done[j] and near[j] < low:
                v, low = j, near[j]
        total += low
        degree[v] += 1
        degree[parent[v]] += 1
        done[v] = True
        for j in range(n):
            if not done[j]:
                w = D[v, j] + pi[v] + pi[j]
                if w < near[j]:
                    near[j], parent[j] = w, v
    a = b = np.inf
    ia = ib = 1
    for j in range(1, n):
        w = D[0, j] + pi[0] + pi[j]
        if w < a:
            a, b, ia, ib = w, a, j, ia
        elif w < b:
            b, ib = w, j
    degree[ia] += 1
    degree[ib] += 1
    degree[0] = 2
    return total + a + b, degree
