"""Generalised assignment problem (min cost): Chu-Beasley-style instance types C, D, E,
heuristic repair/improvement (feasibility phase + cost-improvement phase), and a
Chu-Beasley-style steady-state GA with fitness/unfitness replacement, compiled with numba."""
import time
import numpy as np
import scipy.sparse as sp
import numba as nb
import highspy
from engine import Problem


def gen_gap(m, n, typ, seed):
    r = np.random.default_rng(seed)
    if typ == "C":
        a = r.integers(5, 26, (m, n)).astype(float)
        c = r.integers(10, 51, (m, n)).astype(float)
    elif typ == "D":
        a = r.integers(1, 101, (m, n)).astype(float)
        c = 111 - a + r.integers(-10, 11, (m, n))
    elif typ == "E":
        a = np.floor(1 - 10 * np.log(r.random((m, n)) + 1e-12))
        c = np.floor(1000 / a - 10 * r.random((m, n)))
    b = np.floor(0.8 * a.sum(1) / m)
    return c.astype(float), a, b


@nb.njit(cache=True)
def _improve(s, c, a, b, perm):
    m, n = a.shape
    load = np.zeros(m)
    for j in range(n):
        load[s[j]] += a[s[j], j]
    # phase 1: move jobs off overloaded agents (cheapest agent with room)
    for k in range(n):
        j = perm[k]
        i0 = s[j]
        if load[i0] > b[i0] + 1e-9:
            best = -1
            bc = 1e18
            for i in range(m):
                if i != i0 and load[i] + a[i, j] <= b[i] + 1e-9 and c[i, j] < bc:
                    bc = c[i, j]
                    best = i
            if best >= 0:
                load[i0] -= a[i0, j]
                load[best] += a[best, j]
                s[j] = best
    # phase 2: cost improvement within capacity
    for k in range(n):
        j = perm[k]
        i0 = s[j]
        best = i0
        bc = c[i0, j]
        for i in range(m):
            if c[i, j] < bc and load[i] + a[i, j] <= b[i] + 1e-9:
                bc = c[i, j]
                best = i
        if best != i0:
            load[i0] -= a[i0, j]
            load[best] += a[best, j]
            s[j] = best
    unfit = 0.0
    for i in range(m):
        if load[i] > b[i]:
            unfit += load[i] - b[i]
    cost = 0.0
    for j in range(n):
        cost += c[s[j], j]
    return cost, unfit


@nb.njit(cache=True)
def _ga_chunk(pop, cost, unfit, c, a, b, nchild, seed_state):
    np.random.seed(seed_state)
    P, n = pop.shape
    m = a.shape[0]
    for _ in range(nchild):
        x1, x2 = np.random.randint(P), np.random.randint(P)
        p1 = x1 if (unfit[x1], cost[x1]) < (unfit[x2], cost[x2]) else x2
        x1, x2 = np.random.randint(P), np.random.randint(P)
        p2 = x1 if (unfit[x1], cost[x1]) < (unfit[x2], cost[x2]) else x2
        child = np.empty(n, np.int64)
        cut = np.random.randint(1, n)
        for j in range(n):  # one-point crossover
            child[j] = pop[p1, j] if j < cut else pop[p2, j]
        # mutation: exchange the agents of two random jobs
        j1, j2 = np.random.randint(n), np.random.randint(n)
        t = child[j1]; child[j1] = child[j2]; child[j2] = t
        perm = np.random.permutation(n)
        cc, uu = _improve(child, c, a, b, perm)
        # duplicate check
        dup = False
        for k in range(P):
            if cost[k] == cc and unfit[k] == uu:
                same = True
                for j in range(n):
                    if pop[k, j] != child[j]:
                        same = False
                        break
                if same:
                    dup = True
                    break
        if dup:
            continue
        # replace the member with largest unfitness, then largest cost
        w = 0
        for k in range(1, P):
            if (unfit[k], cost[k]) > (unfit[w], cost[w]):
                w = k
        if (uu, cc) < (unfit[w], cost[w]):
            pop[w] = child
            cost[w] = cc
            unfit[w] = uu


class GAP(Problem):
    sense = 1

    def __init__(self, c, a, b, name="gap"):
        self.name = name
        self.cm, self.a, self.b = c, a, b
        m, n = a.shape
        self.m_, self.n_ = m, n
        self.n = m * n  # var index i*n + j
        self.c = c.reshape(-1).astype(float)
        rows, cols, vals = [], [], []
        for j in range(n):  # assignment rows
            for i in range(m):
                rows.append(j); cols.append(i * n + j); vals.append(1.0)
        for i in range(m):  # capacity rows
            for j in range(n):
                rows.append(n + i); cols.append(i * n + j); vals.append(a[i, j])
        self.A = sp.csr_matrix((vals, (rows, cols)), shape=(n + m, m * n))
        self.rlo = np.concatenate([np.ones(n), np.full(m, -highspy.kHighsInf)])
        self.rhi = np.concatenate([np.ones(n), b])

    def to_x(self, s):
        x = np.zeros(self.n, np.int8)
        x[s * self.n_ + np.arange(self.n_)] = 1
        return x

    def repair(self, x, rng):
        X = x.reshape(self.m_, self.n_) + 1e-6 * rng.random((self.m_, self.n_))
        s = np.argmax(X, axis=0).astype(np.int64)
        cost, unfit = _improve(s, self.cm, self.a, self.b, rng.permutation(self.n_).astype(np.int64))
        if unfit > 0:
            return self.best_known_x if hasattr(self, "best_known_x") else _INFEAS(self)
        return self.to_x(s)

    def obj(self, xint):
        X = xint.reshape(self.m_, self.n_)
        if not (X.sum(0) == 1).all() or ((self.a * X).sum(1) > self.b + 1e-9).any():
            return np.inf
        return float(self.c @ xint)


def _INFEAS(prob):
    x = np.zeros(prob.n, np.int8)  # infeasible marker: obj() returns inf
    return x


def ga(prob, time_limit, seed, pop_size=100):
    t0 = time.time()
    r = np.random.default_rng(seed)
    m, n = prob.m_, prob.n_
    pop = r.integers(0, m, (pop_size, n)).astype(np.int64)
    cost = np.zeros(pop_size)
    unfit = np.zeros(pop_size)
    for k in range(pop_size):
        cost[k], unfit[k] = _improve(pop[k], prob.cm, prob.a, prob.b, r.permutation(n).astype(np.int64))
    def best():
        f = unfit == 0
        return cost[f].min() if f.any() else np.inf
    bv = best()
    trace = [(time.time() - t0, bv, "init")]
    s = int(r.integers(1 << 30))
    nch = 0
    while time.time() - t0 < time_limit:
        _ga_chunk(pop, cost, unfit, prob.cm, prob.a, prob.b, 200, s)
        s += 1
        nch += 200
        b = best()
        if b < bv:
            bv = b
            trace.append((time.time() - t0, bv, "ga"))
    return (bv if np.isfinite(bv) else None), trace, dict(children=nch)
