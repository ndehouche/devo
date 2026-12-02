"""Multidimensional knapsack: instances (Chu & Beasley 1998 generator), repair, and the
Chu-Beasley steady-state GA, compiled with numba so the baseline runs at C speed."""
import time
import numpy as np
import scipy.sparse as sp
import numba as nb
import highspy
from engine import Problem, LP


def gen_mkp(n, m, alpha, seed):
    r = np.random.default_rng(seed)
    w = r.integers(0, 1001, size=(m, n)).astype(float)
    b = np.floor(alpha * w.sum(1))
    p = np.floor(w.sum(0) / m + 500 * r.random(n))
    return p, w, b


@nb.njit(cache=True)
def _repair(x, w, b, order_drop, order_add):
    m, n = w.shape
    load = np.zeros(m)
    for j in range(n):
        if x[j]:
            for i in range(m):
                load[i] += w[i, j]
    # DROP: increasing utility
    for k in range(n):
        j = order_drop[k]
        feas = True
        for i in range(m):
            if load[i] > b[i] + 1e-9:
                feas = False
                break
        if feas:
            break
        if x[j]:
            x[j] = 0
            for i in range(m):
                load[i] -= w[i, j]
    # ADD: decreasing utility
    for k in range(n):
        j = order_add[k]
        if not x[j]:
            ok = True
            for i in range(m):
                if load[i] + w[i, j] > b[i] + 1e-9:
                    ok = False
                    break
            if ok:
                x[j] = 1
                for i in range(m):
                    load[i] += w[i, j]
    return x


@nb.njit(cache=True)
def _ga_chunk(pop, fit, p, w, b, order_drop, order_add, hashes, nchild, seed_state):
    np.random.seed(seed_state)
    P, n = pop.shape
    best = fit.max()
    for _ in range(nchild):
        # binary tournament x2
        a, c = np.random.randint(P), np.random.randint(P)
        p1 = a if fit[a] > fit[c] else c
        a, c = np.random.randint(P), np.random.randint(P)
        p2 = a if fit[a] > fit[c] else c
        child = np.empty(n, np.int8)
        for j in range(n):
            child[j] = pop[p1, j] if np.random.random() < 0.5 else pop[p2, j]
        # mutation: two random bits
        for _k in range(2):
            j = np.random.randint(n)
            child[j] = 1 - child[j]
        child = _repair(child, w, b, order_drop, order_add)
        f = 0.0
        h = np.int64(1469598103934665603)
        for j in range(n):
            if child[j]:
                f += p[j]
                h = (h ^ (j + 1)) * np.int64(1099511628211)
        # duplicate check
        dup = False
        for k in range(P):
            if hashes[k] == h and fit[k] == f:
                dup = True
                break
        if dup:
            continue
        worst = np.argmin(fit)
        if f > fit[worst]:
            pop[worst] = child
            fit[worst] = f
            hashes[worst] = h
            if f > best:
                best = f
    return best


class MKP(Problem):
    sense = -1
    direction = "down"

    def __init__(self, p, w, b, name="mkp"):
        self.name = name
        self.p, self.w, self.b = p, w, b
        m, n = w.shape
        self.n = n
        self.c = -p.astype(float)
        self.A = sp.csr_matrix(w)
        self.rlo = np.full(m, -highspy.kHighsInf)
        self.rhi = b.astype(float)
        # surrogate multipliers from LP duals (as in Chu & Beasley)
        lp = LP(self.c, self.A, self.rlo, self.rhi)
        x, _ = lp.solve(np.zeros(n), np.ones(n))
        duals = -np.asarray(lp.h.getSolution().row_dual)
        duals = np.maximum(duals, 1e-9)
        u = p / (duals @ w + 1e-12)
        self.order_add = np.argsort(-u).astype(np.int64)
        self.order_drop = self.order_add[::-1].copy()

    def repair(self, x, rng):
        xi = (x > 0.5).astype(np.int8)
        return _repair(xi, self.w, self.b, self.order_drop, self.order_add)


def ga(prob, time_limit, seed, pop_size=100):
    t0 = time.time()
    r = np.random.default_rng(seed)
    n = prob.n
    pop = np.zeros((pop_size, n), np.int8)
    fit = np.zeros(pop_size)
    hashes = np.zeros(pop_size, np.int64)
    for k in range(pop_size):
        x = (r.random(n) < 0.5).astype(np.int8)
        # random-order drop then add, as in C&B initialisation (randomised)
        perm = r.permutation(n).astype(np.int64)
        x = _repair(x, prob.w, prob.b, perm, prob.order_add)
        pop[k] = x
        fit[k] = prob.p @ x
        hashes[k] = k  # distinct placeholders
    trace = [(time.time() - t0, fit.max(), "init")]
    best = fit.max()
    chunk = 200
    s = int(r.integers(1 << 30))
    nchildren = 0
    while time.time() - t0 < time_limit:
        b = _ga_chunk(pop, fit, prob.p, prob.w, prob.b, prob.order_drop, prob.order_add,
                      hashes, chunk, s)
        s += 1
        nchildren += chunk
        if b > best:
            best = b
            trace.append((time.time() - t0, best, "ga"))
    return best, trace, dict(children=nchildren)
