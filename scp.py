"""Set covering: random instances in the style of the OR-Library scp4x-scpNRx sets (and unicost),
the Beasley-Chu (1996) heuristic repair (greedy cost/coverage add + redundant-column drop),
and the Beasley-Chu steady-state GA (fusion crossover, variable mutation rate), numba-compiled."""
import time
import numpy as np
import scipy.sparse as sp
import numba as nb
from engine import Problem


def gen_scp(m, n, dens, seed, unicost=False):
    r = np.random.default_rng(seed)
    M = r.random((m, n)) < dens
    for i in range(m):           # every row covered by at least 2 columns
        while M[i].sum() < 2:
            M[i, r.integers(n)] = True
    for j in range(n):           # every column covers at least 1 row
        if not M[:, j].any():
            M[r.integers(m), j] = True
    c = np.ones(n) if unicost else r.integers(1, 101, n).astype(float)
    return c, sp.csr_matrix(M.astype(float))


@nb.njit(cache=True)
def _repair(x, c, rptr, ridx, cptr, cidx, m, n, rnd):
    # w[i] = number of selected columns covering row i
    w = np.zeros(m, np.int64)
    for j in range(n):
        if x[j]:
            for k in range(cptr[j], cptr[j + 1]):
                w[cidx[k]] += 1
    uncov = np.zeros(m, np.bool_)
    for i in range(m):
        uncov[i] = w[i] == 0
    order = np.random.permutation(m) if rnd else np.arange(m)
    for t in range(m):
        i = order[t]
        if not uncov[i]:
            continue
        best = -1
        bv = 1e18
        for k in range(rptr[i], rptr[i + 1]):
            j = ridx[k]
            cnt = 0
            for kk in range(cptr[j], cptr[j + 1]):
                if uncov[cidx[kk]]:
                    cnt += 1
            v = c[j] / cnt
            if v < bv:
                bv = v
                best = j
        x[best] = 1
        for kk in range(cptr[best], cptr[best + 1]):
            w[cidx[kk]] += 1
            uncov[cidx[kk]] = False
    # drop redundant columns, most expensive first
    sel = np.nonzero(x)[0]
    sel = sel[np.argsort(-c[sel])]
    for j in sel:
        red = True
        for kk in range(cptr[j], cptr[j + 1]):
            if w[cidx[kk]] < 2:
                red = False
                break
        if red:
            x[j] = 0
            for kk in range(cptr[j], cptr[j + 1]):
                w[cidx[kk]] -= 1
    return x


@nb.njit(cache=True)
def _ga_chunk(pop, fit, hashes, c, rptr, ridx, cptr, cidx, m, n, nchild, t0child, seed_state):
    np.random.seed(seed_state)
    P = pop.shape[0]
    mf, mc, mg = 10.0, 200.0, 2.0
    for t in range(nchild):
        a, b = np.random.randint(P), np.random.randint(P)
        p1 = a if fit[a] < fit[b] else b
        a, b = np.random.randint(P), np.random.randint(P)
        p2 = a if fit[a] < fit[b] else b
        child = np.empty(n, np.int8)
        f1, f2 = fit[p1], fit[p2]
        pr = f2 / (f1 + f2)  # fusion: fitter parent more likely
        for j in range(n):
            if pop[p1, j] == pop[p2, j]:
                child[j] = pop[p1, j]
            else:
                child[j] = pop[p1, j] if np.random.random() < pr else pop[p2, j]
        tt = t0child + t
        nm = int(np.ceil(mf / (1.0 + np.exp(-4.0 * mg * (tt - mc) / mf))))
        for _k in range(nm):
            j = np.random.randint(n)
            child[j] = 1 - child[j]
        child = _repair(child, c, rptr, ridx, cptr, cidx, m, n, True)
        f = 0.0
        h = np.int64(1469598103934665603)
        for j in range(n):
            if child[j]:
                f += c[j]
                h = (h ^ (j + 1)) * np.int64(1099511628211)
        dup = False
        for k in range(P):
            if hashes[k] == h and fit[k] == f:
                dup = True
                break
        if dup:
            continue
        # replace a random member with below-average fitness
        avg = fit.mean()
        for _try in range(100):
            k = np.random.randint(P)
            if fit[k] > avg:
                break
        pop[k] = child
        fit[k] = f
        hashes[k] = h


class SCP(Problem):
    sense = 1
    direction = "up"

    def __init__(self, c, M, name="scp"):
        self.name = name
        self.M = M.tocsr()
        Mc = M.tocsc()
        self.m_, self.n = M.shape
        self.c = c.astype(float)
        self.A = self.M
        self.rlo = np.ones(self.m_)
        self.rhi = np.full(self.m_, np.inf)
        self.rptr, self.ridx = self.M.indptr.astype(np.int64), self.M.indices.astype(np.int64)
        self.cptr, self.cidx = Mc.indptr.astype(np.int64), Mc.indices.astype(np.int64)

    def repair(self, x, rng):
        xi = (x > 1 - 1e-6).astype(np.int8)  # keep the LP's integral 1s, then greedy completion
        return _repair(xi, self.c, self.rptr, self.ridx, self.cptr, self.cidx, self.m_, self.n, False)


def ga(prob, time_limit, seed, pop_size=100):
    t0 = time.time()
    r = np.random.default_rng(seed)
    n, m = prob.n, prob.m_
    pop = np.zeros((pop_size, n), np.int8)
    fit = np.zeros(pop_size)
    hashes = np.arange(pop_size, dtype=np.int64)
    for k in range(pop_size):
        x = np.zeros(n, np.int8)
        for i in range(m):  # random column for each row
            cols = prob.ridx[prob.rptr[i]:prob.rptr[i + 1]]
            x[r.choice(cols)] = 1
        x = _repair(x, prob.c, prob.rptr, prob.ridx, prob.cptr, prob.cidx, m, n, True)
        pop[k] = x
        fit[k] = prob.c @ x
    bv = fit.min()
    trace = [(time.time() - t0, bv, "init")]
    s = int(r.integers(1 << 30))
    nch = 0
    while time.time() - t0 < time_limit:
        _ga_chunk(pop, fit, hashes, prob.c, prob.rptr, prob.ridx, prob.cptr, prob.cidx, m, n, 100, nch, s)
        s += 1
        nch += 100
        if fit.min() < bv:
            bv = fit.min()
            trace.append((time.time() - t0, bv, "ga"))
    return bv, trace, dict(children=nch)
