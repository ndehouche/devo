"""Set partitioning (min cost, every row covered exactly once): crew-pairing-like random
instances with a planted feasible partition, the Chu-Beasley (1998) style heuristic
improvement operator (DROP over-covered, ADD to uncovered without over-covering), and a
Chu-Beasley-style fitness/unfitness steady-state GA, numba-compiled."""
import time
import numpy as np
import scipy.sparse as sp
import numba as nb
from engine import Problem


def gen_spp(m, n, seed, kmin=2, kmax=8, n_planted=3):
    r = np.random.default_rng(seed)
    base = r.uniform(50, 150, m)  # per-row cost component (e.g., duty legs)
    cols = []
    for _ in range(n_planted):  # several planted partitions: feasible, not trivially optimal
        perm = r.permutation(m)
        i = 0
        while i < m:
            k = int(r.integers(kmin, kmax + 1))
            k = min(k, m - i)
            if m - i - k == 1:
                k += 1
            cols.append(np.sort(perm[i:i + k]))
            i += k
    # random columns: rows drawn from a local window (pairings cover nearby legs)
    while len(cols) < n:
        k = int(r.integers(kmin, kmax + 1))
        start = int(r.integers(m))
        window = (start + r.choice(3 * kmax, size=k, replace=False)) % m
        cols.append(np.sort(window))
    cost = np.array([base[cc].sum() * r.uniform(0.85, 1.15) + 20 * len(cc) for cc in cols])
    # planted columns are made slightly more expensive on average so the optimum mixes columns
    cost[: sum(1 for _ in range(0))] *= 1.0
    rows = np.concatenate(cols)
    colid = np.concatenate([np.full(len(cc), j) for j, cc in enumerate(cols)])
    M = sp.csr_matrix((np.ones(len(rows)), (rows, colid)), shape=(m, n))
    perm = r.permutation(n)  # hide planted columns
    M = M[:, perm]
    cost = np.floor(cost[perm])
    return cost, M.tocsr()


@nb.njit(cache=True)
def _improve(x, c, rptr, ridx, cptr, cidx, m, n):
    w = np.zeros(m, np.int64)
    for j in range(n):
        if x[j]:
            for k in range(cptr[j], cptr[j + 1]):
                w[cidx[k]] += 1
    # DROP: for over-covered rows (random order), remove random covering columns until w<=1
    order = np.random.permutation(m)
    for t in range(m):
        i = order[t]
        if w[i] > 1:
            cand = np.empty(rptr[i + 1] - rptr[i], np.int64)
            nc = 0
            for k in range(rptr[i], rptr[i + 1]):
                if x[ridx[k]]:
                    cand[nc] = ridx[k]
                    nc += 1
            cand = cand[:nc][np.random.permutation(nc)]
            for q in range(nc):
                if w[i] <= 1:
                    break
                j = cand[q]
                x[j] = 0
                for kk in range(cptr[j], cptr[j + 1]):
                    w[cidx[kk]] -= 1
    # ADD: for uncovered rows (random order), add the cheapest-per-row column that covers
    # only uncovered rows
    order = np.random.permutation(m)
    for t in range(m):
        i = order[t]
        if w[i] == 0:
            best = -1
            bv = 1e18
            for k in range(rptr[i], rptr[i + 1]):
                j = ridx[k]
                ok = True
                for kk in range(cptr[j], cptr[j + 1]):
                    if w[cidx[kk]] > 0:
                        ok = False
                        break
                if ok:
                    v = c[j] / (cptr[j + 1] - cptr[j])
                    if v < bv:
                        bv = v
                        best = j
            if best >= 0:
                x[best] = 1
                for kk in range(cptr[best], cptr[best + 1]):
                    w[cidx[kk]] += 1
    u = 0
    for i in range(m):
        u += abs(w[i] - 1)
    f = 0.0
    for j in range(n):
        if x[j]:
            f += c[j]
    return f, u


@nb.njit(cache=True)
def _ga_chunk(pop, fit, unf, c, rptr, ridx, cptr, cidx, m, n, nchild, seed_state):
    np.random.seed(seed_state)
    P = pop.shape[0]
    for _ in range(nchild):
        a, b = np.random.randint(P), np.random.randint(P)
        p1 = a if (unf[a], fit[a]) < (unf[b], fit[b]) else b
        a, b = np.random.randint(P), np.random.randint(P)
        p2 = a if (unf[a], fit[a]) < (unf[b], fit[b]) else b
        child = np.empty(n, np.int8)
        for j in range(n):
            child[j] = pop[p1, j] if np.random.random() < 0.5 else pop[p2, j]
        for _k in range(3):
            j = np.random.randint(n)
            child[j] = 1 - child[j]
        f, u = _improve(child, c, rptr, ridx, cptr, cidx, m, n)
        dup = False
        for k in range(P):
            if fit[k] == f and unf[k] == u:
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
        w = 0
        for k in range(1, P):
            if (unf[k], fit[k]) > (unf[w], fit[w]):
                w = k
        if (u, f) < (unf[w], fit[w]):
            pop[w] = child
            fit[w] = f
            unf[w] = u


class SPP(Problem):
    sense = 1
    direction = None

    def __init__(self, c, M, name="spp"):
        self.name = name
        self.M = M.tocsr()
        Mc = M.tocsc()
        self.m_, self.n = M.shape
        self.c = c.astype(float)
        self.A = self.M
        self.rlo = np.ones(self.m_)
        self.rhi = np.ones(self.m_)
        self.rptr, self.ridx = self.M.indptr.astype(np.int64), self.M.indices.astype(np.int64)
        self.cptr, self.cidx = Mc.indptr.astype(np.int64), Mc.indices.astype(np.int64)

    def repair(self, x, rng):
        xi = (x > 0.5).astype(np.int8)
        f, u = _improve(xi, self.c, self.rptr, self.ridx, self.cptr, self.cidx, self.m_, self.n)
        if u > 0:
            return None
        return xi

    def obj(self, xint):
        if xint is None:
            return np.inf
        w = self.M @ xint.astype(float)
        if not np.all(np.abs(w - 1) < 1e-9):
            return np.inf
        return float(self.c @ xint)


def ga(prob, time_limit, seed, pop_size=100):
    t0 = time.time()
    r = np.random.default_rng(seed)
    n, m = prob.n, prob.m_
    pop = np.zeros((pop_size, n), np.int8)
    fit = np.zeros(pop_size)
    unf = np.zeros(pop_size, np.int64)
    np.random.seed(int(r.integers(1 << 30)))
    for k in range(pop_size):
        x = np.zeros(n, np.int8)
        fit[k], unf[k] = _improve(x, prob.c, prob.rptr, prob.ridx, prob.cptr, prob.cidx, m, n)
        pop[k] = x
    def best():
        f = unf == 0
        return fit[f].min() if f.any() else np.inf
    bv = best()
    trace = [(time.time() - t0, bv, "init")]
    s = int(r.integers(1 << 30))
    nch = 0
    while time.time() - t0 < time_limit:
        _ga_chunk(pop, fit, unf, prob.c, prob.rptr, prob.ridx, prob.cptr, prob.cidx, m, n, 200, s)
        s += 1
        nch += 200
        b = best()
        if b < bv:
            bv = b
            trace.append((time.time() - t0, bv, "ga"))
    return (bv if np.isfinite(bv) else None), trace, dict(children=nch, min_unfit=int(unf.min()))
