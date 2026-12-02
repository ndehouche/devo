"""Maximum independent set on G(n,p) - negative control: the edge-formulation LP is weak
(x = 1/2 everywhere), so there are no informative super-optimal solutions to devolve.
GA: bitstring, conflict repair (drop highest-degree conflicting vertex) + greedy add (min degree)."""
import time
import numpy as np
import scipy.sparse as sp
import numba as nb
import highspy
from engine import Problem


def gen_mis(n, p, seed):
    r = np.random.default_rng(seed)
    iu = np.triu_indices(n, 1)
    mask = r.random(len(iu[0])) < p
    E = np.stack([iu[0][mask], iu[1][mask]], 1).astype(np.int64)
    return n, E


@nb.njit(cache=True)
def _repair(x, aptr, aidx, deg, order_add):
    n = len(x)
    # drop: while conflicts, remove the selected vertex with most selected neighbours
    conf = np.zeros(n, np.int64)
    for v in range(n):
        if x[v]:
            for k in range(aptr[v], aptr[v + 1]):
                if x[aidx[k]]:
                    conf[v] += 1
    while True:
        w, wc = -1, 0
        for v in range(n):
            if x[v] and conf[v] > wc:
                wc, w = conf[v], v
        if w < 0:
            break
        x[w] = 0
        for k in range(aptr[w], aptr[w + 1]):
            u = aidx[k]
            if x[u]:
                conf[u] -= 1
        conf[w] = 0
    # add in order
    for t in range(n):
        v = order_add[t]
        if not x[v]:
            ok = True
            for k in range(aptr[v], aptr[v + 1]):
                if x[aidx[k]]:
                    ok = False
                    break
            if ok:
                x[v] = 1
    return x


@nb.njit(cache=True)
def _ga_chunk(pop, fit, aptr, aidx, deg, nchild, seed_state):
    np.random.seed(seed_state)
    P, n = pop.shape
    for _ in range(nchild):
        a, b = np.random.randint(P), np.random.randint(P)
        p1 = a if fit[a] > fit[b] else b
        a, b = np.random.randint(P), np.random.randint(P)
        p2 = a if fit[a] > fit[b] else b
        child = np.empty(n, np.int8)
        for j in range(n):
            child[j] = pop[p1, j] if np.random.random() < 0.5 else pop[p2, j]
        for _k in range(2):
            j = np.random.randint(n)
            child[j] = 1 - child[j]
        # randomised min-degree add order
        key = deg + np.random.random(n) * 3.0
        order = np.argsort(key)
        child = _repair(child, aptr, aidx, deg, order)
        f = child.sum()
        dup = False
        for k in range(P):
            if fit[k] == f:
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
        w = np.argmin(fit)
        if f >= fit[w]:
            pop[w] = child
            fit[w] = f


class MIS(Problem):
    sense = -1
    direction = "down"

    def __init__(self, n, E, name="mis", clique_cuts=True):
        self.name = name
        self.n = n
        self.E = E
        self.c = -np.ones(n)
        Adj = sp.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr()
        self.aptr, self.aidx = Adj.indptr.astype(np.int64), Adj.indices.astype(np.int64)
        self.deg = np.diff(Adj.indptr).astype(np.float64)
        rows = []
        if clique_cuts:  # greedy edge-to-maximal-clique strengthening of the edge formulation
            adjset = [set(Adj.indices[Adj.indptr[v]:Adj.indptr[v + 1]]) for v in range(n)]
            seen = set()
            for (u, v) in E:
                K = [u, v]
                cand = adjset[u] & adjset[v]
                while cand:
                    w = min(cand)
                    K.append(w)
                    cand &= adjset[w]
                key = tuple(sorted(K))
                if key not in seen:
                    seen.add(key)
                    rows.append(key)
        else:
            rows = [tuple(e) for e in E]
        ri = np.concatenate([[k] * len(K) for k, K in enumerate(rows)])
        ci = np.concatenate([list(K) for K in rows])
        self.A = sp.csr_matrix((np.ones(len(ri)), (ri, ci)), shape=(len(rows), n))
        self.rlo = np.full(len(rows), -highspy.kHighsInf)
        self.rhi = np.ones(len(rows))

    def repair(self, x, rng):
        xi = (x > 0.5).astype(np.int8)
        order = np.argsort(-x + 1e-3 * rng.random(self.n) + 1e-4 * self.deg)
        return _repair(xi, self.aptr, self.aidx, self.deg, order.astype(np.int64))


def ga(prob, time_limit, seed, pop_size=100):
    t0 = time.time()
    r = np.random.default_rng(seed)
    n = prob.n
    pop = np.zeros((pop_size, n), np.int8)
    fit = np.zeros(pop_size, np.int64)
    for k in range(pop_size):
        x = (r.random(n) < 0.2).astype(np.int8)
        x = _repair(x, prob.aptr, prob.aidx, prob.deg, r.permutation(n).astype(np.int64))
        pop[k] = x
        fit[k] = x.sum()
    bv = fit.max()
    trace = [(time.time() - t0, bv, "init")]
    s = int(r.integers(1 << 30))
    nch = 0
    while time.time() - t0 < time_limit:
        _ga_chunk(pop, fit, prob.aptr, prob.aidx, prob.deg, 200, s)
        s += 1
        nch += 200
        if fit.max() > bv:
            bv = fit.max()
            trace.append((time.time() - t0, bv, "ga"))
    return int(bv), trace, dict(children=nch)
