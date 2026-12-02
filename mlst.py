"""Minimum labelling Steiner tree.

Formulation (label space only, exponential, separated lazily):
    min sum_l y_l
    s.t. sum_{l in Lab(delta(S))} y_l >= 1   for every node set S separating two terminals
This is exact for integer y (terminals connected in the subgraph of chosen labels <=> every
terminal cut carries a chosen label). Fractional separation uses root->terminal max-flow with
edge capacities y_{l(e)} (a violated edge cut implies a violated label cut).

Baselines: MVCA-type greedy, the Pilot Method (Cerulli et al. 2006), and a label-subset GA
in the style of Xiong, Golden & Wasil with MVCA repair, all numba-compiled."""
import time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import maximum_flow
import numba as nb
from engine import Problem


def gen_mlst(n, d, nlab, seed, qfrac=0.25):
    r = np.random.default_rng(seed)
    m_target = int(round(d * n * (n - 1) / 2))
    edges = set()
    perm = r.permutation(n)
    for k in range(1, n):  # random spanning tree for connectivity
        u, v = perm[k], perm[r.integers(k)]
        edges.add((min(u, v), max(u, v)))
    while len(edges) < m_target:
        u, v = r.integers(n), r.integers(n)
        if u != v:
            edges.add((min(u, v), max(u, v)))
    E = np.array(sorted(edges), dtype=np.int64)
    lab = r.integers(0, nlab, len(E)).astype(np.int64)
    Q = np.sort(r.choice(n, size=max(2, int(round(qfrac * n))), replace=False)).astype(np.int64)
    return n, E, lab, nlab, Q


@nb.njit(cache=True)
def _find(p, a):
    while p[a] != a:
        p[a] = p[p[a]]
        a = p[a]
    return a


@nb.njit(cache=True)
def _ncomp_terms(sel, n, E, lab, Q):
    p = np.arange(n)
    for e in range(E.shape[0]):
        if sel[lab[e]]:
            a, b = _find(p, E[e, 0]), _find(p, E[e, 1])
            if a != b:
                p[a] = b
    roots = np.empty(len(Q), np.int64)
    for k in range(len(Q)):
        roots[k] = _find(p, Q[k])
    roots = np.sort(roots)
    c = 1
    for k in range(1, len(Q)):
        if roots[k] != roots[k - 1]:
            c += 1
    return c


@nb.njit(cache=True)
def _repair(sel, n, E, lab, L, Q, drop_order):
    # greedy MVCA completion: add the label that minimises the number of terminal components
    c = _ncomp_terms(sel, n, E, lab, Q)
    while c > 1:
        best, bc = -1, 1 << 30
        for l in range(L):
            if not sel[l]:
                sel[l] = True
                cc = _ncomp_terms(sel, n, E, lab, Q)
                sel[l] = False
                if cc < bc:
                    bc, best = cc, l
        sel[best] = True
        c = bc
    # drop redundant labels
    for k in range(L):
        l = drop_order[k]
        if sel[l]:
            sel[l] = False
            if _ncomp_terms(sel, n, E, lab, Q) > 1:
                sel[l] = True
    return sel


@nb.njit(cache=True)
def _pilot(n, E, lab, L, Q):
    best = L + 1
    bestsel = np.ones(L, np.bool_)
    for l0 in range(L):
        sel = np.zeros(L, np.bool_)
        sel[l0] = True
        sel = _repair(sel, n, E, lab, L, Q, np.arange(L))
        k = sel.sum()
        if k < best:
            best = k
            bestsel = sel.copy()
    return best, bestsel


@nb.njit(cache=True)
def _ga_chunk(pop, fit, n, E, lab, L, Q, nchild, seed_state):
    np.random.seed(seed_state)
    P = pop.shape[0]
    for _ in range(nchild):
        a, b = np.random.randint(P), np.random.randint(P)
        p1 = a if fit[a] < fit[b] else b
        a, b = np.random.randint(P), np.random.randint(P)
        p2 = a if fit[a] < fit[b] else b
        child = np.zeros(L, np.bool_)
        for l in range(L):
            child[l] = pop[p1, l] if np.random.random() < 0.5 else pop[p2, l]
        # mutation: add a random label (then redundant labels are removed by repair)
        child[np.random.randint(L)] = True
        child = _repair(child, n, E, lab, L, Q, np.random.permutation(L))
        f = child.sum()
        dup = False
        for k in range(P):
            if fit[k] == f:
                same = True
                for l in range(L):
                    if pop[k, l] != child[l]:
                        same = False
                        break
                if same:
                    dup = True
                    break
        if dup:
            continue
        w = np.argmax(fit)
        if f <= fit[w]:
            pop[w] = child
            fit[w] = f


class MLST(Problem):
    sense = 1
    lazy = True
    direction = "up"

    def __init__(self, n, E, lab, L, Q, name="mlst"):
        self.name = name
        self.nn, self.E, self.lab, self.L, self.Q = n, E, lab, L, Q
        self.n = L
        self.c = np.ones(L)
        # initial rows: singleton cuts for each terminal
        rows, cols = [], []
        for k, t in enumerate(Q):
            ls = np.unique(lab[(E[:, 0] == t) | (E[:, 1] == t)])
            rows += [k] * len(ls)
            cols += list(ls)
        self.A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(Q), L))
        self.rlo = np.ones(len(Q))
        self.rhi = np.full(len(Q), np.inf)
        # adjacency for max-flow (both directions)
        self.u = np.concatenate([E[:, 0], E[:, 1]])
        self.v = np.concatenate([E[:, 1], E[:, 0]])
        self.elab = np.concatenate([lab, lab])

    def _label_cut(self, S_mask):
        cross = S_mask[self.E[:, 0]] != S_mask[self.E[:, 1]]
        ls = np.unique(self.lab[cross])
        return ls

    def separate(self, y):
        cuts = []
        n, E, lab, Q = self.nn, self.E, self.lab, self.Q
        # 1) components of the chosen-label subgraph (exact for integral y)
        chosen = y > 1 - 1e-6
        p = np.arange(n)
        ee = E[chosen[lab]]
        # union-find via scipy connected components
        from scipy.sparse.csgraph import connected_components
        G = sp.csr_matrix((np.ones(len(ee)), (ee[:, 0], ee[:, 1])), shape=(n, n)) if len(ee) else sp.csr_matrix((n, n))
        ncomp, comp = connected_components(G, directed=False)
        tc = np.unique(comp[Q])
        if len(tc) > 1:
            for cidx in tc:
                S = comp == cidx
                ls = self._label_cut(S)
                if y[ls].sum() < 1 - 1e-6:
                    cuts.append((ls, np.ones(len(ls)), 1.0, np.inf))
            if cuts:
                return cuts
        # 2) fractional: max-flow root -> terminal with capacities y_{l(e)}
        if np.all(np.abs(y - np.round(y)) < 1e-6):
            return cuts
        SCALE = 10**6
        capv = np.round(y[self.elab] * SCALE).astype(np.int32)
        C = sp.csr_matrix((capv, (self.u, self.v)), shape=(n, n))
        C.sum_duplicates()
        root = Q[0]
        seen_cuts = set()
        for t in Q[1:]:
            res = maximum_flow(C, int(root), int(t))
            if res.flow_value >= SCALE * (1 - 1e-6):
                continue
            F = res.flow
            R = (C - F)
            R.data = np.maximum(R.data, 0)
            R.eliminate_zeros()
            # BFS on residual graph from root
            from scipy.sparse.csgraph import breadth_first_order
            reach = breadth_first_order(R, int(root), directed=True, return_predecessors=False)
            S = np.zeros(n, bool)
            S[reach] = True
            ls = self._label_cut(S)
            key = ls.tobytes()
            if key in seen_cuts:
                continue
            seen_cuts.add(key)
            if y[ls].sum() < 1 - 1e-6:
                cuts.append((ls, np.ones(len(ls)), 1.0, np.inf))
            if len(cuts) >= 10:
                break
        return cuts

    def repair(self, y, rng):
        sel = y > 0.5
        order = np.argsort(y + 1e-6 * rng.random(self.L)).astype(np.int64)  # drop least-used first
        sel = _repair(sel.copy(), self.nn, self.E, self.lab, self.L, self.Q, order)
        return sel.astype(np.int8)

    def obj(self, x):
        if x is None:
            return np.inf
        if _ncomp_terms(x.astype(np.bool_), self.nn, self.E, self.lab, self.Q) > 1:
            return np.inf
        return float(x.sum())


def pilot(prob):
    t0 = time.time()
    b, sel = _pilot(prob.nn, prob.E, prob.lab, prob.L, prob.Q)
    return int(b), time.time() - t0


def mvca(prob):
    sel = np.zeros(prob.L, np.bool_)
    sel = _repair(sel, prob.nn, prob.E, prob.lab, prob.L, prob.Q, np.arange(prob.L))
    return int(sel.sum())


def ga(prob, time_limit, seed, pop_size=40):
    t0 = time.time()
    r = np.random.default_rng(seed)
    L = prob.L
    pop = np.zeros((pop_size, L), np.bool_)
    fit = np.zeros(pop_size, np.int64)
    for k in range(pop_size):
        sel = r.random(L) < 0.1
        sel = _repair(sel, prob.nn, prob.E, prob.lab, L, prob.Q, r.permutation(L).astype(np.int64))
        pop[k] = sel
        fit[k] = sel.sum()
    bv = fit.min()
    trace = [(time.time() - t0, bv, "init")]
    s = int(r.integers(1 << 30))
    nch = 0
    while time.time() - t0 < time_limit:
        _ga_chunk(pop, fit, prob.nn, prob.E, prob.lab, L, prob.Q, 20, s)
        s += 1
        nch += 20
        if fit.min() < bv:
            bv = fit.min()
            trace.append((time.time() - t0, bv, "ga"))
    return int(bv), trace, dict(children=nch)
