"""Generic assignment-type problems ("GAP family").

Every job j is assigned to exactly one option i. Assigning (i, j) costs c[i, j] and consumes
coef units on one or more capacity rows. Optionally an option carries a fixed cost f[i] paid
if it is used (facility location), and at most P options may be used (p-median).

Covers: GAP, multi-resource GAP (MRGAP), single-source capacitated facility location
(SSCFLP), capacitated p-median (CPMP), multiple-choice multidimensional knapsack (MMKP).

One repair/improvement operator (Chu-Beasley style: cardinality fix, feasibility phase,
cost-improvement phase, facility-closing phase) is shared by the GA and by DGA+R / DIVE+R,
so the comparison isolates the search strategy.
"""
import time
import numpy as np
import scipy.sparse as sp
import numba as nb
import highspy
from engine import Problem

BIG = 1e6


# ----------------------------------------------------------------------------- generators
def gen_mrgap(m, n, K, seed):
    r = np.random.default_rng(seed)
    a = r.integers(1, 101, (m, K, n)).astype(float)                 # type-D-like
    c = np.floor(111 - a.mean(1) + r.integers(-10, 11, (m, n)))
    b = np.floor(0.8 * a.sum(2) / m)                                # (m, K)
    rows, coefs = [], []
    for i in range(m):
        for j in range(n):
            rows.append([i * K + k for k in range(K)])
            coefs.append([a[i, k, j] for k in range(K)])
    return dict(m=m, n=n, c=c, f=np.zeros(m), P=m, rows=rows, coefs=coefs,
                cap=b.reshape(-1), rowfac=-np.ones(m * K, int))


def gen_sscflp(m, n, ratio, seed):
    """Cornuejols-Sridharan-Thizy style: random points, cost = 10 * distance * demand."""
    r = np.random.default_rng(seed)
    F = r.random((m, 2)); C = r.random((n, 2))
    d = r.integers(5, 36, n).astype(float)
    s = r.integers(10, 161, m).astype(float)
    s = np.floor(s * ratio * d.sum() / s.sum())
    f = np.floor(r.uniform(0, 90, m) + r.uniform(100, 110, m) * np.sqrt(s))
    dist = np.sqrt(((F[:, None, :] - C[None, :, :]) ** 2).sum(2))
    c = np.floor(10 * dist * d[None, :])
    rows = [[i] for i in range(m) for j in range(n)]
    coefs = [[d[j]] for i in range(m) for j in range(n)]
    return dict(m=m, n=n, c=c, f=f, P=m, rows=rows, coefs=coefs, cap=s, rowfac=np.arange(m))


def gen_cpmp(n, p, seed, tau=0.9):
    """Osman-Christofides style: points in [0,100]^2, demand U[1,20], Q = sum(d)/(p*tau)."""
    r = np.random.default_rng(seed)
    X = r.uniform(0, 100, (n, 2))
    d = r.integers(1, 21, n).astype(float)
    Q = np.ceil(d.sum() / (p * tau))
    c = np.round(np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(2)))
    rows = [[i] for i in range(n) for j in range(n)]
    coefs = [[d[j]] for i in range(n) for j in range(n)]
    return dict(m=n, n=n, c=c, f=np.zeros(n), P=p, rows=rows, coefs=coefs,
                cap=np.full(n, Q), rowfac=np.arange(n))


def gen_mmkp(G, L, R, seed, tight=0.3):
    """Groups = jobs, items = options; global resource rows; maximise value (cost = -value)."""
    r = np.random.default_rng(seed)
    w = r.integers(1, 101, (R, L, G)).astype(float)
    v = np.floor(w.mean(0) + r.uniform(0, 50, (L, G)))               # correlated with weight
    # feasible by construction: the lightest item of every group fits; capacity adds a share
    # `tight` of the gap between that load and the average-item load
    kstar = w.sum(0).argmin(0)                                       # (G,)
    light = w[:, kstar, np.arange(G)].sum(1)                         # (R,)
    W = np.floor(light + tight * (w.mean(1).sum(1) - light))
    rows = [list(range(R)) for i in range(L) for j in range(G)]
    coefs = [[w[k, i, j] for k in range(R)] for i in range(L) for j in range(G)]
    return dict(m=L, n=G, c=-v, f=np.zeros(L), P=L, rows=rows, coefs=coefs, cap=W,
                rowfac=-np.ones(R, int), sense=-1)


# ----------------------------------------------------------------------------- repair
@nb.njit(cache=True)
def _add(i, j, n, ptr, prow, pcoef, load, sign):
    p = i * n + j
    for k in range(ptr[p], ptr[p + 1]):
        load[prow[k]] += sign * pcoef[k]


@nb.njit(cache=True)
def _fits(i, j, n, ptr, prow, pcoef, load, cap):
    p = i * n + j
    for k in range(ptr[p], ptr[p + 1]):
        if load[prow[k]] + pcoef[k] > cap[prow[k]] + 1e-9:
            return False
    return True


@nb.njit(cache=True)
def _over(i, j, n, ptr, prow, pcoef, load, cap):
    p = i * n + j
    for k in range(ptr[p], ptr[p + 1]):
        if load[prow[k]] > cap[prow[k]] + 1e-9:
            return True
    return False


@nb.njit(cache=True)
def _improve(s, c, f, P, ptr, prow, pcoef, cap, perm, close_phase, strong):
    m, n = c.shape
    R = cap.shape[0]
    load = np.zeros(R)
    cnt = np.zeros(m, np.int64)
    for j in range(n):
        _add(s[j], j, n, ptr, prow, pcoef, load, 1.0)
        cnt[s[j]] += 1
    nused = 0
    for i in range(m):
        if cnt[i] > 0:
            nused += 1
    # phase 0: cardinality - close the least-used options until at most P are used
    while nused > P:
        w, wc = -1, 1 << 40
        for i in range(m):
            if 0 < cnt[i] < wc:
                wc, w = cnt[i], i
        for j in range(n):
            if s[j] == w:
                _add(w, j, n, ptr, prow, pcoef, load, -1.0)
                best, bv = -1, 1e18
                for i in range(m):
                    if i != w and cnt[i] > 0:
                        v = c[i, j] + (0.0 if _fits(i, j, n, ptr, prow, pcoef, load, cap) else BIG)
                        if v < bv:
                            bv, best = v, i
                s[j] = best
                _add(best, j, n, ptr, prow, pcoef, load, 1.0)
                cnt[best] += 1
        cnt[w] = 0
        nused -= 1
    # phase 1: feasibility - move jobs off overloaded rows to the cheapest option that fits
    for t in range(n):
        j = perm[t]
        i0 = s[j]
        if _over(i0, j, n, ptr, prow, pcoef, load, cap):
            _add(i0, j, n, ptr, prow, pcoef, load, -1.0)
            best, bv = -1, 1e18
            for i in range(m):
                if i == i0:
                    continue
                if cnt[i] == 0 and (nused - (1 if cnt[i0] == 1 else 0)) >= P:
                    continue
                if _fits(i, j, n, ptr, prow, pcoef, load, cap):
                    v = c[i, j] + (f[i] if cnt[i] == 0 else 0.0)
                    if v < bv:
                        bv, best = v, i
            if best >= 0:
                cnt[i0] -= 1
                if cnt[i0] == 0:
                    nused -= 1
                if cnt[best] == 0:
                    nused += 1
                cnt[best] += 1
                s[j] = best
                _add(best, j, n, ptr, prow, pcoef, load, 1.0)
            else:
                _add(i0, j, n, ptr, prow, pcoef, load, 1.0)
    # phase 1b: if still infeasible, moves that strictly reduce total overload (shift-and-swap
    # would be stronger; shifts only, to stay close to Chu-Beasley)
    for _rep in range(3 if strong else 0):
        tot = 0.0
        for r in range(R):
            if load[r] > cap[r]:
                tot += load[r] - cap[r]
        if tot <= 0:
            break
        for t in range(n):
            j = perm[t]
            i0 = s[j]
            if not _over(i0, j, n, ptr, prow, pcoef, load, cap):
                continue
            # overload before removing j
            p0 = i0 * n + j
            best, bd = -1, -1e-9
            for i in range(m):
                if i == i0 or (cnt[i] == 0 and (nused - (1 if cnt[i0] == 1 else 0)) >= P):
                    continue
                # delta overload of moving j from i0 to i
                _add(i0, j, n, ptr, prow, pcoef, load, -1.0)
                d = 0.0
                p = i * n + j
                for k in range(ptr[p], ptr[p + 1]):
                    rr = prow[k]
                    d += max(0.0, load[rr] + pcoef[k] - cap[rr]) - max(0.0, load[rr] - cap[rr])
                for k in range(ptr[p0], ptr[p0 + 1]):
                    rr = prow[k]
                    d -= max(0.0, load[rr] + pcoef[k] - cap[rr]) - max(0.0, load[rr] - cap[rr])
                _add(i0, j, n, ptr, prow, pcoef, load, 1.0)
                if d < bd:
                    bd, best = d, i
            if best >= 0:
                _add(i0, j, n, ptr, prow, pcoef, load, -1.0)
                cnt[i0] -= 1
                if cnt[i0] == 0:
                    nused -= 1
                if cnt[best] == 0:
                    nused += 1
                cnt[best] += 1
                s[j] = best
                _add(best, j, n, ptr, prow, pcoef, load, 1.0)
    # phase 2: cost improvement within capacity
    for t in range(n):
        j = perm[t]
        i0 = s[j]
        _add(i0, j, n, ptr, prow, pcoef, load, -1.0)
        base = c[i0, j] + (f[i0] if cnt[i0] == 1 else 0.0)
        best, bv = i0, base - 1e-9
        closes = 1 if cnt[i0] == 1 else 0
        for i in range(m):
            if i == i0:
                continue
            if cnt[i] == 0 and (nused - closes) >= P:
                continue
            v = c[i, j] + (f[i] if cnt[i] == 0 else 0.0)
            if v < bv and _fits(i, j, n, ptr, prow, pcoef, load, cap):
                bv, best = v, i
        if best != i0:
            cnt[i0] -= 1
            if cnt[i0] == 0:
                nused -= 1
            if cnt[best] == 0:
                nused += 1
            cnt[best] += 1
            s[j] = best
        _add(s[j], j, n, ptr, prow, pcoef, load, 1.0)
    # phase 3: try closing each used option (pays off with fixed costs / cardinality)
    if close_phase:
        order = np.random.permutation(m)
        for t in range(m):
            w = order[t]
            if cnt[w] == 0:
                continue
            s2 = s.copy(); load2 = load.copy(); cnt2 = cnt.copy()
            delta = -f[w]
            ok = True
            for j in range(n):
                if s[j] == w:
                    _add(w, j, n, ptr, prow, pcoef, load2, -1.0)
                    best, bv = -1, 1e18
                    for i in range(m):
                        if i != w and cnt2[i] > 0 and c[i, j] < bv and _fits(i, j, n, ptr, prow, pcoef, load2, cap):
                            bv, best = c[i, j], i
                    if best < 0:
                        ok = False
                        break
                    delta += bv - c[w, j]
                    s2[j] = best
                    cnt2[best] += 1
                    _add(best, j, n, ptr, prow, pcoef, load2, 1.0)
            if ok and delta < -1e-9:
                cnt2[w] = 0
                s[:] = s2; load[:] = load2; cnt[:] = cnt2
                nused -= 1
    unfit = 0.0
    for r in range(R):
        if load[r] > cap[r]:
            unfit += load[r] - cap[r]
    if nused > P:
        unfit += BIG * (nused - P)
    cost = 0.0
    for j in range(n):
        cost += c[s[j], j]
    for i in range(m):
        if cnt[i] > 0:
            cost += f[i]
    return cost, unfit


@nb.njit(cache=True)
def _ga_chunk(pop, cost, unfit, c, f, P, ptr, prow, pcoef, cap, close_phase, strong, nchild, seed_state):
    np.random.seed(seed_state)
    NP, n = pop.shape
    m = c.shape[0]
    for _ in range(nchild):
        x1, x2 = np.random.randint(NP), np.random.randint(NP)
        p1 = x1 if (unfit[x1], cost[x1]) < (unfit[x2], cost[x2]) else x2
        x1, x2 = np.random.randint(NP), np.random.randint(NP)
        p2 = x1 if (unfit[x1], cost[x1]) < (unfit[x2], cost[x2]) else x2
        child = np.empty(n, np.int64)
        cut = np.random.randint(1, n)
        for j in range(n):
            child[j] = pop[p1, j] if j < cut else pop[p2, j]
        # mutation: exchange the options of two jobs, and reassign one job at random
        j1, j2 = np.random.randint(n), np.random.randint(n)
        t = child[j1]; child[j1] = child[j2]; child[j2] = t
        child[np.random.randint(n)] = np.random.randint(m)
        cc, uu = _improve(child, c, f, P, ptr, prow, pcoef, cap, np.random.permutation(n), close_phase, strong)
        dup = False
        for k in range(NP):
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
        w = 0
        for k in range(1, NP):
            if (unfit[k], cost[k]) > (unfit[w], cost[w]):
                w = k
        if (uu, cc) < (unfit[w], cost[w]):
            pop[w] = child
            cost[w] = cc
            unfit[w] = uu


# ----------------------------------------------------------------------------- problem
class Assign(Problem):
    direction = None

    def __init__(self, D, name, strong_link=True):
        self.name = name
        m, n = D["m"], D["n"]
        self.m_, self.n_ = m, n
        self.cm = D["c"].astype(float)
        self.f = D["f"].astype(float)
        self.P = int(D["P"])
        self.sense = D.get("sense", 1)
        self.cap = D["cap"].astype(float)
        R = len(self.cap)
        lens = np.array([len(r) for r in D["rows"]])
        self.ptr = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        self.prow = np.concatenate([np.asarray(r, np.int64) for r in D["rows"]])
        self.pcoef = np.concatenate([np.asarray(r, float) for r in D["coefs"]])
        self.has_fac = bool((self.f > 0).any() or self.P < m)
        self.close_phase = self.has_fac
        nx = m * n
        self.nx = nx
        self.n = nx + (m if self.has_fac else 0)
        self.c = np.concatenate([self.cm.reshape(-1), self.f if self.has_fac else []]).astype(float)
        # --- rows
        Ri, Ci, Vi, lo, hi = [], [], [], [], []
        row = 0
        # assignment rows
        jj = np.tile(np.arange(n), m); ii = np.repeat(np.arange(m), n)
        Ri.append(jj); Ci.append(ii * n + jj); Vi.append(np.ones(nx))
        lo += [1.0] * n; hi += [1.0] * n
        row = n
        # capacity rows
        pidx = np.repeat(np.arange(nx), lens)
        Ri.append(row + self.prow); Ci.append(pidx); Vi.append(self.pcoef)
        rowfac = np.asarray(D["rowfac"])
        for r in range(R):
            if self.has_fac and rowfac[r] >= 0:
                Ri.append(np.array([row + r])); Ci.append(np.array([nx + rowfac[r]])); Vi.append(np.array([-self.cap[r]]))
                lo.append(-highspy.kHighsInf); hi.append(0.0)
            else:
                lo.append(-highspy.kHighsInf); hi.append(self.cap[r])
        row += R
        if self.has_fac and strong_link:
            # strong linking x_ij <= y_i
            k = np.arange(nx)
            Ri.append(row + k); Ci.append(k); Vi.append(np.ones(nx))
            Ri.append(row + k); Ci.append(nx + ii); Vi.append(-np.ones(nx))
            lo += [-highspy.kHighsInf] * nx; hi += [0.0] * nx
            row += nx
        if self.has_fac:
            if self.P < m:
                Ri.append(np.full(m, row)); Ci.append(nx + np.arange(m)); Vi.append(np.ones(m))
                lo.append(-highspy.kHighsInf); hi.append(float(self.P))
                row += 1
        self.A = sp.csr_matrix((np.concatenate(Vi), (np.concatenate(Ri), np.concatenate(Ci))), shape=(row, self.n))
        self.rlo, self.rhi = np.array(lo), np.array(hi)

    def to_x(self, s):
        x = np.zeros(self.n, np.int8)
        x[s * self.n_ + np.arange(self.n_)] = 1
        if self.has_fac:
            x[self.nx + np.unique(s)] = 1
        return x

    def improve(self, s, rng, strong=True):
        return _improve(s, self.cm, self.f, self.P, self.ptr, self.prow, self.pcoef, self.cap,
                        rng.permutation(self.n_).astype(np.int64), self.close_phase, strong)

    def repair(self, x, rng):
        X = x[: self.nx].reshape(self.m_, self.n_) + 1e-6 * rng.random((self.m_, self.n_))
        if self.has_fac:  # prefer options the LP opened
            X = X + 1e-3 * x[self.nx:][:, None]
        s = np.argmax(X, axis=0).astype(np.int64)
        cost, unfit = self.improve(s, rng)
        if unfit > 0:
            return None
        return self.to_x(s)

    def obj(self, x):
        if x is None:
            return np.inf
        xv = x.astype(float)
        a = self.A @ xv
        if (a < self.rlo - 1e-6).any() or (a > self.rhi + 1e-6).any():
            return np.inf
        return float(self.c @ xv)


def ga(prob, time_limit, seed, pop_size=100, strong=False):
    t0 = time.time()
    r = np.random.default_rng(seed)
    m, n = prob.m_, prob.n_
    np.random.seed(int(r.integers(1 << 30)))
    pop = r.integers(0, m, (pop_size, n)).astype(np.int64)
    cost = np.zeros(pop_size); unfit = np.zeros(pop_size)
    for k in range(pop_size):
        if time.time() - t0 > time_limit:
            pop, cost, unfit = pop[:k], cost[:k], unfit[:k]
            break
        cost[k], unfit[k] = prob.improve(pop[k], r, strong)
    def best():
        ok = unfit == 0
        return cost[ok].min() if ok.any() else np.inf
    bv = best()
    trace = [(time.time() - t0, prob.natural(bv), "init")] if np.isfinite(bv) else []
    s = int(r.integers(1 << 30))
    nch = 0
    chunk = max(5, int(20000 / max(n, 1)))
    while time.time() - t0 < time_limit and len(pop) > 1:
        _ga_chunk(pop, cost, unfit, prob.cm, prob.f, prob.P, prob.ptr, prob.prow, prob.pcoef,
                  prob.cap, prob.close_phase, strong, chunk, s)
        s += 1
        nch += chunk
        b = best()
        if b < bv:
            bv = b
            trace.append((time.time() - t0, prob.natural(bv), "ga"))
    return (prob.natural(bv) if np.isfinite(bv) else None), trace, dict(children=nch)
