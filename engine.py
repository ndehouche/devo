"""
Generic devolutionary genetic algorithm (DGA) for 0-1 integer programs.

Applies to any binary ILP  min c.x  s.t.  rlo <= A x <= rhi,  x in {0,1}^n  (+ optional
lazily separated cuts).

Individuals are LP relaxations under a set of variable fixings ("genes").
Their LP optima are super-optimal and (usually) infeasible for the ILP.
 - fitness      : number of integral variables; ties -> LP value
 - crossover    : pass on good features  = variables at 1 in both parents are fixed to 1,
                  common fixings are inherited;
                  cut off bad features   = a variable fractional in one parent and integral
                  in the other inherits the integral value (prob p_resolve)
 - mutation     : a variable at 0 in both parents with small reduced cost is fixed to 1
                  (on the MLST: connect a terminal with a previously unused label)
 - stopping     : an individual whose LP solution is integral is feasible and stops reproducing;
                  an epoch ends when the population is exhausted. The incumbent value is
                  imposed as an objective cutoff row, so each new epoch only devolves from
                  solutions that are strictly better than the incumbent; when the root LP
                  with the cutoff is infeasible, the incumbent is proven optimal.
"""
import time
import numpy as np
import highspy
from gmi import gmi_cuts

INF = highspy.kHighsInf
TOL = 1e-6


class LP:
    def __init__(self, c, A, rlo, rhi, threads=1):
        self.n = len(c)
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", threads)
        h.setOptionValue("presolve", "off")  # warm-started dual simplex is faster here
        n = self.n
        h.addVars(n, np.zeros(n), np.ones(n))
        h.changeColsCost(n, np.arange(n, dtype=np.int32), np.asarray(c, dtype=float))
        A = A.tocsr()
        if A.shape[0] > 0:
            h.addRows(A.shape[0], np.asarray(rlo, float), np.asarray(rhi, float), A.nnz,
                      A.indptr.astype(np.int32), A.indices.astype(np.int32), A.data.astype(float))
        self.h = h
        # row store (for GMI cuts on logicals): CSR of initial rows + appended rows
        self.rows = [(A.indices[A.indptr[i]:A.indptr[i+1]].copy(), A.data[A.indptr[i]:A.indptr[i+1]].astype(float).copy())
                     for i in range(A.shape[0])]
        self.RL = list(np.asarray(rlo, float)); self.RU = list(np.asarray(rhi, float))
        self.c = np.asarray(c, dtype=float)
        self.cur_cost = self.c.copy()
        self.idx = np.arange(n, dtype=np.int32)
        self.nsolves = 0
        self.cutoff_row = None

    def add_row(self, idx, vals, lo, hi):
        idx = np.asarray(idx, dtype=np.int32)
        vals = np.asarray(vals, float)
        self.h.addRow(float(lo), float(hi), len(idx), idx, vals)
        self.rows.append((idx, vals)); self.RL.append(float(lo)); self.RU.append(float(hi))

    def set_cutoff(self, ub):
        if self.cutoff_row is None:
            nz = np.nonzero(self.c)[0].astype(np.int32)
            self.h.addRow(-INF, float(ub), len(nz), nz, self.c[nz])
            self.cutoff_row = self.h.getNumRow() - 1
            self.rows.append((nz, self.c[nz].copy())); self.RL.append(-INF); self.RU.append(float(ub))
        else:
            self.h.changeRowBounds(self.cutoff_row, -INF, float(ub))
            self.RU[self.cutoff_row] = float(ub)

    def set_cost(self, cost):
        if cost is None:
            cost = self.c
        if not np.array_equal(cost, self.cur_cost):
            self.h.changeColsCost(self.n, self.idx, cost)
            self.cur_cost = cost.copy() if cost is not self.c else self.c

    def solve(self, lb, ub, cost=None):
        h = self.h
        self.set_cost(cost)
        h.changeColsBounds(self.n, self.idx, lb.astype(float), ub.astype(float))
        h.run()
        self.nsolves += 1
        st = h.getModelStatus()
        if st != highspy.HighsModelStatus.kOptimal:
            return None, None
        sol = h.getSolution()
        x = np.clip(np.asarray(sol.col_value), 0.0, 1.0)
        rc = np.asarray(sol.col_dual)
        return x, rc


class Problem:
    """Interface. Subclasses define c (min form), A, rlo, rhi."""
    name = "problem"
    int_obj = True
    sense = 1  # +1: report c.x ; -1: report -c.x (maximisation problems)

    def separate(self, x):
        return []

    def repair(self, x, rng):
        raise NotImplementedError

    def obj(self, xint):
        return float(self.c @ xint)

    def natural(self, v):
        return self.sense * v


def lp_solve_sep(prob, lp, lb, ub, cost=None, max_rounds=50):
    """Solve LP with bounds, running the problem's separation loop (cuts are global)."""
    for _ in range(max_rounds):
        x, rc = lp.solve(lb, ub, cost)
        if x is None:
            return None, None
        cuts = prob.separate(x)
        if not cuts:
            return x, rc
        for (idx, vals, lo, hi) in cuts:
            lp.add_row(idx, vals, lo, hi)
    return x, rc


class Recorder:
    def __init__(self, prob, t0):
        self.prob, self.t0 = prob, t0
        self.best = np.inf
        self.bestx = None
        self.trace = []  # (t, best natural value)

    def offer(self, xint, source=""):
        v = self.prob.obj(xint)
        if v < self.best - 1e-9:
            self.best = v
            self.bestx = xint.copy()
            self.trace.append((time.time() - self.t0, self.prob.natural(v), source))
            return True
        return False


def _integral(x):
    return np.abs(x - np.round(x)) < TOL


def dga(prob, time_limit=10.0, seed=0, pop_size=12, eps=0.05, p_resolve=0.5, p_mut=0.2,
        use_repair=False, fitness="integrality", restart=True, max_epochs=10**9,
        crossover=True, log_devolution=False, n_offspring=None, p_good=1.0, gmi=False, gmi_root_rounds=5, max_cuts_total=None, dive_rate=0.0):
    rng = np.random.default_rng(seed)
    t0 = time.time()
    rec = Recorder(prob, t0)
    lp = LP(prob.c, prob.A, prob.rlo, prob.rhi)
    n = prob.n
    stats = dict(lethal=0, pruned=0, feasible=0, children=0, epochs=0, proven=False,
                 t_first_feasible=None, v_first_feasible=None,
                 t_natural_stop=None, v_natural_stop=None, root_bound=None, devolution=[])
    seen = set()

    def cutoff():
        return rec.best - 1 + 1e-6 if prob.int_obj else rec.best - 1e-9

    cut_budget = [max_cuts_total if max_cuts_total else 2 * n + prob.A.shape[0]]
    cut_count = [0]

    def make_ind(lb, ub, x, rc):
        z = float(prob.c @ x)
        integ = _integral(x)
        cuts = []
        if gmi and not integ.all() and cut_count[0] < cut_budget[0]:
            try:
                cuts = gmi_cuts(lp, prob.A, prob.rlo, prob.rhi, x, max_cuts=3)
            except Exception:
                cuts = []
        return dict(lb=lb, ub=ub, x=x, rc=rc, z=z, nint=int(integ.sum()), integ=integ, cuts=cuts)

    def add_cuts(cs):
        for c in cs:
            if cut_count[0] >= cut_budget[0]:
                return
            if id(c) in added:
                continue
            added.add(id(c))
            lp.add_row(*c)
            cut_count[0] += 1
    added = set()

    def key(ind):
        if fitness == "integrality":
            return (-ind["nint"], ind["z"])
        elif fitness == "bound":
            return (ind["z"], -ind["nint"])
        else:  # rank-sum hybrid handled by caller ordering; fall back to integrality
            return (-ind["nint"], ind["z"])

    def handle_child(lb, ub, x, rc):
        """Returns individual if it should join population, else None."""
        ind = make_ind(lb, ub, x, rc)
        if np.isfinite(rec.best) and ind["z"] > cutoff():
            stats["pruned"] += 1
            return None
        if use_repair:
            rec.offer(prob.repair(x, rng), "repair")
        if ind["nint"] == n:
            xi = np.round(x).astype(np.int8)
            stats["feasible"] += 1
            if stats["t_first_feasible"] is None:
                stats["t_first_feasible"] = time.time() - t0
                stats["v_first_feasible"] = prob.natural(prob.obj(xi))
            if rec.offer(xi, "devolution") and np.isfinite(rec.best):
                lp.set_cutoff(cutoff())
            return None  # feasible solutions do not reproduce
        return ind

    epoch = 0
    while time.time() - t0 < time_limit and epoch < max_epochs:
        epoch += 1
        stats["epochs"] = epoch
        # ---------- A. initial population of super-optimal solutions ----------
        lb0, ub0 = np.zeros(n), np.ones(n)
        x, rc = lp_solve_sep(prob, lp, lb0, ub0)
        if gmi and epoch == 1 and x is not None:
            for _r in range(gmi_root_rounds):
                cs = gmi_cuts(lp, prob.A, prob.rlo, prob.rhi, x, max_cuts=10)
                if not cs:
                    break
                add_cuts(cs)
                x, rc = lp_solve_sep(prob, lp, lb0, ub0)
                if x is None:
                    break
        if x is None:  # root LP with cutoff infeasible -> incumbent optimal
            stats["proven"] = True
            break
        if stats["root_bound"] is None:
            stats["root_bound"] = prob.natural(float(prob.c @ x))
        pop = []
        root = handle_child(lb0.copy(), ub0.copy(), x, rc)
        if root is not None:
            pop.append(root)
        tries = 0
        while len(pop) < pop_size and tries < 4 * pop_size and time.time() - t0 < time_limit:
            tries += 1
            cost = prob.c * (1.0 + eps * rng.uniform(-1, 1, n))
            # cost perturbation can't produce variety when c==0 for some vars; add tiny noise
            cost = cost + 1e-4 * eps * rng.uniform(-1, 1, n) * (np.abs(prob.c).mean() + 1e-9)
            lb, ub = lb0.copy(), ub0.copy()
            if tries > pop_size and pop:  # perturbation alone not diverse enough: branch on a var
                base = pop[rng.integers(len(pop))]
                frac = np.nonzero(~base["integ"])[0]
                if len(frac):
                    j = rng.choice(frac)
                    if rng.random() < base["x"][j]:
                        lb[j] = 1
                    else:
                        ub[j] = 0
            xk, rck = lp_solve_sep(prob, lp, lb, ub, cost)
            lp.set_cost(None)
            if xk is None:
                continue
            # re-evaluate under true costs: keep its fixings, solve true LP to get a true super-optimal point
            # (perturbed optimum is itself a vertex of the relaxation; keep it as the individual)
            h = hash(np.round(xk, 6).tobytes())
            if h in seen:
                continue
            seen.add(h)
            ind = handle_child(lb, ub, xk, rck)
            if ind is not None:
                pop.append(ind)
        # ---------- C. devolution (generational: parents die, constraints accumulate) ----------
        gen = 0
        while pop and time.time() - t0 < time_limit:
            gen += 1
            pop.sort(key=key)
            if log_devolution:
                stats["devolution"].append((epoch, gen, time.time() - t0,
                                            prob.natural(float(np.mean([p["z"] for p in pop]))),
                                            prob.natural(float(min(p["z"] for p in pop))),
                                            float(np.mean([p["nint"] for p in pop])) / n,
                                            prob.natural(rec.best) if np.isfinite(rec.best) else None))
            children = []
            for _k in range(n_offspring if n_offspring else 2 * pop_size):
                if time.time() - t0 >= time_limit:
                    break
                L = len(pop)
                i1 = min(rng.integers(L), rng.integers(L))  # binary tournament (pop sorted)
                p1 = pop[i1]
                if L > 1 and crossover:
                    i2 = min(rng.integers(L), rng.integers(L))
                    if i2 == i1:
                        i2 = (i1 + 1 + rng.integers(L - 1)) % L
                    p2 = pop[i2]
                else:
                    p2 = p1
                direction = getattr(prob, "direction", None)
                if direction == "up":
                    # covering-type (upward-closed) feasible set: 1-fixings are safe -> union;
                    # 0-fixings are kept only if common to both parents
                    lb = np.maximum(p1["lb"], p2["lb"])
                    ub = np.maximum(p1["ub"], p2["ub"])
                elif direction == "down":
                    # packing-type (downward-closed): 0-fixings are safe -> union; 1-fixings common only
                    lb = np.minimum(p1["lb"], p2["lb"])
                    ub = np.minimum(p1["ub"], p2["ub"])
                else:
                    # inherit the union of both parents' constraints (conflicts: fitter parent wins)
                    lb = np.maximum(p1["lb"], p2["lb"])
                    ub = np.minimum(p1["ub"], p2["ub"])
                    conf = lb > ub
                    lb[conf], ub[conf] = p1["lb"][conf], p1["ub"][conf]
                if p2 is not p1:
                    x1, x2, i1, i2 = p1["x"], p2["x"], p1["integ"], p2["integ"]
                    # pass on good features (common 1s are jointly feasible: p1 contains them)
                    good = i1 & i2 & (x1 > 0.5) & (x2 > 0.5) & (rng.random(n) < p_good)
                    lb[good] = 1
                    # cut off bad features: fractional in one parent, resolved in the other
                    for (xa, ia, ib) in ((x1, i1, i2), (x2, i2, i1)):
                        res = ia & ~ib & (rng.random(n) < p_resolve) & (lb < 0.5) & (ub > 0.5)
                        v = np.round(xa)
                        if direction != "down":
                            lb[res & (v > 0.5)] = 1
                        if direction != "up":
                            ub[res & (v < 0.5)] = 0
                # mutation: introduce a new feature (a var at 0 in both parents, low reduced cost)
                if rng.random() < p_mut:
                    zero = np.nonzero((p1["x"] < TOL) & (p2["x"] < TOL) & (ub > 0.5) & (lb < 0.5))[0]
                    if len(zero):
                        cand = zero[np.argsort(p1["rc"][zero])[:10]]
                        lb[rng.choice(cand)] = 1
                # accelerated devolution: resolve a share of p1's remaining fractional genes at once
                if dive_rate > 0:
                    frac = np.nonzero(~p1["integ"] & (lb < 0.5) & (ub > 0.5))[0]
                    k = int(np.ceil(dive_rate * len(frac)))
                    if k:
                        direction = getattr(prob, "direction", None)
                        xv = p1["x"][frac] + 1e-3 * rng.random(len(frac))
                        if direction == "up":
                            lb[frac[np.argsort(-xv)[:k]]] = 1
                        elif direction == "down":
                            ub[frac[np.argsort(xv)[:k]]] = 0
                        else:  # least fractional first, rounded
                            d = np.abs(xv - np.round(xv))
                            sel = frac[np.argsort(d)[:k]]
                            v = np.round(p1["x"][sel])
                            lb[sel[v > 0.5]] = 1
                            ub[sel[v < 0.5]] = 0
                # strict progress: the child must differ from its parents; otherwise resolve one
                # fractional variable of p1 by randomized rounding (a "cut" on a bad feature)
                hk = hash(lb.tobytes() + ub.tobytes())
                guard = 0
                while hk in seen and guard < 20:
                    guard += 1
                    frac = np.nonzero(~p1["integ"] & (lb < 0.5) & (ub > 0.5))[0]
                    if len(frac) == 0:
                        frac = np.nonzero((lb < 0.5) & (ub > 0.5))[0]
                        if len(frac) == 0:
                            break
                    direction = getattr(prob, "direction", None)
                    if direction == "up":   # raise the most-raised fractional var (safe)
                        j = frac[np.argmax(p1["x"][frac] + 1e-3 * rng.random(len(frac)))]
                        lb[j] = 1
                    elif direction == "down":  # drop the least-used fractional var (safe)
                        j = frac[np.argmin(p1["x"][frac] + 1e-3 * rng.random(len(frac)))]
                        ub[j] = 0
                    else:
                        j = rng.choice(frac)
                        if rng.random() < p1["x"][j]:
                            lb[j] = 1
                        else:
                            ub[j] = 0
                    hk = hash(lb.tobytes() + ub.tobytes())
                if hk in seen:
                    continue
                seen.add(hk)
                stats["children"] += 1
                if gmi:  # cut off the parents' bad (fractional) features with valid inequalities
                    add_cuts(p1["cuts"])
                    if p2 is not p1:
                        add_cuts(p2["cuts"])
                x, rc = lp_solve_sep(prob, lp, lb, ub)
                if x is None:
                    stats["lethal"] += 1
                    continue
                child = handle_child(lb, ub, x, rc)
                if child is not None:
                    children.append(child)
            if np.isfinite(rec.best):
                co = cutoff()
                children = [c for c in children if c["z"] <= co]
            children.sort(key=key)
            pop = children[:pop_size]
        # natural stopping condition of the epoch reached (population exhausted)
        if stats["t_natural_stop"] is None and np.isfinite(rec.best):
            stats["t_natural_stop"] = time.time() - t0
            stats["v_natural_stop"] = prob.natural(rec.best)
        if not restart:
            break
    stats["lp_solves"] = lp.nsolves
    stats["cuts"] = cut_count[0]
    stats["time"] = time.time() - t0
    return rec, stats


def lp_dive(prob, time_limit=10.0, seed=0, eps=0.05, use_repair=True):
    """Ablation: population of 1, no crossover. Repeated randomized LP diving with
    cost perturbation and the same objective cutoff. Same repair as DGA+R."""
    rng = np.random.default_rng(seed)
    t0 = time.time()
    rec = Recorder(prob, t0)
    lp = LP(prob.c, prob.A, prob.rlo, prob.rhi)
    n = prob.n
    stats = dict(dives=0, proven=False)
    first = True
    while time.time() - t0 < time_limit:
        lb, ub = np.zeros(n), np.ones(n)
        cost = None if first else prob.c * (1.0 + eps * rng.uniform(-1, 1, n))
        first = False
        x, rc = lp_solve_sep(prob, lp, lb, ub, cost)
        lp.set_cost(None)
        if x is None:
            if np.isfinite(rec.best):
                stats["proven"] = True
            break
        stats["dives"] += 1
        while time.time() - t0 < time_limit:
            if use_repair:
                rec.offer(prob.repair(x, rng), "repair")
            integ = _integral(x)
            if integ.all():
                if rec.offer(np.round(x).astype(np.int8), "dive"):
                    lp.set_cutoff(rec.best - 1 + 1e-6)
                break
            frac = np.nonzero(~integ)[0]
            # fix the least fractional variable to its rounding (randomized tie-break)
            d = np.abs(x[frac] - np.round(x[frac])) + 1e-3 * rng.random(len(frac))
            j = frac[np.argmin(d)]
            v = round(x[j])
            if v == 1:
                lb[j] = 1
            else:
                ub[j] = 0
            x2, rc2 = lp_solve_sep(prob, lp, lb, ub)
            if x2 is None:  # backtrack once by flipping
                if v == 1:
                    lb[j], ub[j] = 0, 0
                else:
                    lb[j], ub[j] = 1, 1
                x2, rc2 = lp_solve_sep(prob, lp, lb, ub)
                if x2 is None:
                    break
            if np.isfinite(rec.best) and prob.c @ x2 > rec.best - 1 + 1e-6:
                break
            x = x2
    stats["lp_solves"] = lp.nsolves
    return rec, stats
