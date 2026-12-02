"""Gomory mixed-integer cuts from the current HiGHS tableau, made globally valid by
expressing every nonbasic variable's distance to its *global* bound (0/1 for structurals,
row bounds for logicals). Used by the DGA to 'cut off bad features' generically."""
import numpy as np
import highspy

def gmi_cuts(lp, A, rlo, rhi, x, max_cuts=10, away=0.01, max_dyn=1e6):
    h = lp.h
    n = lp.n
    st, basic = h.getBasicVariables()
    sol = h.getSolution()
    rv = np.asarray(sol.row_value)
    m_all = h.getNumRow()
    RL = lp.RL; RU = lp.RU
    cand = []
    for r, k in enumerate(basic):
        if k >= 0:
            f0 = x[k] - np.floor(x[k])
            if away < f0 < 1 - away:
                cand.append((abs(f0 - 0.5), r, k, f0))
    cand.sort()
    cuts = []
    is_basic_col = np.zeros(n, bool); is_basic_row = np.zeros(m_all, bool)
    for k in basic:
        if k >= 0: is_basic_col[k] = True
        else: is_basic_row[-k - 1] = True
    for _, r, k, f0 in cand[:max_cuts]:
        _, abar = h.getReducedRow(r)
        _, beta = h.getBasisInverseRow(r)
        abar = np.asarray(abar); beta = np.asarray(beta)
        # tableau:  sum_j abar_j x_j - sum_i beta_i r_i = 0  (r_i = row activity)
        coef = np.zeros(n); const = 0.0  # cut:  coef.x >= rhs  built as  sum pi_j t_j >= 1
        ok = True
        # structural nonbasics
        for j in np.nonzero(np.abs(abar) > 1e-9)[0]:
            if is_basic_col[j]:
                continue
            a = abar[j]
            if x[j] > 0.5:   # at upper bound 1: x = 1 - t  -> coefficient of t is -a
                a_t = -a; up = True
            else:
                a_t = a; up = False
            fj = a_t - np.floor(a_t)
            pi = fj / f0 if fj <= f0 else (1 - fj) / (1 - f0)
            if pi < 1e-12:
                continue
            if up:   # t = 1 - x
                const += pi; coef[j] -= pi
            else:
                coef[j] += pi
        # logical nonbasics (continuous)
        for i in np.nonzero(np.abs(beta) > 1e-9)[0]:
            if is_basic_row[i]:
                continue
            a = -beta[i]
            if RU[i] - RL[i] < 1e-9:
                continue  # equality row: t = 0 identically
            if abs(rv[i] - RL[i]) <= abs(rv[i] - RU[i]):  # at lower: r = L + t
                a_t = a
                pi = a_t / f0 if a_t > 0 else -a_t / (1 - f0)
                if pi < 1e-12: continue
                if not np.isfinite(RL[i]): ok = False; break
                ri, rd = lp.rows[i]
                coef[ri] += pi * rd; const -= pi * RL[i]
            else:  # at upper: r = U - t
                a_t = -a
                pi = a_t / f0 if a_t > 0 else -a_t / (1 - f0)
                if pi < 1e-12: continue
                if not np.isfinite(RU[i]): ok = False; break
                ri, rd = lp.rows[i]
                coef[ri] -= pi * rd; const += pi * RU[i]
        if not ok:
            continue
        # cut: coef.x + const >= 1  ->  coef.x >= 1 - const
        rhs = 1.0 - const
        nz = np.nonzero(np.abs(coef) > 1e-9)[0]
        if len(nz) == 0:
            continue
        av = np.abs(coef[nz])
        if av.max() / av.min() > max_dyn:
            continue
        viol = rhs - coef[nz] @ x[nz]
        if viol < 1e-4 * max(1.0, abs(rhs)):
            continue
        s = av.max()
        cuts.append((nz, coef[nz] / s, rhs / s, highspy.kHighsInf))
    return cuts
