import time
import numpy as np
import highspy


def milp(prob, time_limit, threads=1, extra_rows=None):
    """HiGHS branch-and-cut on the full model (single thread). For problems with lazily
    separated constraints, re-solves after adding violated cuts (outer loop)."""
    t0 = time.time()
    n = prob.n
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", threads)
    h.setOptionValue("mip_rel_gap", 0.0)
    h.addVars(n, np.zeros(n), np.ones(n))
    h.changeColsCost(n, np.arange(n, dtype=np.int32), prob.c)
    h.changeColsIntegrality(n, np.arange(n, dtype=np.int32),
                            np.array([highspy.HighsVarType.kInteger] * n))
    A = prob.A.tocsr()
    if A.shape[0]:
        h.addRows(A.shape[0], prob.rlo.astype(float), prob.rhi.astype(float), A.nnz,
                  A.indptr.astype(np.int32), A.indices.astype(np.int32), A.data.astype(float))
    best, bound, proven = np.inf, -np.inf, False
    trace = []
    def _cb(e):
        try:
            v = e.data_out.objective_function_value
            trace.append((time.time() - t0, float(v)))
        except Exception:
            pass
    try:
        h.cbMipImprovingSolution.subscribe(_cb)
        has_cb = True
    except Exception:
        has_cb = False
    while True:
        rem = time_limit - (time.time() - t0)
        if rem <= 0.05:
            break
        h.setOptionValue("time_limit", rem)
        h.run()
        info = h.getInfo()
        st = h.getModelStatus()
        if info.primal_solution_status == 0:  # no solution
            bound = max(bound, info.mip_dual_bound)
            break
        x = np.round(np.asarray(h.getSolution().col_value)).astype(np.int8)
        cuts = prob.separate(x.astype(float))
        if cuts:
            for (idx, vals, lo, hi) in cuts:
                idx = np.asarray(idx, np.int32)
                h.addRow(float(lo), float(hi), len(idx), idx, np.asarray(vals, float))
            continue
        best = prob.obj(x)
        bound = info.mip_dual_bound
        proven = st == highspy.HighsModelStatus.kOptimal
        break
    # improving-solution trace is only trustworthy when no lazy cuts were needed (final loop)
    nat_trace = [(t, prob.natural(v)) for (t, v) in trace] if not getattr(prob, "lazy", False) else []
    if np.isfinite(best):
        nat_trace.append((time.time() - t0, prob.natural(best)))
    return dict(trace=nat_trace, best=prob.natural(best) if np.isfinite(best) else None,
                bound=prob.natural(bound) if np.isfinite(bound) else None,
                proven=proven, time=time.time() - t0)
