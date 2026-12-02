import time, json, sys
import numpy as np
import mkp, scp, gap, mlst, mis, spp, assign
from engine import dga, lp_dive
from milp import milp

MODS = dict(mkp=mkp, scp=scp, gap=gap, mlst=mlst, mis=mis, spp=spp, mrgap=assign, sscflp=assign, cpmp=assign, mmkp=assign)


def build(pkey, spec, iseed):
    if pkey == "mkp":
        n, m, a = spec
        return mkp.MKP(*mkp.gen_mkp(n, m, a, iseed), name=f"mkp_{n}x{m}_a{a}_s{iseed}")
    if pkey == "scp":
        m, n, d, uni = spec
        return scp.SCP(*scp.gen_scp(m, n, d, iseed, uni), name=f"scp_{m}x{n}_d{d}{'_uni' if uni else ''}_s{iseed}")
    if pkey == "gap":
        m, n, t = spec
        return gap.GAP(*gap.gen_gap(m, n, t, iseed), name=f"gap{t}_{m}x{n}_s{iseed}")
    if pkey == "mlst":
        n, d, L = spec
        return mlst.MLST(*mlst.gen_mlst(n, d, L, iseed), name=f"mlst_n{n}_d{d}_L{L}_s{iseed}")
    if pkey == "mis":
        n, p = spec
        return mis.MIS(*mis.gen_mis(n, p, iseed), name=f"mis_n{n}_p{p}_s{iseed}")
    if pkey == "mrgap":
        m, n, K = spec
        return assign.Assign(assign.gen_mrgap(m, n, K, iseed), f"mrgap_{m}x{n}_K{K}_s{iseed}")
    if pkey == "sscflp":
        m, n, ratio = spec
        return assign.Assign(assign.gen_sscflp(m, n, ratio, iseed), f"sscflp_{m}x{n}_r{ratio}_s{iseed}")
    if pkey == "cpmp":
        n, p = spec
        return assign.Assign(assign.gen_cpmp(n, p, iseed), f"cpmp_n{n}_p{p}_s{iseed}")
    if pkey == "mmkp":
        G, L, R = spec
        return assign.Assign(assign.gen_mmkp(G, L, R, iseed), f"mmkp_{G}x{L}_R{R}_s{iseed}")
    if pkey == "spp":
        m, n = spec
        return spp.SPP(*spp.gen_spp(m, n, iseed), name=f"spp_{m}x{n}_s{iseed}")


DGA_DEFAULTS = dict(eps=0.01, pop_size=12, p_resolve=0.5, p_mut=0.2, dive_rate=0.1)


def run(pkey, prob, method, T, seed, dga_kw=None):
    kw = dict(DGA_DEFAULTS)
    if dga_kw:
        kw.update(dga_kw)
    t0 = time.time()
    out = dict(method=method, seed=seed)
    if method in ("GA", "GA+"):
        if method == "GA+":
            best, trace, st = MODS[pkey].ga(prob, T, seed, strong=True)
        else:
            best, trace, st = MODS[pkey].ga(prob, T, seed)
        out["trace"] = [(float(t), float(v)) for (t, v, *_) in trace if v is not None and np.isfinite(v)]
        out["stats"] = st
    elif method in ("DGA", "DGA+R"):
        rec, st = dga(prob, T, seed, use_repair=(method == "DGA+R"), **kw)
        out["trace"] = [(float(t), float(v)) for (t, v, _) in rec.trace]
        st.pop("devolution", None)
        out["stats"] = {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in st.items()}
    elif method == "DIVE+R":
        rec, st = lp_dive(prob, T, seed, eps=kw["eps"], use_repair=True)
        out["trace"] = [(float(t), float(v)) for (t, v, _) in rec.trace]
        out["stats"] = st
    elif method == "MILP":
        r = milp(prob, T)
        out["trace"] = r.pop("trace")
        out["stats"] = r
    out["wall"] = time.time() - t0
    return out


def at(trace, t, sense):
    """best natural value found by time t (None if nothing yet)."""
    v = None
    for (tt, vv) in trace:
        if tt <= t:
            v = vv if v is None else (min(v, vv) if sense == 1 else max(v, vv))
    return v
