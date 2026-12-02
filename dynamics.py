"""Two auxiliary experiments on assignment-type instances.

    python dynamics.py devolution   # pure DGA, generation-by-generation log -> results/devolution.json
    python dynamics.py popsize      # DGA+R with population 2..24 (and DIVE+R as size 1), 10 s
                                    #   -> results/popsize.json
    python dynamics.py              # both

Option: --workers N (parallel runs, default 2).
"""
import argparse, json, os
import warnings; warnings.filterwarnings("ignore")
from multiprocessing import Pool
import numpy as np
from runner import build, run, at
from engine import dga


def devolution_job(args):
    pk, spec = args
    P = build(pk, spec, 1)
    rec, st = dga(P, 60, 0, eps=0.01, pop_size=12, dive_rate=0.0, restart=False, log_devolution=True)
    # each entry of "dev": (epoch, generation, elapsed s, mean LP value, best LP value,
    #                       mean share of integral variables, incumbent or None)
    return P.name, dict(dev=st["devolution"], best=P.natural(rec.best) if np.isfinite(rec.best) else None,
                        t=st["time"], root=st["root_bound"], lethal=st["lethal"], children=st["children"],
                        sense=P.sense)


def popsize_job(args):
    pk, spec, ps, s = args
    P = build(pk, spec, 1)
    o = run(pk, P, "DGA+R", 10, s, dict(pop_size=ps)) if ps > 0 else run(pk, P, "DIVE+R", 10, s)
    return dict(inst=P.name, pop=ps, seed=s, v=at(o["trace"], 10, P.sense), sense=P.sense)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", nargs="?", choices=["devolution", "popsize", "all"], default="all")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    with Pool(a.workers) as pool:
        if a.which in ("devolution", "all"):
            D = dict(pool.map(devolution_job, [("mmkp", (100, 10, 5)), ("cpmp", (100, 10)),
                                               ("mrgap", (20, 200, 3)), ("gap", (20, 200, "D"))]))
            with open("results/devolution.json", "w") as fh:
                json.dump(D, fh, default=str)
            for k, v in D.items():
                print(k, "best", v["best"], "time", round(v["t"], 2), "lethal", v["lethal"], "/", v["children"])
        if a.which in ("popsize", "all"):
            jobs = [(pk, spec, ps, s)
                    for pk, spec in [("mrgap", (20, 200, 3)), ("mmkp", (250, 10, 10)), ("cpmp", (100, 10))]
                    for ps in [0, 2, 4, 8, 12, 24] for s in range(2)]
            R = pool.map(popsize_job, jobs)
            with open("results/popsize.json", "w") as fh:
                json.dump(R, fh)
            print("popsize done")
