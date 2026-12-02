"""Equal-time benchmark. Generates the instances, runs every method and writes one JSON file
per run (best value found over time) to results/<suite>/.

    python benchmark.py scoping   # 22 instances, six problem classes, 20 s per run
    python benchmark.py gap       # 16 GAP instances (types C, D, E), 30 s per run
    python benchmark.py family    # 24 MRGAP / MMKP / CPMP / SSCFLP instances, 30 s per run

Options: --time SECONDS (per run), --workers N (parallel runs, default 2).
Runs whose output file already exists are skipped, so an interrupted benchmark can be resumed.
"""
import argparse, json, os, time
from multiprocessing import Pool

SUITES = {
    # problem -> list of generator specs; instance seeds; methods with number of seeds
    "scoping": dict(
        specs={
            "mkp": [(100, 5, 0.25), (250, 10, 0.25), (250, 10, 0.75), (500, 30, 0.25), (500, 30, 0.75)],
            "scp": [(200, 1000, 0.02, False), (300, 3000, 0.02, False), (400, 4000, 0.05, False),
                    (200, 1000, 0.02, True), (1000, 10000, 0.02, False)],
            "gap": [(10, 100, "C"), (10, 100, "D"), (20, 200, "D"), (20, 200, "E"), (40, 400, "D")],
            "mlst": [(100, 0.2, 100), (100, 0.5, 100), (200, 0.1, 200), (200, 0.05, 250)],
            "mis": [(200, 0.05), (300, 0.1)],
            "spp": [(100, 1500)],
        },
        iseeds=(1,), time=20.0,
        methods={"MILP": 1, "GA": 3, "DGA": 3, "DGA+R": 3, "DIVE+R": 3}),
    "gap": dict(
        specs={"gap": [(10, 100, "C"), (10, 100, "D"), (20, 200, "D"), (40, 400, "D"), (80, 800, "D"),
                       (20, 200, "E"), (40, 400, "E"), (80, 800, "E")]},
        iseeds=(2, 3), time=30.0,
        methods={"MILP": 1, "DGA": 1, "GA": 2, "DGA+R": 2, "DIVE+R": 2}),
    "family": dict(
        specs={
            "mmkp": [(100, 10, 5), (250, 10, 10), (500, 10, 10)],
            "mrgap": [(10, 100, 3), (20, 200, 3), (40, 400, 3)],
            "sscflp": [(30, 150, 3), (50, 300, 3), (80, 400, 3)],
            "cpmp": [(100, 10), (150, 12), (200, 20)],
        },
        iseeds=(1, 2), time=30.0,
        methods={"MILP": 1, "DGA": 1, "GA": 2, "GA+": 2, "DGA+R": 2, "DIVE+R": 2}),
}


def job(args):
    out_dir, T, pk, spec, iseed, meth, seed = args
    import warnings; warnings.filterwarnings("ignore")
    from runner import build, run
    P = build(pk, spec, iseed)
    fn = f"{out_dir}/{P.name}__{meth}__{seed}.json"
    if os.path.exists(fn):
        return fn
    o = run(pk, P, meth, T, seed)
    o.update(problem=pk, instance=P.name, spec=str(spec), sense=P.sense, T=T)
    with open(fn, "w") as fh:
        json.dump(o, fh, default=str)
    return fn


def warm_up():
    """Compile the numba kernels (cached on disk) so that compilation time is not charged to any run."""
    import warnings; warnings.filterwarnings("ignore")
    from runner import build, run
    for pk, spec in [("mkp", (30, 3, 0.5)), ("scp", (30, 100, 0.1, False)), ("gap", (3, 15, "D")),
                     ("mlst", (20, 0.3, 20)), ("mis", (30, 0.2)), ("spp", (20, 100)),
                     ("mrgap", (3, 15, 2)), ("sscflp", (4, 15, 3)), ("cpmp", (15, 3)), ("mmkp", (10, 5, 3))]:
        P = build(pk, spec, 0)
        for m in ("GA", "GA+") if pk in ("mrgap", "sscflp", "cpmp", "mmkp") else ("GA",):
            run(pk, P, m, 0.5, 0)
        run(pk, P, "DGA+R", 0.5, 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("suite", choices=SUITES)
    ap.add_argument("--time", type=float, default=None, help="seconds per run")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    S = SUITES[a.suite]
    T = a.time or S["time"]
    out_dir = f"results/{a.suite}"
    os.makedirs(out_dir, exist_ok=True)
    jobs = [(out_dir, T, pk, spec, iseed, meth, s)
            for pk, specs in S["specs"].items() for spec in specs for iseed in S["iseeds"]
            for meth, ns in S["methods"].items() for s in range(ns)]
    print("warming up compiled kernels...", flush=True)
    warm_up()
    t0 = time.time()
    with Pool(a.workers) as pool:
        for i, fn in enumerate(pool.imap_unordered(job, jobs)):
            print(f"{i+1}/{len(jobs)} {time.time()-t0:.0f}s {fn}", flush=True)
