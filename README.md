# Devolutionary genetic algorithms for assignment-type 0-1 programs

A devolutionary genetic algorithm (DGA) evolves linear programming relaxations rather than
solutions. An individual is the LP relaxation of a 0-1 program under a set of variable
fixings; its optimum is super-optimal and usually fractional. Crossover combines the fixings
of two parents (variables at 1 in both parents are fixed to 1, and a variable that is
fractional in one parent inherits its integral value from the other), mutation fixes
low-reduced-cost variables, and fitness is the number of integral variables, with ties broken
by the LP value. Individuals whose relaxation becomes integral are feasible solutions; the
incumbent value is imposed as an objective cutoff, and an infeasible root relaxation under the
cutoff proves the incumbent optimal.

This repository contains the instance generators, the implementation of every compared method,
the benchmark scripts and the plotting script.

## Methods

| Name | Description |
|---|---|
| `DGA` | pure devolutionary GA (LP relaxations only) |
| `DGA+R` | DGA with a problem-specific repair/improvement operator applied to every LP solution |
| `DIVE+R` | ablation without population or crossover: randomised LP diving with the same repair |
| `GA` | steady-state genetic algorithm with heuristic repair in the Chu–Beasley style (Numba-compiled) |
| `GA+` | `GA` with an additional overload-reducing repair phase (assignment-type problems only) |
| `MILP` | HiGHS branch-and-cut, single thread |

## Problems and instance generators

All instances are generated at random from a specification and an instance seed.

| Key | Problem | Generator |
|---|---|---|
| `gap` | generalised assignment, types C, D, E | `gap.gen_gap(m, n, type, seed)` |
| `mrgap` | multi-resource GAP | `assign.gen_mrgap(m, n, K, seed)` |
| `mmkp` | multiple-choice multidimensional knapsack | `assign.gen_mmkp(groups, items, R, seed)` |
| `cpmp` | capacitated p-median | `assign.gen_cpmp(n, p, seed)` |
| `sscflp` | single-source capacitated facility location | `assign.gen_sscflp(m, n, ratio, seed)` |
| `mkp` | multidimensional knapsack | `mkp.gen_mkp(n, m, alpha, seed)` |
| `scp` | set covering (weighted or unicost) | `scp.gen_scp(m, n, density, seed, unicost)` |
| `mlst` | minimum labelling Steiner tree | `mlst.gen_mlst(n, density, labels, seed)` |
| `mis` | maximum independent set | `mis.gen_mis(n, p, seed)` |
| `spp` | set partitioning | `spp.gen_spp(m, n, seed)` |

## Files

| File | Content |
|---|---|
| `engine.py` | generic DGA (`dga`) and LP diving (`lp_dive`) for any 0-1 program `min c.x, rlo <= Ax <= rhi` |
| `gmi.py` | optional globally valid Gomory mixed-integer cuts from the HiGHS tableau (`gmi=True`) |
| `milp.py` | HiGHS branch-and-cut reference with an anytime trace |
| `assign.py` | assignment-type problems (MRGAP, MMKP, CPMP, SSCFLP): generators, shared repair, GA / GA+ |
| `gap.py`, `mkp.py`, `scp.py`, `mlst.py`, `mis.py`, `spp.py` | generator, model, repair and GA for each problem |
| `runner.py` | `build(problem, spec, instance_seed)` and `run(problem, instance, method, seconds, seed)` |
| `benchmark.py` | equal-time benchmarks |
| `dynamics.py` | devolution log and population-size experiment |
| `plots.py` | figures |

## Installation

Python 3.11 or later (tested with 3.13).

```
pip install -r requirements.txt
```

## Reproducing the experiments

```
python benchmark.py gap         # 16 GAP instances (types C, D, E; 10x100 to 80x800), 30 s per run
python benchmark.py family      # 24 MRGAP / MMKP / CPMP / SSCFLP instances, 30 s per run
python benchmark.py scoping     # 22 instances of six problem classes, 20 s per run
python dynamics.py              # devolution log (60 s cap) and population sizes 1-24 (10 s per run)
python plots.py                 # figures/anytime, figures/devolution, figures/popsize (.pdf/.eps/.png)
```

`benchmark.py` accepts `--time SECONDS` and `--workers N` (default 2 parallel runs, one thread
each). Existing result files are skipped, so an interrupted run can be resumed. With the default
settings and two workers, the three benchmarks take roughly 30, 60 and 50 minutes. Absolute
results depend on the machine, since every method runs under a wall-clock limit.

Stochastic methods are run with several seeds (`GA`, `GA+`, `DGA+R`, `DIVE+R`: 2 seeds in the
`gap` and `family` suites, 3 in `scoping`); `DGA` and `MILP` are run once in the first two.

## Output format

Each run writes `results/<suite>/<instance>__<method>__<seed>.json` with

- `trace`: list of `[time_s, value]` pairs, one per improvement of the best solution found,
  in the problem's natural objective (maximisation for MKP, MMKP and MIS, minimisation otherwise);
- `sense`: `1` for minimisation, `-1` for maximisation;
- `stats`: method-specific counters (LP solves, lethal offspring, bound and optimality proof for `MILP`, ...);
- `problem`, `instance`, `spec`, `method`, `seed`, `T`, `wall`.

The gap of a run at time *t* is measured against the best value found by any method on the
instance (`runner.at(trace, t, sense)` returns the best value found by time *t*).

## Single run

```python
from runner import build, run
P = build("gap", (40, 400, "D"), 1)          # GAP type D, 40 agents, 400 jobs, instance seed 1
out = run("gap", P, "DGA+R", 10, 0)          # 10 s, seed 0
print(out["trace"][-1])
```
