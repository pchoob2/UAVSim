# UAVSim

Code and data for the paper

> S. E. Seilabi, P. Choobchian, S. Labi. *Pricing Drone Access to Private Urban Airspace: Two-Sided Truthful
> Mechanisms under a Subsidy Budget.* Submitted to *Transportation Research Part B: Methodological*.

The package implements the two mechanisms of the paper on a real downtown network (River North, Chicago):

- **TS-VCG**: a two-sided Vickrey–Clarke–Groves mechanism that allocates (parcel, time-slot) airspace resources to
  carriers' route plans and pays owners their marginal contributions;
- **TS-Clock**: a two-sided clock auction that is obviously strategyproof and never exceeds a subsidy budget fixed in
  advance;

together with the benchmark mechanisms, the experiments, and the scripts that produce every figure and table.

## Installation

Python 3.10 or later.

```bash
git clone https://github.com/pchoob2/UAVSim.git
cd UAVSim
pip install -r requirements.txt
```

All integer programs are solved with HiGHS through `scipy.optimize.milp` (no commercial solver is needed).

## Repository structure

```
uavsim/
  data/river_north.json   Network of the paper: 30 parcels, 24 signalized intersections, 12 OD points (feet)
  extract_map.py          Rebuilds data/river_north.json from the vector map (requires pdfplumber)
  network.py              Airspace graph: load_river_north() and synthetic_cbd() (scaling tests)
  instance.py             Corridor congestion, requests, route options, (parcel, slot) resources, values, costs
  mechanism.py            TS-VCG, benchmark mechanisms, stability (blocking) check
  clock.py                TS-Clock (budget B, public price cap, priority rules)
  fragmentation.py        Ownership structures for the ownership-fragmentation experiment
  run_experiments.py      Experiments E1-E15 -> uavsim/results/*.json
  make_tables.py          LaTeX tables -> uavsim/tables/*.tex
  make_figures.py         Figures -> uavsim/figures/*.pdf (+ .png previews)
  verify.py               Solver-status log and reproduction check
  figures.py, figstyle.py Map drawing and figure style
```

The `results/`, `tables/`, and `figures/` folders contain the outputs reported in the paper.

## Reproducing the results

Run all commands from the repository root (the folder that contains `uavsim/`).

```bash
python -m uavsim.run_experiments                  # all experiments (several hours on one core)
python -m uavsim.run_experiments --only E2 E3     # selected experiments
python -m uavsim.run_experiments --quick          # small test run (minutes)
python -m uavsim.make_tables
python -m uavsim.make_figures
```

| Experiment | Paper |
|---|---|
| E1 | Worked example (route figure; plan and payment tables in the appendix) |
| E2 | Mechanism comparison table (50 instances per scenario); benchmark-range figure |
| E3 | Welfare–budget trade-off figure; cost-of-public-funds table (with E2) |
| E4, E4b | Unilateral misreport tests |
| E5 | One-at-a-time sensitivity figure |
| E6 | Computation times on synthetic grids |
| E7 | Collusion tests (pairs of owners) |
| E8 | Fragmentation bound and its decomposition |
| E9 | Ownership-structure experiment |
| E10 | Route substitutability and capacity |
| E11 | TS-Clock step sizes and starting offer |
| E12 | TS-Clock priority rules |
| E13 | Link congestion versus intersection holding |
| E14 | Separation buffer (guard slots) |
| E15 | Holding-delay sweep |

Random seeds are fixed in the code: evaluation instances use seeds 0–49 (main comparison) or 0–19, and TS-Clock is
tuned and its budgets are set on separate instances (seeds 100–103).

## Verification

```bash
python -m uavsim.verify main         # re-solves all TS-VCG and TS-Clock problems of the main comparison
python -m uavsim.verify incentives   # re-runs all misreport and collusion tests
```

Both commands require a relative optimality gap of zero, log the status and achieved gap of every integer program, and
check that the saved results are reproduced (`uavsim/results/verification_*.json`). In the paper's runs, all
105,857 solves were certified optimal (achieved gaps at most 2.5e-16) and every reported number was reproduced.
Computation times depend on the machine.

## Citation

If you use this code, please cite the paper (see `CITATION.cff`).

## License

MIT (see `LICENSE`).
