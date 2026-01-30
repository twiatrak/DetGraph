# DetGraph

Detecting subtle graph changes via spectral statistics.

This is an ambitious student-style research codebase for **Track A (node-aligned)** change detection: given two graphs on the same vertex set, decide whether the generating mechanism changed.

## What is this?

DetGraph is a small Python package + CLI for running synthetic experiments on graph change detection.

Input:
- Two node-aligned graphs `G0, G1` (same nodes, different edges).

Output:
- A detection statistic (or a family of statistics) and an evaluation on synthetic regimes (ROC AUC, approximate power).

Core idea:
- “Simple” summaries can miss structural changes.
- The **spectrum** (eigenvalues) of adjacency / Laplacian can be sensitive to structure even when density is held fixed.

## Motivation & backstory

The original motivation was: *can we detect (and maybe localize) subtle changes when the graphs are comparable node-by-node?*

We explored a few regimes:
- ER vs planted subgraph (a localized dense block)
- SBM parameter shifts
- SBM label-flips (a localized “who belongs to which block” perturbation)

and a few statistics:
- baselines: density difference, degree-distribution distance
- spectral: top-k eigenvalue distance (“eigvals”), projector distance (“projector”), and a trace-LSS style heat statistic (“heat”)

## Conclusion reached (so far)

The strongest and most interesting finding is:

**Eigenvalue-based detection works extremely well for constant-density structural changes (SBM shifts), even when density/degree baselines fail.**

In particular, for a two-block SBM where snapshot 1 shifts `(p_in, p_out)` by `±δ` while keeping expected density approximately constant, the naive “density changed” baseline is near chance — but the adjacency-spectrum distance separates null vs alt strongly.

We also observed scaling behavior consistent with a real story: as `n` increases, the smallest detectable `δ` decreases (threshold curves improve).

Where to see the evidence:
- Generated experiment outputs live in `artifacts/` (CSV tables + PNG plots).
- The commands that generate those outputs are in `python -m detgraph.cli` (see below).

## How to run

### Setup

1) Create/activate a Python environment (Python 3.10+ recommended)

2) Install dependencies:

```bash
pip install -r requirements.txt
```

3) Run unit tests:

```bash
python -m pytest -q
```

### Quick smoke (small)

ER vs planted subgraph:

```bash
python -m detgraph.cli synthetic --model planted --n 200 --p 0.05 --s 25 --p_plant 0.25 --reps 40 --stat eigvals --k 10 --which-matrix adjacency
```

This prints an AUC and saves a CSV in `artifacts/`.

### Main story reproduction (one-command “bundle”)

This is the recommended command if you want the current best result in one shot.

It runs a multi-`n` grid over `δ`, repeats across multiple random seeds, and then **merges** everything into one combined CSV/summary/plot.

```bash
python -m detgraph.cli paper-constdens \
	--ns 80,120,200 \
	--seeds 0,1,2 \
	--p_in0 0.10 --p_out0 0.02 \
	--delta-min 0.0 --delta-max 0.02 --delta-num 9 \
	--reps 60 \
	--stat eigvals --k 10 --which-matrix adjacency \
	--out-prefix sbm_grid_constdens_stateigvals
```

Outputs (under `artifacts/`):
- Per-seed grids: `sbm_grid_constdens_stateigvals_seed{seed}.csv` and `..._summary.csv`
- Combined: `sbm_grid_constdens_stateigvals_ALL_combined.csv`, `..._combined_summary.csv`, `..._combined.png`

The `*_summary.csv` files contain threshold-style summaries such as the smallest `δ` achieving target AUC/power.

## Other useful commands

### Calibrated p-value for a single observed pair

```bash
python -m detgraph.cli pvalue --n 200 --p 0.05 --alt planted --s 25 --p_plant 0.25 --stat eigvals --k 10 --which-matrix adjacency --calibration paired-swap --null-reps 200
```

### Grid / combine (manual workflow)

If you want more control than `paper-constdens`:

- Run a grid:

```bash
python -m detgraph.cli sbm-grid --ns 80,120,200 --delta-min 0.0 --delta-max 0.02 --delta-num 9 --reps 60 --stat eigvals --k 10 --seed 0 --out-prefix sbm_grid_constdens_stateigvals_seed0
```

- Combine multiple grids:

```bash
python -m detgraph.cli combine-grid --root artifacts --pattern sbm_grid_constdens_stateigvals_seed*.csv --out-prefix sbm_grid_constdens_stateigvals_ALL
```

## Notes

### Calibration note

With two node-aligned graphs, a practical (and often surprisingly strong) nonparametric calibration is the **paired edge-swap permutation**: for each possible edge `(i,j)`, swap `A0[i,j]` and `A1[i,j]` independently w.p. 1/2. This is exact under edge-level exchangeability of the pair.

### Windows/WSL note

If you’re on Windows and using WSL, the most reliable invocation is still `python -m ...` from your active Windows Python environment. Also, `cmd.exe` quoting can interfere with glob patterns; if a glob doesn’t match, try passing explicit `--csv` paths or avoid quoting the pattern.

## Project goals (stretch)

- Detection: does the generating mechanism change?
- Localization (optional): where did it change?
- Theory: one clean theorem that matches a regime map.

If you want to extend this into a report: the current “best figure” is the combined constant-density SBM plot produced by `paper-constdens`.
