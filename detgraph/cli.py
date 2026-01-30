from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .graphs import (
    er_graph,
    planted_subgraph,
    planted_subgraph_on,
    sbm_graph,
    sbm_graph_from_labels,
    flip_binary_labels,
    degrees,
)
from .localization import embedding_drift_scores
from .stats import compute_statistic, ALL_STATS
from .calibration import build_null
from .eval import summarize_result
from .util import artifact_path


def cmd_synthetic(args: argparse.Namespace) -> int:
    rng = np.random.default_rng(args.seed)

    null_scores = []
    alt_scores = []

    for r in range(args.reps):
        seed0 = int(rng.integers(0, 2**31 - 1))
        seed1 = int(rng.integers(0, 2**31 - 1))

        # Null pair: same generator params
        if args.model == "planted":
            if args.coupled:
                a0 = er_graph(args.n, args.p, seed=seed0)
                a1, _ = planted_subgraph_on(a0, s=args.s, p_plant=args.p, seed=seed1)
            else:
                a0 = er_graph(args.n, args.p, seed=seed0)
                a1 = er_graph(args.n, args.p, seed=seed1)
        elif args.model in {"sbm", "sbmflip"}:
            a0, _ = sbm_graph(args.n, sizes=[args.n // 2, args.n - args.n // 2], p_in=args.p_in0, p_out=args.p_out0, seed=seed0)
            a1, _ = sbm_graph(args.n, sizes=[args.n // 2, args.n - args.n // 2], p_in=args.p_in0, p_out=args.p_out0, seed=seed1)
        else:
            raise ValueError("unknown model")

        s0 = compute_statistic(a0, a1, args.stat, k=args.k, which_matrix=args.which_matrix, t=args.t, hutch=args.hutch)
        null_scores.append(s0)

        # Alt pair: G0 is baseline, G1 has change
        if args.model == "planted":
            g0 = er_graph(args.n, args.p, seed=seed0)
            if args.coupled:
                g1, mask = planted_subgraph_on(g0, s=args.s, p_plant=args.p_plant, seed=seed1)
            else:
                g1, mask = planted_subgraph(args.n, args.p, args.s, args.p_plant, seed=seed1)
            changed = mask.astype(int)
        elif args.model == "sbm":
            g0, labels = sbm_graph(args.n, sizes=[args.n // 2, args.n - args.n // 2], p_in=args.p_in0, p_out=args.p_out0, seed=seed0)
            g1, _ = sbm_graph(args.n, sizes=[args.n // 2, args.n - args.n // 2], p_in=args.p_in1, p_out=args.p_out1, seed=seed1)
            changed = labels.astype(int)
        elif args.model == "sbmflip":
            # Generate a base labeling and graph; alt flips a subset of labels but keeps (p_in, p_out) the same.
            g0, labels0 = sbm_graph(args.n, sizes=[args.n // 2, args.n - args.n // 2], p_in=args.p_in0, p_out=args.p_out0, seed=seed0)
            labels1, flip_mask = flip_binary_labels(labels0 % 2, s=args.flip_s, seed=seed1)
            g1 = sbm_graph_from_labels(labels1, p_in=args.p_in0, p_out=args.p_out0, seed=seed1 + 7)
            changed = flip_mask.astype(int)
        else:
            raise ValueError("unknown model")

        s1 = compute_statistic(g0, g1, args.stat, k=args.k, which_matrix=args.which_matrix, t=args.t, hutch=args.hutch)
        alt_scores.append(s1)

    null_scores = np.asarray(null_scores, dtype=float)
    alt_scores = np.asarray(alt_scores, dtype=float)

    meta = vars(args).copy()
    res = summarize_result(null_scores, alt_scores, meta=meta)

    out = pd.DataFrame(
        {
            "score": np.concatenate([null_scores, alt_scores]),
            "label": np.concatenate([np.zeros_like(null_scores), np.ones_like(alt_scores)]),
        }
    )

    # Encode key parameters so repeated runs don't overwrite each other.
    parts = [
        "synthetic",
        str(args.model),
        str(args.stat),
        f"n{args.n}",
        f"reps{args.reps}",
    ]
    if args.model == "planted":
        parts += [f"p{args.p}", f"s{args.s}", f"pplant{args.p_plant}"]
    elif args.model == "sbm":
        parts += [f"pin0{args.p_in0}", f"pout0{args.p_out0}", f"pin1{args.p_in1}", f"pout1{args.p_out1}"]

    # Stat-specific knobs
    if args.stat in {"eigvals", "projector"}:
        parts += [f"k{args.k}", f"mat{args.which_matrix}"]
    if args.stat == "heat":
        parts += [f"t{args.t}", f"h{args.hutch}"]

    fname = "_".join(parts) + ".csv"
    path = artifact_path(fname)
    out.to_csv(path, index=False)

    print(f"AUC={res.auc:.3f}  saved={path}")
    return 0


def cmd_localize(args: argparse.Namespace) -> int:
    """Run a single planted-subgraph localization trial and report metrics."""
    rng = np.random.default_rng(args.seed)
    seed0 = int(rng.integers(0, 2**31 - 1))
    seed1 = int(rng.integers(0, 2**31 - 1))

    g0 = er_graph(args.n, args.p, seed=seed0)
    # Coupled change: only the planted block is resampled.
    g1, mask = planted_subgraph_on(g0, s=args.s, p_plant=args.p_plant, seed=seed1)
    y = mask.astype(int)

    score_embed = embedding_drift_scores(g0, g1, k=args.k, which_matrix=args.which_matrix)
    score_deg = np.abs(degrees(g1) - degrees(g0))

    # Compute node-level AUCs (higher score => more likely changed)
    from sklearn.metrics import roc_auc_score, average_precision_score

    auc_embed = float(roc_auc_score(y, score_embed))
    ap_embed = float(average_precision_score(y, score_embed))
    auc_deg = float(roc_auc_score(y, score_deg))
    ap_deg = float(average_precision_score(y, score_deg))

    out = pd.DataFrame(
        {
            "node": np.arange(args.n, dtype=int),
            "label": y,
            "score_embed": score_embed,
            "score_deg": score_deg,
        }
    )
    fname = f"localize_planted_n{args.n}_p{args.p}_s{args.s}_pplant{args.p_plant}_k{args.k}_mat{args.which_matrix}_seed{args.seed}.csv"
    path = artifact_path(fname)
    out.to_csv(path, index=False)

    print(f"embed: AUC={auc_embed:.3f} AP={ap_embed:.3f} | degree: AUC={auc_deg:.3f} AP={ap_deg:.3f} | saved={path}")
    return 0


def cmd_localize_sbmflip(args: argparse.Namespace) -> int:
    """Localize nodes whose SBM community membership changed (label flips)."""
    rng = np.random.default_rng(args.seed)
    seed0 = int(rng.integers(0, 2**31 - 1))
    seed1 = int(rng.integers(0, 2**31 - 1))

    g0, labels0 = sbm_graph(args.n, sizes=[args.n // 2, args.n - args.n // 2], p_in=args.p_in, p_out=args.p_out, seed=seed0)
    labels1, flip_mask = flip_binary_labels(labels0 % 2, s=args.flip_s, seed=seed1)
    g1 = sbm_graph_from_labels(labels1, p_in=args.p_in, p_out=args.p_out, seed=seed1 + 7)

    y = flip_mask.astype(int)
    score_embed = embedding_drift_scores(g0, g1, k=args.k, which_matrix=args.which_matrix)
    score_deg = np.abs(degrees(g1) - degrees(g0))

    from sklearn.metrics import roc_auc_score, average_precision_score

    auc_embed = float(roc_auc_score(y, score_embed))
    ap_embed = float(average_precision_score(y, score_embed))
    auc_deg = float(roc_auc_score(y, score_deg))
    ap_deg = float(average_precision_score(y, score_deg))

    out = pd.DataFrame(
        {
            "node": np.arange(args.n, dtype=int),
            "label": y,
            "score_embed": score_embed,
            "score_deg": score_deg,
        }
    )
    fname = (
        f"localize_sbmflip_n{args.n}_pin{args.p_in}_pout{args.p_out}_flip{args.flip_s}_"
        f"k{args.k}_mat{args.which_matrix}_seed{args.seed}.csv"
    )
    path = artifact_path(fname)
    out.to_csv(path, index=False)
    print(f"embed: AUC={auc_embed:.3f} AP={ap_embed:.3f} | degree: AUC={auc_deg:.3f} AP={ap_deg:.3f} | saved={path}")
    return 0


def cmd_plot_sweep(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.csv)
    if "delta" not in df.columns:
        raise ValueError("CSV must contain a 'delta' column")
    df = df.sort_values("delta")

    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.plot(df["delta"], df.get("auc", np.nan), marker="o", label="AUC")
    ax.set_xlabel("delta")
    ax.set_ylabel("AUC")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, alpha=0.3)

    if "power" in df.columns:
        ax2 = ax.twinx()
        ax2.plot(df["delta"], df["power"], marker="s", color="tab:orange", label="Power")
        ax2.set_ylabel("Power")
        ax2.set_ylim(0.0, 1.0)
        lines, labels = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines + lines2, labels + labels2, loc="lower right")
    else:
        ax.legend(loc="lower right")

    out = args.out
    if out is None or str(out).strip() == "":
        out = str(args.csv) + ".png"
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    print(f"saved={out}")
    return 0


def _parse_csv_list(values: list[str]) -> list[Path]:
    out: list[Path] = []
    for v in values:
        v = str(v).strip()
        if not v:
            continue
        # Allow comma-separated lists as well as repeated args.
        parts = [p.strip() for p in v.split(",") if p.strip()]
        out.extend([Path(p) for p in parts])
    return out


def cmd_combine_grid(args: argparse.Namespace) -> int:
    """Combine multiple sbm-grid runs into one CSV + summary + plot.

    Useful because long runs can get truncated output; this stitches results
    from multiple partial sweeps.
    """
    root = Path(args.root)
    csv_paths = _parse_csv_list(getattr(args, "csvs", []) or [])

    if not csv_paths:
        pattern = str(args.pattern).strip()
        # Be forgiving about quoting/whitespace that can happen when invoking
        # via nested shells (e.g., WSL -> cmd.exe /c). A glob pattern should not
        # contain spaces unless explicitly intended.
        if (pattern.startswith('"') and pattern.endswith('"')) or (pattern.startswith("'") and pattern.endswith("'")):
            pattern = pattern[1:-1].strip()
        if any(ch.isspace() for ch in pattern):
            first, *rest = pattern.split()
            print(f"warning: --pattern contained whitespace; using {first!r} and ignoring {rest!r}")
            pattern = first

        csv_paths = sorted(root.glob(pattern))
        if not csv_paths:
            # Fallback: allow recursive search under root.
            csv_paths = sorted(root.rglob(pattern))

    # Keep only main grid CSVs (exclude summaries)
    csv_paths = [p for p in csv_paths if p.suffix.lower() == ".csv" and not p.name.endswith("_summary.csv")]
    if not csv_paths:
        raise ValueError("No grid CSVs found; pass CSV paths or set --pattern")

    frames = []
    summary_frames = []
    for p in csv_paths:
        df = pd.read_csv(p)
        df["source"] = p.name
        frames.append(df)

        sp = p.with_name(f"{p.stem}_summary.csv")
        if sp.exists():
            sdf = pd.read_csv(sp)
            sdf["source"] = sp.name
            summary_frames.append(sdf)

    combined = pd.concat(frames, ignore_index=True)
    out_prefix = str(args.out_prefix)
    combined_path = artifact_path(f"{out_prefix}_combined.csv", root=root)
    combined.to_csv(combined_path, index=False)
    print(f"saved={combined_path}")

    combined_summary = None
    if summary_frames:
        combined_summary = pd.concat(summary_frames, ignore_index=True)
        summary_path = artifact_path(f"{out_prefix}_combined_summary.csv", root=root)
        combined_summary.to_csv(summary_path, index=False)
        print(f"saved={summary_path}")

    # Plot AUC curves by n
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for n in sorted(set(combined["n"].tolist())):
        sub = combined[combined["n"] == n].sort_values("delta")
        # If multiple sources exist for same (n, delta), average them.
        sub = sub.groupby("delta", as_index=False).agg({"auc": "mean", "power": "mean"})
        ax.plot(sub["delta"], sub["auc"], marker="o", label=f"n={int(n)}")

    ax.set_xlabel("delta")
    ax.set_ylabel("AUC")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")

    # Add threshold vertical lines if we have a combined summary.
    if combined_summary is not None and "delta_both" in combined_summary.columns:
        # One threshold per n: smallest delta_both across sources (most optimistic).
        best = (
            combined_summary.dropna(subset=["delta_both"]).groupby("n", as_index=False)["delta_both"].min()
        )
        for _, row in best.iterrows():
            ax.axvline(float(row["delta_both"]), linestyle="--", alpha=0.20)

    fig.tight_layout()
    out_png = artifact_path(f"{out_prefix}_combined.png", root=root)
    fig.savefig(out_png, dpi=160)
    print(f"saved={out_png}")
    return 0


def cmd_pvalue(args: argparse.Namespace) -> int:
    # Single observed pair: generate null distribution and compute p-value.
    rng = np.random.default_rng(args.seed)
    seed0 = int(rng.integers(0, 2**31 - 1))
    seed1 = int(rng.integers(0, 2**31 - 1))

    a0 = er_graph(args.n, args.p, seed=seed0)
    if args.alt == "none":
        a1 = er_graph(args.n, args.p, seed=seed1)
    elif args.alt == "planted":
        a1, _ = planted_subgraph(args.n, args.p, args.s, args.p_plant, seed=seed1)
    else:
        raise ValueError("unknown alt")

    observed = compute_statistic(a0, a1, args.stat, k=args.k, which_matrix=args.which_matrix, t=args.t, hutch=args.hutch)
    pairs = build_null(a0, a1, calibration=args.calibration, reps=args.null_reps, seed=args.seed)
    null_stats = np.array(
        [
            compute_statistic(b0, b1, args.stat, k=args.k, which_matrix=args.which_matrix, t=args.t, hutch=args.hutch)
            for (b0, b1) in pairs
        ],
        dtype=float,
    )

    p = (np.sum(null_stats >= observed) + 1.0) / (len(null_stats) + 1.0)
    print(f"observed={observed:.6g}  p={p:.6g}  calibration={args.calibration}")
    return 0


def _linspace_inclusive(start: float, stop: float, num: int) -> np.ndarray:
    if num <= 1:
        return np.array([float(start)], dtype=float)
    return np.linspace(float(start), float(stop), int(num), dtype=float)


def _parse_int_list(s: str) -> list[int]:
    parts = [p.strip() for p in str(s).split(",") if p.strip()]
    if not parts:
        raise ValueError("expected a non-empty comma-separated list")
    return [int(p) for p in parts]


def _normalize_csv_name(name: str) -> str:
    n = str(name).strip()
    if not n:
        raise ValueError("expected a non-empty output name")
    return n if n.lower().endswith(".csv") else f"{n}.csv"


def cmd_sbm_sweep(args: argparse.Namespace) -> int:
    """Sweep SBM shifts while keeping expected density fixed.

    For two equal-sized blocks, the average edge probability is approximately
    (p_in + p_out)/2. We enforce constant density by setting:

        p_in1 = p_in0 + delta
        p_out1 = p_out0 - delta
    """
    rng = np.random.default_rng(args.seed)
    deltas = _linspace_inclusive(args.delta_min, args.delta_max, args.delta_num)

    rows: list[dict] = []

    for delta in deltas:
        p_in1 = args.p_in0 + float(delta)
        p_out1 = args.p_out0 - float(delta)
        if not (0.0 <= p_in1 <= 1.0 and 0.0 <= p_out1 <= 1.0):
            continue

        null_scores = []
        alt_scores = []

        for r in range(args.reps):
            seed0 = int(rng.integers(0, 2**31 - 1))
            seed1 = int(rng.integers(0, 2**31 - 1))

            # Null: same params in both snapshots
            a0, _ = sbm_graph(args.n, sizes=[args.n // 2, args.n - args.n // 2], p_in=args.p_in0, p_out=args.p_out0, seed=seed0)
            a1, _ = sbm_graph(args.n, sizes=[args.n // 2, args.n - args.n // 2], p_in=args.p_in0, p_out=args.p_out0, seed=seed1)
            null_scores.append(
                compute_statistic(a0, a1, args.stat, k=args.k, which_matrix=args.which_matrix, t=args.t, hutch=args.hutch)
            )

            # Alt: snapshot 1 has shifted SBM params
            g0, _ = sbm_graph(args.n, sizes=[args.n // 2, args.n - args.n // 2], p_in=args.p_in0, p_out=args.p_out0, seed=seed0)
            g1, _ = sbm_graph(args.n, sizes=[args.n // 2, args.n - args.n // 2], p_in=p_in1, p_out=p_out1, seed=seed1)
            alt_scores.append(
                compute_statistic(g0, g1, args.stat, k=args.k, which_matrix=args.which_matrix, t=args.t, hutch=args.hutch)
            )

        null_scores = np.asarray(null_scores, dtype=float)
        alt_scores = np.asarray(alt_scores, dtype=float)
        res = summarize_result(null_scores, alt_scores, meta={"delta": float(delta), **vars(args)})

        # Approximate power at level alpha by thresholding with the empirical null
        # (this is not a per-instance calibrated test; it’s a quick regime-map metric).
        thr = float(np.quantile(null_scores, 1.0 - args.alpha))
        power = float(np.mean(alt_scores >= thr))

        rows.append(
            {
                "n": int(args.n),
                "p_in0": float(args.p_in0),
                "p_out0": float(args.p_out0),
                "delta": float(delta),
                "p_in1": float(p_in1),
                "p_out1": float(p_out1),
                "stat": str(args.stat),
                "k": int(args.k),
                "which_matrix": str(args.which_matrix),
                "t": float(args.t),
                "hutch": int(args.hutch),
                "reps": int(args.reps),
                "alpha": float(args.alpha),
                "auc": float(res.auc),
                "power": float(power),
            }
        )

        if getattr(args, "verbose", False):
            print(f"delta={delta:.4g} auc={res.auc:.3f} power@{args.alpha:.3g}={power:.3f}")

    out = pd.DataFrame(rows)
    fname = (
        f"sbm_sweep_constdens_stat{args.stat}_n{args.n}_pin0{args.p_in0}_pout0{args.p_out0}_"
        f"d{args.delta_min}-{args.delta_max}-m{args.delta_num}_reps{args.reps}.csv"
    )
    root = getattr(args, "root", "artifacts")
    path = artifact_path(fname, root=root)
    out.to_csv(path, index=False)
    print(f"saved={path}")
    if len(out) > 0:
        best = out.sort_values("auc", ascending=False).iloc[0]
        print(f"best: delta={best['delta']:.4g} auc={best['auc']:.3f} power@{args.alpha:.3g}={best['power']:.3f}")
    return 0


def cmd_sbm_grid(args: argparse.Namespace) -> int:
    """Sweep SBM constant-density shifts across multiple n values.

    Produces a long-form CSV with one row per (n, delta).
    """
    ns = _parse_int_list(args.ns)
    deltas = _linspace_inclusive(args.delta_min, args.delta_max, args.delta_num)

    rows: list[dict] = []
    for n in ns:
        sub_args = argparse.Namespace(**{**vars(args), "n": int(n)})
        # Reuse the same logic as cmd_sbm_sweep by calling it in-memory.
        # (Keep it simple and explicit to avoid refactoring the whole file.)
        rng = np.random.default_rng(int(args.seed) + int(n))
        for delta in deltas:
            p_in1 = float(sub_args.p_in0) + float(delta)
            p_out1 = float(sub_args.p_out0) - float(delta)
            if not (0.0 <= p_in1 <= 1.0 and 0.0 <= p_out1 <= 1.0):
                continue

            null_scores = []
            alt_scores = []

            for _ in range(int(sub_args.reps)):
                seed0 = int(rng.integers(0, 2**31 - 1))
                seed1 = int(rng.integers(0, 2**31 - 1))

                a0, _ = sbm_graph(n, sizes=[n // 2, n - n // 2], p_in=sub_args.p_in0, p_out=sub_args.p_out0, seed=seed0)
                a1, _ = sbm_graph(n, sizes=[n // 2, n - n // 2], p_in=sub_args.p_in0, p_out=sub_args.p_out0, seed=seed1)
                null_scores.append(
                    compute_statistic(a0, a1, sub_args.stat, k=sub_args.k, which_matrix=sub_args.which_matrix, t=sub_args.t, hutch=sub_args.hutch)
                )

                g0, _ = sbm_graph(n, sizes=[n // 2, n - n // 2], p_in=sub_args.p_in0, p_out=sub_args.p_out0, seed=seed0)
                g1, _ = sbm_graph(n, sizes=[n // 2, n - n // 2], p_in=p_in1, p_out=p_out1, seed=seed1)
                alt_scores.append(
                    compute_statistic(g0, g1, sub_args.stat, k=sub_args.k, which_matrix=sub_args.which_matrix, t=sub_args.t, hutch=sub_args.hutch)
                )

            null_scores = np.asarray(null_scores, dtype=float)
            alt_scores = np.asarray(alt_scores, dtype=float)
            res = summarize_result(null_scores, alt_scores, meta={"n": n, "delta": float(delta), **vars(sub_args)})
            thr = float(np.quantile(null_scores, 1.0 - float(sub_args.alpha)))
            power = float(np.mean(alt_scores >= thr))

            rows.append(
                {
                    "n": int(n),
                    "p_in0": float(sub_args.p_in0),
                    "p_out0": float(sub_args.p_out0),
                    "delta": float(delta),
                    "p_in1": float(p_in1),
                    "p_out1": float(p_out1),
                    "stat": str(sub_args.stat),
                    "k": int(sub_args.k),
                    "which_matrix": str(sub_args.which_matrix),
                    "reps": int(sub_args.reps),
                    "alpha": float(sub_args.alpha),
                    "auc": float(res.auc),
                    "power": float(power),
                }
            )

            if getattr(args, "verbose", False):
                print(f"n={n} delta={delta:.4g} auc={res.auc:.3f} power@{float(sub_args.alpha):.3g}={power:.3f}")

    out = pd.DataFrame(rows)
    root = getattr(args, "root", "artifacts")
    if getattr(args, "out_prefix", None):
        fname = _normalize_csv_name(str(args.out_prefix))
    else:
        fname = (
            f"sbm_grid_constdens_stat{args.stat}_ns{args.ns}_pin00{args.p_in0}_pout00{args.p_out0}_"
            f"d{args.delta_min}-{args.delta_max}-m{args.delta_num}_reps{args.reps}.csv"
        )
    path = artifact_path(fname, root=root)
    out.to_csv(path, index=False)
    print(f"saved={path}")

    # Summarize a simple "threshold" per n: smallest delta meeting targets.
    # This is a convenient go/no-go and scaling diagnostic.
    auc_target = float(getattr(args, "auc_target", 0.8))
    power_target = float(getattr(args, "power_target", 0.8))

    summary_rows: list[dict] = []
    if len(out) > 0:
        for n in sorted(set(out["n"].tolist())):
            sub = out[out["n"] == n].sort_values("delta")
            d_auc = sub[sub["auc"] >= auc_target]["delta"].min()
            d_pow = sub[sub["power"] >= power_target]["delta"].min()
            d_both = sub[(sub["auc"] >= auc_target) & (sub["power"] >= power_target)]["delta"].min()
            summary_rows.append(
                {
                    "n": int(n),
                    "auc_target": auc_target,
                    "power_target": power_target,
                    "delta_auc": float(d_auc) if pd.notna(d_auc) else np.nan,
                    "delta_power": float(d_pow) if pd.notna(d_pow) else np.nan,
                    "delta_both": float(d_both) if pd.notna(d_both) else np.nan,
                }
            )

    if summary_rows:
        summary = pd.DataFrame(summary_rows)
        summary_path = path.with_name(f"{path.stem}_summary.csv")
        summary.to_csv(summary_path, index=False)
        print(f"saved={summary_path}")
        for row in summary_rows:
            print(
                f"n={row['n']} threshold: delta_auc={row['delta_auc']} delta_power={row['delta_power']} delta_both={row['delta_both']}"
            )

    if args.plot:
        fig, ax = plt.subplots(figsize=(6.8, 4.2))
        for n in sorted(set(out["n"].tolist())):
            sub = out[out["n"] == n].sort_values("delta")
            ax.plot(sub["delta"], sub["auc"], marker="o", label=f"n={n}")
            # Add a vertical line at the joint threshold if available.
            if summary_rows:
                match = next((r for r in summary_rows if r["n"] == int(n)), None)
                if match is not None and not np.isnan(match["delta_both"]):
                    ax.axvline(float(match["delta_both"]), linestyle="--", alpha=0.25)
        ax.set_xlabel("delta")
        ax.set_ylabel("AUC")
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right")
        fig.tight_layout()
        out_png = str(path.with_suffix(".png"))
        fig.savefig(out_png, dpi=160)
        print(f"saved={out_png}")

    return 0


def cmd_paper_constdens(args: argparse.Namespace) -> int:
    """One-command reproducible bundle for the constant-density SBM story.

    Runs sbm-grid across multiple seeds and then combines all runs into a single
    combined CSV + combined summary + combined plot.
    """
    root = str(getattr(args, "root", "artifacts"))
    seeds = _parse_int_list(args.seeds)
    base_prefix = str(args.out_prefix).strip() if getattr(args, "out_prefix", None) else "sbm_grid_constdens_bundle"

    csvs: list[str] = []
    for seed in seeds:
        per_seed_prefix = f"{base_prefix}_seed{int(seed)}"
        grid_args = argparse.Namespace(
            ns=args.ns,
            p_in0=args.p_in0,
            p_out0=args.p_out0,
            delta_min=args.delta_min,
            delta_max=args.delta_max,
            delta_num=args.delta_num,
            reps=args.reps,
            alpha=args.alpha,
            seed=int(seed),
            stat=args.stat,
            k=args.k,
            which_matrix=args.which_matrix,
            t=args.t,
            hutch=args.hutch,
            plot=bool(getattr(args, "plot_per_seed", False)),
            verbose=bool(getattr(args, "verbose", False)),
            auc_target=float(getattr(args, "auc_target", 0.8)),
            power_target=float(getattr(args, "power_target", 0.8)),
            root=root,
            out_prefix=per_seed_prefix,
        )
        rc = int(cmd_sbm_grid(grid_args))
        if rc != 0:
            return rc
        csv_path = artifact_path(_normalize_csv_name(per_seed_prefix), root=root)
        csvs.append(str(csv_path))

    combined_prefix = f"{base_prefix}_ALL"
    combine_args = argparse.Namespace(
        csvs=csvs,
        root=root,
        pattern="*.csv",
        out_prefix=combined_prefix,
    )
    return int(cmd_combine_grid(combine_args))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="detgraph")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("synthetic", help="Compute AUC on synthetic null vs alt")
    s.add_argument("--model", choices=["planted", "sbm", "sbmflip"], default="planted")
    s.add_argument("--n", type=int, default=200)
    s.add_argument("--reps", type=int, default=50)
    s.add_argument("--seed", type=int, default=0)

    # Planted params
    s.add_argument("--p", type=float, default=0.05)
    s.add_argument("--s", type=int, default=25)
    s.add_argument("--p_plant", type=float, default=0.25)
    s.add_argument("--coupled", action="store_true", help="For planted model: couple snapshots by only resampling the planted block")

    # SBM params
    s.add_argument("--p_in0", type=float, default=0.10)
    s.add_argument("--p_out0", type=float, default=0.02)
    s.add_argument("--p_in1", type=float, default=0.12)
    s.add_argument("--p_out1", type=float, default=0.02)

    # SBM flip params
    s.add_argument("--flip-s", dest="flip_s", type=int, default=20)

    s.add_argument("--stat", choices=ALL_STATS, default="projector")
    s.add_argument("--k", type=int, default=10)
    s.add_argument("--which-matrix", choices=["adjacency", "normlap"], default="adjacency")
    s.add_argument("--t", type=float, default=1.0)
    s.add_argument("--hutch", type=int, default=30)
    s.set_defaults(func=cmd_synthetic)

    loc = sub.add_parser("localize", help="One-shot localization on a coupled planted subgraph")
    loc.add_argument("--n", type=int, default=200)
    loc.add_argument("--p", type=float, default=0.05)
    loc.add_argument("--s", type=int, default=25)
    loc.add_argument("--p_plant", type=float, default=0.25)
    loc.add_argument("--k", type=int, default=10)
    loc.add_argument("--which-matrix", choices=["adjacency", "normlap"], default="adjacency")
    loc.add_argument("--seed", type=int, default=0)
    loc.set_defaults(func=cmd_localize)

    loc2 = sub.add_parser("localize-sbmflip", help="Localize flipped nodes in an SBM label-flip alternative")
    loc2.add_argument("--n", type=int, default=200)
    loc2.add_argument("--p_in", type=float, default=0.10)
    loc2.add_argument("--p_out", type=float, default=0.02)
    loc2.add_argument("--flip-s", dest="flip_s", type=int, default=20)
    loc2.add_argument("--k", type=int, default=10)
    loc2.add_argument("--which-matrix", choices=["adjacency", "normlap"], default="adjacency")
    loc2.add_argument("--seed", type=int, default=0)
    loc2.set_defaults(func=cmd_localize_sbmflip)

    pl = sub.add_parser("plot-sweep", help="Plot AUC/power vs delta from an sbm-sweep CSV")
    pl.add_argument("csv", type=str)
    pl.add_argument("--out", type=str, default=None)
    pl.set_defaults(func=cmd_plot_sweep)

    cg = sub.add_parser("combine-grid", help="Combine multiple sbm-grid CSVs into one CSV/plot")
    cg.add_argument(
        "--csv",
        dest="csvs",
        action="append",
        default=[],
        help="Grid CSV path(s). Can be repeated or comma-separated. If omitted, uses --pattern under --root.",
    )
    cg.add_argument("--root", type=str, default="artifacts", help="Folder containing grid CSVs")
    cg.add_argument(
        "--pattern",
        type=str,
        default="sbm_grid_constdens_stat*.csv",
        help="Glob pattern under --root (ignored if --csv is provided)",
    )
    cg.add_argument("--out-prefix", type=str, default="sbm_grid_constdens", help="Prefix for combined outputs")
    cg.set_defaults(func=cmd_combine_grid)

    pv = sub.add_parser("pvalue", help="Compute a calibrated p-value for one observed pair")
    pv.add_argument("--n", type=int, default=200)
    pv.add_argument("--p", type=float, default=0.05)
    pv.add_argument("--alt", choices=["none", "planted"], default="planted")
    pv.add_argument("--s", type=int, default=25)
    pv.add_argument("--p_plant", type=float, default=0.25)
    pv.add_argument("--stat", choices=ALL_STATS, default="projector")
    pv.add_argument("--k", type=int, default=10)
    pv.add_argument("--which-matrix", choices=["adjacency", "normlap"], default="adjacency")
    pv.add_argument("--t", type=float, default=1.0)
    pv.add_argument("--hutch", type=int, default=30)
    pv.add_argument("--calibration", choices=["paired-swap", "er", "chung-lu"], default="paired-swap")
    pv.add_argument("--null-reps", type=int, default=200)
    pv.add_argument("--seed", type=int, default=0)
    pv.set_defaults(func=cmd_pvalue)

    sw = sub.add_parser("sbm-sweep", help="Regime sweep for SBM shift at (approx) constant density")
    sw.add_argument("--n", type=int, default=200)
    sw.add_argument("--p_in0", type=float, default=0.10)
    sw.add_argument("--p_out0", type=float, default=0.02)
    sw.add_argument("--delta-min", type=float, default=0.0)
    sw.add_argument("--delta-max", type=float, default=0.04)
    sw.add_argument("--delta-num", type=int, default=9)
    sw.add_argument("--reps", type=int, default=80)
    sw.add_argument("--alpha", type=float, default=0.05)
    sw.add_argument("--seed", type=int, default=0)
    sw.add_argument("--root", type=str, default="artifacts", help="Output folder for CSV artifacts")

    sw.add_argument("--stat", choices=ALL_STATS, default="eigvals")
    sw.add_argument("--k", type=int, default=10)
    sw.add_argument("--which-matrix", choices=["adjacency", "normlap"], default="adjacency")
    sw.add_argument("--t", type=float, default=1.0)
    sw.add_argument("--hutch", type=int, default=30)
    sw.add_argument("--verbose", action="store_true")
    sw.set_defaults(func=cmd_sbm_sweep)

    grid = sub.add_parser("sbm-grid", help="Sweep SBM constant-density shift across multiple n")
    grid.add_argument("--ns", type=str, default="80,120,200", help="Comma-separated n values, e.g. 80,120,200")
    grid.add_argument("--p_in0", type=float, default=0.10)
    grid.add_argument("--p_out0", type=float, default=0.02)
    grid.add_argument("--delta-min", type=float, default=0.0)
    grid.add_argument("--delta-max", type=float, default=0.02)
    grid.add_argument("--delta-num", type=int, default=9)
    grid.add_argument("--reps", type=int, default=60)
    grid.add_argument("--alpha", type=float, default=0.05)
    grid.add_argument("--seed", type=int, default=0)
    grid.add_argument("--stat", choices=ALL_STATS, default="eigvals")
    grid.add_argument("--k", type=int, default=10)
    grid.add_argument("--which-matrix", choices=["adjacency", "normlap"], default="adjacency")
    grid.add_argument("--t", type=float, default=1.0)
    grid.add_argument("--hutch", type=int, default=30)
    grid.add_argument("--root", type=str, default="artifacts", help="Output folder for CSV/PNG artifacts")
    grid.add_argument(
        "--out-prefix",
        type=str,
        default=None,
        help="Output filename prefix (without .csv). If omitted, uses a default name derived from params.",
    )
    grid.add_argument("--plot", action="store_true", help="Also save a PNG with AUC curves by n")
    grid.add_argument("--verbose", action="store_true")
    grid.add_argument("--auc-target", dest="auc_target", type=float, default=0.8)
    grid.add_argument("--power-target", dest="power_target", type=float, default=0.8)
    grid.set_defaults(func=cmd_sbm_grid)

    pb = sub.add_parser(
        "paper-constdens",
        help="Run multi-seed SBM constant-density grid + combine into one bundle",
    )
    pb.add_argument("--ns", type=str, default="80,120,200", help="Comma-separated n values, e.g. 80,120,200")
    pb.add_argument("--seeds", type=str, default="0,1,2", help="Comma-separated seeds, e.g. 0,1,2")
    pb.add_argument("--p_in0", type=float, default=0.10)
    pb.add_argument("--p_out0", type=float, default=0.02)
    pb.add_argument("--delta-min", type=float, default=0.0)
    pb.add_argument("--delta-max", type=float, default=0.02)
    pb.add_argument("--delta-num", type=int, default=9)
    pb.add_argument("--reps", type=int, default=60)
    pb.add_argument("--alpha", type=float, default=0.05)
    pb.add_argument("--stat", choices=ALL_STATS, default="eigvals")
    pb.add_argument("--k", type=int, default=10)
    pb.add_argument("--which-matrix", choices=["adjacency", "normlap"], default="adjacency")
    pb.add_argument("--t", type=float, default=1.0)
    pb.add_argument("--hutch", type=int, default=30)
    pb.add_argument("--auc-target", dest="auc_target", type=float, default=0.8)
    pb.add_argument("--power-target", dest="power_target", type=float, default=0.8)
    pb.add_argument("--root", type=str, default="artifacts", help="Output folder for all artifacts")
    pb.add_argument(
        "--out-prefix",
        type=str,
        default="sbm_grid_constdens",
        help="Prefix for the whole bundle; per-seed runs append _seedX and combined appends _ALL",
    )
    pb.add_argument("--plot-per-seed", dest="plot_per_seed", action="store_true", help="Also save a PNG per seed")
    pb.add_argument("--verbose", action="store_true")
    pb.set_defaults(func=cmd_paper_constdens)

    return p


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
