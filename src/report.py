"""Comparison table of all models and learning curves of the trained ones.

Owner: Can

    python -m src.report table                                   # every results/oof_*.csv
    python -m src.report table results results/kaggle_3d --blend 3d+b1_dicom
    python -m src.report curves results/kaggle_3d/3d_log.csv results/b2_log.csv

table: CV score, Aneurysm Present AUC and mean location AUC of every model, then the score inside
each modality, as Markdown tables for the README and the notebook. Arguments are folders (all
oof_*.csv in them) or files; a later file with the same name replaces an earlier one. All models are
scored on the same series: if one model has only some folds (e.g. --folds 0), the others are scored
on those folds too, so the numbers stay comparable. --blend a+b adds the rank average of a and b
(src.utils.rank_average); B1-LGBM + B2 is always added, as in Assignment 1.

curves: one panel per measure (validation score, classification loss, heatmap loss, share of series
whose heatmap peak is <= 15 mm from a localizer point), epochs on the x axis. Thin lines are the folds,
the thick line is their mean. Saved as a PNG (default results/figures/learning_curves.png).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import ID_COL, RESULTS_DIR, cv_report, rank_average

TRAIN_CSV = Path(__file__).resolve().parent.parent / "data" / "raw" / "train.csv"
MODALITIES = ["CTA", "MRA", "MRI T2", "MRI T1post"]

# Display names and table order; models not listed here come after them, by name
NAMES = {
    "b0": "B0", "b1_lr": "B1-LR", "b1_lgbm": "B1-LGBM", "b2": "B2", "b1_lgbm+b2": "B1-LGBM + B2",
    "b1_dicom": "B1-DICOM", "3d": "3D (ours)", "3d_noaux": "3D without localizer loss",
    "3d_v1": "3D v1 (no heatmap peaks)",
}
DEFAULT_BLENDS = ["b1_lgbm+b2"]


def display_name(name):
    return NAMES.get(name, " + ".join(NAMES.get(part, part) for part in name.split("+")))


def load_oofs(paths):
    """{name: OOF DataFrame} from folders (every oof_*.csv) and files; name = file name without 'oof_'."""
    files = []
    for path in map(Path, paths):
        files += sorted(path.glob("oof_*.csv")) if path.is_dir() else [path]
    return {f.stem.removeprefix("oof_"): pd.read_csv(f) for f in files}


def comparison(train, oofs, blends=()):
    """Two DataFrames (overall, per modality), one row per model, scored on the series all models share."""
    common = set.intersection(*(set(oof[ID_COL]) for oof in oofs.values()))
    oofs = {name: oof[oof[ID_COL].isin(common)].reset_index(drop=True) for name, oof in oofs.items()}
    for blend in blends:
        parts = blend.split("+")
        if all(p in oofs for p in parts):
            oofs[blend] = rank_average([oofs[p] for p in parts])
        else:
            print(f"Skipping blend {blend}: missing {[p for p in parts if p not in oofs]}")

    n_all = len(train)
    train = train[train[ID_COL].isin(common)]
    if len(train) < n_all:
        folds = sorted(int(f) for f in next(iter(oofs.values()))["fold"].unique())
        print(f"Scored on {len(train)} of {n_all} series (folds {folds}), the same for every model\n")

    order = [n for n in NAMES if n in oofs] + sorted(n for n in oofs if n not in NAMES)
    overall, per_modality = {}, {}
    for name in order:
        report = cv_report(train, oofs[name])
        s = report["summary"]
        overall[display_name(name)] = {
            "CV score": f"{s['cv_score']:.3f}" + (f" ± {s['cv_std']:.3f}" if np.isfinite(s["cv_std"]) else ""),
            "Aneurysm Present AUC": f"{s['present_auc']:.3f}",
            "Mean location AUC": f"{s['mean_location_auc']:.3f}",
        }
        per_modality[display_name(name)] = {m: f"{report['per_modality'].get(m, np.nan):.3f}" for m in MODALITIES}
    return pd.DataFrame(overall).T, pd.DataFrame(per_modality).T


def markdown(table, first="Model"):
    """A DataFrame as a Markdown table (pandas' to_markdown needs the tabulate package)."""
    rows = [[first, *table.columns], ["---"] * (len(table.columns) + 1)]
    rows += [[str(i), *map(str, r)] for i, r in zip(table.index, table.to_numpy())]
    return "\n".join("| " + " | ".join(r) + " |" for r in rows)


# Learning curves -------------------------------------------------------------------------------------

# Categorical colours in fixed order (one per run), checked for colour-blind separation;
# text and axes stay grey so that the colour only says which run a line belongs to
RUN_COLORS = ["#257de0", "#f47230", "#00b894"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

# (title, columns that hold the measure in the log; the first one present is used)
PANELS = [
    ("Validation score (competition metric)", ["valid_score"]),
    ("Training loss: 14 labels (weighted BCE)", ["cls_loss", "train_loss"]),
    ("Training loss: localizer heatmap (focal)", ["aux_loss"]),
    ("Heatmap peak <= 15 mm from a localizer point", ["loc_hit"]),
]


def _direct_labels(ax, ends, min_gap=0.07):
    """Write each text next to the end of its line; texts closer than min_gap (share of the y range)
    are pushed apart vertically, and a thin connector leads from the line end to the moved text."""
    if not ends:
        return
    low, high = ax.get_ylim()
    gap = min_gap * (high - low)
    ends = sorted(ends, key=lambda e: e[1])
    ys = [ends[0][1]]
    for _, y, _ in ends[1:]:
        ys.append(max(y, ys[-1] + gap))
    shift = max(0.0, ys[-1] - (high - gap / 2))  # keep the top label inside the axes
    for (x, y, text), y_text in zip(ends, ys):
        ax.annotate(text, (x, y), xytext=(x + 0.6, y_text - shift), va="center", fontsize=9, color=TEXT,
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=0, shrinkB=2))


def plot_curves(log_paths, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if len(log_paths) > len(RUN_COLORS):
        raise ValueError(f"at most {len(RUN_COLORS)} runs in one figure")
    runs = [(display_name(Path(p).stem.removesuffix("_log")), pd.read_csv(p), color)
            for p, color in zip(log_paths, RUN_COLORS)]

    def column(log, names):
        found = [c for c in names if c in log and log[c].notna().any()]
        return found[0] if found else None

    # A run without an auxiliary loss has an untrained heatmap: its localization says nothing
    def shown(log, title, names):
        col = column(log, names)
        if col == "loc_hit" and column(log, ["aux_loss"]) is None:
            return None
        return col

    panels = [(t, n) for t, n in PANELS if any(shown(log, t, n) for _, log, _ in runs)]
    ncols = 2 if len(panels) > 1 else 1
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.2 * ncols, 3.6 * nrows), squeeze=False)
    for ax in axes.flat[len(panels):]:
        ax.remove()

    for ax, (title, names) in zip(axes.flat, panels):
        ends = []  # (epoch, value, text) at the end of every mean line
        for label, log, color in runs:
            col = shown(log, title, names)
            if col is None:
                continue
            for _, fold in log.groupby("fold"):
                ax.plot(fold["epoch"], fold[col], color=color, alpha=0.3, lw=0.8)
            mean = log.groupby("epoch")[col].mean()
            ax.plot(mean.index, mean.to_numpy(), color=color, lw=2, label=label)
            ends.append((mean.index[-1], mean.iloc[-1], f"{label}  {mean.iloc[-1]:.3f}"))
        max_epoch = max(log["epoch"].max() for _, log, _ in runs)
        if title.startswith("Validation"):
            _direct_labels(ax, ends)
            ax.set_xlim(right=max_epoch + 0.3 * max_epoch)  # room for the labels
        ax.set_title(title, loc="left", fontsize=10.5, color=TEXT)
        ax.set_xlabel("epoch", fontsize=9, color=MUTED)
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.set_xticks([t for t in ax.get_xticks() if 1 <= t <= max_epoch])
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        for side in ["left", "bottom"]:
            ax.spines[side].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=8.5)

    handles = [plt.Line2D([], [], color=c, lw=2) for _, _, c in runs] + [plt.Line2D([], [], color=MUTED, lw=0.8, alpha=0.6)]
    fig.legend(handles, [label for label, _, _ in runs] + ["single folds"], loc="upper center",
               ncol=len(runs) + 1, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="white")
    print(f"Saved {out}")


def main():
    parser = argparse.ArgumentParser(description="Comparison table and learning curves.")
    sub = parser.add_subparsers(dest="command", required=True)
    table = sub.add_parser("table", help="Markdown comparison tables of OOF predictions")
    table.add_argument("paths", nargs="*", default=[str(RESULTS_DIR)], help="folders or oof_*.csv files")
    table.add_argument("--blend", action="append", default=[], help="rank average, e.g. 3d+b1_dicom")
    table.add_argument("--train-csv", default=str(TRAIN_CSV))
    curves = sub.add_parser("curves", help="learning curves from <name>_log.csv files (at most 3)")
    curves.add_argument("logs", nargs="+")
    curves.add_argument("--out", default=str(RESULTS_DIR / "figures" / "learning_curves.png"))
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # the ± in the tables, also when the output goes to a file

    if args.command == "table":
        overall, per_modality = comparison(pd.read_csv(args.train_csv), load_oofs(args.paths),
                                           DEFAULT_BLENDS + args.blend)
        print(markdown(overall))
        print("\nScore inside each modality:\n")
        print(markdown(per_modality))
    else:
        plot_curves(args.logs, args.out)


if __name__ == "__main__":
    main()
