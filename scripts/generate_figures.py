"""Draw the training chart and the four result charts from the CSV files in results/metrics/.

Run from the repository root:  uv run python scripts/generate_figures.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.text import Annotation

ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = ROOT / "results" / "metrics"
FIGURES_DIR = ROOT / "results" / "figures"

MODELS = ["Ministral 3B", "Ministral 3B LoRA", "Ministral 8B"]
COLOURS = {"Ministral 3B": "#4C78A8", "Ministral 3B LoRA": "#2A9D78", "Ministral 8B": "#E68A47"}
MARKERS = {"Ministral 3B": "o", "Ministral 3B LoRA": "s", "Ministral 8B": "D"}
CONDITIONS = ["Clean", "+3 tables", "+5 tables", "+10 tables", "Renamed tables"]
PERTURBATIONS = CONDITIONS[1:]
# comparison name in the CSV files -> the baseline it compares the LoRA with
COMPARISONS = {"LoRA minus 3B": "Ministral 3B", "LoRA minus 8B": "Ministral 8B"}


# serif fonts and thin black frames, as in a paper. STIX ships with Matplotlib
plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 11,
    "axes.linewidth": 0.7,
    "axes.axisbelow": True,
    "grid.color": "#D9D9D9",
    "grid.linewidth": 0.6,
    "figure.titlesize": 15,
    "figure.titleweight": "bold",
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "legend.frameon": False,
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "svg.hashsalt": "schema-shift",   # same ids in the SVG files on every run
})


def read(name):
    return pd.read_csv(METRICS_DIR / f"{name}.csv")


def add_legend(fig, ax, title=None):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=len(labels), title=title)


def underline(fig, text):
    """Matplotlib can't underline text, so draw a line from one bottom corner of it to the other."""
    fig.add_artist(Annotation("", xy=(1, 0), xycoords=text, xytext=(0, 0), textcoords=text,
                              arrowprops={"arrowstyle": "-", "linewidth": 0.9, "shrinkA": 0, "shrinkB": 0}))


def point_with_interval(ax, y, row, value_column, model, label):
    """One estimate and its interval, which doesn't have to be symmetric."""
    value = row[value_column]
    errors = [[value - row["lower 95% (pp)"]], [row["upper 95% (pp)"] - value]]
    return ax.errorbar(value, y, xerr=errors, fmt=MARKERS[model], color=COLOURS[model], label=label,
                       markersize=5, elinewidth=1.2, capsize=3, capthick=1)


def execution_accuracy():
    summary = read("robustness_evaluation_summary").set_index(["model", "condition"])

    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    height = 0.27
    for i, model in enumerate(MODELS):
        values = summary.loc[[(model, c) for c in CONDITIONS], "EX (%)"]
        y = np.arange(len(CONDITIONS)) + (i - 1) * height
        bars = ax.barh(y, values, height=height, color=COLOURS[model], label=model,
                       edgecolor="black", linewidth=0.5)
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)

    ax.set_yticks(range(len(CONDITIONS)), CONDITIONS)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Execution accuracy (%)")
    ax.tick_params(axis="y", length=0)
    fig.suptitle("Execution accuracy across schema conditions")
    add_legend(fig, ax)
    return fig


def inference_efficiency():
    summary = read("robustness_evaluation_summary").set_index(["model", "condition"])
    # label position next to each point: offset in points and alignment
    offsets = {"Ministral 3B": (9, 0, "left"), "Ministral 3B LoRA": (9, 0, "left"),
               "Ministral 8B": (0, 24, "center")}

    fig, ax = plt.subplots(figsize=(7, 4.2), layout="constrained")
    for model in MODELS:
        row = summary.loc[(model, "Clean")]
        point = (row["median latency (s)"], row["EX (%)"])
        ax.plot(*point, MARKERS[model], color=COLOURS[model], markersize=8)
        dx, dy, align = offsets[model]
        cost = row["cost per 1,000 correct (USD)"]
        ax.annotate(f"{model}\n${cost:.3f} per 1,000 correct", point, xytext=(dx, dy),
                    textcoords="offset points", ha=align, va="center", fontsize=10)

    ax.set_xlim(0.5, 1.5)
    ax.set_ylim(50, 85)
    ax.set_xlabel("Median inference latency (s)")
    ax.set_ylabel("Execution accuracy (%)")
    ax.grid()
    fig.suptitle("Execution accuracy and inference latency")
    return fig


def robustness_degradation():
    drops = read("bootstrap_robustness_drops").set_index(["model", "perturbation"])

    fig, ax = plt.subplots(figsize=(7, 4.4), layout="constrained")
    for i, model in enumerate(MODELS):
        for j, perturbation in enumerate(PERTURBATIONS):
            point_with_interval(ax, j + (i - 1) * 0.22, drops.loc[(model, perturbation)], "drop (pp)",
                                model, model if j == 0 else None)

    ax.axvline(0, color="black", linewidth=0.7, linestyle="--", zorder=1)
    ax.set_yticks(range(len(PERTURBATIONS)), PERTURBATIONS)
    ax.set_ylim(len(PERTURBATIONS) - 0.5, -0.5)
    ax.set_xlim(-3, 13)
    ax.set_xlabel("Drop from clean accuracy (percentage points)")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x")
    fig.suptitle("Accuracy drop under schema perturbations")
    add_legend(fig, ax, title="Estimates with 95% bootstrap confidence intervals")
    return fig


def bootstrap_comparison():
    advantage = read("bootstrap_accuracy_differences").set_index(["comparison", "condition"])
    drop = read("bootstrap_drop_differences").set_index(["comparison", "perturbation"])
    # in the formulas, the hyphen of "fine-tuned" is U+2010: a "-" would be drawn as a minus sign
    rows = [
        (advantage, "difference (pp)", CONDITIONS, (-5, 27), "Accuracy difference",
         "$\\mathit{fine‐tuned}$ minus $\\mathit{baseline}$ (percentage points), positive: fine-tuned more accurate"),
        (drop, "difference in drop (pp)", PERTURBATIONS, (-6, 13), "Difference in accuracy drop",
         "$\\mathit{fine‐tuned\\ drop}$ minus $\\mathit{baseline\\ drop}$ (percentage points), positive: fine-tuned loses more\n\nLines show 95% bootstrap confidence intervals"),
    ]

    # one row per measure and one column per baseline, so each line holds a single interval
    fig = plt.figure(figsize=(7, 6.4), layout="constrained")
    parts = fig.subfigures(2, 1, height_ratios=[len(CONDITIONS) + 1.5, len(PERTURBATIONS) + 1.5])
    for part, (data, column, conditions, limits, title, xlabel) in zip(parts, rows):
        axes = part.subplots(1, 2, sharex=True, sharey=True)
        for ax, (comparison, baseline) in zip(axes, COMPARISONS.items()):
            for y, condition in enumerate(conditions):
                row = data.loc[(comparison, condition)]
                point_with_interval(ax, y, row, column, baseline, None)
                ax.annotate(f"{row[column]:+.1f}", (row[column], y), xytext=(0, 4),
                            textcoords="offset points", ha="center", va="bottom", fontsize=9,
                            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5})
            ax.axvline(0, color="black", linewidth=0.7, linestyle="--", zorder=1)
            ax.set_title(f"vs {baseline}", fontsize=11)
            ax.tick_params(axis="y", length=0)
            ax.grid(axis="x")
        axes[0].set_yticks(range(len(conditions)), conditions)
        axes[0].set_ylim(len(conditions) - 0.5, -0.7)
        axes[0].set_xlim(limits)
        heading = part.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
        underline(fig, heading)
        part.supxlabel(xlabel, fontsize=10)

    fig.suptitle("Ministral 3B LoRA compared with the baselines")
    return fig


def lora_training_curves():
    log = read("lora_training_log")
    training = log.dropna(subset=["loss"])          # average loss of the last 10 updates
    validation = log.dropna(subset=["eval_loss"])   # measured once at the end of each epoch
    colour = COLOURS["Ministral 3B LoRA"]

    accuracy = read("lora_validation_comparison").set_index("model")["normalised accuracy (%)"]
    # epoch 0 is the pretrained 3B, scored on the same validation questions
    accuracy = accuracy.loc[["Ministral 3B", "Ministral 3B LoRA — Epoch 1", "Ministral 3B LoRA — Epoch 2"]]

    fig, (loss_ax, accuracy_ax) = plt.subplots(1, 2, figsize=(7, 3.3), layout="constrained")
    loss_ax.plot(training["epoch"], training["loss"], color=colour, linewidth=1.4, label="Training")
    loss_ax.plot(validation["epoch"], validation["eval_loss"], "D", color="black", markersize=5,
                 label="Validation", clip_on=False, zorder=3)
    for epoch, value in zip(validation["epoch"], validation["eval_loss"]):
        loss_ax.annotate(f"{value:.4f}", (epoch, value), xytext=(0, 7), textcoords="offset points",
                         ha="center", fontsize=9)
    loss_ax.set_ylim(0, 1.2)
    loss_ax.set_title("Loss", fontsize=11)
    loss_ax.legend()

    accuracy_ax.plot([0, 1, 2], accuracy, "s-", color=colour, linewidth=1.4, markersize=5)
    for epoch, value in enumerate(accuracy):
        accuracy_ax.annotate(f"{value:.1f}", (epoch, value), xytext=(0, 7), textcoords="offset points",
                             ha="center", fontsize=9)
    accuracy_ax.annotate("Epoch 0: pretrained\nMinistral 3B", (0, accuracy.iloc[0]), xytext=(2, -10),
                         textcoords="offset points", ha="left", va="top", fontsize=9)
    accuracy_ax.set_ylim(40, 80)
    accuracy_ax.set_title("Validation execution accuracy (%)", fontsize=11)

    for ax in [loss_ax, accuracy_ax]:
        ax.grid()
        ax.set_xlim(-0.15, 2.15)   # room for the labels of the first and last points
        ax.set_xticks([0, 1, 2])
        ax.set_xlabel("Epoch")

    fig.suptitle("Training of Ministral 3B LoRA")
    return fig


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for draw in [lora_training_curves, execution_accuracy, inference_efficiency, robustness_degradation, bootstrap_comparison]:
        fig = draw()
        # no dates in the files, so running the script again doesn't change them
        for extension, metadata in [("svg", {"Date": None}), ("pdf", {"CreationDate": None})]:
            path = FIGURES_DIR / f"{draw.__name__}.{extension}"
            fig.savefig(path, metadata=metadata)
            print("saved", path.relative_to(ROOT))
        plt.close(fig)


if __name__ == "__main__":
    main()
