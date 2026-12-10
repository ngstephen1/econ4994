"""Draw the supplementary preprint figures from the archived prediction-cohort tables."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

PAPER = Path(__file__).resolve().parents[1] / "reports/professor_model/arxiv_20261128"
SCENARIOS = ["scenario_1_no_systemic", "scenario_2_systemic"]
METHODS = ["ols_control", "ols_penalty", "ml_histgb"]
LABELS = ["OLS", "OLS + penalty", "Boosting"]
BLUE, RED = "#38596d", "#8b2549"


def setup(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", linewidth=.6, color="#d9dee1")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#929a9e")
    ax.tick_params(length=0, pad=5)


def save(fig, name):
    fig.savefig(PAPER / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def build():
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 10})
    calibration = pd.read_csv(PAPER / "tables/calibration.csv").sort_values("delta")
    x = 100 * calibration.delta
    y = 100 * calibration.minority_approved / calibration.minority_eligible
    chosen = calibration.selected
    assert chosen.sum() == 1
    fig, ax = plt.subplots(figsize=(7.1, 2.55), layout="constrained")
    setup(ax)
    ax.scatter(x, y, s=17, color=BLUE, zorder=3)
    ax.axhline(6, color="#63666a", linestyle="--", lw=1)
    ax.scatter(x[chosen], y[chosen], s=55, marker="D", color=RED, zorder=4)
    ax.annotate("Selected: 518 of 8,618 (6.01%)", (x[chosen].item(), y[chosen].item()),
                xytext=(.12, 14), arrowprops={"arrowstyle": "->", "color": RED}, color=RED)
    ax.text(.005, 6.65, "6% target", color="#55585c", fontsize=9)
    ax.set(xlabel="Penalty added to perceived default risk (percentage points)",
           ylabel="Minority approval", xlim=(0,.208), ylim=(0,20))
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    save(fig, "penalty_calibration")

    portfolios = pd.read_csv(PAPER / "tables/portfolio.csv").set_index(["scenario_id", "method_id"])
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.55), sharex=True, sharey=True, layout="constrained")
    for j, (ax, scenario) in enumerate(zip(axes, SCENARIOS), 1):
        setup(ax)
        ax.set_title(f"Scenario {j}", loc="left", fontsize=11, fontweight="bold")
        for method, label, marker in zip(METHODS, LABELS, ["o", "s", "D"]):
            row = portfolios.loc[scenario, method]
            color = RED if method == "ml_histgb" else BLUE
            point = row.number_approved, 100 * row.capital_utilization
            ax.scatter(*point, color=color, marker=marker, s=38)
            offset = (-3, 7) if method == "ols_control" else (4, 7)
            align = "right" if method == "ols_control" else "left"
            if method == "ml_histgb":
                offset, align = (-4,-14), "right"
            ax.annotate(label, point, xytext=offset, textcoords="offset points", ha=align, fontsize=9)
        ax.set(xlim=(3100,6350), ylim=(60,110), yticks=[60,70,80,90,100],
               xticks=[3500,4500,5500], xlabel="Applicants funded")
    axes[0].yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    axes[0].set_ylabel("Capital used")
    save(fig, "capital_and_reach")


if __name__ == "__main__":
    build()
