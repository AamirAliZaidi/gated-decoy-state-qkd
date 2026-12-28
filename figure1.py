import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from qkd.protocols import PROTOCOLS
from qkd.results import ROOT, coverage_beyond_range, loss_shares

COLORS = {"bb84": "#1F5C99", "mdi": "#B8501B"}
GREY = "#666666"
GROUPS = ["above 5", "2 to 5", "1 to 2", "0.5 to 1", "0 to 0.5", "last point"]
STYLE = {"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
         "font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8, "legend.frameon": False,
         "pdf.fonttype": 42, "hatch.linewidth": 0.7}


def draw_loss(ax, shares):
    width, x = 0.2, np.arange(len(GROUPS))
    for name, (left, right) in {"bb84": (-0.34, -0.14), "mdi": (0.14, 0.34)}.items():
        table = shares[shares["protocol"] == name].set_index("distance_to_cutoff_km").loc[GROUPS]
        alone, gate = table["loss_share_network_alone_pct"].to_numpy(), table["loss_share_with_gate_pct"].to_numpy()
        color = COLORS[name]
        ax.bar(x + left, alone, width, color=color, edgecolor=color, linewidth=0.7, zorder=2)
        ax.bar(x + right, np.maximum(gate, 0), width, color="white", edgecolor=color, hatch="//////", linewidth=0.7,
               zorder=2)
        for position, value in zip(x + right, gate):
            if value < 0.3:
                ax.plot([position - 0.08, position + 0.08], [0.5, 0.5], color=color, lw=1.2, solid_capstyle="butt",
                        zorder=3)
        ax.text(5 + left, alone[-1] + 1.3, f"{alone[-1]:.0f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(5 + right - 0.08, gate[-1] + 1.3, f"{gate[-1]:.0f}", ha="left", va="bottom", fontsize=7.5)
    ax.set_xticks(x, ["above\n5", "2\nto 5", "1\nto 2", "0.5\nto 1", "0\nto 0.5", "last\npoint"])
    ax.tick_params(axis="x", length=0)
    ax.set(xlim=(-0.55, 5.55), ylim=(0, 88), yticks=[0, 20, 40, 60, 80], ylabel="Share of total loss (%)")
    ax.set_xlabel("Distance to the cutoff (km)", labelpad=2)
    ax.set_title("(a) Loss inside the training range", loc="left", fontsize=8.5)
    handles = [Patch(facecolor=COLORS[name], edgecolor=COLORS[name], label=PROTOCOLS[name].title) for name in COLORS]
    handles += [Patch(facecolor=GREY, edgecolor=GREY, label="network alone"),
                Patch(facecolor="white", edgecolor=GREY, hatch="//////", label="with the gate")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.03, 0.97), ncol=2, columnspacing=1.2,
              handlelength=1.4, handleheight=0.9, borderaxespad=0, fontsize=8)


def draw_coverage(ax, coverage):
    dashes = {"dark counts": "-", "pulses": (0, (4, 2))}
    for name, marker in {"bb84": "o", "mdi": "s"}.items():
        for label, line in dashes.items():
            table = coverage[(coverage["protocol"] == name) & (coverage["input"] == label)]
            mean, low, high = (100 * table[column] for column in ("coverage", "coverage_lo", "coverage_hi"))
            solid = label == "dark counts"
            ax.errorbar(table["plotted_at"], mean, yerr=[mean - low, high - mean], color=COLORS[name], ls=line, lw=1.2,
                        marker=marker, ms=4, mfc=COLORS[name] if solid else "white", mec=COLORS[name], mew=1,
                        elinewidth=0.7, capsize=0, zorder=3 if solid else 2)
    ax.axhline(95, color=GREY, lw=0.8, ls=":", zorder=1)
    ax.text(1.6, 96.5, "aim: 95%", ha="right", va="bottom", fontsize=7.5, color=GREY)
    ax.set(xlim=(-0.1, 1.62), ylim=(-3, 108), yticks=[0, 20, 40, 60, 80, 100])
    ax.set_xticks([0, 0.5, 1.0, 1.5], ["in\nrange", "0.5", "1.0", "1.5"])
    ax.set_xlabel("Decades beyond the range", labelpad=2)
    ax.set_ylabel("Coverage of the bound (%)", labelpad=2)
    ax.set_title("(b) Bound beyond the range", loc="left", fontsize=8.5)
    handles = [Line2D([], [], color=GREY, marker="D", ms=3.6, lw=1.2, ls=line, label=label,
                      mfc=GREY if label == "dark counts" else "white") for label, line in dashes.items()]
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.01, 0.85), fontsize=8, handlelength=2.3,
              handletextpad=0.5, labelspacing=0.25, borderaxespad=0, borderpad=0)


def main():
    shares = pd.concat([loss_shares(name) for name in PROTOCOLS], ignore_index=True)
    coverage = pd.concat([coverage_beyond_range(name) for name in PROTOCOLS], ignore_index=True)
    tables, figures = ROOT / "results" / "tables", ROOT / "figures"
    tables.mkdir(exist_ok=True)
    figures.mkdir(exist_ok=True)
    shares.round(4).to_csv(tables / "figure_1a.csv", index=False)
    coverage.round(5).to_csv(tables / "figure_1b.csv", index=False)

    plt.rcParams.update(STYLE)
    figure = plt.figure(figsize=(5.31, 2.2))
    draw_loss(figure.add_axes([0.085, 0.215, 0.525, 0.68]), shares)
    draw_coverage(figure.add_axes([0.715, 0.215, 0.28, 0.68]), coverage)
    figure.savefig(figures / "figure_1.pdf")
    figure.savefig(figures / "figure_1.png", dpi=300)


if __name__ == "__main__":
    main()
