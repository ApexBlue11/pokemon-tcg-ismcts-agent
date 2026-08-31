"""Generate the two report figures for the Strategy Category writeup.

Static PNGs (GitHub README + Kaggle Media Gallery both render fixed-theme
images), light-mode chart surface, categorical palette + status colors from
the dataviz skill's reference palette (validated: `validate_palette.js`).
No Pokemon Elements of any kind -- pure data visualization, our own numbers.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "docs" / "assets"
OUT.mkdir(parents=True, exist_ok=True)

# --- palette (validated light-mode slots) -----------------------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECOND = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
GOOD, CRITICAL = "#006300", "#d03b3b"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    "text.color": INK,
    "axes.edgecolor": BASELINE,
    "axes.labelcolor": INK_SECOND,
    "xtick.color": INK_SECOND,
    "ytick.color": INK_SECOND,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
})


def style_axes(ax, ygrid=True):
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(BASELINE)
        ax.spines[spine].set_linewidth(1)
    if ygrid:
        ax.yaxis.grid(True, color=GRID, linewidth=1, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


# ============================================================ Chart 1 =======
def chart_wallclock_confound():
    groups = ["Wall-clock 2.0s\n(speed confounded)", "Fixed sims=160\n(quality isolated)"]
    control = [80.6, 73.1]
    draw_term = [76.0, 76.1]
    deltas = [-4.6, 3.1]

    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200)
    x = [0, 1.15]
    w = 0.32
    b1 = ax.bar([xi - w / 2 - 0.02 for xi in x], control, width=w,
                color=BLUE, zorder=3, label="Control")
    b2 = ax.bar([xi + w / 2 + 0.02 for xi in x], draw_term, width=w,
                color=ORANGE, zorder=3, label="+ Draw-odds term")

    for bars, vals in ((b1, control), (b2, draw_term)):
        for rect, v in zip(bars, vals):
            ax.text(rect.get_x() + rect.get_width() / 2, v + 1.6, f"{v:.1f}%",
                    ha="center", va="bottom", fontsize=10, color=INK)

    for xi, d in zip(x, deltas):
        color = GOOD if d > 0 else CRITICAL
        sign = "+" if d > 0 else ""
        ax.annotate(f"{sign}{d:.1f}pp", xy=(xi, max(control[x.index(xi)] if False else 0, 0)),
                    xytext=(xi, 94), ha="center", fontsize=12, fontweight="bold",
                    color=color)

    ax.set_ylim(0, 100)
    ax.set_ylabel("Field-average win rate (6-opponent gauntlet)")
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=10.5)
    ax.set_title("Same component, opposite verdict: gating cost vs. gating quality",
                fontsize=12.5, fontweight="bold", color=INK, pad=14)
    style_axes(ax)
    ax.legend(loc="upper left", frameon=False, fontsize=10, ncol=1)
    fig.tight_layout()
    fig.savefig(OUT / "wallclock_confound.png")
    plt.close(fig)


# ============================================================ Chart 2 =======
def chart_budget_ceiling():
    budgets = ["Budget 2.0s", "Budget 4.0s", "Budget 6.0s"]
    p50 = [114, 228, 342]
    p90 = [166, 332, 498]
    p99 = [284, 568, 852]
    GUARD = 420

    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=200)
    x = list(range(len(budgets)))
    w = 0.26
    series = [("p50", p50, BLUE), ("p90", p90, ORANGE), ("p99", p99, AQUA)]
    for i, (name, vals, color) in enumerate(series):
        offs = [xi + (i - 1) * (w + 0.02) for xi in x]
        bars = ax.bar(offs, vals, width=w, color=color, zorder=3, label=name)
        for rect, v in zip(bars, vals):
            exceeds = v > GUARD
            ax.text(rect.get_x() + rect.get_width() / 2, v + 14, f"{v}s",
                    ha="center", va="bottom", fontsize=8.7,
                    color=CRITICAL if exceeds else INK,
                    fontweight="bold" if exceeds else "normal")

    ax.set_xlim(-0.62, len(budgets) - 1 + 0.62)
    ax.axhline(GUARD, color=CRITICAL, linestyle="--", linewidth=1.6, zorder=4)
    ax.text(-0.55, GUARD + 20, "420s think-clock guard",
            color=CRITICAL, fontsize=9.5, fontweight="bold", ha="left")

    ax.set_ylim(0, 950)
    ax.set_ylabel("Projected full-budget spend at this percentile (s)")
    ax.set_xticks(x)
    ax.set_xticklabels(budgets, fontsize=10.5)
    ax.set_title("Searched decisions per game (p50/p90/p99, n=800 agent-games)\n"
                "vs. the agent's own think-clock guard",
                fontsize=12, fontweight="bold", color=INK, pad=14)
    style_axes(ax)
    ax.legend(loc="upper left", frameon=False, fontsize=10, ncol=3)
    fig.tight_layout()
    fig.savefig(OUT / "budget_ceiling.png")
    plt.close(fig)


if __name__ == "__main__":
    chart_wallclock_confound()
    chart_budget_ceiling()
    print("wrote:", *sorted(p.name for p in OUT.glob("*.png")))
