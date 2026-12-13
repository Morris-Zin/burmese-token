"""The two figures in the README."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

COLORS = ["#257de0", "#f47230", "#00b894"]
INK, MUTED = "#333333", "#777777"


def _clean(ax: plt.Axes) -> None:
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK)


def premium_bars(table: pd.DataFrame, path: Path) -> None:
    """Grouped bars: one group per tokenizer, one bar per corpus."""
    corpora = list(dict.fromkeys(table["corpus"]))
    units = list(dict.fromkeys(table.index))[::-1]
    height = 0.8 / len(corpora)
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for i, corpus in enumerate(corpora):
        rows = table[table["corpus"] == corpus]
        values = [rows.loc[u, "premium"] for u in units]
        ys = [y + (len(corpora) - 1 - 2 * i) * height / 2 for y in range(len(units))]
        ax.barh(ys, values, height=height - 0.04, color=COLORS[i], label=corpus)
        for y, v in zip(ys, values):
            ax.text(v + 0.08, y, f"{v:.1f}x", va="center", fontsize=8, color=INK)
    ax.axvline(1, color=MUTED, linewidth=1)
    ax.set_yticks(range(len(units)), units)
    ax.set_xlabel("Burmese size relative to the same English text (English = 1x)")
    ax.set_title("How much bigger is Burmese than English?", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _clean(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def share_curve(sweep: pd.DataFrame, path: Path) -> None:
    """Premium of a trained tokenizer against the Burmese share of its training text."""
    fig, ax = plt.subplots(figsize=(7, 3.8))
    x = sweep["burmese_sentence_share"] * 100
    ax.fill_between(x, sweep["min"], sweep["max"], color=COLORS[0], alpha=0.2, linewidth=0)
    ax.plot(x, sweep["premium"], color=COLORS[0], linewidth=2, marker="o", markersize=5)
    low, high = sweep["premium"].idxmin(), sweep["premium"].idxmax()
    for i, dy in [(high, 9), (low, -15)]:
        ax.annotate(f"{sweep['premium'][i]:.1f}x", (x[i], sweep["premium"][i]),
                    textcoords="offset points", xytext=(0, dy), ha="center", fontsize=9, color=INK)
    ax.axhline(1, color=MUTED, linewidth=1, linestyle="--")
    ax.set_ylim(bottom=0.7)
    ax.text(x.min(), 1.04, "parity with English", fontsize=8, color=MUTED)
    ax.set_xscale("log")
    ax.set_xticks([0.1, 0.3, 1, 3, 10, 50], ["0.1%", "0.3%", "1%", "3%", "10%", "50%"])
    ax.set_xlabel("Share of Burmese sentences in the tokenizer's training text")
    ax.set_ylabel("Burmese token premium")
    ax.set_title("The less Burmese a tokenizer sees, the more Burmese costs", loc="left",
                 fontsize=11, color=INK)
    _clean(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def extension_tradeoff(rows: pd.DataFrame, path: Path) -> None:
    """Premium against bits per character, one panel per tokenizer."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, label in zip(axes, ["32k", "Tekken"]):
        data = rows.dropna(subset=[f"{label} premium"])
        x, y = data[f"{label} premium"], data[f"{label} bits/char"]
        for (method, xi, yi) in zip(data["method"], x, y):
            color = COLORS[1] if method == "Original" else COLORS[2] if "syllables" in method else COLORS[0]
            ax.scatter(xi, yi, color=color, s=40, zorder=3)
            offset, align = ((-6, 9), "left") if "4,096" in method else ((7, -12), "left") \
                if "syllables" in method else ((-7, -3), "right") if "BPE" in method else ((6, 4), "left")
            ax.annotate(method.replace("+ ", ""), (xi, yi), textcoords="offset points", xytext=offset,
                        ha=align, fontsize=7.5, color=INK)
        ax.set_title(f"Mistral {label}", loc="left", fontsize=10, color=INK)
        ax.set_xlabel("Burmese token premium (lower is cheaper)")
        ax.set_xlim(left=0 if x.max() > 4 else 0.6, right=x.max() * 1.35)
        ax.set_ylim(bottom=2.6)
        _clean(ax)
    axes[0].set_ylabel("Bits per character (lower is better)")
    fig.suptitle("Adding Burmese tokens cuts tokens without making text harder to predict",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
