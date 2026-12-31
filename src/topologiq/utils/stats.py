"""Utilities to assist calculation of MGRAPH, BGRAPH manager, and BGRAPH stats.

Usage:
    Call any function/class from a separate script.

"""

####################
# PLOTTER #
####################
from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

Entry = dict[str, str | int | float | bool]
Stats = dict[str, Entry]

# clifford_t -> style
RANGE_COLORS = {False: "tab:blue", True: "tab:cyan"}
LINE_STYLES = {
    False: dict(color="tab:red", marker="s", linestyle="-", markersize=7),
    True: dict(
        color="tab:orange",
        marker="o",
        linestyle="--",
        markersize=10,
        markerfacecolor="none",
        markeredgewidth=2,
    ),
}
SERIES_LABELS = {False: "Clifford", True: "Clifford + T"}


def _mode(values: list[int]) -> int:
    """Most common value; ties broken by the smallest value."""
    counts = Counter(values)
    top = max(counts.values())
    return min(v for v, c in counts.items() if c == top)


def plot_counts(
    stats: Stats,
    title: str = "Resource Estimation by Logical Qubits",
    include_failed: bool = False,
) -> None:
    """Plot resource estimates grouped by logical qubit count.

    For each logical-qubit count and each circuit flavour (clifford_t False/True):
      - ranges (left axis): low-mode-high of ``num_patch_total`` across entries,
        drawn like a candlestick: a vertical stem from low to high with flat caps,
        and a bold horizontal marker at the mode
      - lines (right axis): mean of ``qubits_physical`` across entries in the group

    Entries with ``success=False`` are skipped unless ``include_failed=True``.
    The left axis ticks at perfect squares, labelled with the chip side length.
    """
    # groups[logical_qubits][clifford_t] -> list of entries
    groups: dict[int, dict[bool, list[Entry]]] = defaultdict(lambda: defaultdict(list))
    for entry in stats.values():
        if not include_failed and not entry.get("success", True):
            continue
        groups[int(entry["qubits_logical"])][bool(entry["clifford_t"])].append(entry)

    logical_qubits = sorted(groups)
    if not logical_qubits:
        raise ValueError("no entries to plot")

    _, ax1 = plt.subplots()
    ax2 = ax1.twinx()

    slot_width = 0.38
    offsets = {False: -slot_width / 2, True: slot_width / 2}
    cap = slot_width * 0.38  # half-width of the low/high caps
    stem_lw = 2.0
    mode_lw = 3.5  # bold marker at the mode

    range_handles: dict[bool, object] = {}
    max_high = 0
    for variant in (False, True):
        xs: list[float] = []
        los: list[int] = []
        modes: list[int] = []
        highs: list[int] = []
        for q in logical_qubits:
            entries = groups[q].get(variant)
            if not entries:
                continue
            patches = [int(e["num_patch_total"]) for e in entries]
            xs.append(q + offsets[variant])
            los.append(min(patches))
            modes.append(_mode(patches))
            highs.append(max(patches))
        if not xs:
            continue
        color = RANGE_COLORS[variant]

        # stems (low -> high) and flat caps
        ax1.vlines(xs, los, highs, colors=color, linewidths=stem_lw, zorder=3)
        ax1.hlines(
            los,
            [x - cap for x in xs],
            [x + cap for x in xs],
            colors=color,
            linewidths=stem_lw,
            zorder=3,
        )
        ax1.hlines(
            highs,
            [x - cap for x in xs],
            [x + cap for x in xs],
            colors=color,
            linewidths=stem_lw,
            zorder=3,
        )
        # bold marker at the mode (slightly wider than the caps)
        ax1.hlines(
            modes,
            [x - cap * 1.15 for x in xs],
            [x + cap * 1.15 for x in xs],
            colors=color,
            linewidths=mode_lw,
            zorder=4,
        )
        max_high = max(max_high, *highs)

        # legend proxy: stem with caps + a bold mode tick
        range_handles[variant] = Line2D(
            [0],
            [0],
            color=color,
            linewidth=stem_lw,
            marker="|",
            markersize=10,
            markeredgewidth=stem_lw,
            label=f"{SERIES_LABELS[variant]} (patch number, range)",
        )

    line_handles: dict[bool, object] = {}
    for variant in (False, True):
        xs: list[float] = []
        ys: list[float] = []
        for q in logical_qubits:
            entries = groups[q].get(variant)
            xs.append(float(q))
            if entries:
                ys.append(statistics.fmean(int(e["qubits_physical"]) for e in entries))
            else:
                ys.append(float("nan"))  # break the line at missing points
        if all(math.isnan(y) for y in ys):
            continue
        (line,) = ax2.plot(
            xs,
            ys,
            label=f"{SERIES_LABELS[variant]} (physical qubits, mean)",
            **LINE_STYLES[variant],
        )
        line_handles[variant] = line

    # Left axis: ticks at perfect squares, labelled with the underlying chip side length.
    # ceil() so the top tick always covers the tallest range, even for non-square values.
    max_side = math.ceil(math.sqrt(max_high)) if max_high > 0 else 1
    sides = range(1, max_side + 1)
    tick_vals = [s**2 for s in sides]
    ax1.set_yticks(tick_vals)
    ax1.set_yticklabels([f"{s}×{s}\n={v}" for s, v in zip(sides, tick_vals)])  # noqa: RUF001
    ax1.set_ylim(0, tick_vals[-1])

    # X axis: integer ticks only — logical qubit counts are whole numbers
    ax1.set_xticks(logical_qubits)
    ax1.set_xlim(min(logical_qubits) - 0.6, max(logical_qubits) + 0.6)

    ax1.set_xlabel("Logical Qubits (input)")
    ax1.set_ylabel("Logical Surface / Total Patches (output)")
    ax2.set_ylabel("Physical Qubits (estimate)")
    ax1.set_title(title)
    ax1.grid(True, axis="y")

    # One combined legend for both axes
    handles = [range_handles[v] for v in (False, True) if v in range_handles]
    handles += [line_handles[v] for v in (False, True) if v in line_handles]
    labels = [h.get_label() for h in handles]
    ax1.legend(handles, labels, loc="upper left")

    plt.tight_layout()
    plt.show()
