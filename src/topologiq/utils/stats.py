"""Utilities to assist calculation of MGRAPH, BGRAPH manager, and BGRAPH stats.

Usage:
    Call any function/class from a separate script.

"""

####################
# PLOTTER #
####################
import math

from matplotlib import pyplot as plt


def plot_counts(
    qubit_counts: dict[int, dict[str, int]], title: str = "Resource Estimation by Logical Qubits"
) -> None:
    """Plot a dict of {qubit_n: {"patches": ..., "qubits": ...}} as bars (patches) + line (qubits) with dual y-axes."""
    logical_qubits = list(qubit_counts.keys())
    num_patches_total = [counts["patches"] for counts in qubit_counts.values()]
    physical_qubits = [counts["qubits"] for counts in qubit_counts.values()]

    _, ax1 = plt.subplots()
    ax2 = ax1.twinx()

    ax1.bar(
        logical_qubits,
        num_patches_total,
        color="tab:blue",
        alpha=0.6,
        label="total patches",
        width=0.5,
    )
    (line2,) = ax2.plot(
        logical_qubits, physical_qubits, marker="s", color="tab:red", label="physical qubits"
    )

    # Left axis: ticks at perfect squares, labelled with the underlying chip side length
    max_patches = max(num_patches_total, default=0)
    max_side = math.isqrt(max_patches)
    sides = range(1, max_side + 1)
    tick_vals = [s**2 for s in sides]

    ax1.set_yticks(tick_vals)
    ax1.set_yticklabels([f"{s}×{s}\n={v}" for s, v in zip(sides, tick_vals)])  # noqa: RUF001

    # X axis: integer ticks only — logical qubit counts are whole numbers
    ax1.set_xticks(logical_qubits)

    ax1.set_xlabel("logical qubits")
    ax1.set_ylabel("logical surface (total patches)")
    ax2.set_ylabel("physical qubits")
    ax1.set_title(title)

    ax1.legend(handles=[line2], loc="upper left")
    ax1.grid(True, axis="y")
    plt.tight_layout()
    plt.show()
