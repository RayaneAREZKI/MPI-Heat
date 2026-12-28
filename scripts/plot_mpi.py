
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# -----------------------------------------
# Project paths
# -----------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "results" / "mpi"
SERIAL_DIR = PROJECT_DIR / "results" / "serial"

SERIAL_STATS_FILE = SERIAL_DIR / "serial_stats.csv"

PROCESSES = [2, 4, 8]


# -----------------------------------------
# Load simulation data
# -----------------------------------------

def load_data(processes):

    heatmap_file = RESULTS_DIR / f"mpi_heatmap_np{processes}.csv"
    history_file = RESULTS_DIR / f"mpi_history_np{processes}.csv"
    stats_file = RESULTS_DIR / f"mpi_stats_np{processes}.csv"

    heatmap = np.loadtxt(heatmap_file, delimiter=",")

    history = pd.read_csv(history_file)

    stats_df = pd.read_csv(stats_file)

    stats = dict(zip(stats_df["metric"], stats_df["value"]))

    return heatmap, history, stats


# -----------------------------------------
# MPI simulation dashboard
# -----------------------------------------

def plot_mpi():

    # Load data for each MPI configuration

    data = {}

    for processes in PROCESSES:
        data[processes] = load_data(processes)

    # Extract reference data (4 processes)

    heatmap, history, stats = data[4]

    grid_size = int(float(stats["grid_size"]))
    steps = int(float(stats["steps"]))

    min_temp = float(stats["minimum_temperature"])
    max_temp = float(stats["maximum_temperature"])

    # Load sequential execution time

    serial_stats_df = pd.read_csv(SERIAL_STATS_FILE)

    serial_stats = dict(zip(
        serial_stats_df["metric"],
        serial_stats_df["value"]
    ))

    serial_time = float(serial_stats["execution_time"])

    # Extract execution times

    execution_times = []

    for processes in PROCESSES:

        _, _, stats = data[processes]

        execution_times.append(
            float(stats["execution_time"])
        )

    # Calculate MPI speedup and parallel efficiency

    speedups = [
        serial_time / execution_time
        for execution_time in execution_times
    ]

    efficiencies = [
        speedup / processes * 100
        for speedup, processes in zip(speedups, PROCESSES)
    ]

    # Create figure

    fig, axes = plt.subplots(
        3, 2,
        figsize=(16, 16)
    )

    fig.suptitle(
        "MPI-Heat | Parallel MPI Simulation",
        fontsize=20,
        fontweight="bold",
        y=0.98
    )

    # -----------------------------------------
    # 1. Full temperature heatmap
    # -----------------------------------------

    ax1 = axes[0, 0]

    image1 = ax1.imshow(
        heatmap,
        cmap="inferno",
        origin="lower",
        interpolation="nearest"
    )

    zoom = 2.5
    ny, nx = heatmap.shape
    y_max, x_max = divmod(int(heatmap.argmax()), nx)

    demi_largeur = nx / (2 * zoom)
    demi_hauteur = ny / (2 * zoom)

    # Empêche la fenêtre de sortir de l'image

    cx = min(max(x_max, demi_largeur - 0.5), nx - 0.5 - demi_largeur)
    cy = min(max(y_max, demi_hauteur - 0.5), ny - 0.5 - demi_hauteur)

    ax1.set_xlim(cx - demi_largeur, cx + demi_largeur)
    ax1.set_ylim(cy - demi_hauteur, cy + demi_hauteur)

    ax1.set_title("Temperature Heatmap (4 processes)")
    ax1.set_xlabel("X position")
    ax1.set_ylabel("Y position")

    colorbar1 = fig.colorbar(image1, ax=ax1, pad=0.03)
    colorbar1.set_label("Temperature (°C)")

    # -----------------------------------------
    # 2. Zoomed temperature heatmap
    # -----------------------------------------

    ax2 = axes[0, 1]

    center_y, center_x = np.array(heatmap.shape) // 2

    zoom = 60

    zoomed_heatmap = heatmap[
        center_y - zoom:center_y + zoom,
        center_x - zoom:center_x + zoom
    ]

    image2 = ax2.imshow(
        zoomed_heatmap,
        cmap="inferno",
        origin="lower",
        interpolation="nearest"
    )

    ax2.set_title("Central Region (120 x 120)")
    ax2.set_xlabel("X position")
    ax2.set_ylabel("Y position")

    colorbar2 = fig.colorbar(image2, ax=ax2, pad=0.03)
    colorbar2.set_label("Temperature (°C)")

    # -----------------------------------------
    # 3. Center temperature evolution
    # -----------------------------------------

    ax3 = axes[1, 0]

    for processes in PROCESSES:

        _, history, _ = data[processes]

        ax3.plot(
            history["step"],
            history["center_temperature"],
            marker="o",
            linewidth=2,
            label=f"{processes} processes"
        )

    ax3.set_title("Center Temperature Evolution")
    ax3.set_xlabel("Simulation Steps")
    ax3.set_ylabel("Temperature (°C)")

    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # -----------------------------------------
    # 4. Execution time comparison
    # -----------------------------------------

    ax4 = axes[1, 1]

    bars = ax4.bar(
        [str(p) for p in PROCESSES],
        execution_times,
        edgecolor="black"
    )

    ax4.set_title("MPI Execution Time Comparison")
    ax4.set_xlabel("Number of Processes")
    ax4.set_ylabel("Execution Time (seconds)")

    ax4.grid(True, axis="y", alpha=0.3)

    for bar, time in zip(bars, execution_times):

        ax4.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{time:.4f}s",
            ha="center",
            va="bottom",
            fontsize=10
        )

    # -----------------------------------------
    # 5. MPI Speedup
    # -----------------------------------------

    ax5 = axes[2, 0]

    bars = ax5.bar(
        [str(p) for p in PROCESSES],
        speedups,
        edgecolor="black"
    )

    ax5.plot(
        [str(p) for p in PROCESSES],
        PROCESSES,
        linestyle="--",
        marker="o",
        label="Ideal speedup"
    )

    ax5.set_title("MPI Speedup")
    ax5.set_xlabel("Number of Processes")
    ax5.set_ylabel("Speedup (x)")

    ax5.legend()
    ax5.grid(True, axis="y", alpha=0.3)

    for bar, speedup in zip(bars, speedups):

        ax5.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{speedup:.2f}x",
            ha="center",
            va="bottom",
            fontsize=10
        )

    # -----------------------------------------
    # 6. Parallel Efficiency
    # -----------------------------------------

    ax6 = axes[2, 1]

    bars = ax6.bar(
        [str(p) for p in PROCESSES],
        efficiencies,
        edgecolor="black"
    )

    ax6.axhline(
        y=100,
        linestyle="--",
        label="Ideal efficiency (100%)"
    )

    ax6.set_title("Parallel Efficiency")
    ax6.set_xlabel("Number of Processes")
    ax6.set_ylabel("Efficiency (%)")

    ax6.legend()
    ax6.grid(True, axis="y", alpha=0.3)

    for bar, efficiency in zip(bars, efficiencies):

        ax6.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{efficiency:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10
        )

    # -----------------------------------------
    # Simulation statistics
    # -----------------------------------------

    statistics_text = (
        f"Grid size: {grid_size} x {grid_size}     "
        f"Iterations: {steps}     "
        f"Sequential time: {serial_time:.4f} s\n"
        f"MPI times (2 / 4 / 8): "
        f"{' / '.join(f'{t:.4f}s' for t in execution_times)}     "
        f"Speedup: {' / '.join(f'{s:.2f}x' for s in speedups)}\n"
        f"Efficiency: {' / '.join(f'{e:.1f}%' for e in efficiencies)}     "
        f"Temperature range: {min_temp:.6f} - {max_temp:.6f} °C"
    )

    fig.text(
        0.5,
        0.025,
        statistics_text,
        ha="center",
        va="center",
        fontsize=10,
        family="monospace",
        bbox=dict(
            boxstyle="round,pad=0.7",
            facecolor="whitesmoke",
            alpha=0.9
        )
    )

    # -----------------------------------------
    # Layout and export
    # -----------------------------------------

    plt.tight_layout(
        rect=[0.04, 0.09, 0.96, 0.95],
        h_pad=3.5,
        w_pad=2.5
    )

    output_file = RESULTS_DIR / "mpi_visualization.png"

    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    print("MPI visualization generated successfully.")
    print(f"Saved to: {output_file}")

    print("\n--- MPI Performance Results ---")
    print(f"Sequential execution time: {serial_time:.6f} seconds")

    for processes, time, speedup, efficiency in zip(
        PROCESSES,
        execution_times,
        speedups,
        efficiencies
    ):

        print(f"\nProcesses: {processes}")
        print(f"Execution time: {time:.6f} seconds")
        print(f"Speedup: {speedup:.2f}x")
        print(f"Parallel efficiency: {efficiency:.2f}%")

    plt.show()

if __name__ == "__main__":
    plot_mpi()
