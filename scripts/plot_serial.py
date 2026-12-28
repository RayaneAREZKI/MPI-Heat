
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# -----------------------------------------
# Project paths
# -----------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "results" / "serial"

HEATMAP_FILE = RESULTS_DIR / "serial_heatmap.csv"
HISTORY_FILE = RESULTS_DIR / "serial_history.csv"
STATS_FILE = RESULTS_DIR / "serial_stats.csv"


# -----------------------------------------
# Load simulation data
# -----------------------------------------

def load_data():

    heatmap = np.loadtxt(HEATMAP_FILE, delimiter=",")

    history = pd.read_csv(HISTORY_FILE)

    stats_df = pd.read_csv(STATS_FILE)

    stats = dict(zip(stats_df["metric"], stats_df["value"]))

    return heatmap, history, stats


# -----------------------------------------
# Sequential simulation dashboard
# -----------------------------------------

def plot_serial():

    heatmap, history, stats = load_data()

    # Extract useful statistics
    grid_size = int(float(stats["grid_size"]))
    steps = int(float(stats["steps"]))

    min_temp = float(stats["minimum_temperature"])
    max_temp = float(stats["maximum_temperature"])
    execution_time = float(stats["execution_time"])

    # Create figure
    fig, axes = plt.subplots(
        2, 2,
        figsize=(15, 11)
    )

    fig.suptitle(
        "MPI-Heat | Sequential Simulation",
        fontsize=19,
        fontweight="bold"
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

    ax1.set_title("Temperature Heatmap")
    ax1.set_xlabel("X position")
    ax1.set_ylabel("Y position")

    colorbar1 = fig.colorbar(image1, ax=ax1)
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

    colorbar2 = fig.colorbar(image2, ax=ax2)
    colorbar2.set_label("Temperature (°C)")

    # -----------------------------------------
    # 3. Center temperature evolution
    # -----------------------------------------

    ax3 = axes[1, 0]

    ax3.plot(
        history["step"],
        history["center_temperature"],
        marker="o",
        linewidth=2
    )

    ax3.set_title("Center Temperature Evolution")
    ax3.set_xlabel("Simulation Steps")
    ax3.set_ylabel("Temperature (°C)")

    ax3.grid(True, alpha=0.3)

    # -----------------------------------------
    # 4. Final temperature distribution
    # -----------------------------------------

    ax4 = axes[1, 1]

    temperatures = heatmap.flatten()

    ax4.hist(
        temperatures,
        bins=60,
        log=True,
        edgecolor="black"
    )

    ax4.set_title("Final Temperature Distribution")
    ax4.set_xlabel("Temperature (°C)")
    ax4.set_ylabel("Number of cells (log scale)")

    ax4.grid(True, alpha=0.3)

    # -----------------------------------------
    # Simulation statistics
    # -----------------------------------------

    statistics_text = (
        f"Grid size: {grid_size} x {grid_size}\n"
        f"Iterations: {steps}\n"
        f"Minimum temperature: {min_temp:.6f} °C\n"
        f"Maximum temperature: {max_temp:.6f} °C\n"
        f"Execution time: {execution_time:.4f} seconds"
    )

    fig.text(
        0.5,
        0.015,
        statistics_text,
        ha="center",
        fontsize=11,
        family="monospace",
        bbox=dict(
            boxstyle="round,pad=0.6",
            facecolor="whitesmoke",
            alpha=0.8
        )
    )

    # -----------------------------------------
    # Layout and export
    # -----------------------------------------

    plt.tight_layout(rect=[0, 0.09, 1, 0.94])

    output_file = RESULTS_DIR / "serial_visualization.png"

    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    print("Sequential visualization generated successfully.")
    print(f"Saved to: {output_file}")

    plt.show()


# -----------------------------------------
# Main
# -----------------------------------------

if __name__ == "__main__":
    plot_serial()
