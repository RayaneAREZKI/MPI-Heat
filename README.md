# MPI-Heat

2D heat diffusion in C, with a sequential version and a parallel version using MPI.

This is a personal project I built to practice domain decomposition and communication between processes. Both versions solve the same problem, so their results can be compared cell by cell.

## Contents

- [Model and numerical method](#model-and-numerical-method)
- [MPI implementation](#mpi-implementation)
- [Project structure](#project-structure)
- [Results](#results)
- [Performance analysis](#performance-analysis)
- [Validation](#validation)
- [Build and run](#build-and-run)
- [Limitations and future work](#limitations-and-future-work)

## Model and numerical method

The program solves the 2D heat equation:

```
∂T/∂t = α (∂²T/∂x² + ∂²T/∂y²)
```

It uses an explicit finite difference scheme on a uniform grid (Δx = Δy):

```
T(i,j)^(n+1) = T(i,j)^n + r [ T(i-1,j)^n + T(i+1,j)^n + T(i,j-1)^n + T(i,j+1)^n - 4 T(i,j)^n ]

r = αΔt / Δx²
```

The scheme is stable for `0 < r ≤ 1/4`.

| Parameter | Value |
|---|---|
| Grid size | 512 × 512 |
| Time steps | 1000 |
| r | 0.2 |
| Initial condition | 100 °C in the center cell, 0 °C elsewhere |
| Boundary condition | Fixed at 0 °C |

These values are `#define` constants in the source files.

## MPI implementation

### Domain decomposition

The grid is split by rows. Each process gets `N / size` rows, and the first `N % size` processes get one more row. This way the number of processes does not have to divide 512.

### Distribution and collection

Rank 0 sets the initial condition. `MPI_Scatterv` sends each process its block of rows, and `MPI_Gatherv` collects the final grid on rank 0. The "v" versions are needed because the blocks can have different sizes.

### Ghost cells and halo exchange

To update its first and last rows, a process needs one row from each neighbor. Each local array therefore has two extra ghost rows:

```
row 0                 ghost row  <- last row of the previous process
rows 1..local_rows    rows owned by this process
row local_rows + 1    ghost row  <- first row of the next process
```

Before every time step, two `MPI_Sendrecv` calls fill these ghost rows. `MPI_Sendrecv` does the send and the receive together, which avoids a deadlock caused by the order of blocking calls. The first and last processes use `MPI_PROC_NULL` as their missing neighbor.

### Computation

Each process updates only its own rows and skips the global boundary. The two local arrays are then swapped with a pointer exchange.

Every 100 steps, `MPI_Reduce` brings the center temperature to rank 0. At the end, another `MPI_Reduce` keeps the time of the slowest process.

## Project structure

```
.
├── src/
│   ├── heat_serial.c
│   └── heat_mpi.c
├── scripts/
│   ├── plot_serial.py
│   └── plot_mpi.py
├── results/
│   ├── serial/
│   │   ├── serial_heatmap.csv
│   │   ├── serial_history.csv
│   │   ├── serial_stats.csv
│   │   └── serial_visualization.png
│   └── mpi/
│       ├── mpi_heatmap_np{2,4,8}.csv
│       ├── mpi_history_np{2,4,8}.csv
│       ├── mpi_stats_np{2,4,8}.csv
│       └── mpi_visualization.png
└── README.md
```

## Results

### Sequential simulation

![Sequential simulation dashboard](results/serial/serial_visualization.png)

The dashboard shows the final temperature heatmap, the central 120 × 120 region, the center temperature over time and the final temperature distribution (log scale).

### MPI simulation

![MPI simulation dashboard](results/mpi/mpi_visualization.png)

The heatmaps come from the 4-process run. The other plots show the center temperature for 2, 4 and 8 processes, the execution times, the speedup and the parallel efficiency. Please read the speedup and efficiency plots together with the limits described below.

## Performance analysis

Recorded times, from the `*_stats.csv` files:

| Version | Processes | Time (s) | Speedup | Efficiency |
|---|---|---|---|---|
| Sequential | 1 | 1.9570 | — | — |
| MPI | 2 | 0.8427 | 2.32 | 116.1 % |
| MPI | 4 | 0.6349 | 3.08 | 77.1 % |
| MPI | 8 | 0.5269 | 3.71 | 46.4 % |

```
Speedup(p)    = T_serial / T_MPI(p)
Efficiency(p) = Speedup(p) / p × 100
```

**These speedup and efficiency values are only indicative.** The sequential version was run on Windows and the MPI version on Linux (WSL). The 116 % efficiency with 2 processes is what the formula gives with these times, but it should not be read as real superlinear speedup, because the two measurements are not equivalent:

- The operating system and the build environment are different (Windows and WSL).
- The sequential version uses `clock()`. The MPI version uses `MPI_Wtime()`.
- The sequential version copies three full grids with `memcpy` at each step. The MPI version only swaps two pointers.
- The sequential timed region includes console output and the minimum/maximum search. The MPI one includes `MPI_Reduce` calls but not that search.

The 8-process run may also have used more processes than physical cores (oversubscription), which limits what can be concluded from it. Each configuration has a single recorded time, on one computer.

Between the MPI runs themselves, the time goes down from 0.84 s to 0.53 s when going from 2 to 8 processes, which is far from ideal scaling.

## Validation

The committed results for 2, 4 and 8 processes match the sequential results:

- The final 512 × 512 grids have the same values (8 decimals).
- The center temperature history is the same.
- The maximum temperature is 0.03977382 °C and the minimum is 0 °C in all runs.

In the history files, `step` is the loop index, so the value at `step = 0` is taken after the first update.

## Build and run

Requirements: a C compiler, OpenMPI, and Python 3 with NumPy, Pandas and Matplotlib.

Run these commands from the project root.

### Sequential version

```bash
gcc src/heat_serial.c -o heat_serial
./heat_serial
mv serial_*.csv results/serial/
```

### MPI version

```bash
mpicc src/heat_mpi.c -o heat_mpi

for np in 2 4 8; do
    mpirun --oversubscribe -np $np ./heat_mpi
    for f in heatmap history stats; do
        mv mpi_$f.csv results/mpi/mpi_${f}_np$np.csv
    done
done
```

The programs write their CSV files in the current directory, so the files have to be moved before the next run. `--oversubscribe` is only needed when there are fewer cores than processes.

Running these commands replaces the committed results.

### Plots

```bash
python3 scripts/plot_serial.py
python3 scripts/plot_mpi.py
```

## Technologies

C, MPI (OpenMPI), Python, NumPy, Pandas, Matplotlib, Linux / WSL.

## Limitations and future work

Current limitations:

- 1D decomposition only (by rows).
- Every process allocates the full global array, even though only rank 0 needs it.
- Grid size and number of steps are fixed at compile time.
- Performance was not measured with a controlled benchmark protocol.

Possible next steps:

- Time exactly the same region in both versions, with the same timer, and replace `memcpy` with a pointer swap in the sequential code.
- Compile both versions with the same optimization level and repeat each run several times.
- Use non-blocking communication (`MPI_Isend` / `MPI_Irecv`) to compute interior cells while halos are exchanged.
- Try a 2D decomposition.
