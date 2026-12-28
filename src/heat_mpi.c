
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <mpi.h>

#define N 512
#define STEPS 1000
#define r 0.2

int main(int argc, char *argv[]) {

    
    MPI_Init(&argc, &argv);

    int rank, size;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size > N) {
        if (rank == 0) {
            printf("Error: too many processes for the grid.\n");
        }
        MPI_Finalize();
        return 1;
    }

    static double current[N][N];

    memset(current, 0, sizeof(current));

    if (rank == 0) {
        current[N/2][N/2] = 100.0;
    }

    //divide the rows between processes
    int rows_per_process = N / size;
    int remainder = N % size;
    int local_rows = rows_per_process;

    if (rank < remainder) {
        local_rows++;
    }

    //prepare the distribution information on the root process
    int *sendcounts = NULL;
    int *displs = NULL;

    if (rank == 0) {

        sendcounts = malloc(size * sizeof(int));
        displs = malloc(size * sizeof(int));

        if (sendcounts == NULL || displs == NULL) {
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        int offset = 0;

        for (int i = 0; i < size; i++) {

            int rows = rows_per_process;

            if (i < remainder) {
                rows++;
            }

            sendcounts[i] = rows * N;
            displs[i] = offset;

            offset += sendcounts[i];
        }
    }

    //allocate local matrices with two ghost rows
    double *local_current = calloc((local_rows + 2) * N, sizeof(double));
    double *local_next = calloc((local_rows + 2) * N, sizeof(double));

    if (local_current == NULL || local_next == NULL) {
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    //distribute the global matrix among all processes
    MPI_Scatterv(current, sendcounts, displs, MPI_DOUBLE,local_current + N, local_rows * N, MPI_DOUBLE,0, MPI_COMM_WORLD);

    printf("Process %d received %d rows.\n", rank, local_rows);

    int global_start_row = rank * rows_per_process;

    if (rank < remainder) {
        global_start_row += rank;
    } else {
        global_start_row += remainder;
    }

    FILE *history = NULL;

    if (rank == 0) {
        history = fopen("mpi_history.csv", "w");

        if (history == NULL) {
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        fprintf(history, "step,center_temperature\n");
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();

    int prev_rank = (rank == 0) ? MPI_PROC_NULL : rank - 1;
    int next_rank = (rank == size - 1) ? MPI_PROC_NULL : rank + 1;

    for (int step = 0; step < STEPS; step++) {

        // Exchange halo rows with neighboring processes

        MPI_Sendrecv(local_current + N, N, MPI_DOUBLE,prev_rank, 0,local_current + (local_rows + 1) * N, N, MPI_DOUBLE,next_rank, 0,MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        MPI_Sendrecv(local_current + local_rows * N, N, MPI_DOUBLE,next_rank, 1,local_current, N, MPI_DOUBLE,prev_rank, 1,MPI_COMM_WORLD, MPI_STATUS_IGNORE); 

        //heat diffusion 
        for (int i = 1; i <= local_rows; i++) {

            if (rank == 0 && i == 1) {
                continue;
            }
            if (rank == size - 1 && i == local_rows) {
                continue;
            }
            for (int j = 1; j < N - 1; j++) {

                local_next[i * N + j] =local_current[i * N + j] +r * (local_current[(i - 1) * N + j] +local_current[(i + 1) * N + j] +local_current[i * N + j - 1] +local_current[i * N + j + 1] -4 * local_current[i * N + j]);
            }
        }

        //swap the local matrices
        double *temp = local_current;
        local_current = local_next;
        local_next = temp;

        //record center temperature every 100 steps

        if (step % 100 == 0) {

            double local_center = 0.0;
            double global_center = 0.0;

            int center_row = N / 2;

            if (center_row >= global_start_row &&
                center_row < global_start_row + local_rows) {

                int local_center_row = center_row - global_start_row + 1;

                local_center = local_current[local_center_row * N + N/2];
            }

            MPI_Reduce(&local_center, &global_center, 1, MPI_DOUBLE,
                       MPI_SUM, 0, MPI_COMM_WORLD);

            if (rank == 0) {
                fprintf(history, "%d,%.8f\n", step, global_center);
            }
        }
    }

    double end = MPI_Wtime();

    if (rank == 0) {
        fclose(history);
    }

    double local_time = end - start;
    double execution_time = 0.0;

    MPI_Reduce(&local_time, &execution_time, 1, MPI_DOUBLE,MPI_MAX, 0, MPI_COMM_WORLD);

    MPI_Gatherv(local_current + N, local_rows * N, MPI_DOUBLE,current, sendcounts, displs, MPI_DOUBLE,0, MPI_COMM_WORLD);

    if (rank == 0) {

        double max_temp = current[0][0];
        double min_temp = current[0][0];

        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {

                if (current[i][j] > max_temp)
                    max_temp = current[i][j];

                if (current[i][j] < min_temp)
                    min_temp = current[i][j];
            }
        }

        printf("\n--- MPI Heat Simulation ---\n");
        printf("Processes: %d\n", size);
        printf("Steps: %d\n", STEPS);
        printf("Center temperature: %.6f C\n", current[N/2][N/2]);
        printf("Maximum temperature: %.6f C\n", max_temp);
        printf("Minimum temperature: %.6f C\n", min_temp);
        printf("Execution time: %.6f seconds\n", execution_time);


        //final heatmap
        FILE *heatmap = fopen("mpi_heatmap.csv", "w");
        if (heatmap == NULL) {
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {

                fprintf(heatmap, "%.8f", current[i][j]);

                if (j < N - 1) {
                    fprintf(heatmap, ",");
                }
            }
            fprintf(heatmap, "\n");
        }
        fclose(heatmap);

        //simulation statistics
        FILE *stats = fopen("mpi_stats.csv", "w");
        if (stats == NULL) {
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        fprintf(stats, "metric,value\n");
        fprintf(stats, "grid_size,%d\n", N);
        fprintf(stats, "steps,%d\n", STEPS);
        fprintf(stats, "processes,%d\n", size);
        fprintf(stats, "minimum_temperature,%.8f\n", min_temp);
        fprintf(stats, "maximum_temperature,%.8f\n", max_temp);
        fprintf(stats, "execution_time,%.8f\n", execution_time);

        fclose(stats);

    }

    free(local_current);
    free(local_next);

    if (rank == 0) {
        free(sendcounts);
        free(displs);
    }
    MPI_Finalize();

    return 0;
}
