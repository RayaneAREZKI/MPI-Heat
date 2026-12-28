#include <stdio.h>
#include <string.h>
#include <time.h>

#define N 512
#define STEPS 1000
#define r 0.2  // Coefficient_diffusion

double current[N][N];
double next[N][N];
double temp[N][N]; 


int main(void){

    current[N / 2][N / 2] = 100.0;

    printf("Initial temperature: %.2f C\n", current[N / 2][N / 2]);


    FILE *history = fopen("serial_history.csv", "w");

    if (history == NULL) {
        printf("Error creating history CSV\n");
        return 1;
    }

    fprintf(history, "step,center_temperature\n");
    
    clock_t start = clock();

    for (int step = 0; step < STEPS; step++) {
    for (int i = 1; i < N - 1; i++) {

        for (int j = 1; j < N - 1; j++) {

        next[i][j] = current[i][j] + r * ( (current[i - 1][j] + current[i + 1][j] + current[i][j-1] + current[i][j+1]) - (4*current[i][j]));

        }
    }

    //swap the current and next matrix 
    memcpy(temp, current, sizeof(current));
    memcpy(current, next, sizeof(current));
    memcpy(next, temp, sizeof(current));

    if (step % 100 == 0) {
        printf("Step %d : Center temperature: %.4f C\n", step, current[N / 2][N / 2]);
        fprintf(history, "%d,%.8f\n",step, current[N / 2][N / 2]);
    }
}   
    fclose(history); 

    //evaluate the coherence of temperature propagation 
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
    printf("Maximum temperature: %.6f C\n", max_temp);
    printf("Minimum temperature: %.6f C\n", min_temp);

    //evaluate execution time 
    clock_t end = clock();
    double execution_time = (double)(end - start) / CLOCKS_PER_SEC;
    printf("Execution time: %.4f seconds\n", execution_time);

    
    //file about heatmap
    FILE *heatmap = fopen("serial_heatmap.csv", "w");
    if (heatmap == NULL) {
        printf("Error creating heatmap CSV\n");
        return 1;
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

    //file about stats
    FILE *stats = fopen("serial_stats.csv", "w");

    if (stats == NULL) {
        printf("Error creating stats CSV\n");
        return 1;
    }

    fprintf(stats, "metric,value\n");
    fprintf(stats, "grid_size,%d\n", N);
    fprintf(stats, "steps,%d\n", STEPS);
    fprintf(stats, "minimum_temperature,%.8f\n", min_temp);
    fprintf(stats, "maximum_temperature,%.8f\n", max_temp);
    fprintf(stats, "execution_time,%.8f\n", execution_time);

    fclose(stats);
    

    return 0;
}
