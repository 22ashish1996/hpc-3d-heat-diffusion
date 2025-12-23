#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>
 
#define NX 50
#define NY 50
#define NZ 50
#define STEPS 500

#define DX 1.0
#define DY 1.0
#define DZ 1.0
#define DT 0.1
#define ALPHA 0.1

double ***alloc3D(int x, int y, int z) {
    double ***a = malloc(x * sizeof(double **));
    for (int i = 0; i < x; i++) {
        a[i] = malloc(y * sizeof(double *));
        for (int j = 0; j < y; j++) {
            a[i][j] = malloc(z * sizeof(double));
        }
    }
    return a;
}

void free3D(double ***a, int x, int y) {
    for (int i = 0; i < x; i++) {
        for (int j = 0; j < y; j++) {
            free(a[i][j]);
        }
        free(a[i]);
    }
    free(a);
}

int main() {
    double ***T = alloc3D(NX, NY, NZ);
    double ***Tnew = alloc3D(NX, NY, NZ);

    for (int i = 0; i < NX; i++)
        for (int j = 0; j < NY; j++)
            for (int k = 0; k < NZ; k++)
                T[i][j][k] = 0.0;

    for (int i = 20; i < 30; i++)
        for (int j = 20; j < 30; j++)
            for (int k = 20; k < 30; k++)
                T[i][j][k] = 100.0;

    for (int step = 0; step < STEPS; step++) {
      #pragma omp parallel for collapse(3)
 
       for (int i = 1; i < NX - 1; i++) {
            for (int j = 1; j < NY - 1; j++) {
                for (int k = 1; k < NZ - 1; k++) {

                    double laplacian =
                        (T[i+1][j][k] - 2*T[i][j][k] + T[i-1][j][k]) +
                        (T[i][j+1][k] - 2*T[i][j][k] + T[i][j-1][k]) +
                        (T[i][j][k+1] - 2*T[i][j][k] + T[i][j][k-1]);

                    Tnew[i][j][k] = T[i][j][k] + ALPHA * DT * laplacian;
                }
            }
        }
        double ***tmp = T;
        T = Tnew;
        Tnew = tmp;
    }

    FILE *f = fopen("data/output_slice.csv", "w");
    for (int i = 0; i < NX; i++) {
        for (int j = 0; j < NY; j++) {
            fprintf(f, "%lf,", T[i][j][NZ/2]);
        }
        fprintf(f, "\n");
    }
    fclose(f);

    printf("Simulation complete\n");
    return 0;
}
