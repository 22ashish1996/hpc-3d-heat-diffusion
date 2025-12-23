#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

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

int main(int argc, char *argv[]) {

    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int local_nx = NX / size;
    int start_x = rank * local_nx;

    double ***T = alloc3D(local_nx + 2, NY, NZ);
    double ***Tnew = alloc3D(local_nx + 2, NY, NZ);

    // Initialize
    for (int i = 0; i < local_nx + 2; i++)
        for (int j = 0; j < NY; j++)
            for (int k = 0; k < NZ; k++)
                T[i][j][k] = 0.0;

    // Hot region
    for (int i = 1; i <= local_nx; i++) {
        int global_i = start_x + i;
        if (global_i >= 20 && global_i < 30)
            for (int j = 20; j < 30; j++)
                for (int k = 20; k < 30; k++)
                    T[i][j][k] = 100.0;
    }

    for (int step = 0; step < STEPS; step++) {

        // Exchange ghost layers
        if (rank > 0)
            MPI_Sendrecv(T[1][0], NY*NZ, MPI_DOUBLE, rank-1, 0,
                         T[0][0], NY*NZ, MPI_DOUBLE, rank-1, 0,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        if (rank < size-1)
            MPI_Sendrecv(T[local_nx][0], NY*NZ, MPI_DOUBLE, rank+1, 0,
                         T[local_nx+1][0], NY*NZ, MPI_DOUBLE, rank+1, 0,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        for (int i = 1; i <= local_nx; i++) {
            for (int j = 1; j < NY-1; j++) {
                for (int k = 1; k < NZ-1; k++) {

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

    if (rank == 0)
        printf("MPI simulation complete using %d processes\n", size);

    MPI_Finalize();
    return 0;
}


