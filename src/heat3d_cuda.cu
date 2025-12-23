#include <stdio.h>
#include <cuda.h>

#define NX 50
#define NY 50
#define NZ 50
#define STEPS 500

#define ALPHA 0.1
#define DT 0.1

__global__ void heat_step(double *T, double *Tnew) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i > 0 && i < NX-1 && j > 0 && j < NY-1 && k > 0 && k < NZ-1) {
        int idx = i*NY*NZ + j*NZ + k;
        int xm = (i-1)*NY*NZ + j*NZ + k;
        int xp = (i+1)*NY*NZ + j*NZ + k;
        int ym = i*NY*NZ + (j-1)*NZ + k;
        int yp = i*NY*NZ + (j+1)*NZ + k;
        int zm = i*NY*NZ + j*NZ + (k-1);
        int zp = i*NY*NZ + j*NZ + (k+1);

        Tnew[idx] = T[idx] + ALPHA * DT *
            (T[xp] + T[xm] + T[yp] + T[ym] + T[zp] + T[zm] - 6*T[idx]);
    }
}

int main() {
    size_t size = NX * NY * NZ * sizeof(double);

    double *h_T = (double*)malloc(size);
    double *h_Tnew = (double*)malloc(size);

    for (int i = 0; i < NX*NY*NZ; i++)
        h_T[i] = 0.0;

    for (int i = 20; i < 30; i++)
        for (int j = 20; j < 30; j++)
            for (int k = 20; k < 30; k++)
                h_T[i*NY*NZ + j*NZ + k] = 100.0;

    double *d_T, *d_Tnew;
    cudaMalloc(&d_T, size);
    cudaMalloc(&d_Tnew, size);

    cudaMemcpy(d_T, h_T, size, cudaMemcpyHostToDevice);

    dim3 threads(8, 8, 8);
    dim3 blocks(
        (NX + threads.x - 1) / threads.x,
        (NY + threads.y - 1) / threads.y,
        (NZ + threads.z - 1) / threads.z
    );

    for (int s = 0; s < STEPS; s++) {
        heat_step<<<blocks, threads>>>(d_T, d_Tnew);
        double *tmp = d_T;
        d_T = d_Tnew;
        d_Tnew = tmp;
    }

    cudaMemcpy(h_T, d_T, size, cudaMemcpyDeviceToHost);

    printf("CUDA simulation complete\n");

    cudaFree(d_T);
    cudaFree(d_Tnew);
    free(h_T);
    free(h_Tnew);

    return 0;
}
