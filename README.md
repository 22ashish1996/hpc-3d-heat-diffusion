# HPC 3D Heat Diffusion Simulation

## Description
This project implements a 3D heat diffusion solver using:
- Serial CPU
- OpenMP (shared memory)
- MPI (distributed memory)
- CUDA (GPU acceleration)

## Folder Structure
src/   - Source files  
build/ - Compiled executables  
data/  - Output results  

## How to Run

### CPU
gcc src/heat3d_cpu.c -O2 -o build/heat3d_cpu -lm
./build/heat3d_cpu

### OpenMP
gcc src/heat3d_openmp.c -O2 -fopenmp -o build/heat3d_openmp -lm
./build/heat3d_openmp

### MPI
mpicc src/heat3d_mpi.c -O2 -o build/heat3d_mpi -lm
mpirun --oversubscribe -np 4 build/heat3d_mpi

### CUDA
nvcc src/heat3d_cuda.cu -O2 -o build/heat3d_cuda
./build/heat3d_cuda
