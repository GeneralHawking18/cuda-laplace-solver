# Laplace Equation Solver: Sequential C vs. CUDA

Course project for **Parallel Computing** at **Hanoi University of Science and Technology (HUST)**.

The programs solve the 2-D Laplace equation ∇²u = 0 on a rectangular grid with fixed (Dirichlet) boundary values, using iterative finite-difference relaxation. Each interior point is repeatedly replaced by the average of its four neighbours:

```
u[i][j] = 0.25 * (u[i-1][j] + u[i+1][j] + u[i][j-1] + u[i][j+1])
```

There are two implementations:

| File | Implementation |
|---|---|
| `gs_seq.c` | **Sequential Gauss–Seidel** in C. It updates the grid in place, so each update immediately uses neighbours that were already updated in the same sweep. It stops when the summed change in a sweep drops below `1e-6`, or after 100 iterations. |
| `gs_parallel.cu` | **Parallel CUDA version.** One thread handles one grid point on a 2-D grid of 32×8 thread blocks. The kernel reads from one buffer and writes to another, and the host swaps the two buffers after each sweep. This is a **Jacobi-style** update, since true Gauss–Seidel ordering is inherently sequential. The total change is accumulated with `atomicAdd`. It stops when the mean change drops below `1e-6`, or after 1000 iterations. |

Boundary conditions in both programs: top edge = 50, bottom edge = 300, left edge = 75, right edge = 100.

## Build and run

You need a Linux machine with an NVIDIA GPU and the [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads), which provides `nvcc`.

```bash
# Sequential version
gcc gs_seq.c -o gs_seq
./gs_seq

# CUDA version
nvcc gs_parallel.cu -o gs_parallel
./gs_parallel
```

Each program prints the initial grid, how many iterations it needed to converge, and the final grid.

`gs_seq.c` includes `<malloc.h>`, which exists on Linux/glibc but not on macOS.

## Notes

- The grid size is hard-coded to a small 6×5 demo grid: `m = 6; n = 5` in `gs_seq.c` and `n = 6; m = 5` in `gs_parallel.cu`. Change these values in `main()` to try larger problems.
- The repository contains no timing or speed-up measurements.

## Author

Hoang Anh Chung ([@GeneralHawking18](https://github.com/GeneralHawking18))
