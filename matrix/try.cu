#include <stdio.h>
#include <cuda_runtime.h>

#define TILE 16

__global__ void mat_mul(int *A, int *B, int *C, int N)
{
    __shared__ float tA[TILE][TILE];
    __shared__ float tB[TILE][TILE];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int r = blockIdx.x * TILE + tx;
    int c = blockIdx.y * TILE + ty;

    float sum = 0.0f;
    int nt = (N + TILE - 1) / TILE;
    for (int t = 0; t < nt; t++)
    {
        int ar = r;
        int ac = t * TILE + tx;

        if (ar < N && ac < N)
        {
            tA[ty][tx] = A[ar * N + ac];
        }
        else
        {
            tA[ty][tx] = 0.0f;
        }

        int br = t * TILE + tx;
        int bc = c;

        if (br < N && bc < N)
        {
            tB[ty][tx] = B[br * N + bc];
        }

        __syncthreads();

        for (int k = 0; k < TILE; k++)
        {
            sum += tA[ty][k] * tB[k][tx];
        }

        __syncthreads();
    }

    if (r < N && c < N)
    {
        C[r * N + c] = sum;
    }
}   