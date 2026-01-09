#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

// void sum(int *a, int *b);

// void sum(int *a, int *b, int *c)
// {
//     *c = *a + *b;
//     printf("%d %d\n", *a, *b);
// }

__global__ void sumt(int *a, int *b, int *c, int n)
{

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n)
    {
        c[idx] = a[idx] + b[idx];
    }
}

int main()
{
    int n = 5;
    int size = n * sizeof(int);

    int *a = (int *)malloc(size);
    int *b = (int *)malloc(size);

    for (int i = 0; i < n; i++)
    {
        a[i] = i + 1;
        b[i] = i + 1;
    }

    int *c = (int *)malloc(size);

    int *da, *db, *dc;

    cudaMalloc((void **)&da, size);
    cudaMalloc((void **)&db, size);
    cudaMalloc((void **)&dc, size);

    cudaMemcpy(da, a, size, cudaMemcpyHostToDevice);
    cudaMemcpy(db, b, size, cudaMemcpyHostToDevice);

    int BLOCK_SIZE = 16;
    int num_blocks = (n + BLOCK_SIZE - 1) / (BLOCK_SIZE);

    dim3 block(BLOCK_SIZE);
    dim3 grid((n + BLOCK_SIZE - 1) / 16);

    sumt<<<grid, block>>>(da, db, dc, n);

    cudaMemcpy(c, dc, size, cudaMemcpyDeviceToHost);

    for (int i = 0; i < n; i++)
    {
        printf("%d\n", c[i]);
    }

    // int a = 5;
    // int *b = &a;

    // int **c = &b;
    // *b = 10;
    // printf("%d %p %d %d\n", a, b, *b, **c);
    // int x = 5;
    // int y = 5;
    // int z;
    // sum(&x, &y, &z);
    // printf("%d", z);
}