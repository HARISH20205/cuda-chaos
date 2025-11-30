#include <stdio.h>

__global__ void prefixSum(int *input, int *output, int n)
{
    extern __shared__ int temp[];
    int thid = threadIdx.x;
    int offset = 1;

    temp[2 * thid] = (2 * thid < n) ? input[2 * thid] : 0;
    temp[2 * thid + 1] = (2 * thid + 1 < n) ? input[2 * thid + 1] : 0;

    for (int d = n >> 1; d > 0; d >>= 1)
    {
        __syncthreads();
        if (thid < d)
        {
            int ai = offset * (2 * thid + 1) - 1;
            int bi = offset * (2 * thid + 2) - 1;
            temp[bi] += temp[ai];
        }
        offset *= 2;
    }

    if (thid == 0)
    {
        temp[n - 1] = 0;
    }

    for (int d = 1; d < n; d *= 2)
    {
        offset >>= 1;
        __syncthreads();
        if (thid < d)
        {
            int ai = offset * (2 * thid + 1) - 1;
            int bi = offset * (2 * thid + 2) - 1;
            int t = temp[ai];
            temp[ai] = temp[bi];
            temp[bi] += t;
        }
    }
    __syncthreads();
    if (2 * thid < n)
        output[2 * thid] = temp[2 * thid];
    if (2 * thid + 1 < n)
        output[2 * thid + 1] = temp[2 * thid + 1];
}

int main()
{

    int n = 2000;
    int nextPowerOf2 = 1;
    while (nextPowerOf2 < n)
        nextPowerOf2 <<= 1;

    int threads = nextPowerOf2 / 2;
    if (threads > 1024)
    {
        printf("Error: Array size too large for single-block prefix sum.\n");
        printf("Maximum supported size is 1024 elements.\n");
        printf("Requested size: %d (requires %d threads)\n", nextPowerOf2, threads);
        // return 1;
    }

    int *h_input = new int[nextPowerOf2];
    int *h_output = new int[nextPowerOf2];

    for (int i = 0; i < n; i++)
    {
        h_input[i] = 1;
    }
    for (int i = n; i < nextPowerOf2; i++)
    {
        h_input[i] = 0;
    }

    int *d_input, *d_output;
    cudaMalloc(&d_input, nextPowerOf2 * sizeof(int));
    cudaMalloc(&d_output, nextPowerOf2 * sizeof(int));

    cudaMemcpy(d_input, h_input, nextPowerOf2 * sizeof(int), cudaMemcpyHostToDevice);

    int sharedMemSize = nextPowerOf2 * sizeof(int);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        printf("CUDA error before kernel: %s\n", cudaGetErrorString(err));
        return 1;
    }

    prefixSum<<<1, threads, sharedMemSize>>>(d_input, d_output, nextPowerOf2);

    err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        printf("CUDA kernel launch error: %s\n", cudaGetErrorString(err));
        return 1;
    }

    cudaDeviceSynchronize();
    err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        printf("CUDA kernel execution error: %s\n", cudaGetErrorString(err));
        return 1;
    }

    cudaMemcpy(h_output, d_output, nextPowerOf2 * sizeof(int), cudaMemcpyDeviceToHost);

    printf("input:  ");
    for (int i = 0; i < n; i++)
        printf("%d ", h_input[i]);
    printf("\noutput: ");
    for (int i = 0; i < n; i++)
        printf("%d ", h_output[i]);
    printf("\n");

    delete[] h_input;
    delete[] h_output;
    cudaFree(d_input);
    cudaFree(d_output);

    return 0;
}