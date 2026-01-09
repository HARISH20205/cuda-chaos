#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define min(a, b) ((a) < (b) ? (a) : (b))

void matmul(int *a, int *b, int *c, int n)
{

    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < n; j++)
        {
            c[i * n + j] = 0;
            for (int k = 0; k < n; k++)
            {
                c[i * n + j] += a[i * n + k] * b[k * n + j];
            }
        }
    }
}

void tiled(int *a, int *b, int *c, int n, int t)
{
    for (int ii = 0; ii < n; ii += t)
    {
        for (int jj = 0; jj < n; jj += t)
        {
            for (int kk = 0; kk < n; kk += t)
            {
                for (int i = ii; i < min(ii + t, n); i++)
                {
                    for (int j = jj; j < min(jj + t, n); j++)
                    {
                        for (int k = kk; k < min(kk + t, n); k++)
                        {
                            c[i * n + j] += a[i * n + k] * b[k * n + j];
                        }
                    }
                }
            }
        }
    }
}

int main()
{
    int n = 4;
    int mat1[4][4] = {{1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}};
    int mat2[4][4] = {{1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}};

    int mat3[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};

    int *a = (int *)mat1;
    int *b = (int *)mat2;
    int *c = (int *)mat3;

    tiled(a, b, c, n, 2);

    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < n; j++)
        {
            printf("%d ", mat3[i][j]);
        }
        printf("\n");
    }
}
