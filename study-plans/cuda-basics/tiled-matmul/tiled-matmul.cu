#include <cuda_runtime.h>

#define TILE_DIM 16

__global__ void tiled_matmul_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ float shmA[TILE_DIM][TILE_DIM+1];
    __shared__ float shmB[TILE_DIM][TILE_DIM+1];

    int ty = threadIdx.y;
    int tx = threadIdx.x;

    int row = blockIdx.y * blockDim.y + ty;
    int col = blockIdx.x * blockDim.x + tx;

    int tiles = (K + TILE_DIM-1) / TILE_DIM;

    float score = 0.0;

    for (int t = 0; t < tiles; ++t) {
        int aCol = t * TILE_DIM + tx;
        int bRow = t * TILE_DIM + ty;
        
        if (row < M && aCol < K) {
            shmA[ty][tx] = A[row * K + aCol];
        } else {
            shmA[ty][tx] = 0.0;
        }
        
        if (bRow < K && col < N) {
            shmB[ty][tx] = B[bRow * N + col];
        } else {
            shmB[ty][tx] = 0.0;
        }
        __syncthreads();

        for (int k = 0; k < TILE_DIM; ++k) {
            score += shmA[ty][k] * shmB[k][tx];
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = score;
    }
}

extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 threads(TILE_DIM, TILE_DIM);
    dim3 blocks((N + TILE_DIM - 1) / TILE_DIM, (M + TILE_DIM - 1) / TILE_DIM);
    tiled_matmul_kernel<<<blocks, threads>>>(A, B, C, M, N, K);
    cudaDeviceSynchronize();
}