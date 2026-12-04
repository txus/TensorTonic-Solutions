#include <cuda_runtime.h>

constexpr int BLOCK_SIZE = 256;

__global__ void sum_kernel(const float* input, float* result, int N) {
    __shared__ float shm[BLOCK_SIZE];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;

    if (gid < N) {
        shm[tid] = input[gid];
    } else {
        shm[tid] = 0.0;
    }
    __syncthreads();

    for (int s = BLOCK_SIZE/2; s >= 1; s /= 2) {
        if (tid < s) {
            shm[tid] += shm[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(result, shm[0]);
    }
}

extern "C" void solve(const float* input, float* result, int N) {
    int threads = BLOCK_SIZE;
    int blocks = (N + threads - 1) / threads;
    cudaMemset(result, 0, sizeof(float));
    sum_kernel<<<blocks, threads>>>(input, result, N);
    cudaDeviceSynchronize();
}
