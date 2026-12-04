#include <cuda_runtime.h>
#include <math.h>

constexpr int BLOCK_SIZE = 256;

__global__ void array_abs_sum(const float* input, float* output, int N) {
    __shared__ float shm[BLOCK_SIZE];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;

    if (gid < N) {
        shm[tid] = fabsf(input[gid]);
    } else {
        shm[tid] = 0.0;
    }
    __syncthreads();

    for (int s = BLOCK_SIZE/2; s >= 1; s /= 2) {
        if (tid < s) { shm[tid] += shm[tid + s]; }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(output, shm[0]);
    }
}

__global__ void l1_normalize_kernel(const float* input, float* output, float* sum, int N) {
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;

    if (gid < N) {
        output[gid] = input[gid] / sum[0];
    }
}

extern "C" void solve(const float* input, float* output, int N) {
    int threads = BLOCK_SIZE;
    int blocks = (N + threads - 1) / threads;
    float *sum;
    cudaMalloc((void**)&sum, sizeof(float));
    cudaMemset(sum, 0, sizeof(float));
    array_abs_sum<<<blocks, threads>>>(input, sum, N);
    l1_normalize_kernel<<<blocks, threads>>>(input, output, sum, N);
    cudaDeviceSynchronize();
}
