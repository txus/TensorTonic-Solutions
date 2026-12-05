#include <cuda_runtime.h>
#include <math.h>

constexpr int BLOCK_SIZE = 256;

__global__ void cosine_partials_kernel(const float* A, const float* B, float* scratch, int N) {
    __shared__ float shmDot[BLOCK_SIZE];
    __shared__ float shmAL2[BLOCK_SIZE];
    __shared__ float shmBL2[BLOCK_SIZE];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;

    if (gid < N) {
        float a = A[gid];
        float b = B[gid];
        shmDot[tid] = a * b;
        shmAL2[tid] = powf(a, 2);
        shmBL2[tid] = powf(b, 2);
    } else {
        shmDot[tid] = 0.0;
        shmAL2[tid] = 0.0;
        shmBL2[tid] = 0.0;
    }
    __syncthreads();

    for (int s = BLOCK_SIZE/2; s >= 1; s /= 2) {
        if (tid < s) {
            shmDot[tid] += shmDot[tid + s];
            shmAL2[tid] += shmAL2[tid + s];
            shmBL2[tid] += shmBL2[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(&scratch[0], shmDot[0]);
        atomicAdd(&scratch[1], shmAL2[0]);
        atomicAdd(&scratch[2], shmBL2[0]);
    }
}

__global__ void cosine_finalize_kernel(const float* scratch, float* result) {
    result[0] = scratch[0] / (sqrtf(scratch[1]) * sqrtf(scratch[2]));
}

extern "C" void solve(const float* A, const float* B, float* result, int N) {
    float* scratch;
    cudaMalloc(&scratch, 3 * sizeof(float));
    cudaMemset(scratch, 0, 3 * sizeof(float));

    int threads = BLOCK_SIZE;
    int blocks = (N + threads - 1) / threads;
    if (blocks > 1024) blocks = 1024;

    cosine_partials_kernel<<<blocks, threads>>>(A, B, scratch, N);
    cosine_finalize_kernel<<<1, 1>>>(scratch, result);

    cudaDeviceSynchronize();
    cudaFree(scratch);
}