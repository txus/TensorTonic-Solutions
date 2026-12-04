#include <cuda_runtime.h>
#include <math.h>
#include <float.h>

constexpr int BLOCK_SIZE = 256;

__global__ void cross_entropy_row_kernel(const float* logits, const int* target, float* loss, int B, int C) {
    __shared__ float shm_max[BLOCK_SIZE];
    __shared__ float shm_expsum[BLOCK_SIZE];
    __shared__ float shm_loss[BLOCK_SIZE];
    
    int batchOff = blockIdx.x * C;
    int tid = threadIdx.x;

    // calculate max
    float max = -FLT_MAX;

    for (int t = tid; t < C; t += BLOCK_SIZE) {
        max = fmaxf(logits[batchOff + t], max);
    }

    if (tid < C) {
        shm_max[tid] = max;
    } else {
        shm_max[tid] = -FLT_MAX;
    }
    __syncthreads();

    for (int s = BLOCK_SIZE/2; s >= 1; s /= 2) {
        if (tid < s) { shm_max[tid] = fmaxf(shm_max[tid], shm_max[tid + s]); }
        __syncthreads();
    }
    max = shm_max[0];

    // calculate sum of exps
    float expsum = 0.0;

    for (int t = tid; t < C; t += BLOCK_SIZE) {
        expsum += expf(logits[batchOff + t] - max);
    }

    if (tid < C) {
        shm_expsum[tid] = expsum;
    } else {
        shm_expsum[tid] = 0.0;
    }
    __syncthreads();

    for (int s = BLOCK_SIZE/2; s >= 1; s /= 2) {
        if (tid < s) { shm_expsum[tid] += shm_expsum[tid + s]; }
        __syncthreads();
    }
    expsum = shm_expsum[0];

    if (tid == 0) {
        atomicAdd(loss, (logits[batchOff + target[blockIdx.x]] - max - log(expsum)) * -1/B);
    }
}

extern "C" void solve(const float* logits, const int* target, float* loss, int B, int C) {
    cudaMemset(loss, 0, sizeof(float));

    int threads = BLOCK_SIZE;
    dim3 blocks(B);
    cross_entropy_row_kernel<<<blocks, threads>>>(logits, target, loss, B, C);
    cudaDeviceSynchronize();
}