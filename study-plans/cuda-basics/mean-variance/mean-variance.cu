#include <cuda_runtime.h>

constexpr int BLOCK_SIZE = 256;

__global__ void mean_variance_kernel(const float* input, float* mean_out, float* var_out, int N) {
    __shared__ float shm_sum[BLOCK_SIZE];
    __shared__ float shm_sum_of_sqs[BLOCK_SIZE];

    int tid = threadIdx.x;
    int blockOffset = blockIdx.x * blockDim.x;
    int gid = blockOffset + tid;

    if (gid < N) {
        float in = input[gid];
        shm_sum[tid] = in;
        shm_sum_of_sqs[tid] = powf(in, 2);
    } else {
        shm_sum[tid] = 0.0;
        shm_sum_of_sqs[tid] = 0.0;
    }
    __syncthreads();

    for (int s = BLOCK_SIZE/2; s >= 1; s /= 2) {
        if (tid < s) {
            shm_sum[tid] += shm_sum[tid + s];
            shm_sum_of_sqs[tid] += shm_sum_of_sqs[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(mean_out, shm_sum[0]);
        atomicAdd(var_out, shm_sum_of_sqs[0]);
    }
}

__global__ void finalize_kernel(float* mean_out, float* var_out, int N) {
    float mean = mean_out[0] / N;
    mean_out[0] = mean;
    var_out[0] = (var_out[0] / N) - powf(mean, 2);
}

extern "C" void solve(const float* input, float* mean_out, float* var_out, int N) {
    int threads = BLOCK_SIZE;
    int blocks = (N + threads - 1) / threads;
    cudaMemset(mean_out, 0, sizeof(float));
    cudaMemset(var_out, 0, sizeof(float));
    mean_variance_kernel<<<blocks, threads>>>(input, mean_out, var_out, N);
    finalize_kernel<<<1, 1>>>(mean_out, var_out, N);
    cudaDeviceSynchronize();
}
