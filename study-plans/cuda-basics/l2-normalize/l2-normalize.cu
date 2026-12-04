#include <cuda_runtime.h>
#include <math.h>

constexpr int BLOCK_SIZE = 256;

__global__ void reduce_sq_sum(const float* input, float* sumv, int N) {
    __shared__ float shm[BLOCK_SIZE];
    int tid = threadIdx.x;

    float sum = 0.0;
    for (int s = tid; s < N; s += BLOCK_SIZE) {
        sum += powf(input[s], 2);
    }

    shm[tid] = sum;
    __syncthreads();

    for (int s = BLOCK_SIZE/2; s >= 1; s /= 2) {
        if (tid < s) { shm[tid] += shm[tid + s]; }
        __syncthreads();
    }

    if (tid == 0) {
        sumv[0] = rsqrtf(shm[0]);
    }
}

__global__ void divide_by_sqrt(const float* input, float* output, const float* sumv, int N) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < N) {
        output[gid] = input[gid] * sumv[0];
    }
}

extern "C" void solve(const float* input, float* output, int N) {
    float* d_sum;
    cudaMalloc(&d_sum, sizeof(float));
    cudaMemset(d_sum, 0, sizeof(float));

    reduce_sq_sum<<<1, BLOCK_SIZE>>>(input, d_sum, N);

    int threads = BLOCK_SIZE;
    int blocks = (N + threads - 1) / threads;
    divide_by_sqrt<<<blocks, threads>>>(input, output, d_sum, N);

    cudaDeviceSynchronize();
    cudaFree(d_sum);
}
