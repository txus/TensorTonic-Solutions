#include <cuda_runtime.h>
#include <math.h>

constexpr int BLOCK_SIZE = 256;

__global__ void rms_norm_kernel(const float* input, const float* gamma, float* output, int M, int N, float eps) {
    __shared__ float shm[BLOCK_SIZE];
    int rowOffset = blockIdx.x * N;
    int tid = threadIdx.x;

    float sum = 0.0;
    for (int n = tid; n < N; n += BLOCK_SIZE) {
        sum += powf(input[rowOffset + n], 2) + eps;
    }
    shm[tid] = sum;
    __syncthreads();

    for (int s = BLOCK_SIZE/2; s >= 1; s /= 2) {
        if (tid < s) {
            shm[tid] += shm[tid + s];
        }
        __syncthreads();
    }
    sum = sqrt(shm[0] / N);

    for (int n = tid; n < N; n += BLOCK_SIZE) {
        output[rowOffset + n] = input[rowOffset + n] / sum * gamma[n];
    }
}

extern "C" void solve(const float* input, const float* gamma, float* output, int M, int N, float eps) {
    int threads = BLOCK_SIZE;
    dim3 blocks(M);
    rms_norm_kernel<<<blocks, threads>>>(input, gamma, output, M, N, eps);
    cudaDeviceSynchronize();
}