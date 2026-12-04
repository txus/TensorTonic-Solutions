#include <cuda_runtime.h>
#include <math.h>

constexpr int BLOCK_SIZE = 256;

__global__ void layer_norm_kernel(const float* input, const float* gamma, const float* beta, float* output, int M, int N, float eps) {
    __shared__ float shm_sum[BLOCK_SIZE];
    __shared__ float shm_sum_of_squares[BLOCK_SIZE];

    int tid = threadIdx.x;
    int rowOffset = blockIdx.x * N;

    float sum = 0.0;
    float sum_of_squares = 0.0;

    // reduce everything to BLOCK_SIZE numbers
    for (int i = tid; i < N; i += BLOCK_SIZE) {
        if (i < N) {
            float in = input[rowOffset + i];
            sum += in;
            sum_of_squares += powf(in, 2);
        }
    }
    shm_sum[tid] = sum;
    shm_sum_of_squares[tid] = sum_of_squares;
    __syncthreads();

    // block reduction in shmem
    for (int stride = BLOCK_SIZE/2; stride >= 1; stride /= 2) {
        if (tid < stride) {
            shm_sum[tid] += shm_sum[tid + stride];
            shm_sum_of_squares[tid] += shm_sum_of_squares[tid + stride];
        }
        __syncthreads();
    }
    float mean = shm_sum[0] / N;
    float variance = (shm_sum_of_squares[0] / N) - powf(mean, 2);

    for (int i = tid; i < N; i += BLOCK_SIZE) {
        if (i < N) {
            int offset = rowOffset + i;
            output[offset] = ((input[offset] - mean) / sqrt(variance + eps)) * gamma[i] + beta[i];
        }
    }
}

extern "C" void solve(const float* input, const float* gamma, const float* beta, float* output, int M, int N, float eps) {
    int threads = BLOCK_SIZE;
    dim3 blocks(M);
    layer_norm_kernel<<<blocks, threads>>>(input, gamma, beta, output, M, N, eps);
    cudaDeviceSynchronize();
}
