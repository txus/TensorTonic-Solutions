#include <cuda_runtime.h>
#include <math.h>
#include <float.h>

constexpr int BLOCK_SIZE = 256;

__global__ void scores_kernel(const float* Q, const float* K, float* scores, int N, int D) {
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (y < N && x < N) {
        float score = 0.0;
    
        for (int d = 0; d < D; ++d) {
            score += Q[y * D + d] * K[x * D + d];
        }
    
        scores[y * N + x] = score / sqrtf(D);
    }
}

__global__ void softmax_rows_kernel(float* scores, int N) {
    __shared__ float shm[BLOCK_SIZE];

    int tid = threadIdx.x;
    int q = blockIdx.x;

    float max = -FLT_MAX;
    for (int k = tid; k < N; k += BLOCK_SIZE) {
        max = fmaxf(scores[q * N + k], max);
    }
    if (tid < N) {
        shm[tid] = max;
    } else {
        shm[tid] = -FLT_MAX;
    }
    __syncthreads();

    for (int s = BLOCK_SIZE/2; s >= 1; s /= 2) {
        if (tid < s) {
            shm[tid] = fmaxf(shm[tid], shm[tid + s]);
        }
        __syncthreads();
    }
    max = shm[0];

    float expsum = 0.0;
    for (int k = tid; k < N; k += BLOCK_SIZE) {
        expsum += expf(scores[q * N + k] - max);
    }
    if (tid < N) {
        shm[tid] = expsum;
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
    expsum = shm[0];

    for (int k = tid; k < N; k += BLOCK_SIZE) {
        if (k < N) {
            scores[q * N + k] = expf(scores[q * N + k] - max) / expsum;
        }
    }
}

__global__ void av_kernel(const float* attn, const float* V, float* output, int N, int D) {
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int x = blockIdx.x * blockDim.x + threadIdx.x;

    float value = 0.0;
    
    // attn is NxN, V is NxD, output is NxD
    for (int n = 0; n < N; ++n) {
        value += attn[y * N + n] * V[n * D + x];
    }

    if (y < N && x < D) {
        output[y * D + x] = value;
    }
}

extern "C" void solve(const float* Q, const float* K, const float* V, float* output, int N, int D) {
    float* scores;
    cudaMalloc(&scores, (size_t)N * N * sizeof(float));

    dim3 sThreads(16, 16);
    dim3 sBlocks((N + 15) / 16, (N + 15) / 16);
    scores_kernel<<<sBlocks, sThreads>>>(Q, K, scores, N, D);

    softmax_rows_kernel<<<N, BLOCK_SIZE>>>(scores, N);

    dim3 oThreads(16, 16);
    dim3 oBlocks((D + 15) / 16, (N + 15) / 16);
    av_kernel<<<oBlocks, oThreads>>>(scores, V, output, N, D);

    cudaDeviceSynchronize();
    cudaFree(scores);
}