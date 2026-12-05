#include <cuda_runtime.h>
#include <math.h>
#include <float.h>

constexpr int TM = 16;
constexpr int TN = 16;
constexpr int TK = 16;

constexpr int BLOCK_SIZE = 256;

__global__ void scores_kernel(const float* Q, const float* K, float* scores, int N, int D) {
    __shared__ float shmQ[TM][TK];
    __shared__ float shmK[TM][TK];
    
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int x = blockIdx.x * blockDim.x + threadIdx.x;

    int tiles = (D + TK-1) / TK;

    float score = 0.0;

    for (int t = 0; t < tiles; ++t) {
        int qCol = t * TK + threadIdx.x;
        int kRow = t * TK + threadIdx.y;
        if (y < N && qCol < D) {
            shmQ[threadIdx.y][threadIdx.x] = Q[y * D + qCol];
        } else {
            shmQ[threadIdx.y][threadIdx.x] = 0.0;
        }
        if (kRow < D && x < N) {
            // load from gmem onto shared transposed
            shmK[threadIdx.y][threadIdx.x] = K[x * D + kRow];
        } else {
            shmK[threadIdx.y][threadIdx.x] = 0.0;
        }
        __syncthreads();

        for (int k = 0; k < TK; ++k) {
            score += shmQ[threadIdx.y][k] * shmK[k][threadIdx.x];
        }
        __syncthreads();
    }
    
    if (y < N && x < N) {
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
    __shared__ float shmA[TM][TK];
    __shared__ float shmV[TM][TK];
    
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int x = blockIdx.x * blockDim.x + threadIdx.x;

    int tiles = (N + TK-1) / TK;

    float value = 0.0;

    for (int t = 0; t < tiles; ++t) {
        int aCol = t * TK + threadIdx.x;
        int vRow = t * TK + threadIdx.y;
        if (y < N && aCol < N) {
            shmA[threadIdx.y][threadIdx.x] = attn[y * N + aCol];
        } else {
            shmA[threadIdx.y][threadIdx.x] = 0.0;
        }
        if (vRow < N && x < D) {
            shmV[threadIdx.y][threadIdx.x] = V[vRow * D + x];
        } else {
            shmV[threadIdx.y][threadIdx.x] = 0.0;
        }
        __syncthreads();

        for (int k = 0; k < TK; ++k) {
            value += shmA[threadIdx.y][k] * shmV[k][threadIdx.x];
        }
        __syncthreads();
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