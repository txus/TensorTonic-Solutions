#include <cuda_runtime.h>
#include <float.h>

constexpr int BLOCK_SIZE = 256;

__device__ __forceinline__ void __argmin(float* shm_vals, int* shm_idxs, int tid, int tid_s) {
    float left = shm_vals[tid];
    float left_idx = shm_idxs[tid];
    float right = shm_vals[tid_s];
    float right_idx = shm_idxs[tid_s];
    if (right < left) {
        shm_vals[tid] = right;
        shm_idxs[tid] = right_idx;
    } else if (right == left) {
        shm_idxs[tid] = min(left_idx, right_idx);
    }
}

__global__ void argmin_kernel(const float* input, float* block_vals, int* block_idxs, int N) {
    __shared__ float shm_vals[BLOCK_SIZE];
    __shared__ int shm_idxs[BLOCK_SIZE];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;

    if (gid < N) {
        shm_vals[tid] = input[gid];
        shm_idxs[tid] = gid;
    } else {
        shm_vals[tid] = FLT_MAX;
        shm_idxs[tid] = gid;
    }
    __syncthreads();

    for (int s = BLOCK_SIZE/2; s >= 1; s /= 2) {
        if (tid < s) {
            __argmin(
                shm_vals,
                shm_idxs,
                tid,
                tid + s
            );
        }
        __syncthreads();
    }

    if (tid == 0) {
        block_vals[blockIdx.x] = shm_vals[0];
        block_idxs[blockIdx.x] = shm_idxs[0];
    }
}

__global__ void argmin_finalize_kernel(const float* block_vals, const int* block_idxs, int* result, int num_blocks) {
    __shared__ float shm_vals[BLOCK_SIZE];
    __shared__ int shm_idxs[BLOCK_SIZE];
    
    int tid = threadIdx.x;

    float minimum = FLT_MAX;
    int idx = INT_MAX;

    for (int s = tid; s < num_blocks; s += BLOCK_SIZE) {
        float right = block_vals[s];
        int right_idx = block_idxs[s];
        if (right < minimum) {
            minimum = right;
            idx = right_idx;
        } else if (right == minimum) {
            idx = min(idx, right_idx);
        }
    }
    shm_vals[tid] = minimum;
    shm_idxs[tid] = idx;
    __syncthreads();

    for (int s = BLOCK_SIZE/2; s >= 1; s /= 2) {
        if (tid < s) {
            __argmin(
                shm_vals,
                shm_idxs,
                tid,
                tid + s
            );
        }
        __syncthreads();
    }

    if (tid == 0) {
        result[0] = shm_idxs[0];
    }
}

extern "C" void solve(const float* input, int* result, int N) {
    int threads = BLOCK_SIZE;
    int blocks = (N + threads - 1) / threads;

    float* block_vals = nullptr;
    int* block_idxs = nullptr;
    cudaMalloc(&block_vals, blocks * sizeof(float));
    cudaMalloc(&block_idxs, blocks * sizeof(int));

    argmin_kernel<<<blocks, threads>>>(input, block_vals, block_idxs, N);
    argmin_finalize_kernel<<<1, threads>>>(block_vals, block_idxs, result, blocks);
    cudaDeviceSynchronize();

    cudaFree(block_vals);
    cudaFree(block_idxs);
}