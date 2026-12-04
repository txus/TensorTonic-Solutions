#include <cuda_runtime.h>
#include <float.h>

constexpr int BLOCK_SIZE = 256;

__global__ void max_kernel(const float* input, float* result, int N) {
    __shared__ float shm[BLOCK_SIZE];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;

    float max = -FLT_MAX;
    if (gridDim.x == 1) { // do in-register reduction for the single-block case
        for (int s = tid; s < N; s += BLOCK_SIZE) {
            max = fmaxf(max, input[s]);
        }
    } else if (gid < N) {
        max = input[gid];
    }

    shm[tid] = max;
    __syncthreads();

    for (int s = BLOCK_SIZE/2; s >= 1; s /= 2) {
        if (tid < s) {
            shm[tid] = fmaxf(shm[tid], shm[tid + s]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        result[blockIdx.x] = shm[0];
    }
}

extern "C" void solve(const float* input, float* result, int N) {
    int threads = BLOCK_SIZE;
    int blocks = (N + threads - 1) / threads;
    float* scratch;
    cudaMalloc((void**)&scratch, blocks * sizeof(float));
    max_kernel<<<blocks, threads>>>(input, scratch, N);
    max_kernel<<<1, threads>>>(scratch, result, blocks);
    cudaDeviceSynchronize();
}
