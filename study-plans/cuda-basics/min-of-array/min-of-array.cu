#include <cuda_runtime.h>
#include <float.h>

constexpr int BLOCK_SIZE = 256;

__global__ void min_kernel(const float* input, float* result, int N) {
    __shared__ float shm[BLOCK_SIZE];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;

    if (gid < N) {
        shm[tid] = input[gid];
    } else {
        shm[tid] = FLT_MAX;
    }
    __syncthreads();

    for (int s = BLOCK_SIZE/2; s >= 1; s /= 2) {
        if (tid < s) {
            shm[tid] = fminf(shm[tid], shm[tid + s]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        bool written = false;
        float val = shm[0];
        float assumed = result[0];
        while (!written) {
            float desired = fminf(assumed, val);
            float found = __uint_as_float(atomicCAS((unsigned int*)result, __float_as_uint(assumed), __float_as_uint(desired)));
            if (found == assumed) {
                written = true;
            } else {
                assumed = found;
            }
        }
    }
}

extern "C" void solve(const float* input, float* result, int N) {
    int threads = BLOCK_SIZE;
    int blocks = (N + threads - 1) / threads;
    float init = FLT_MAX;
    cudaMemcpy(result, &init, sizeof(float), cudaMemcpyHostToDevice);
    min_kernel<<<blocks, threads>>>(input, result, N);
    cudaDeviceSynchronize();
}
