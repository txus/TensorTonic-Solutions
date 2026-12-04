#include <cuda_runtime.h>

__global__ void conv1d_kernel(const float* input, const float* kernel, float* output, int N, int kN) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    float acc = 0.0;

    for (int a = 0; a < kN; ++a) {
        acc += input[gid + a] * kernel[a];
    }

    if (gid < (N-kN+1)) {
        output[gid] = acc;
    }
}

extern "C" void solve(const float* input, const float* kernel, float* output, int N, int kN) {
    int outN = N - kN + 1;
    int threads = 256;
    dim3 blocks((outN + 255) / 256);
    conv1d_kernel<<<blocks, threads>>>(input, kernel, output, N, kN);
    cudaDeviceSynchronize();
}
