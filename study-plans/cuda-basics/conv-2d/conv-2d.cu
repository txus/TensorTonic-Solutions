#include <cuda_runtime.h>

__global__ void conv2d_kernel(const float* input, const float* kernel, float* output, int H, int W, int kH, int kW) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float acc = 0.0;

    for (int r = 0; r < kH; ++r) {
        for (int c = 0; c < kW; ++c) {
            acc += input[(row + r) * W + (col + c)] * kernel[r * kW + c];
        }
    }

    int outRows = H-kH+1;
    int outCols = W-kW+1;

    if (row < outRows && col < outCols) {
        output[row * outCols + col] = acc;
    }
}

extern "C" void solve(const float* input, const float* kernel, float* output, int H, int W, int kH, int kW) {
    int outH = H - kH + 1;
    int outW = W - kW + 1;
    dim3 threads(16, 16);
    dim3 blocks((outW + 15) / 16, (outH + 15) / 16);
    conv2d_kernel<<<blocks, threads>>>(input, kernel, output, H, W, kH, kW);
    cudaDeviceSynchronize();
}
