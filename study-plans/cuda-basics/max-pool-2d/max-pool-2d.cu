#include <cuda_runtime.h>
#include <float.h>

__global__ void max_pool_2d_kernel(const float* input, float* output, int H, int W, int kH, int kW, int sH, int sW) {
    int gy = blockIdx.y * blockDim.y + threadIdx.y;
    int gx = blockIdx.x * blockDim.x + threadIdx.x;

    float acc = -FLT_MAX;

    for (int y = 0; y < kH; ++y) {
        for (int x = 0; x < kW; ++x) {
            acc = fmaxf(input[(gy * sH + y) * W + (gx * sW + x)], acc);
        }
    }

    int outX = (W-kW) / sW + 1;
    int outY = (H-kH) / sH + 1;

    if (gx < outX && gy < outY) {
        output[gy * outX + gx] = acc;
    }
}

extern "C" void solve(const float* input, float* output, int H, int W, int kH, int kW, int sH, int sW) {
    int outH = (H - kH) / sH + 1;
    int outW = (W - kW) / sW + 1;
    dim3 threads(16, 16);
    dim3 blocks((outW + 15) / 16, (outH + 15) / 16);
    max_pool_2d_kernel<<<blocks, threads>>>(input, output, H, W, kH, kW, sH, sW);
    cudaDeviceSynchronize();
}
