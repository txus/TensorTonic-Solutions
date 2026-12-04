#include <cuda_runtime.h>

__global__ void conv3d_kernel(const float* input, const float* kernel, float* output, int D, int H, int W, int kD, int kH, int kW) {
    int gy = blockIdx.y * blockDim.y + threadIdx.y;
    int gx = blockIdx.x * blockDim.x + threadIdx.x;
    int gz = blockIdx.z * blockDim.z + threadIdx.z;

    float acc = 0.0;
    for (int y = 0; y < kH; ++y) {
        for (int x = 0; x < kW; ++x) {
            for (int z = 0; z < kD; ++z) {
                acc += input[(gz + z) * (H*W) + (gy + y) * W + (gx + x)] * kernel[z * (kH*kW) + y * kW + x];
            }
        }
    }

    int outZs = D-kD+1;
    int outYs = H-kH+1;
    int outXs = W-kW+1;

    if (gy < outYs && gz < outZs && gx < outXs) {
        output[gz * (outXs*outYs) + gy * outXs + gx] = acc;
    }
}

extern "C" void solve(const float* input, const float* kernel, float* output, int D, int H, int W, int kD, int kH, int kW) {
    int outD = D - kD + 1;
    int outH = H - kH + 1;
    int outW = W - kW + 1;
    dim3 threads(8, 8, 8);
    dim3 blocks((outW + 7) / 8, (outH + 7) / 8, (outD + 7) / 8);
    conv3d_kernel<<<blocks, threads>>>(input, kernel, output, D, H, W, kD, kH, kW);
    cudaDeviceSynchronize();
}
