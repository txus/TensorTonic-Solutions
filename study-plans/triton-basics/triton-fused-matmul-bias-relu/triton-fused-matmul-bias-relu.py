import torch
import triton
import triton.language as tl


@triton.jit
def fused_matmul_bias_relu_kernel(
    a_ptr, b_ptr, bias_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pidm = tl.program_id(axis=0)
    pidn = tl.program_id(axis=1)

    offs_am = pidm * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_bn = pidn * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_am = offs_am < M
    mask_bn = offs_bn < N

    bias = tl.load(bias_ptr + offs_bn, mask=mask_bn, other=0.0)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for pidk in range(0, tl.cdiv(K, BLOCK_K)):
        offs_k = pidk * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K

        a_ptrs = a_ptr + offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak
        mask_a = mask_am[:, None] & mask_k[None, :]
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn
        mask_b = mask_k[:, None] & mask_bn[None, :]

        a = tl.load(a_ptrs, mask=mask_a, other=0.0)
        b = tl.load(b_ptrs, mask=mask_b, other=0.0)

        acc = tl.dot(a, b, acc, input_precision="ieee")

    acc += bias[None, :]

    acc = tl.where(acc > 0.0, acc, 0.0)

    offs_cm = pidm * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_cn = pidn * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_cm = offs_cm < M
    mask_cn = offs_cn < N

    c_ptrs = c_ptr + offs_cm[:, None] * stride_cm + offs_cn[None, :] * stride_cn
    mask_c = mask_cm[:, None] & mask_cn[None, :]

    tl.store(c_ptrs, acc, mask=mask_c)
    

def solve(A: torch.Tensor, B: torch.Tensor, bias: torch.Tensor, out: torch.Tensor) -> None:
    """Launch fused kernel: out = relu(A @ B + bias)."""
    M, K = A.shape
    K2, N = B.shape
    BLOCK_M = 64
    BLOCK_N = 64
    BLOCK_K = 32
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    fused_matmul_bias_relu_kernel[grid](
        A, B, bias, out,
        M, N, K,
        A.stride(0), A.stride(1),
        B.stride(0), B.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
    )