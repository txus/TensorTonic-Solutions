import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({'BLOCK_M': 64, 'BLOCK_N': 64, 'BLOCK_K': 32}, num_stages=2, num_warps=4),
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 64, 'BLOCK_K': 32}, num_stages=2, num_warps=4),
        triton.Config({'BLOCK_M': 64, 'BLOCK_N': 128, 'BLOCK_K': 32}, num_stages=2, num_warps=4),
    ],
    key=['M', 'N', 'K'],
)
@triton.jit
def matmul_autotune_kernel(
    a_ptr, b_ptr, c_ptr,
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

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for pidk in range(0, tl.cdiv(K, BLOCK_K)):
        offs_ak = pidk * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_ak = offs_ak < K
        mask_a = mask_am[:, None] & mask_ak[None, :]

        offs_bk = pidk * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_bk = offs_bk < K
        mask_b = mask_bk[:, None] & mask_bn[None, :]
        
        a_ptrs = a_ptr + offs_am[:, None] * stride_am + offs_ak[None, :] * stride_ak
        a = tl.load(a_ptrs, mask=mask_a, other=0.0)

        b_ptrs = b_ptr + offs_bk[:, None] * stride_bk + offs_bn[None, :] * stride_bn
        b = tl.load(b_ptrs, mask=mask_b, other=0.0)

        acc = tl.dot(a, b, acc, input_precision="ieee")

    offs_cm = pidm * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_cn = pidn * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_cm = offs_am < M
    mask_cn = offs_bn < N
    mask_c = mask_cm[:, None] & mask_cn[None, :]
    
    c_ptrs = c_ptr + offs_cm[:, None] * stride_cm + offs_cn[None, :] * stride_cn
    tl.store(c_ptrs, acc, mask=mask_c)

def solve(A: torch.Tensor, B: torch.Tensor, out: torch.Tensor) -> None:
    """Launch the autotuned matmul kernel: out = A @ B."""
    M, K = A.shape
    K2, N = B.shape
    grid = lambda META: (triton.cdiv(M, META['BLOCK_M']), triton.cdiv(N, META['BLOCK_N']))
    matmul_autotune_kernel[grid](
        A, B, out,
        M=M, N=N, K=K,
        stride_am=A.stride(0), stride_ak=A.stride(1),
        stride_bk=B.stride(0), stride_bn=B.stride(1),
        stride_cm=out.stride(0), stride_cn=out.stride(1),
    )