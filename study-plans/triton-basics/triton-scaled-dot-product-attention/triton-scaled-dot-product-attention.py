import torch
import triton
import triton.language as tl


@triton.jit
def matmul_qk_kernel(
    Q_ptr, K_ptr, S_ptr,
    N, D, scale,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(axis=0) # which queries
    pid_n = tl.program_id(axis=1) # which keys

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < N
    
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D

    Q = tl.load(Q_ptr + offs_m[:, None] * D + offs_d[None, :], mask=mask_m[:, None] & mask_d[None, :], other=0.0)
    K = tl.load(K_ptr + offs_d[:, None] + offs_n[None, :] * D, mask=mask_d[:, None] & mask_n[None, :], other=0.0)

    S = tl.dot(Q, K, input_precision="ieee") * scale

    tl.store(S_ptr + offs_m[:, None] * N + offs_n[None, :], S, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def softmax_rows_kernel(
    S_ptr, N, BLOCK_N: tl.constexpr,
):
    row = tl.program_id(axis=0)
    S_ptr += row * N

    offs = tl.arange(0, BLOCK_N)
    mask = offs < N

    cols = tl.load(S_ptr + offs, mask=mask, other=-float('inf'))

    max = tl.max(cols)
    expd = tl.exp(cols - max)
    sum = tl.sum(expd)

    tl.store(S_ptr + offs, expd / sum, mask=mask)

@triton.jit
def matmul_av_kernel(
    S_ptr, V_ptr, out_ptr,
    N, D,
    BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(axis=0) # which scores

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < N
    
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D

    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

    for pid_n in range(0, tl.cdiv(N, BLOCK_N)):
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        
        S = tl.load(S_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask_m[:, None] & mask_n[None, :], other=0.0)
        V = tl.load(V_ptr + offs_n[:, None] * D + offs_d[None, :], mask=mask_n[:, None] & mask_d[None, :], other=0.0)
    
        acc = tl.dot(S, V, acc=acc, input_precision="ieee")
    
    tl.store(out_ptr + offs_m[:, None] * D + offs_d[None, :], acc, mask=mask_m[:, None] & mask_d[None, :])


def solve(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, out: torch.Tensor) -> None:
    """Launch the three-stage attention: QK^T -> softmax -> @V."""
    N, D = Q.shape
    scale = 1.0 / (D ** 0.5)
    S = torch.empty((N, N), device=Q.device, dtype=torch.float32)

    BLOCK_M = 16
    BLOCK_N = 16
    BLOCK_D = 16
    while BLOCK_D < D:
        BLOCK_D *= 2
    BLOCK_N_PADDED = 16
    while BLOCK_N_PADDED < N:
        BLOCK_N_PADDED *= 2

    grid_qk = ((N + BLOCK_M - 1) // BLOCK_M, (N + BLOCK_N - 1) // BLOCK_N)
    matmul_qk_kernel[grid_qk](
        Q, K, S, N, D, scale,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
    )

    softmax_rows_kernel[(N,)](S, N, BLOCK_N=BLOCK_N_PADDED)

    grid_av = ((N + BLOCK_M - 1) // BLOCK_M,)
    matmul_av_kernel[grid_av](
        S, V, out, N, D,
        BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D, BLOCK_N=BLOCK_N,
    )