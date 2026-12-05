import torch
import triton
import triton.language as tl
import math


@triton.jit
def gelu_kernel(x_ptr, out_ptr, n, sqrt_2, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n

    x = tl.load(x_ptr + offs, mask=mask)
    out = 0.5 * x * (tl.math.erf(x/sqrt_2) + 1)
    tl.store(out_ptr + offs, out, mask=mask)

def solve(x: torch.Tensor, out: torch.Tensor) -> None:
    """Launch gelu_kernel: out = 0.5 * x * (1 + erf(x / sqrt(2)))."""
    n = x.numel()
    BLOCK_SIZE = 1024
    grid = ((n + BLOCK_SIZE - 1) // BLOCK_SIZE,)
    gelu_kernel[grid](x, out, n, math.sqrt(2), BLOCK_SIZE=BLOCK_SIZE)