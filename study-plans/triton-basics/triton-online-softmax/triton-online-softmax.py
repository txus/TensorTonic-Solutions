import torch
import triton
import triton.language as tl


@triton.jit
def online_softmax_kernel(
    x_ptr, out_ptr,
    M, N,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    x_ptr += pid * N
    out_ptr += pid * N

    m = -float('inf')
    l = 0.0

    for pidn in range(0, tl.cdiv(N, BLOCK_SIZE)):
        offsets = pidn * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < N
        x = tl.load(x_ptr + offsets, mask=mask, other=-float('inf'))
        m_new = tl.maximum(tl.max(x, axis=0), m)
        alpha = tl.exp(m - m_new)
        scores = tl.exp(x - m_new)
        l_new = l * alpha + tl.sum(scores, axis=0)

        m = m_new
        l = l_new

    for pidn in range(0, tl.cdiv(N, BLOCK_SIZE)):
        offsets = pidn * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < N
        x = tl.load(x_ptr + offsets, mask=mask, other=-float('inf'))
        tl.store(out_ptr + offsets, tl.exp(x - m) / l, mask=mask)


def solve(x: torch.Tensor, out: torch.Tensor) -> None:
    """
    Launch the online softmax kernel row-wise.
    """
    M, N = x.shape
    BLOCK_SIZE = 1024
    grid = (M,)
    online_softmax_kernel[grid](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)