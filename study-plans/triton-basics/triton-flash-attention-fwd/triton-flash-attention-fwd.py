import torch
import triton
import triton.language as tl


@triton.jit
def flash_attention_fwd_kernel(
    Q_ptr, K_ptr, V_ptr, out_ptr,
    QN, KVN, D, scale,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_DMODEL: tl.constexpr,
):
    # load queries into registers
    pid_m = tl.program_id(axis=0)
    qstart = pid_m * BLOCK_M
    offs_m = qstart + tl.arange(0, BLOCK_M) # how many queries
    offs_d = tl.arange(0, BLOCK_DMODEL)
    mask_m = offs_m < QN
    mask_d = offs_d < D

    # Q: BLOCK_M x D
    Q = tl.load(Q_ptr + offs_m[:, None] * D + offs_d[None, :], mask=mask_m[:, None] & mask_d[None, :], other=0.0)

    m = tl.full((BLOCK_M,), -float('inf'), dtype=tl.float32)
    l = tl.zeros((BLOCK_M,), dtype=tl.float32)
    O = tl.zeros((BLOCK_M, BLOCK_DMODEL), dtype=tl.float32)

    for pid_n in range(0, tl.cdiv(KVN, BLOCK_N)):
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N) # how many keys/values we load
        mask_n = offs_n < KVN
        # K : D x BLOCK_N, because we load transposed
        K = tl.load(K_ptr + offs_d[:, None] + offs_n[None, :] * D, mask=mask_d[:, None] & mask_n[None, :], other=0.0)
        # V : BLOCK_N x D
        V = tl.load(V_ptr + offs_n[:, None] * D + offs_d[None, :], mask=mask_n[:, None] & mask_d[None, :], other=0.0)

        raw_scores = tl.dot(Q, K, input_precision="ieee") * scale # BLOCK_M x BLOCK_N
        raw_scores = tl.where(mask_n[None, :], raw_scores, -float('inf'))

        m_new = tl.maximum(m, tl.max(raw_scores, axis=1)) # BLOCK_M
        alpha = tl.exp(m - m_new) # BLOCK_M

        scores = tl.exp(raw_scores - m_new[:, None]) # BLOCK_M x BLOCK_N

        l = alpha * l + tl.sum(scores, axis=1)

        O = alpha[:, None] * O + tl.dot(scores, V, input_precision="ieee")
        m = m_new

    O /= l[:, None]

    tl.store(out_ptr + offs_m[:, None] * D + offs_d[None, :], O, mask=mask_m[:, None] & mask_d[None, :])
    

def solve(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, out: torch.Tensor) -> None:
    """Launch the FlashAttention forward kernel: out = softmax(Q K^T / sqrt(D)) V."""
    QN, D = Q.shape
    KVN, _ = K.shape
    assert(V.shape[0] == KVN, "Ks and Vs need the same shape")
    scale = 1.0 / (D ** 0.5)
    BLOCK_M = 16
    BLOCK_N = 16
    BLOCK_DMODEL = 16
    while BLOCK_DMODEL < D:
        BLOCK_DMODEL *= 2
    grid = ((QN + BLOCK_M - 1) // BLOCK_M,)
    flash_attention_fwd_kernel[grid](
        Q, K, V, out,
        QN, KVN, D, scale,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_DMODEL=BLOCK_DMODEL,
    )