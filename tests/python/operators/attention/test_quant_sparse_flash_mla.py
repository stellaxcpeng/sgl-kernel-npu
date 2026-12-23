"""Numerical smoke test for the paired A5 HiF8 operators."""

import math

import pytest
import torch


@pytest.mark.parametrize(
    "width,page_size,topk", [(1, 128, 2048), (4, 128, 2048), (4, 64, 2051)]
)
def test_quant_sparse_flash_mla(width, page_size, topk):
    import torch_npu
    from sgl_kernel_npu.operators import attention
    from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

    if get_hardware().generation != Generation.ARCH35:
        pytest.skip("HiF8 sparse MLA requires Ascend 950")

    device = torch.device("npu")
    heads = 16
    # A KPool of four may append up to three causal tail indices.
    # Use exactly representable values, distinct descales and non-identity
    # page mapping. A single visible key should return its value unchanged.
    q = torch.zeros(width, heads, 512, dtype=torch.bfloat16, device=device)
    q[..., 0] = 2
    kv = torch.zeros(2, page_size, 1, 512, dtype=torch.bfloat16, device=device)
    kv[1, 0] = 1
    kv[0, 0] = 2
    q_scale = torch.tensor([0.5], dtype=torch.float32, device=device)
    k_scale = torch.tensor([0.25], dtype=torch.float32, device=device)

    def encode(x, scale):
        return torch_npu.npu_quantize(
            x, scale.reciprocal().bfloat16(), None, torch_npu.hifloat8, -1, False
        )

    indices = torch.full((width, 1, topk), -1, dtype=torch.int32, device=device)
    indices[:, 0, 0] = 0
    indices[1:, 0, 1] = page_size
    counts = torch.full((width, 1), 2, dtype=torch.int32, device=device)
    counts[0] = 1
    common = {
        "cu_seqlens_q": torch.tensor([0, width], dtype=torch.int32, device=device),
        "seqused_q": torch.tensor([width], dtype=torch.int32, device=device),
        "seqused_ori_kv": torch.tensor(
            [page_size + width], dtype=torch.int32, device=device
        ),
        "ori_topk_length": counts,
        "cmp_ratio": 1,
        "ori_mask_mode": 0,
        "cmp_mask_mode": 0,
        "ori_win_left": -1,
        "ori_win_right": -1,
        "layout_q": "TND",
        "layout_kv": "PA_BBND",
    }
    plan = attention.quant_sparse_flash_mla_metadata(
        num_heads_q=heads,
        num_heads_kv=1,
        head_dim=512,
        batch_size=1,
        max_seqlen_q=width,
        max_seqlen_ori_kv=2 * page_size,
        max_seqlen_cmp_kv=0,
        ori_topk=topk,
        cmp_topk=0,
        has_ori_kv=True,
        has_cmp_kv=False,
        **common,
    )
    assert plan.numel() == attention.get_quant_sparse_flash_mla_metadata_size(device)
    output, _ = attention.quant_sparse_flash_mla(
        encode(q, q_scale),
        q_descale=q_scale,
        ori_kv=encode(kv, k_scale),
        ori_kv_descale=k_scale,
        ori_block_table=torch.tensor([[1, 0]], dtype=torch.int32, device=device),
        ori_sparse_indices=indices,
        metadata=plan,
        sinks=torch.full(
            (heads,), torch.finfo(torch.float32).min, dtype=torch.float32, device=device
        ),
        softmax_scale=0.5,
        topk_value_mode=1,
        return_softmax_lse=False,
        **common,
    )
    expected = torch.ones_like(q)
    expected[1:] = 1 + 1 / (1 + math.exp(-1))
    torch.testing.assert_close(output, expected, atol=0.02, rtol=0.01)
