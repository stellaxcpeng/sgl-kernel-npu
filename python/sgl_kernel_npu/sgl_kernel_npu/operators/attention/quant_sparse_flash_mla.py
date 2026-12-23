"""HiFloat8 per-tensor sparse MLA on Ascend 950."""

from functools import lru_cache

from ..utils.cann import detect_cann_version
from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator
from .sparse_flash_mla_metadata import get_sparse_flash_mla_metadata_size


@lru_cache(maxsize=1)
def _bindings():
    version = detect_cann_version()
    if not version.startswith(("9.2.", "9.3.")):
        raise RuntimeError(f"HiF8 sparse MLA requires CANN 9.2 or 9.3, got {version}")
    from ..._third_party.sgl_ops_transformer import ops

    return ops.quant_sparse_flash_mla, ops.quant_sparse_flash_mla_metadata


def get_quant_sparse_flash_mla_metadata_size(device=None):
    """The bundled QSMLA and SMLA producers share the core-count ABI."""
    _bindings()
    return get_sparse_flash_mla_metadata_size(device)


@register_impl(
    "attention.quant_sparse_flash_mla_metadata",
    "auto",
    supported_generations={Generation.ARCH35},
)
def _metadata(**kwargs):
    _, producer = _bindings()
    return producer(quant_mode=1, **kwargs)


@register_impl(
    "attention.quant_sparse_flash_mla",
    "auto",
    supported_generations={Generation.ARCH35},
)
def _attention(q, **kwargs):
    attention, _ = _bindings()
    return attention(q, quant_mode=1, **kwargs)


@register_operator("attention.quant_sparse_flash_mla_metadata")
def quant_sparse_flash_mla_metadata(*, impl="auto", **kwargs):
    """Build the core-split plan for per-tensor HiF8 Q and KV."""
    return get_impl_by_name("attention.quant_sparse_flash_mla_metadata", impl)(**kwargs)


@register_operator("attention.quant_sparse_flash_mla")
def quant_sparse_flash_mla(q, *, impl="auto", **kwargs):
    """Read raw HiFloat8 bytes using FP32 descales and return BF16 output and LSE."""
    return get_impl_by_name("attention.quant_sparse_flash_mla", impl)(q, **kwargs)
