"""Compiler lowering for the BF16 two-query C200 sparse-prefill kernel."""

from .gcu_max_state import update_max_in_place
from .gcu_logits_max import forward_row_max
from .gcu_packed_k_prefetch import prefetch_packed_k
from .gcu_row_broadcast import lower_rows


def lower_paired_direct(source):
    """Keep the original IR if any stage does not match the supported kernel."""
    ir = source
    matches = {}
    for transform, expected in (
        (update_max_in_place, 2),
        (forward_row_max, 2),
        (prefetch_packed_k, 1),
        (lower_rows, 4),
    ):
        ir, count = transform(ir)
        matches[transform.__name__] = count
        if count != expected:
            return source, matches
    return ir, matches
