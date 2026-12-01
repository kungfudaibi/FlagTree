import hashlib

import pytest

from triton.backends.enflame.backend import _version_key
from triton.backends.enflame.compiler import GCUOptions
from triton.backends.enflame.gcu_paired_direct import lower_paired_direct
from triton.backends.enflame.gcu_row_broadcast import lower_rows


def test_paired_prefill_option_has_separate_cache_key():
    plain = GCUOptions(arch="gcu300")
    enabled = GCUOptions(arch="gcu300", paired_sparse_prefill=True)
    fields = (f"{name}-{value}" for name, value in vars(plain).items() if name != "paired_sparse_prefill")
    original_key = _version_key() + "_" + "_".join(fields)
    assert plain.hash() == hashlib.sha256(original_key.encode("utf-8")).hexdigest()
    assert plain.hash() != enabled.hash()


@pytest.mark.parametrize("extra_reader", [False, True])
def test_private_row_broadcast(extra_reader):
    observer = '"test.observe"(%tile) : (memref<8x128xf32>) -> ()' if extra_reader else ""
    source = """
    "builtin.module"() ({
      "func.func"() <{sym_name = "row_broadcast", function_type = (memref<8xf32>, memref<9xi32>) -> ()}> ({
      ^bb0(%rows: memref<8xf32>, %tag: memref<9xi32>):
        %zero = "arith.constant"() <{value = 0 : index}> : () -> index
        %one = "arith.constant"() <{value = 1 : index}> : () -> index
        %eight = "arith.constant"() <{value = 8 : index}> : () -> index
        "scf.for"(%zero, %eight, %one) ({
        ^bb0(%i: index):
          %src = "memref.reinterpret_cast"(%rows) <{operandSegmentSizes = array<i32: 1,0,0,0>,
                    static_offsets = array<i64: 0>, static_sizes = array<i64: 8,1>, static_strides = array<i64: 1,1>}>
                    : (memref<8xf32>) -> memref<8x1xf32>
          %tile = "memref.alloc"() <{operandSegmentSizes = array<i32: 0,0>}> : () -> memref<8x128xf32>
          "memref_ext.broadcast_start"(%tile,%src,%tag,%zero) : (memref<8x128xf32>,memref<8x1xf32>,memref<9xi32>,index) -> ()
          "memref.dma_wait"(%tag,%zero,%eight) : (memref<9xi32>,index,index) -> ()
          %flat = "memref.reinterpret_cast"(%tile) <{operandSegmentSizes = array<i32: 1,0,0,0>,
                    static_offsets = array<i64: 0>, static_sizes = array<i64: 1024>, static_strides = array<i64: 1>}>
                    : (memref<8x128xf32>) -> memref<1024xf32>
          %v = "vector.load"(%flat,%zero) : (memref<1024xf32>,index) -> vector<128xf32>
          "test.consume"(%v) : (vector<128xf32>) -> ()
          EXTRA_READER
          "memref.dealloc"(%tile) : (memref<8x128xf32>) -> ()
          "scf.yield"() : () -> ()
        }) : (index,index,index) -> ()
        "func.return"() : () -> ()
      }) : () -> ()
    }) : () -> ()
    """.replace("EXTRA_READER", observer)
    lowered, count = lower_rows(source)
    if extra_reader:
        assert count == 0 and lowered == source
    else:
        assert count == 1 and '"vector.broadcast"' in lowered
        assert '"memref_ext.broadcast_start"' not in lowered
        assert lower_rows(lowered) == (lowered, 0)
    # An incomplete match leaves the original program available to the backend.
    assert lower_paired_direct(source)[0] == source
