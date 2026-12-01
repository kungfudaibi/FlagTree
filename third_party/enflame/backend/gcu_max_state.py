"""Reuse the private running-maximum buffers carried by the paired Direct loop."""

from mlir import ir
from .gcu_row_broadcast import _constant, _users, _walk


def _plan(loop, index, ops):
    body = loop.regions[0].blocks[0]
    initial = loop.operands[index + 3]
    carried = body.arguments[index + 1]
    end = ops[-1]
    dst = end.operands[index]
    if str(dst.type) != "memref<8xf32>" or list(loop.results[index].uses):
        return None
    if not isinstance(initial.owner, ir.Operation) or initial.owner.name != "memref.alloc":
        return None
    if sorted(op.name for op in _users(initial)) != ["memref.dealloc", "memref_ext.slice_start", "scf.for"]:
        return None
    if not isinstance(dst.owner, ir.Operation) or dst.owner.name != "memref.alloc":
        return None
    uses = _users(dst)
    if sorted(op.name for op in uses) != ["memref.dma_start", "scf.yield"] or end not in uses:
        return None
    dma = next(op for op in uses if op.name == "memref.dma_start")
    if dma.block != body or len(dma.operands) != 7:
        return None
    tmp, src_offset, destination, dst_offset, size, tag, slot = dma.operands
    if destination != dst or (_constant(src_offset), _constant(dst_offset), _constant(size)) != (0, 0, 8):
        return None
    if not isinstance(tmp.owner, ir.Operation) or tmp.owner.name != "memref.alloc" or tmp.type != dst.type:
        return None
    if (
        len({tmp, dst, initial}) != 3
        or tmp.owner.block != loop.block
        or dst.owner.block != loop.block
        or not tmp.owner.is_before_in_block(loop)
        or not dst.owner.is_before_in_block(loop)
    ):
        return None
    wait = ops[ops.index(dma) + 1]
    if wait.name != "memref.dma_wait" or list(wait.operands) != [tag, slot, size]:
        return None
    reads = _users(carried)
    if len(reads) != 2 or any(op.name != "vector.load" or op.block != body for op in reads):
        return None
    first, last = sorted(reads, key=ops.index)
    if list(first.operands) != list(last.operands) or first.result.type != last.result.type:
        return None
    users = _users(tmp)
    if sorted(op.name for op in users) != [
        "memref.dma_start",
        "memref.reinterpret_cast",
        "vector.load",
        "vector.store",
    ]:
        return None
    if any(op.block != body for op in users):
        return None
    writer = next(op for op in users if op.name == "vector.store")
    view = next(op for op in users if op.name == "memref.reinterpret_cast")
    load = next(op for op in users if op.name == "vector.load")
    if not (
        first.is_before_in_block(writer)
        and writer.is_before_in_block(last)
        and writer.is_before_in_block(load)
        and writer.is_before_in_block(view)
        and writer.is_before_in_block(dma)
    ):
        return None
    aliases = _users(view.result)
    if len(aliases) != 1 or aliases[0].name != "memref_ext.broadcast_start" or aliases[0].operands[1] != view.result:
        return None
    if (
        writer.operands[1] != tmp
        or _constant(writer.operands[2]) != 0
        or _constant(first.operands[1]) != 0
        or writer.operands[0].type != first.result.type
    ):
        return None
    return first, last, wait, dma, tmp, dst, carried


def update_max_in_place(source):
    with ir.Context() as ctx:
        ctx.allow_unregistered_dialects = True
        module = ir.Module.parse(source)
        matched = 0
        for loop in [op for op in _walk(module.operation) if op.name == "scf.for"]:
            body = loop.regions[0].blocks[0]
            ops = [op.operation for op in body.operations]
            if not ops or ops[-1].name != "scf.yield":
                continue
            indices = [i for i, v in enumerate(ops[-1].operands) if str(v.type) == "memref<8xf32>"]
            plans = [_plan(loop, i, ops) for i in indices]
            if len(plans) != 2 or not all(plans):
                continue
            for first, last, wait, dma, tmp, dst, carried in plans:
                last.result.replace_all_uses_with(first.result)
                last.erase()
                wait.erase()
                dma.erase()
                for buffer in (tmp, dst):
                    alloc = buffer.owner
                    buffer.replace_all_uses_with(carried)
                    alloc.erase()
                matched += 1
        if not matched:
            return source, 0
        module.operation.verify()
        return module.operation.get_asm(print_generic_op_form=True), matched
