"""Pipeline the read-only packed-K input of the paired GCU300 Direct kernel."""

from mlir import ir


from .gcu_row_broadcast import _constant, _walk


def _single(ops):
    items = list(ops)
    return items[0] if len(items) == 1 else None


def _transfer(block_ops, tile):
    return _single(op for op in block_ops if op.name == "memref_ext.slice_start" and op.operands[0] == tile)


def _wait(ops, dma):
    pair = list(dma.operands)[-2:]
    return _single(op for op in ops if op.name == "memref.dma_wait" and list(op.operands)[:2] == pair)


def _address(source, body, dma):
    pages, address = set(), set()
    pure = {"arith.addi", "arith.muli", "arith.index_cast", "gcu.int2ptr", "gcu.ptr2memref", "memref.reinterpret_cast"}

    def visit(v):
        if v in list(body.arguments):
            pages.add(v)
            return True
        op = v.owner
        if not isinstance(op, ir.Operation) or op.block != body:
            return True
        if op.name not in pure or not op.is_before_in_block(dma) or len(op.results) != 1:
            return False
        address.add(op)
        return all(visit(x) for x in op.operands)

    if not visit(source) or len(pages) != 1 or not address:
        return None
    page = pages.pop()
    if page == body.arguments[0]:
        return None
    if any(use.owner.operation not in address | {dma} for op in address for use in op.result.uses):
        return None
    return page, [op.operation for op in body.operations if op.operation in address]


def _schedule(loop):
    body = loop.regions[0].blocks[0]
    ops = [v.operation for v in body.operations]
    qks = [
        op
        for op in ops
        if op.name == "gcu.matmul"
        and list(op.attributes["operandSegmentSizes"]) == [1, 1, 1, 0, 0]
        and str(op.operands[2].type) == "memref<128x128xbf16>"
    ]
    if len(qks) != 2:
        return False
    a, b = qks
    begin, end, step = list(loop.operands)[:3]
    if str(end.type) != "i32" or (_constant(begin), _constant(step)) != (0, 1):
        return False
    tile = a.operands[2]
    alloc = tile.owner
    dma = _transfer(ops, tile)
    second = _transfer(ops, b.operands[2])
    release = _single(op for op in ops if op.name == "memref.dealloc" and op.operands[0] == tile)
    if not dma or not second or not release or not isinstance(alloc, ir.Operation) or alloc.name != "memref.alloc":
        return False
    if set(u.owner.operation for u in tile.uses) != {dma, a, release} or len(alloc.operands) != 0:
        return False
    if not (ops.index(dma) < ops.index(a) < ops.index(release) < ops.index(b) and ops.index(second) < ops.index(a)):
        return False
    wait_a = _wait(ops[ops.index(dma) + 1 : ops.index(a)], dma)
    wait_b = _wait(ops[ops.index(a) + 1 : ops.index(b)], second)
    if not wait_a or not wait_b:
        return False
    tag = dma.operands[-2]
    outer = [o.operation for o in loop.block.operations]
    before = outer[: outer.index(loop)]
    # Select slot 4 only when drained before the loop, with no in-loop users.
    prior = [
        op
        for op in before
        if tag in op.operands and any(_constant(x) == 4 and str(x.type) == "index" for x in op.operands)
    ]
    if (
        not prior
        or prior[-1].name != "memref.dma_wait"
        or prior[-1].operands[0] != tag
        or _constant(prior[-1].operands[1]) != 4
    ):
        return False
    slot = prior[-1].operands[1]
    for op in _walk(loop):
        if tag in op.operands:
            # Decline indirect/unknown users and dynamically selected DMA slots.
            if op.name == "memref.dma_wait":
                ix = 1
            elif op.name in {
                "memref_ext.slice_start",
                "memref_ext.broadcast_start",
                "memref_ext.deslice_start",
                "memref.dma_start",
            }:
                ix = -1
            else:
                return False
            if op.name == "memref.dma_start":
                ix = list(op.operands).index(tag) + 1
            if _constant(op.operands[ix]) in (4, None):
                return False
    dep = _address(dma.operands[1], body, dma)
    if dep is None:
        return False
    page, address = dep
    pos = list(body.arguments).index(page) - 1
    initial = loop.operands[pos + 3]
    following = ops[-1].operands[pos]
    if (
        not isinstance(following.owner, ir.Operation)
        or following.owner.block != body
        or not following.owner.is_before_in_block(wait_b)
    ):
        return False

    def conditional_submit(left, right, page_value):
        cond = ir.Operation.create(
            "arith.cmpi",
            results=[ir.IntegerType.get_signless(1)],
            operands=[left, right],
            attributes={"predicate": ir.IntegerAttr.get(ir.IntegerType.get_signless(64), 2)},
        )
        branch = ir.Operation.create("scf.if", operands=[cond.result], regions=2)
        block = ir.Block.create_at_start(branch.regions[0], [])
        with ir.InsertionPoint(block):
            mapping = {page: page_value}
            for old in [*address, dma]:
                copy = old.clone()
                for j, v in enumerate(old.operands):
                    copy.operands[j] = mapping.get(v, v)
                if old == dma:
                    copy.operands[len(copy.operands) - 1] = slot
                else:
                    mapping[old.result] = copy.result
            ir.Operation.create("scf.yield")

    with ir.Location.unknown():
        alloc.move_before(loop)
        release.move_after(loop)
        with ir.InsertionPoint(loop):
            conditional_submit(begin, end, initial)
        with ir.InsertionPoint(wait_b):
            nxt = ir.Operation.create("arith.addi", results=[end.type], operands=[body.arguments[0], step])
            conditional_submit(nxt.result, end, following)
        wait_a.operands[1] = slot
        dma.erase()
        for op in reversed(address):
            op.erase()
    return True


def prefetch_packed_k(source):
    with ir.Context() as ctx:
        ctx.allow_unregistered_dialects = True
        module = ir.Module.parse(source)
        loops = [op for op in _walk(module.operation) if op.name == "scf.for"]
        matched = sum(_schedule(loop) for loop in loops)
        if not matched:
            return source, 0
        module.operation.verify()
        return module.operation.get_asm(print_generic_op_form=True), matched
