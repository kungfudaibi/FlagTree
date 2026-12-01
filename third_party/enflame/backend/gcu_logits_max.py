"""Forward the visible and masked FP32 logits into their per-row maximum reductions."""

from mlir import ir
from .gcu_row_broadcast import _constant, _users, _view, _walk


def _rows_written(tile, select, block):
    if not isinstance(tile.owner, ir.Operation) or tile.owner.name != "memref.alloc":
        return None
    users = _users(tile)
    if (
        sorted(op.name for op in users) != ["arith.select", "memref.dealloc", "memref.reinterpret_cast"]
        or select not in users
    ):
        return None
    flat = next(op for op in users if op.name == "memref.reinterpret_cast")
    if not _view(flat.result, [1024], [1]):
        return None
    writes = {}
    for user in _users(flat.result):
        if user.name == "vector.load":
            continue
        if (
            user.name != "vector.store"
            or user.block != block
            or len(user.operands) != 3
            or user.operands[1] != flat.result
            or str(user.operands[0].type) != "vector<128xf32>"
        ):
            return None
        offset = _constant(user.operands[2])
        if offset is None or offset % 128 or offset // 128 in writes:
            return None
        writes[offset // 128] = user
    return writes if set(writes) == set(range(8)) else None


def _rewrite(view):
    if not _view(view.result, [1, 8, 128], [1024, 128, 1]) or view.parent.name != "scf.for":
        return False
    selected = view.operands[0]
    select = selected.owner
    if not isinstance(select, ir.Operation) or select.name != "arith.select":
        return False
    # All accesses through the selected alias must be reads.
    for alias in _users(selected):
        if alias.name != "memref.reinterpret_cast" or any(op.name != "vector.load" for op in _users(alias.result)):
            return False
    cond, masked, visible = select.operands
    branches = [
        op
        for op in _users(cond)
        if op.name == "scf.if"
        and op.block == view.block
        and select.is_before_in_block(op)
        and op.is_before_in_block(view)
    ]
    if len(branches) != 1:
        return False
    branch = branches[0]
    before = _rows_written(visible, select, branch.block)
    inside = _rows_written(masked, select, branch.regions[0].blocks[0])
    if not inside or not before or not all(op.is_before_in_block(branch) for op in before.values()):
        return False
    rows = {}
    buffer = None
    for load in _users(view.result):
        if load.name != "vector.load" or len(load.operands) != 4 or str(load.result.type) != "vector<128xf32>":
            return False
        indices = list(load.operands)[1:]
        z, row, z2 = map(_constant, indices)
        reductions = _users(load.result)
        if z != 0 or z2 != 0 or row not in before or row in rows or len(reductions) != 1:
            return False
        red = reductions[0]
        if (
            red.name != "vector.reduction"
            or str(red.attributes["kind"]) != "#vector.kind<maxnumf>"
            or len(red.operands) != 1
        ):
            return False
        stores = _users(red.result)
        if len(stores) != 1 or stores[0].name != "memref.store" or list(stores[0].operands)[2:] != indices:
            return False
        store = stores[0]
        if any(op.block != branch.block for op in (load, red, store)):
            return False
        if buffer is not None and buffer != store.operands[1]:
            return False
        buffer = store.operands[1]
        rows[row] = (load, red, store)
    if len(rows) != 8 or not _view(buffer, [1, 8, 1], [8, 1, 1]):
        return False
    cast = buffer.owner
    alloc = cast.operands[0].owner
    if (
        not isinstance(alloc, ir.Operation)
        or alloc.name != "memref.alloc"
        or len(alloc.operands)
        or alloc.block != branch.block
        or not branch.is_before_in_block(alloc)
    ):
        return False
    ops = [o.operation for o in branch.block.operations]
    first = min(before.values(), key=ops.index)
    for _, _, store in rows.values():
        # The cloned stores need indices already defined before both producers.
        for value in list(store.operands)[2:]:
            owner = value.owner
            if owner.block == first.block and not owner.is_before_in_block(first):
                return False
    alloc.move_before(first)
    cast.move_before(first)
    for row, (load, red, store) in rows.items():
        for producer in (before[row], inside[row]):
            with ir.InsertionPoint(producer):
                reduced = red.clone()
                reduced.operands[0] = producer.operands[0]
                reduced.move_after(producer)
                saved = store.clone()
                saved.operands[0] = reduced.result
                saved.move_after(reduced)
        store.erase()
        red.erase()
        load.erase()
    view.erase()
    return True


def forward_row_max(source):
    with ir.Context() as ctx:
        ctx.allow_unregistered_dialects = True
        module = ir.Module.parse(source)
        views = [
            op
            for op in _walk(module.operation)
            if op.name == "memref.reinterpret_cast" and str(op.result.type) == "memref<1x8x128xf32>"
        ]
        count = sum(_rewrite(view) for view in views)
        if not count:
            return source, 0
        module.operation.verify()
        return module.operation.get_asm(print_generic_op_form=True), count
