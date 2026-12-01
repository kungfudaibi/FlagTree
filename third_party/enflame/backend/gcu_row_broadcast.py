"""Replace synchronous private [8,1] -> [8,128] row temporaries in GCU IR."""

from mlir import ir


def _walk(op):
    for region in op.regions:
        for block in region.blocks:
            for child in block.operations:
                yield child.operation
                yield from _walk(child.operation)


def _users(value):
    return [use.owner.operation for use in value.uses]


def _view(value, sizes, strides):
    cast = value.owner
    if not isinstance(cast, ir.Operation) or cast.name != "memref.reinterpret_cast":
        return False
    return (
        len(cast.operands) == 1
        and list(cast.attributes["static_offsets"]) == [0]
        and list(cast.attributes["static_sizes"]) == sizes
        and list(cast.attributes["static_strides"]) == strides
    )


def _constant(value):
    op = value.owner
    if isinstance(op, ir.Operation) and op.name == "arith.constant":
        value = op.attributes["value"]
        if ir.IntegerAttr.isinstance(value):
            return ir.IntegerAttr(value).value


def _rewrite(op):
    if len(op.operands) != 4 or op.parent.name != "scf.for":
        return False
    dst, src, tag, slot = op.operands
    if (str(dst.type), str(src.type)) != ("memref<8x128xf32>", "memref<8x1xf32>"):
        return False
    alloc = dst.owner
    if not isinstance(alloc, ir.Operation) or alloc.name != "memref.alloc" or not _view(src, [8, 1], [1, 1]):
        return False
    state = src.owner.operands[0]
    if str(state.type) != "memref<8xf32>":
        return False
    uses = _users(dst)
    if sorted(u.name for u in uses) != ["memref.dealloc", "memref.reinterpret_cast", op.name]:
        return False
    flat = next(u for u in uses if u.name == "memref.reinterpret_cast")
    release = next(u for u in uses if u.name == "memref.dealloc")
    ops = [o.operation for o in op.block.operations]
    wait = ops[ops.index(op) + 1]
    if (
        wait.name != "memref.dma_wait"
        or list(wait.operands)[:2] != [tag, slot]
        or _constant(wait.operands[2]) != 8
        or not _view(flat.result, [1024], [1])
    ):
        return False
    loads = _users(flat.result)
    if not loads or release.block != op.block or flat.block != op.block:
        return False
    rows = {}
    for load in loads:
        if (
            load.block != op.block
            or load.name != "vector.load"
            or len(load.operands) != 2
            or str(load.result.type) != "vector<128xf32>"
            or not wait.is_before_in_block(load)
            or not load.is_before_in_block(release)
        ):
            return False
        index = _constant(load.operands[1])
        if index is None or not 0 <= index < 1024 or index % 128:
            return False
        rows[load] = index // 128
    # Forward an SSA value only if the private state has a single writer and no aliases.
    packed = None
    writer = None
    if isinstance(state.owner, ir.Operation) and state.owner.name == "memref.alloc":
        uses = _users(state)
        if sorted(u.name for u in uses) == ["memref.dealloc", "memref.reinterpret_cast", "vector.store"]:
            writer = next(u for u in uses if u.name == "vector.store")
            if (
                writer.block == op.block
                and writer.is_before_in_block(op)
                and _constant(writer.operands[2]) == 0
                and len(_users(src)) == 1
                and str(writer.operands[0].type) == "vector<128xf32>"
            ):
                packed = writer.operands[0]
    last_read = max(ops.index(load) for load in loads)
    read_only = {"gcu.border", "memref.alloc", "memref.reinterpret_cast", "vector.load"}
    if packed is None and any(item.name not in read_only for item in ops[ops.index(wait) + 1 : last_read]):
        return False
    # Read just before each consumer. A forwarded SSA value is immutable. For
    # a memory-backed row, require the above write- and release-free interval.
    scalar = ir.F32Type.get()
    for load, row in rows.items():
        with ir.Location.unknown(), ir.InsertionPoint(load):
            if packed is not None:
                lane = ir.Operation.create(
                    "vector.extract",
                    results=[scalar],
                    operands=[packed],
                    attributes={"static_position": ir.DenseI64ArrayAttr.get([row])},
                ).result
            else:
                index = ir.IndexType.get()
                offset = ir.Operation.create(
                    "arith.constant", results=[index], attributes={"value": ir.IntegerAttr.get(index, row)}
                ).result
                lane = ir.Operation.create(
                    "memref.load",
                    results=[scalar],
                    operands=[state, offset],
                    attributes={"nontemporal": ir.BoolAttr.get(False)},
                ).result
            value = ir.Operation.create("vector.broadcast", results=[load.result.type], operands=[lane]).result
        load.result.replace_all_uses_with(value)
        load.erase()
    for dead in (flat, release, wait, op, alloc):
        dead.erase()
    if packed is not None:
        dead_release = next(u for u in _users(state) if u.name == "memref.dealloc")
        src.owner.erase()
        writer.erase()
        dead_release.erase()
        state.owner.erase()
    return True


def lower_rows(source):
    with ir.Context() as ctx:
        ctx.allow_unregistered_dialects = True
        module = ir.Module.parse(source)
        starts = [op for op in _walk(module.operation) if op.name == "memref_ext.broadcast_start"]
        count = sum(_rewrite(op) for op in starts)
        if not count:
            return source, 0
        module.operation.verify()
        return module.operation.get_asm(print_generic_op_form=True), count
