"""Observe actual lowering decisions. Optional overrides are research diagnostics only."""
import inspect
import json
from torch._inductor import ir
from torch._inductor.virtualized import V


def install(out, select, intervene):
    events = []
    reuse_original = ir.StorageBox.should_realize_on_reuse
    large_original = ir.Loops.has_large_inner_fn
    hint_original = ir.StorageBox.realize_hint
    reads_original = ir.StorageBox.has_exceeded_max_reads

    def fx():
        return getattr(V.graph, "current_node", None)

    def fields(box):
        n = fx()
        origin = getattr(box, "origin_node", None)
        return {"node": getattr(n, "name", None), "op": str(getattr(n, "target", None)),
                "users": {x.name: str(x.target) for x in getattr(n, "users", {})},
                "origin": getattr(origin, "name", None), "origin_op": str(getattr(origin, "target", None))}

    def reuse(box, users, *, graph_reuse=True):
        result = reuse_original(box, users, graph_reuse=graph_reuse)
        if not isinstance(box.data, (ir.Pointwise, ir.Reduction)):
            return result
        row = fields(box.data)
        users_fx = set(row["users"].values())
        eligible = (result and select == "activation" and graph_reuse
                    and "aten.gt.Scalar" in users_fx and "aten.where.self" in users_fx)
        row.update(predicate="should_realize_on_reuse", users_count=users, stock=result,
                   reads=box.num_reads(), opcount=box.data.inner_fn_opcount().num_ops,
                   graph_reuse=graph_reuse, override=bool(eligible and intervene))
        events.append(row)
        return False if eligible and intervene else result

    def large(loop, threshold=None):
        result = large_original(loop, threshold)
        row = fields(loop)
        op, origin = row["op"], row["origin_op"]
        eligible = (select == "rope" and result and threshold is None
                    and (op == "aten.cat.default" or origin == "aten.cat.default")
                    and loop.inner_fn_opcount().num_ops == 31)
        if result or eligible:
            row.update(predicate="has_large_inner_fn", threshold=loop.get_realize_opcount_threshold(threshold),
                       opcount=loop.inner_fn_opcount().num_ops, stock=result, override=bool(eligible and intervene))
            events.append(row)
        return False if eligible and intervene else result

    def reads(box):
        result = reads_original(box)
        if result:
            row = fields(box.data)
            row.update(predicate="has_exceeded_max_reads", stock=result)
            events.append(row)
        return result

    def hint(box):
        before = type(box.data).__name__
        row = fields(box.data)
        res = hint_original(box)
        row.update(predicate="realize_hint", before=before, after=type(box.data).__name__)
        events.append(row)
        return res

    methods = ((ir.StorageBox, "should_realize_on_reuse", reuse),
               (ir.Loops, "has_large_inner_fn", large),
               (ir.StorageBox, "has_exceeded_max_reads", reads),
               (ir.StorageBox, "realize_hint", hint))
    with (out / "installed_predicates.txt").open("w") as target:
        for cls, name, wrap in methods:
            old = getattr(cls, name)
            source, line = inspect.getsourcelines(old)
            target.write(f"{inspect.getsourcefile(old)}:{line}\n" + "".join(source) + "\n")
            setattr(cls, name, wrap)
    return events
