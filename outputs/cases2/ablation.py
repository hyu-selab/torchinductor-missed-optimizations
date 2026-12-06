"""Force only the corresponding BN result / completed Q and K RoPE results to be materialized."""
import argparse
from collections import Counter
from contextlib import contextmanager
import csv
from pathlib import Path
import random
import torch
from torch._inductor import config, ir, metrics
from torch._inductor.virtualized import V
from run_case import compare, compile_fn, configure, dump, graph_capture, inputs, model_pair, profile_once


@contextmanager
def select_boundary(case, enable_override, rows):
    old = ir.StorageBox.has_exceeded_max_reads

    def check(box):
        stock = old(box)
        n = getattr(V.graph, "current_node", None)
        if n is None or n.op != "call_function":
            return stock
        vals = n.meta.get("val")
        if not isinstance(vals, torch.Tensor):
            return stock
        shp = list(vals.shape)
        users = {str(u.target) for u in n.users}
        op = str(n.target)
        if case == "activation":
            selected = (op == "aten.add.Tensor" and shp[1:] == [58,28,28]
                        and users in ({"aten.gt.Scalar", "aten.where.self"}, {"aten.relu.default"}))
        else:
            selected = (op in {"aten.cat.default", "aten.add.Tensor"} and len(shp) == 4
                        and shp[2:] == [128,64] and (
                            (shp[1] == 8 and users == {"aten.expand.default"})
                            or (shp[1] == 4 and users == {"aten.unsqueeze.default"})))
        if selected:
            rows.append({"node":n.name,"target":str(n.target),"users":sorted(users),"shape":shp,
                         "type_before":type(box.data).__name__,"stock":stock,"off":enable_override})
            return True if enable_override else stock
        return stock
    ir.StorageBox.has_exceeded_max_reads = check
    try:
        yield
    finally:
        ir.StorageBox.has_exceeded_max_reads = old


def main(case, mode, out, trial):
    configure(out, mode == "trace")
    config.force_disable_caches = True
    a,b = model_pair(case)
    x = inputs(case)
    refs = [a(x),b(x)]
    states = ["A-on","B-on","A-off","B-off"]
    rng = random.Random(637+trial)
    rng.shuffle(states)
    graphs = {}
    for label in states:
        cell = out / label
        cell.mkdir(parents=True, exist_ok=True)
        torch._dynamo.reset()
        metrics.reset()
        if mode == "trace":
            config.trace.debug_dir = str(cell / "trace")
        is_b = label.startswith("B")
        fn = compile_fn(b if is_b else a)
        rows = []
        with select_boundary(case,label.endswith("off"),rows):
            y = fn(x)
            torch.cuda.synchronize()
            missing = 1 if case == "activation" else 2
            if len(set(row["node"] for row in rows)) != missing:
                raise AssertionError(f"boundary selector hit wrong FX nodes: {rows!r}")
            dump(cell / "boundary.json",rows)
            dump(cell / "compiled.json",{"generated_kernels":metrics.generated_kernel_count,
                 "check_Ae":compare(refs[0],y),"check_same_eager":compare(refs[int(is_b)],y)})
            if mode == "trace":
                profile_once(fn,x,cell)
            else:
                for _ in range(30): fn(x)
                graphs[label] = graph_capture(fn,x,24)
    if mode == "trace":
        return
    graphs["A2-on"] = graphs["A-on"]
    for _ in range(40):
        for gr,_ in graphs.values(): gr.replay()
    torch.cuda.synchronize()
    measured=[]
    for i in range(22):
        order = list(graphs)
        rng.shuffle(order)
        for pos, name in enumerate(order):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record(); graphs[name][0].replay(); end.record(); end.synchronize()
            measured.append({"case":case,"pid":trial,"block":i,"order":pos,"variant":name,
                             "event_us":start.elapsed_time(end)*1000/24})
    with (out / "times.csv").open("w") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(measured[0]))
        writer.writeheader()
        writer.writerows(measured)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("case",choices=["activation","rope"])
    p.add_argument("mode",choices=["trace","time"])
    p.add_argument("out",type=Path)
    p.add_argument("--trial",type=int,default=0)
    args=p.parse_args()
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    with torch.inference_mode():
        main(args.case,args.mode,out,args.trial)
