"""Invoke one stage from a fresh process. See README.md for commands."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import random
import statistics
import time

import torch
from torch._dynamo.utils import counters
from torch._inductor import config, metrics
from blocks import Attention, Block


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, default=str))


def configure(out, trace):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config.compile_threads = 1
    config.max_autotune = False
    config.triton.cudagraphs = False
    config.trace.enabled = trace
    if trace:
        config.trace.debug_dir = str(out / "trace")
        config.force_disable_caches = True


def model_pair(case):
    torch.manual_seed(0)
    if case == "activation":
        a = Block(lambda z: torch.where(z > 0, z, torch.zeros_like(z)))
        b = Block(torch.relu)
    else:
        a = Attention(True)
        b = Attention(False)
    b.load_state_dict(a.state_dict())
    return [m.cuda().eval() for m in (a, b)]


def inputs(case, seed=0, secondary=False, scale=1.0):
    dims = {"activation":((2,116,28,28),(1,116,14,14)), "rope":((2,128,512),(1,31,512))}
    return torch.randn(dims[case][int(secondary)], device="cuda",
                       generator=torch.Generator(device="cuda").manual_seed(seed)) * scale


def compile_fn(model):
    return torch.compile(model, backend="inductor", fullgraph=True, dynamic=False)


def profile_once(fn, x, path):
    from torch.profiler import profile, ProfilerActivity
    try:
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            result = fn(x)
            torch.cuda.synchronize()
        dev = sorted([e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA],
                     key=lambda e: e.time_range.start)
        events = [{"name":e.name,"us":e.time_range.elapsed_us()} for e in dev]
        dump(path / "gpu_events.json", {"events":events,"device_activity_us":sum(e["us"] for e in events),
                                       "kernel_us_excluding_memory_api":sum(e["us"] for e in events if not e["name"].lower().startswith(("memcpy","memset","[cuda memcpy","[cuda memset"))),
                                       "output_shape":list(result.shape)})
        prof.export_chrome_trace(str(path / "profile.json"))
    except Exception as exc:
        dump(path / "profile_error.json", {"exception":repr(exc)})


def probe(case, selected, diagnostic, out):
    from predicates import install
    events = install(out, case, diagnostic)
    a,b = model_pair(case)
    target = a if selected == "A" else b
    x = inputs(case)
    before = time.perf_counter()
    fn = compile_fn(target)
    fn(x)
    torch.cuda.synchronize()
    dump(out / "compile.json", {"case":case, "variant":selected, "intervene":diagnostic,
          "compiled_first_call_s":time.perf_counter()-before, "kernels_generated":metrics.generated_kernel_count,
          "torch":torch.__version__, "commit":torch.version.git_version, "cuda_device":torch.cuda.get_device_name(),
          "counter":{group:dict(v) for group,v in counters.items()},
          "fx_source":str(Path(__file__).with_name("blocks.py"))})
    dump(out / "decisions.json", events)
    profile_once(fn,x,out)


def compare(ref, y):
    ref, y = ref.detach(), y.detach()
    bits = (ref.contiguous().view(torch.int32) != y.contiguous().view(torch.int32)).sum().item()
    finite = torch.isfinite(y) & torch.isfinite(ref)
    ref64, y64 = ref[finite].double(), y[finite].double()
    diff = (ref64-y64).abs()
    nz = ref64 != 0
    rel = (diff[nz]/ref64[nz].abs()).max().item() if nz.any() else 0
    if ((~nz) & (diff != 0)).any(): rel = "infinity"
    return {"shape":list(ref.shape),"comparison_shape":list(y.shape),"dtype":str(ref.dtype),"comparison_dtype":str(y.dtype),
            "max_abs_finite":diff.max().item() if diff.numel() else None, "max_rel_finite":rel if diff.numel() else None,
            "close_equal_nan":torch.allclose(y,ref,rtol=1e-4,atol=1e-5,equal_nan=True),
            "bit_exact":bits==0,"different_bits_elements":bits,"different_fraction":bits/ref.numel(),
            "finite_pairs":int(finite.sum()),"nonfinite_class_mismatch":int(((torch.isnan(y)!=torch.isnan(ref)) |
               (torch.isposinf(y)!=torch.isposinf(ref)) | (torch.isneginf(y)!=torch.isneginf(ref))).sum())}


def check(case, out):
    a,b = model_pair(case)
    f,g = compile_fn(a),compile_fn(b)
    rows = []
    for secondary in (False,True):
        test_data = []
        for seed in (0,1,31):
            for scale in (.25,1.,8.):
                test_data.append((f"seed={seed},scale={scale}",inputs(case,seed,secondary,scale)))
        for edge,val in (("zero",0.),("signed-zero",-0.),("negative",-2.),("NaN",math.nan),("+Inf",math.inf),("-Inf",-math.inf)):
            x = inputs(case,0,secondary)
            if math.isfinite(val): x.fill_(val)
            else: x.reshape(-1)[0] = val
            test_data.append((edge,x))
        for desc,x in test_data:
            ae,be,ac,bc = a(x),b(x),f(x),g(x)
            for name,ref,y in (("Ae-Be",ae,be),("Ae-Ac",ae,ac),("Ae-Bc",ae,bc),("Ac-Bc",ac,bc)):
                rows.append({"input":desc,"input_shape":list(x.shape),"pair":name,**compare(ref,y)})
    dump(out / "checks.json",rows)
    if case == "activation":
        v=torch.tensor([0.,-0.,-3.,2.,math.nan,math.inf,-math.inf],device="cuda")
        activations={"where":lambda z:torch.where(z>0,z,torch.zeros_like(z)), "relu":torch.relu,
                     "mul":lambda z:z*(z>0).to(z.dtype)}
        edges={}
        for name,op in activations.items():
            for mode,fn in (("eager",op),("compiled",compile_fn(op))):
                r=fn(v)
                edges[f"{name}/{mode}"]=[f"0x{n & 0xffffffff:08x}" for n in r.view(torch.int32).tolist()]
        dump(out / "activation_edge_bits.json",edges)


def graph_capture(fn, x, inner):
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(inner):
            y = fn(x)
    return g, y


def time_cases(case, pid, out):
    a,b = model_pair(case)
    x = inputs(case)
    f,g = compile_fn(a),compile_fn(b)
    for _ in range(30):
        f(x); g(x)
    torch.cuda.synchronize()
    inner = 24
    graphs = [graph_capture(h, x, inner) for h in (f,g)]
    comparators = {"A":(f,graphs[0][0]),"B":(g,graphs[1][0]),"A2":(f,graphs[0][0])}
    rng=random.Random(117+pid)
    for _ in range(30):
        graphs[0][0].replay(); graphs[1][0].replay()
    torch.cuda.synchronize()
    rows=[]
    for block in range(18):
        kinds=["graph","direct"]
        rng.shuffle(kinds)
        for kind in kinds:
            variants=list(comparators)
            rng.shuffle(variants)
            for pos,label in enumerate(variants):
                func,graph=comparators[label]
                st,en=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize()
                t=time.perf_counter_ns()
                st.record()
                if kind=="graph": graph.replay()
                else:
                    for _ in range(inner): func(x)
                en.record()
                en.synchronize()
                host_us=(time.perf_counter_ns()-t)/1000/inner
                rows.append({"case":case,"pid":pid,"block":block,"kind":kind,"order":pos,"variant":label,
                             "inner":inner,"event_us":st.elapsed_time(en)*1000/inner,"host_us":host_us})
    with (out / "times.csv").open("w") as io:
        writer=csv.DictWriter(io,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("case",choices=["activation","rope"])
    parser.add_argument("stage",choices=["probe","check","time"])
    parser.add_argument("out",type=Path)
    parser.add_argument("--variant",choices=["A","B"],default="A")
    parser.add_argument("--diagnostic",action="store_true")
    parser.add_argument("--pid",type=int,default=0)
    args=parser.parse_args(); args.out=args.out.resolve();args.out.mkdir(parents=True,exist_ok=True)
    configure(args.out,args.stage=="probe")
    with torch.inference_mode():
        if args.stage=="probe":probe(args.case,args.variant,args.diagnostic,args.out)
        elif args.stage=="check":check(args.case,args.out)
        else:time_cases(args.case,args.pid,args.out)
