"""Run prediction head or all 24 layers of google/mobilebert-uncased in FP32."""
import argparse
import contextlib
import copy
import gzip
import json
import os
import random
import sys
import time
import types
from pathlib import Path

import torch
from torch._inductor import config
from transformers import MobileBertForPreTraining

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiment1"))
from instrument import disable_target, observe_target

# Chosen before inspecting logits, to permit FP32 accumulation and cancellation
# through 24 transformer layers. Integer input IDs and output metadata are exact.
ATOL = 0.0005
RTOL = 0.0001
PAIRS = (("A_eager", "B_eager"), ("A_eager", "A_compiled"),
         ("A_eager", "B_compiled"), ("A_compiled", "B_compiled"))


def moved_reshape(self, hidden_states):
    hidden_states = self.transform(hidden_states)
    weight = torch.cat([self.decoder.weight.t(), self.dense.weight], dim=0)
    flat = hidden_states.reshape(-1, weight.shape[0])
    flat = flat.matmul(weight) + self.decoder.bias
    return flat.reshape(*hidden_states.shape[:-1], weight.shape[1])


class Full(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, mask):
        output = self.model(input_ids=x, attention_mask=mask)
        return output.prediction_logits, output.seq_relationship_logits


def make_inputs(scope, model, seed, seq, edge=False):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    if scope == "head":
        x = torch.randn((2, seq, model.config.hidden_size), device="cuda", generator=generator)
        x *= {1: 1.0, 2: 0.1, 3: 10.0}.get(seed, 1.0)
        if edge:
            x[0, :3] = 0.0
            x[0, 0] = -0.0
            x[0, 1, 0] = float("nan")
            x[0, 2, 0] = float("inf")
        return (x,)
    ids = torch.randint(1, model.config.vocab_size, (2, seq), device="cuda", generator=generator)
    mask = torch.ones_like(ids)
    if edge:
        ids[0, -4:] = 0
        mask[0, -4:] = 0
    return (ids, mask)


def compare(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        raise RuntimeError("Output metadata changed")
    diff = (a.double() - b.double()).abs()
    finite = a.isfinite() & b.isfinite()
    rel = torch.where(a == 0, torch.where(diff == 0, 0., float("inf")), diff / a.double().abs())
    different = (a.contiguous().view(torch.int32) != b.contiguous().view(torch.int32)).sum().item()
    def maxfinite(tensor):
        if not finite.any().item():
            return None
        x = tensor[finite].max().item()
        return x if x != float("inf") else "Infinity"
    return dict(shape=list(a.shape), dtype=str(a.dtype), total=a.numel(), bit_different=different,
                bit_difference_rate=different/a.numel(), bit_equal=different == 0,
                max_abs_finite_pairs=maxfinite(diff), max_rel_finite_pairs=maxfinite(rel),
                nonfinite_a=(~a.isfinite()).sum().item(), nonfinite_b=(~b.isfinite()).sum().item(),
                nonfinite_class_mismatch=((a.isnan() != b.isnan()) | (a.isposinf() != b.isposinf())
                                          | (a.isneginf() != b.isneginf())).sum().item(),
                close=torch.allclose(a,b,atol=ATOL,rtol=RTOL,equal_nan=True))


@torch.inference_mode()
def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(913)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, info = MobileBertForPreTraining.from_pretrained(args.checkpoint, local_files_only=True,
                                                            output_loading_info=True)
    info = {k: sorted(v) if isinstance(v,set) else v for k,v in info.items()}
    (out / "weights.json").write_text(json.dumps(info, indent=2, default=str))
    assert not any(info.values()), info
    model = model.cuda().eval()
    clone = copy.deepcopy(model)
    clone.cls.predictions.forward = types.MethodType(moved_reshape, clone.cls.predictions)
    eager = {"A":model.cls.predictions, "B":clone.cls.predictions} if args.scope == "head" else {
        "A": Full(model).eval(), "B": Full(clone).eval()}
    inputs = make_inputs(args.scope,model,1,args.seq)
    compiled = {}
    first = {}
    compile_order = ["A", "B"] if args.rep % 2 == 0 else ["B", "A"]
    for label in compile_order:
        fn = eager[label]
        with contextlib.ExitStack() as stack:
            if args.job == "trace":
                config.trace.enabled = True
                config.trace.debug_dir = str((out / ("trace-"+label)).resolve())
                config.force_disable_caches = True
                fp = stack.enter_context(gzip.open(out / ("matcher-"+label+".jsonl.gz"), "wt"))
                def emit(event, **data):
                    fp.write(json.dumps(dict(event=event, **data))+"\n")
                stack.enter_context(observe_target(emit, off=args.setting=="off"))
            elif args.setting == "off":
                stack.enter_context(disable_target())
            start = time.perf_counter()
            compiled[label] = torch.compile(fn, fullgraph=True, dynamic=False, backend="inductor")
            compiled[label](*inputs)
            torch.cuda.synchronize()
            first[label] = time.perf_counter()-start
    (out / "first_call_seconds.json").write_text(json.dumps(first))
    if args.job in ("check", "trace"):
        for seed in [1,2,3,4]:
            inp = make_inputs(args.scope,model,seed,args.seq,edge=seed==4)
            vals = {k+"_eager":m(*inp) for k,m in eager.items()}
            vals.update({k+"_compiled":m(*inp) for k,m in compiled.items()})
            for a,b in PAIRS:
                aa = vals[a] if isinstance(vals[a],tuple) else (vals[a],)
                bb = vals[b] if isinstance(vals[b],tuple) else (vals[b],)
                for i,(x,y) in enumerate(zip(aa,bb,strict=True)):
                    log(dict(seed=seed,seq=args.seq,edge=seed==4,output=i,ref=a,other=b,
                             atol=ATOL,rtol=RTOL,**compare(x,y)), out/"correctness.jsonl")
        if args.job == "trace":
            for label,fn in compiled.items():
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                         torch.profiler.ProfilerActivity.CUDA]) as prof:
                    fn(*inputs)
                    torch.cuda.synchronize()
                kernels=[dict(name=e.name,duration_us=e.time_range.elapsed_us()) for e in prof.events()
                         if e.device_type == torch.autograd.DeviceType.CUDA]
                (out/("kernels-"+label+".json")).write_text(json.dumps(kernels))
    else:
        rng = random.Random(3826 + args.rep)
        for _ in range(30):
            for fn in compiled.values():
                fn(*inputs)
        torch.cuda.synchronize()
        for block in range(20):
            order = ["A", "B", "A_control"]
            rng.shuffle(order)
            for label in order:
                fn = compiled["A" if label=="A_control" else label]
                start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                count = 20 if args.scope=="head" else 6
                torch.cuda.synchronize()
                wall = time.perf_counter_ns()
                start.record()
                for _ in range(count):
                    fn(*inputs)
                end.record()
                end.synchronize()
                host = (time.perf_counter_ns()-wall)/count/1000
                log(dict(rep=args.rep,block=block,label=label,scope=args.scope,setting=args.setting,
                         effective_calls=count,seq=args.seq,cuda_us=start.elapsed_time(end)*1000/count,
                         host_us=host), out/"timings.jsonl")


def log(data, dest):
    with dest.open("a") as fp:
        fp.write(json.dumps(data, allow_nan=False)+"\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--scope", choices=["head","full"], required=True)
    p.add_argument("--setting", choices=["on","off"], required=True)
    p.add_argument("--job", choices=["trace","check","time"], required=True)
    p.add_argument("--rep", type=int, default=0)
    p.add_argument("--seq", type=int, default=64)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    run(p.parse_args())
