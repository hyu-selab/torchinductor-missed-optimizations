"""Correctness and uninstrumented timing. Run once per OS process."""
import argparse
import contextlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import time
import types

import torch
from torch._inductor import config
from torch._functorch import config as ft_config
from instrument import disable_target


def original(x, w, b):
    return x @ w.T + b


def move_reshape(x, w, b):
    flat = x.reshape(-1, w.shape[1])
    return ((flat @ w.T) + b).reshape(x.shape[0], x.shape[1], -1)


def native_api(x, w, b):
    return torch.nn.functional.linear(x, w, b)


SHAPES = [(2, 197, 192, 576), (1, 128, 128, 384), (4, 256, 256, 768)]
FUNCTIONS = {'A_on': original, 'B_on': move_reshape, 'C_on': native_api,
             'A_off': original, 'B_off': move_reshape}
ATOL, RTOL = 1e-4, 1e-5


def setup():
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.fp32_precision = 'ieee'
    torch.backends.cudnn.fp32_precision = 'ieee'
    config.triton.cudagraphs = False
    config.max_autotune = False
    config.max_autotune_gemm = False
    config.max_autotune_pointwise = False
    config.fx_graph_cache = False
    config.fx_graph_remote_cache = False
    ft_config.enable_autograd_cache = False
    ft_config.enable_remote_autograd_cache = False
    torch.set_num_threads(1)


def inputs(shape, seed, kind='normal'):
    batch, tokens, k, n = shape
    gen = torch.Generator(device='cuda').manual_seed(seed)
    args = [torch.randn(s, device='cuda', generator=gen) for s in [(batch,tokens,k), (n,k), (n,)]]
    x, w, b = args
    if kind in ('small', 'large'):
        for arg in args:
            arg.mul_(0.0625 if kind == 'small' else 8.)
    elif kind == 'signed_zero':
        x.fill_(-0.)
        b.zero_()
        b[::2] = -0.
    elif kind == 'nonfinite':
        x[0,0,0] = torch.nan
        x[0,1,0] = torch.inf
        x[0,2,0] = -torch.inf
        b[:2] = torch.tensor([torch.inf, -torch.inf], device='cuda')
    return args


def build(shape, args, process, log):
    compiled = {}
    # Each arm and shape owns a separate Dynamo code object. FX and AOT graph
    # caches are disabled, so the off-arm cannot load the on-arm graph.
    order = list(FUNCTIONS)
    random.Random(6101 + process).shuffle(order)
    for label in order:
        fn = FUNCTIONS[label]
        unique = label + '_' + '_'.join(map(str,shape))
        code = fn.__code__.replace(co_name=unique, co_qualname=unique)
        wrapped = types.FunctionType(code, fn.__globals__, unique)
        start = time.perf_counter()
        with disable_target() if label.endswith('_off') else contextlib.nullcontext():
            compiled[label] = torch.compile(wrapped, backend='inductor', fullgraph=True, dynamic=False)
            compiled[label](*args)
            torch.cuda.synchronize()
        log('compile_and_first_call', shape=shape, arm=label, seconds=time.perf_counter()-start)
    return compiled


def delta(ref, got):
    ref, got = ref.contiguous(), got.contiguous()
    finite = ref.isfinite() & got.isfinite()
    r, g = ref[finite].double(), got[finite].double()
    d = (r-g).abs()
    rel = torch.where(d==0, 0., d / r.abs())
    max_rel = rel.max().item() if rel.numel() else None
    changed = int((ref.view(torch.int32) != got.view(torch.int32)).sum().item())
    fail = int((~torch.isclose(got, ref, atol=ATOL, rtol=RTOL, equal_nan=True)).sum().item())
    return dict(reference_shape=list(ref.shape), candidate_shape=list(got.shape),
                reference_dtype=str(ref.dtype),candidate_dtype=str(got.dtype),
                n=ref.numel(), finite_pairs=int(finite.sum()), atol=ATOL, rtol=RTOL,
                abs_max=d.max().item() if d.numel() else None,
                rel_max='Infinity' if max_rel==math.inf else max_rel,
                nonfinite_class_mismatch=int(((ref.isnan()!=got.isnan()) |
                    (ref.isposinf()!=got.isposinf()) | (ref.isneginf()!=got.isneginf())).sum()),
                outside_tolerance=fail, close=fail==0, bitwise_equal=changed==0,
                bits_different=changed, bits_different_fraction=changed/ref.numel())


def verify(compiled, shape, log):
    for seed in (20261202, 17, 91):
        for kind in ('normal','small','large','signed_zero','nonfinite'):
            args = inputs(shape,seed,kind)
            y = {label: fn(*args) for label, fn in compiled.items()}
            y.update(A_eager=original(*args), B_eager=move_reshape(*args), C_eager=native_api(*args))
            pairs = [('A_eager', a) for a in y if a!='A_eager']
            pairs += [('A_on','B_on'), ('A_on','C_on'), ('A_off','B_off'),
                      ('A_on','A_off'), ('B_on','B_off'), ('B_eager','B_on'), ('C_eager','C_on')]
            for a,b in pairs:
                log('accuracy',shape=shape,seed=seed,inputs=kind,reference=a,candidate=b,**delta(y[a],y[b]))


def gpu_status():
    return subprocess.check_output(['nvidia-smi','--query-gpu=index,pstate,clocks.current.sm,temperature.gpu,utilization.gpu,memory.free,power.draw','--format=csv,noheader'],text=True).splitlines()


def bench(compiled, shape, args, process, log):
    arms = dict(compiled, A_repeat=compiled['A_on'])
    rng = random.Random(20261202 + process*127 + shape[1])
    for f in arms.values():
        for _ in range(80):
            f(*args)
    for _ in range(80):
        for f in arms.values():
            f(*args)
    torch.cuda.synchronize()
    log('gpu_before', shape=shape, values=gpu_status())
    start_event, end_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start_event.record()
    end_event.record()
    end_event.synchronize()
    # Randomized cyclic Latin square repeated four times, equal representation
    # for each condition at each position. Each row has all six conditions.
    for square in range(4):
        base = list(arms)
        rng.shuffle(base)
        shifts = list(range(len(base)))
        rng.shuffle(shifts)
        for row, shift in enumerate(shifts):
            order = base[shift:]+base[:shift]
            for pos, arm in enumerate(order):
                f = arms[arm]
                start = time.perf_counter_ns()
                start_event.record()
                for _ in range(48):
                    f(*args)
                end_event.record()
                end_event.synchronize()
                wall_us = (time.perf_counter_ns()-start)/48000
                event_us = start_event.elapsed_time(end_event)*1000/48
                log('time',shape=shape,block=square*6+row,position=pos,arm=arm,
                    calls=48, gpu_event_us=event_us, synchronized_host_us=wall_us)
    log('gpu_after', shape=shape, values=gpu_status())


def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['verify','time'])
    p.add_argument('--process',type=int,default=0)
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    setup()
    with a.output.open('x',buffering=1) as out, torch.inference_mode(), torch.autocast('cuda',enabled=False):
        def log(event,**kwargs):
            print(json.dumps(dict(event=event, process=a.process, **kwargs),allow_nan=False),file=out)
        log('settings',torch=torch.__version__,commit=torch.version.git_version,
            device=torch.cuda.get_device_name(),gpu_visible=os.getenv('CUDA_VISIBLE_DEVICES'),
            autocast=torch.is_autocast_enabled('cuda'),tf32=torch.backends.cuda.matmul.fp32_precision,
            cudnn=torch.backends.cudnn.fp32_precision,
            config={k:str(v) for k,v in config.get_config_copy().items()},
            ft_cache=ft_config.enable_autograd_cache)
        shapes = SHAPES[a.process%3:] + SHAPES[:a.process%3]
        for shape in shapes:
            args=inputs(shape,20261202)
            compiled=build(shape,args,a.process,log)
            with torch.compiler.set_stance('fail_on_recompile'):
                if a.mode=='time':
                    bench(compiled,shape,args,a.process,log)
                else:
                    verify(compiled,shape,log)
        log('complete')

if __name__=='__main__':
    main()
