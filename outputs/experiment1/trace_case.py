"""Capture compiler decisions, GPU code and an untimed one-forward CUPTI trace."""
import argparse
from collections import Counter
import hashlib
import inspect
import json
import os
from pathlib import Path
import traceback

import torch
import torch.nn.functional as F
from torch._dynamo.utils import counters
from torch._inductor import config, metrics
from torch._inductor.fx_passes import post_grad
from instrument import observe_target


def original(x, w, b):
    return x @ w.T + b


def move_reshape(x, w, b):
    flat = x.reshape(-1, w.shape[1])
    return ((flat @ w.T) + b).reshape(x.shape[0], x.shape[1], -1)


def native_api(x, w, b):
    return F.linear(x, w, b)


PROGRAMS = {'A': original, 'B': move_reshape, 'C': native_api}
SHAPES = [(2,197,192,576), (1,128,128,384), (4,256,256,768)]


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str) + '\n')


def forward_profile(fn, args, path):
    from torch.profiler import ProfilerActivity, profile
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        y = fn(*args)
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(path))
    trace = json.loads(path.read_text())['traceEvents']
    # Kineto includes API calls, memory transfers and a profiler boundary in the same trace.
    kernels = [dict(name=e['name'], duration_us=e['dur'], ts=e['ts'],
                    args=e.get('args', {})) for e in trace if e.get('cat') == 'kernel' and e.get('ph') == 'X']
    return {'output_shape':list(y.shape), 'output_dtype':str(y.dtype),
            'kernel_count':len(kernels),'kernel_total_us':sum(e['duration_us'] for e in kernels),
            'kernels':kernels, 'trace_categories':dict(Counter(e.get('cat','') for e in trace))}


def trace_one(path, shape, program, off, appendix=False):
    path.mkdir(parents=True, exist_ok=False)
    torch._dynamo.reset()
    counters.clear()
    metrics.reset()
    decisions = []
    def emit(event, **kwargs):
        decisions.append({'event':event, **kwargs})
    config.trace.debug_dir = str(path.resolve())
    batch, tokens, k, n = shape
    if appendix:
        gen = torch.Generator(device='cpu').manual_seed(20261031)
        args = [t.cuda() for t in (torch.randn((batch,tokens,k),generator=gen),
                                   torch.randn((n,k),generator=gen)*0.02, torch.randn(n,generator=gen))]
    else:
        gen = torch.Generator(device='cuda').manual_seed(2026)
        args = [torch.randn(size, device='cuda', dtype=torch.float32, generator=gen)
                for size in ((batch,tokens,k),(n,k),(n,))]
    with (torch.no_grad() if appendix else torch.inference_mode()), torch.autocast('cuda', enabled=False):
        # Dynamo captures the source-level graph; compile_fx is the same Inductor entry
        # that the registered backend dispatches to. This observer runs only in this diagnostic process.
        from torch._inductor.compile_fx import compile_fx
        def graph_backend(gm, inputs):
            (path/'dynamo_fx.py').write_text(gm.code)
            return compile_fx(gm, inputs)
        fn = torch.compile(PROGRAMS[program], backend=graph_backend, fullgraph=True, dynamic=False)
        try:
            with observe_target(emit, off):
                fn(*args)
                torch.cuda.synchronize()
        finally:
            save(path/'matcher.json', decisions)
        for _ in range(5):
            fn(*args)
        profile = forward_profile(fn, args, path/'profiler.json')
    summary = {'shape_B_T_K_N':shape, 'program':program,'target_off':off,
               'generated_kernel_count': metrics.generated_kernel_count,
               'compiler_counters': {'/'.join([str(group),str(name)]):v for group,items in counters.items()
                                  for name,v in items.items() if isinstance(v,(int,float,str))},
               'events':dict(Counter(e['event'] for e in decisions)),
               'other_entry_names':[e['name'] for e in decisions if e['event']=='entry_apply'],
               'profile':profile}
    save(path/'summary.json',summary)
    return {k:summary[k] for k in ('shape_B_T_K_N','program','target_off','generated_kernel_count','events')} | {
            'runtime_kernel_names':[e['name'] for e in profile['kernels']],
            'runtime_kernel_count':profile['kernel_count'],'profile_kernel_total_us':profile['kernel_total_us']}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--shape',type=int,nargs=4,action='append',metavar=('B','T','K','N'))
    parser.add_argument('--conditions', nargs='+',default=['A-on','B-on','C-on','A-off','B-off'],
                        choices=['A-on','B-on','C-on','A-off','B-off'])
    parser.add_argument('--appendix',action='store_true',help='Use appendix CPU RNG, scaled w, and no_grad')
    ns=parser.parse_args()
    ns.out.mkdir(parents=True,exist_ok=True)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    config.force_disable_caches=True
    config.compile_threads=1
    config.max_autotune=False
    config.max_autotune_gemm=False
    config.triton.cudagraphs=False
    config.trace.enabled=True
    source=Path(inspect.getfile(post_grad.addmm))
    rule_names=['addmm','is_valid_addmm_fusion','should_prefer_unfused_addmm','_is_bias_like_addmm_input']
    save(ns.out/'rule_source.json', {'torch':str(torch.__version__),'git_commit':torch.version.git_version,
         'compiled_cuda':torch.version.cuda,'device':str(torch.cuda.get_device_properties(0)),
         'visible_devices':os.getenv('CUDA_VISIBLE_DEVICES'), 'source_file':str(source),
         'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
         'source':{name:{'line':inspect.getsourcelines(getattr(post_grad,name))[1],
                         'code':inspect.getsource(getattr(post_grad,name))} for name in rule_names},
         'settings':{k:getattr(config,k) for k in ('max_autotune','max_autotune_gemm','max_autotune_pointwise',
              'triton.cudagraphs','triton.autotune_pointwise','force_disable_caches','compile_threads','trace.enabled')}})
    results=[]
    for shape in ns.shape or SHAPES:
        for condition in ns.conditions:
            case=ns.out/('_'.join(map(str,shape)))/condition
            print(case,flush=True)
            try:
                program, mode=condition.split('-')
                results.append(trace_one(case,shape,program,mode=='off',ns.appendix))
            except Exception:
                err=traceback.format_exc()
                (case/'error.txt').write_text(err)
                print(err,flush=True)
                raise
            finally:
                save(ns.out/'index.json',results)


if __name__=='__main__':
    main()
