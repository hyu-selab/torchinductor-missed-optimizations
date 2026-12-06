"""Run one unobserved stock arm with the existing appendix input and cache setup."""
import argparse
import ast
import json
import os
import shutil
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import appendix_gpu
import run
from trace_case import forward_profile

import torch
from torch._functorch import config as ft_config
from torch._inductor import config
from torch._inductor.codecache import PyCodeCache


def calls(path):
    nodes=[]
    for item in ast.walk(ast.parse(path.read_text())):
        if isinstance(item,ast.Call) and isinstance(item.func,ast.Attribute):
            fn=ast.unparse(item.func)
            if fn.startswith('extern_kernels.') or fn.startswith('triton_') and fn.endswith('.run'):
                nodes.append((item.lineno,ast.unparse(item)))
    return [s for _,s in sorted(nodes)]


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arm',choices=run.FUNCTIONS)
    p.add_argument('--out',type=Path,required=True)
    opts=p.parse_args()
    arm=opts.arm
    out=opts.out/arm
    out.mkdir(parents=True,exist_ok=False)
    ref=HERE.parent/'raw'/'appendix'/'trace'/'2_197_192_576'/arm.replace('_','-')
    orig_build=run.build
    run.FUNCTIONS={arm:run.FUNCTIONS[arm]}
    def stock_build(shape,inputs,process,log):
        compiled=orig_build(shape,inputs,process,log)
        # Read the wrapper already loaded by the ordinary stock compiler. No compiler hooks.
        generated=[Path(m.__file__) for m in PyCodeCache.modules if m.__file__ and
                   'extern_kernels.' in Path(m.__file__).read_text()]
        assert len(generated)==1,generated
        wrapper=out/'output_code.py'
        shutil.copyfile(generated[0],wrapper)
        fn=compiled[arm]
        for _ in range(5):
            fn(*inputs)
        got=forward_profile(fn,inputs,out/'profiler.json')
        expected=json.loads((ref/'summary.json').read_text())
        stock=[e['name'] for e in sorted(got['kernels'],key=lambda x:x['ts'])]
        old=[e['name'] for e in sorted(expected['profile']['kernels'],key=lambda x:x['ts'])]
        stock_calls=calls(wrapper)
        old_calls=calls(next(ref.rglob('output_code.py')))
        assert stock and old and stock_calls and old_calls
        result=dict(arm=arm,kernel_names_order_identical=stock==old,wrapper_calls_identical=stock_calls==old_calls,
             stock_kernels=stock, reference_kernels=old,stock_calls=stock_calls,reference_calls=old_calls,
             shape=shape,reference=str(ref.relative_to(HERE.parent)),gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),
             config=dict(force_disable_caches=config.force_disable_caches,fx_graph_cache=config.fx_graph_cache,
                         fx_graph_remote_cache=config.fx_graph_remote_cache,autograd_cache=ft_config.enable_autograd_cache,
                         remote_autograd_cache=ft_config.enable_remote_autograd_cache,trace_enabled=config.trace.enabled))
        (out/'comparison.json').write_text(json.dumps(result,indent=2))
        return compiled
    # Reuse the appendix's own input creation, precision setup, no_grad context and stock build.
    # Only the outer benchmark driver is wrapped, to read the emitted source/probe an already compiled callable.
    run.build=stock_build
    sys.argv=[str(appendix_gpu.__file__),'verify','--output',str(out/'appendix.jsonl')]
    appendix_gpu.main()
