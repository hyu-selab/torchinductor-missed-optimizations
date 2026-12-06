"""Run intact torchvision model definitions extracted from the pinned upstream module."""
import argparse
import ast
from collections import Counter
from contextlib import contextmanager,nullcontext
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import types
import numpy as np
import torch
from torch import nn
from torch._inductor import config
from torch._dynamo.utils import counters

HERE=Path(__file__).resolve().parent
SITE=HERE/'source/squeezenet.py'
# Only the class definitions are needed. This avoids a binary torchvision
# dependency. The constructor's non-computational analytics call is a no-op.
src=ast.parse(SITE.read_text(),str(SITE))
src.body=[n for n in src.body if isinstance(n,ast.ClassDef) and n.name in ['Fire','SqueezeNet']]
_log_api_usage_once=lambda module: None
import torch.nn.init as init
exec(compile(src,str(SITE),'exec'))


def moved(self,x):
    x=self.squeeze_activation(self.squeeze(x))
    joined=torch.cat([self.expand1x1(x),self.expand3x3(x)],1)
    return self.expand1x1_activation(joined)


def forward(self,x):
    return self.network(x)


def make_wrappers(ckpt,labels):
    a=SqueezeNet(version='1_1')
    a.load_state_dict(torch.load(ckpt,weights_only=True,map_location='cpu'),strict=True)
    a=a.eval().cuda()
    modules={}
    for arm in labels:
        m=copy.deepcopy(a)
        m.load_state_dict(a.state_dict(keep_vars=True),assign=True)
        for name,v in a.state_dict().items():
            assert v.data_ptr()==m.state_dict()[name].data_ptr()
        sites=[q for q in m.modules() if isinstance(q,Fire)]
        assert len(sites)==8
        if arm.startswith('B'):
            for q in (sites[:1] if arm=='B1' else sites):
                q.forward=types.MethodType(moved,q)
        if arm=='C':
            for q in sites:
                q.forward=types.MethodType(Fire.forward,q)
        entry=types.FunctionType(forward.__code__.replace(co_name='forward_'+arm,co_qualname='forward_'+arm),globals())
        wrapper=type('Whole_'+arm,(nn.Module,),{'forward':entry})()
        wrapper.network=m
        modules[arm]=wrapper.eval()
    return modules


def compare(a,b):
    nonfinite=(a.isnan()!=b.isnan())|(a.isposinf()!=b.isposinf())|(a.isneginf()!=b.isneginf())
    finite=a.isfinite()&b.isfinite()
    av,bv=a[finite].double(),b[finite].double()
    ab=(av-bv).abs()
    rel=torch.where(ab==0,0,ab/av.abs())
    bits=int((a.contiguous().view(torch.int32)!=b.contiguous().view(torch.int32)).sum())
    return dict(shape=list(b.shape),dtype=str(b.dtype),close=bool(a.shape==b.shape and a.dtype==b.dtype and torch.allclose(b,a,atol=.0005,rtol=.0001,equal_nan=True)),abs_max=float(ab.max()),rel_max=str(float(rel.max())),bit_different=bits,n=b.numel(),nonfinite_mismatch=int(nonfinite.sum()),top1_equal=bool(torch.equal(a.argmax(-1),b.argmax(-1))))


def read_image(n=224):
    return torch.from_numpy(np.load(HERE/f'input/dog{n}.npy')).cuda()


def serialize(x):
    if isinstance(x,torch.Tensor):return str(x.shape)
    return str(x)


@contextmanager
def cat_observer(folder):
    from torch._inductor import lowering
    from torch._inductor.virtualized import V
    records=[]
    def profile(frame,event,result):
        if event!='return' or frame.f_code.co_name!='cat' or frame.f_code.co_filename!=lowering.__file__: return
        local=frame.f_locals
        node=V.current_node
        records.append(dict(node=node.name if node else None,
            users=[str(u.target) for u in node.users] if node else [],
            fields={k:local[k] for k in ['dim','pointwise_uses','fuse_pointwise_use','horizontal_fuse_cat','has_multi_consumers','fusable_reduction'] if k in local},
            result=type(result.data.data).__name__ if hasattr(getattr(result,'data',None),'data') else str(type(result))))
    old=sys.getprofile()
    try:
        sys.setprofile(profile)
        yield
    finally:
        sys.setprofile(old)
        (folder/'cat-decisions.json').write_text(json.dumps(records,indent=2,default=serialize))


@torch.inference_mode()
def main(a, source_validation=None, observer=None):
    out=a.out; out.mkdir(parents=True,exist_ok=False)
    config.compile_threads=2
    config.triton.cudagraphs=False
    config.max_autotune=False
    torch.backends.cuda.matmul.fp32_precision='ieee'; torch.backends.cudnn.fp32_precision='ieee'
    torch.set_num_threads(1)
    labels=a.arms.split(',')
    eager=make_wrappers(a.ckpt,labels)
    x=read_image()
    fns={}
    def log(event,**info):
        with (out/'data.jsonl').open('a') as f:print(json.dumps(dict(event=event,**info),default=serialize),file=f)
    rng=random.Random(11097+a.rep)
    order=list(labels);rng.shuffle(order)
    for label in order:
        p=out/label;p.mkdir()
        if a.mode=='trace':
            config.force_disable_caches=True;config.trace.enabled=True;config.trace.debug_dir=str(p.resolve())
        before=counters['stats']['unique_graphs']
        with (observer or cat_observer)(p) if a.mode=='trace' else nullcontext():
            fns[label]=torch.compile(eager[label],fullgraph=True,dynamic=False,backend='inductor')
            t=time.perf_counter();fns[label](x);torch.cuda.synchronize()
            log('compile',arm=label,sec=time.perf_counter()-t,unique_graphs=counters['stats']['unique_graphs']-before)
        if a.mode=='trace':
            for _ in range(5):fns[label](x)
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                fns[label](x);torch.cuda.synchronize()
            prof.export_chrome_trace(str(p/'kineto.json'))
            ev=json.loads((p/'kineto.json').read_text())['traceEvents']
            kernels=[dict(name=i['name'],us=i['dur']) for i in ev if i.get('cat')=='kernel' and i.get('ph')=='X']
            log('kernels',arm=label,count=len(kernels),us=sum(k['us'] for k in kernels),kernels=kernels)
    if a.mode=='trace':return
    tests={'photo':x}
    if a.mode=='check' and source_validation:
        tests.update(source_validation(x))
    if a.mode=='check' and not source_validation:
        tests.update({f'rand-{i}':torch.randn(x.shape,device='cuda',generator=torch.Generator(device='cuda').manual_seed(i)) for i in [1,17,91]})
        tests.update(zero=torch.zeros_like(x),photo192=read_image(192))
    for tag,xx in tests.items():
        ae,ac=eager['A'](xx),fns['A'](xx)
        for label in labels:
            be,bc=eager[label](xx),fns[label](xx)
            for name,ref,cand in [('Ae-Be',ae,be),('Ae-Ac',ae,ac),('Ae-Bc',ae,bc),('Ac-Bc',ac,bc)]:
                log('accuracy',arm=label,input=tag,pair=name,**compare(ref,cand))
    if a.mode=='check':return
    for _ in range(30):
        for f in fns.values():f(x)
    torch.cuda.synchronize()
    gs={};returns={}
    for label in order:
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):y=fns[label](x)
        gs[label]=graph;returns[label]=y
        graph.replay();torch.cuda.synchronize()
        log('replay_check',arm=label,**compare(fns[label](x),y))
    callbacks={'ordinary':{k:(lambda f=f:f(x)) for k,f in fns.items()},'replay':{k:g.replay for k,g in gs.items()}}
    for mode,arms in callbacks.items():
        for _ in range(30):
            for f in arms.values():f()
        torch.cuda.synchronize()
        arms['AA']=arms['A']
        for block in range(12):
            keys=list(arms);rng.shuffle(keys)
            for k in keys:
                b,e=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                f=arms[k];torch.cuda.synchronize();t=time.perf_counter_ns();b.record()
                for _ in range(12):f()
                e.record();e.synchronize();wall=(time.perf_counter_ns()-t)/12000
                log('time',rep=a.rep,mode=mode,arm=k,block=block,event_us=b.elapsed_time(e)*1000/12,wall_us=wall)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['trace','check','time'])
    p.add_argument('--out',type=Path,required=True);p.add_argument('--ckpt',type=Path,required=True)
    p.add_argument('--arms',default='A,B1,B8,C');p.add_argument('--rep',type=int,default=0)
    main(p.parse_args())
