import argparse
import contextlib
import copy
import functools
import json
import os
import random
import time
import types
from pathlib import Path
import sys

import torch
import torchvision
from torch import nn
from torch._inductor import config
from torch._functorch import config as ft
from torchvision.models.shufflenetv2 import InvertedResidual

ROOT=Path(__file__).resolve().parent
WORK=Path(os.environ.get("VISION_WORK","work/vision-follow"))
W=torchvision.models.ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1


def rewritten(self,x):
    if self.stride == 1:
        x1,x2=x.chunk(2,dim=1)
        x2=self.branch2(x2)
    else:
        x1,x2=self.branch1(x),self.branch2(x)
    return torch.stack((x1,x2), dim=2).flatten(1,2)


def distinct(f,name):
    return types.FunctionType(f.__code__.replace(co_name=name,co_qualname=name),f.__globals__,name,f.__defaults__,f.__closure__)


def se_reduction(self,x):
    v = self.avgpool(x).flatten(1)
    w1, w2 = self.fc1.weight.flatten(1), self.fc2.weight.flatten(1)
    d1 = (v.unsqueeze(1) * w1).sum(-1) + self.fc1.bias
    h = self.activation(d1)
    d2 = (h.unsqueeze(1) * w2).sum(-1) + self.fc2.bias
    return self.scale_activation(d2).reshape_as(v[:, :, None, None]) * x


def se_linear(self,x):
    v = self.avgpool(x).flatten(1)
    h = self.activation(torch.nn.functional.linear(v,self.fc1.weight.flatten(1),self.fc1.bias))
    y = torch.nn.functional.linear(h,self.fc2.weight.flatten(1),self.fc2.bias)
    return self.scale_activation(y).reshape_as(v[:, :, None, None]) * x


def subject(base,label,model):
    tensors={k:t for k,t in list(base.named_parameters())+list(base.named_buffers())}
    m=copy.deepcopy(base,{id(t):t for t in tensors.values()})
    assert all(tensors[k] is t for k,t in list(m.named_parameters())+list(m.named_buffers()))
    idx=0
    for name,sub in m.named_modules():
        if model!='shuffle' and isinstance(sub,torchvision.ops.SqueezeExcitation):
            fn=se_reduction if model=='se' else se_linear
            if label not in ('B','S') or (label=='S' and idx>0):
                fn=type(sub).forward
            sub.forward=types.MethodType(distinct(fn,f'{label}_se_{idx}'),sub)
            idx+=1
        elif model=='shuffle' and isinstance(sub,InvertedResidual):
            fn=rewritten if label=='B' or label=='S' and idx==0 else InvertedResidual.forward
            sub.forward=types.MethodType(distinct(fn,f'{label}_residual_{idx}'),sub)
            idx+=1
    assert idx==(16 if model=='shuffle' else 9),idx
    m.forward=types.MethodType(distinct(type(m).forward,label+'_main'),m)
    return m


def close(a,b):
    assert a.shape == b.shape and a.dtype == b.dtype
    a=a.contiguous();b=b.contiguous()
    finite=a.isfinite() & b.isfinite()
    d=(a.double()-b.double()).abs()[finite]
    dv=(d/torch.where(a[finite]==0,torch.ones_like(a[finite]),a[finite].abs()).double())
    zero_bad=bool(((a==0)&(b!=0)&finite).any())
    return dict(shape=list(a.shape),dtype=str(a.dtype),pass_tol=torch.allclose(a,b,atol=5e-4,rtol=1e-4,equal_nan=True),
                pass_strict_diagnostic=torch.allclose(a,b,atol=1e-5,rtol=1e-4,equal_nan=True),
                max_abs_finite=d.max().item() if d.numel() else None,max_rel_finite=('Infinity' if zero_bad else dv.max().item()) if d.numel() else None,
                bits=int((a.view(torch.int32)!=b.view(torch.int32)).sum()),elements=a.numel(),nonfinite_mismatch=int(((a.isnan()!=b.isnan())|(a.isposinf()!=b.isposinf())|(a.isneginf()!=b.isneginf())).sum()))


def setup():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.fp32_precision='ieee'
    torch.backends.cudnn.fp32_precision='ieee'
    config.triton.cudagraphs=False
    config.max_autotune=config.max_autotune_gemm=config.max_autotune_pointwise=False
    config.fx_graph_cache=False
    config.fx_graph_remote_cache=False
    ft.enable_autograd_cache=False
    ft.enable_remote_autograd_cache=False


def timed(fn,n):
    a=torch.cuda.Event(enable_timing=True)
    b=torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    t=time.perf_counter_ns();a.record()
    for _ in range(n):fn()
    b.record(); b.synchronize()
    return [a.elapsed_time(b)*1000/n,(time.perf_counter_ns()-t)/1000/n]


@torch.inference_mode()
def main(a):
    setup()
    a.out.mkdir(parents=True,exist_ok=False)
    def log(file,**d):
        with (a.out/(file+'.jsonl')).open('a') as f:print(json.dumps(d,default=str),file=f)
    from PIL import Image
    weights=W if a.model=='shuffle' else torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
    real=weights.transforms()(Image.open(WORK/'dog.jpg').convert('RGB')).cuda()[None].repeat(a.batch,1,1,1)
    base=(torchvision.models.shufflenet_v2_x1_0 if a.model=='shuffle' else torchvision.models.mobilenet_v3_small)(weights=None)
    weight=base.load_state_dict(torch.load(WORK/('shuffle.pth' if a.model=='shuffle' else 'mobilenet.pth'),weights_only=True))
    base=base.eval().cuda()
    labels=a.arms.split(',')
    rng=random.Random(19323+a.rep); order=labels.copy();rng.shuffle(order)
    e={l:subject(base,l.split('-')[0],a.model) for l in labels}
    state=dict(list(base.named_parameters())+list(base.named_buffers()))
    for l,m in e.items():
        arm_state=dict(list(m.named_parameters())+list(m.named_buffers()))
        log('shared_tensors',label=l,total=len(state),same_object=sum(arm_state[k] is t for k,t in state.items()),
            same_address=sum(arm_state[k].data_ptr()==t.data_ptr() for k,t in state.items()),
            first_example=next(iter(state)),first_address=next(iter(state.values())).data_ptr())
    log('environment',run_id=a.rep,batch=a.batch,job=a.job,argv=sys.argv,torch=torch.__version__,
        torch_git=torch.version.git_version,torchvision=torchvision.__version__,torchvision_git=torchvision.version.git_version,
        gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
        params=sum(t.numel() for t in base.parameters()),pid=os.getpid(),compile_order=order,weight_load=str(weight))
    c={}
    from torch._dynamo.utils import counters
    from torch._inductor import metrics
    from torch._inductor.virtualized import V
    from torch._inductor import lowering
    for label in order:
        from torch._inductor.scheduler import Scheduler
        orig_fuse=Scheduler.fuse_two_nodes
        def describe(n):
            parts=[]
            for sub in n.get_nodes():
                buf=getattr(sub,'node',None)
                origins=getattr(buf,'origins',[])
                parts.append(dict(name=sub.get_name(), red=sub.is_reduction(), buffers=list(sub.get_buffer_names()), origins=[dict(name=v.name,op=str(v.target),source=str(v.meta.get('nn_module_stack',''))[-550:],stack=str(v.meta.get('stack_trace',''))[-480:]) for v in origins]))
            return parts
        if a.job=='trace':
            def fuse(self,n1,n2,*args,**kwargs):
                d1,d2=describe(n1),describe(n2)
                out=orig_fuse(self,n1,n2,*args,**kwargs)
                log('fusions',label=label,left=d1,right=d2,result=out.get_name())
                return out
            Scheduler.fuse_two_nodes=fuse
        orig=lowering.lowerings[torch.ops.aten.cat.default]
        if a.job=='trace':
            config.trace.enabled=True
            config.trace.debug_dir=str((a.out/'trace'/label).resolve())
            def cat_probe(*args,**kwargs):
                fx=V.get_current_node()
                y=orig(*args,**kwargs)
                item=y
                chain=[]
                while item is not None and len(chain)<5:
                    chain.append(type(item).__name__); item=getattr(item,'data',None)
                log('cat',label=label,fx=fx.format_node(),user=[n.format_node() for n in fx.users],size=y.get_size(),chain=chain)
                return y
            lowering.lowerings[torch.ops.aten.cat.default]=cat_probe
        before=counters['stats']['unique_graphs'];metrics.reset()
        try:
            t=time.perf_counter()
            fn=torch.compile(e[label],backend='inductor',fullgraph=True,dynamic=False)
            from ablation import se_product_boundary
            intervention=(se_product_boundary(label.endswith('-off'),a.job=='trace',lambda event,**kw: log('boundaries',label=label,event=event,**kw))
                          if a.model=='se' and (label.endswith('-off') or a.job=='trace') else contextlib.nullcontext())
            with intervention:
                out=fn(real);torch.cuda.synchronize()
            c[label]=fn
            log('compile',label=label,first_s=time.perf_counter()-t,unique_delta=counters['stats']['unique_graphs']-before,
                kernels=metrics.generated_kernel_count,config={k:str(getattr(config,k)) for k in ('max_autotune','triton.cudagraphs','fx_graph_cache')})
        finally:
            lowering.lowerings[torch.ops.aten.cat.default]=orig
            Scheduler.fuse_two_nodes=orig_fuse
    if a.job=='trace':
        for l in labels:
            for _ in range(8):c[l](real)
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as p:
                c[l](real);torch.cuda.synchronize()
            p.export_chrome_trace(str(a.out/(l+'-profile.json')))
            rec=json.loads((a.out/(l+'-profile.json')).read_text())['traceEvents']
            kernels=[(d['name'],d['dur']) for d in rec if d.get('cat')=='kernel' and d.get('ph')=='X']
            log('kernels',label=l,n=len(kernels),sum_us=sum(x[1] for x in kernels),all=kernels)
        return
    if a.job in ['screen','verify','final']:
        g1=torch.Generator(device='cuda').manual_seed(11)
        g2=torch.Generator(device='cuda').manual_seed(12)
        inputs={'dog':real,'dog_flip':real.flip([-1]),'normal11':torch.randn(real.shape,device='cuda',generator=g1),
                'normal12_scaled4':4*torch.randn(real.shape,device='cuda',generator=g2),'zero':torch.zeros_like(real)}
        if a.job in ['final','verify']:
            for path in sorted((WORK/'images').glob('*.jpg')):
                with Image.open(path) as img:
                    inputs[path.stem]=weights.transforms()(img.convert('RGB')).cuda()[None].repeat(a.batch,1,1,1)
            for name,val in [('nan',float('nan')),('posinf',float('inf')),('neginf',float('-inf')),('negative_zero',-0.)]:
                xp=real.clone();xp[:,1,112,112]=val
                inputs[name]=xp
        for nm,x in inputs.items():
            ya=e['A'](x);yc=c['A'](x)
            for l in labels:
                eb=e[l](x);cb=c[l](x)
                for ref,cand,u,v in [('Ae','Be',ya,eb),('Ae','Ac',ya,yc),('Ae','Bc',ya,cb),('Ac','Bc',yc,cb)]:
                    extra={}
                    if nm not in ('nan','posinf','neginf'):
                        extra={'ref_top1':u.argmax(1).tolist(),'candidate_top1':v.argmax(1).tolist(),
                               'first_top1_class':weights.meta['categories'][v[0].argmax().item()]}
                    log('accuracy',label=l,input=nm,ref=ref,candidate=cand,
                        ref_nan=int(u.isnan().sum()),candidate_nan=int(v.isnan().sum()),**extra,**close(u,v))
        if a.job=='verify':return
    with torch.compiler.set_stance('fail_on_recompile'):
        funcs={l:functools.partial(c[l],real) for l in labels}
        quiet=list(funcs.values())
        for _ in range(30):
            for f in quiet:f()
        torch.cuda.synchronize()
        graphs={};refs={}
        for l in order:
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):refs[l]=c[l](real)
            graphs[l]=g.replay
            graphs[l]();torch.cuda.synchronize();log('replay_accuracy',label=l,**close(c[l](real),refs[l]))
        modes=[('ordinary',funcs),('replay',graphs)]
        if a.job=='final' and a.rep%2:modes.reverse()
        for mode,fns in modes:
            fns['AA']=fns['A']
            for _ in range(20):
                for f in fns.values():f()
            for i in range(a.blocks):
                if a.job=='final':
                    if i%len(fns)==0:
                        cyclic=list(fns);rng.shuffle(cyclic)
                        offsets=list(range(len(fns)));rng.shuffle(offsets)
                    k=offsets[i%len(fns)]
                    names=cyclic[k:]+cyclic[:k]
                else:
                    names=list(fns);rng.shuffle(names)
                for pos,l in enumerate(names):
                    t,h=timed(fns[l],8)
                    log('time',mode=mode,arm=l,block=i,position=pos,event_us=t,wall_us=h)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',choices=['shuffle','se','linear'],default='shuffle')
    p.add_argument('job',choices=['trace','screen','verify','final']);p.add_argument('--arms',default='A,S,B,P')
    p.add_argument('--batch',type=int,default=1);p.add_argument('--rep',type=int,default=0)
    p.add_argument('--blocks',type=int,default=12);p.add_argument('--out',type=Path,required=True)
    main(p.parse_args())
