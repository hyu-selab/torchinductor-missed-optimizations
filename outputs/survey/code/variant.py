from models import *
from detect import scan,graph
from contextlib import contextmanager,nullcontext
from unittest.mock import patch
import sys,time,traceback
from torch._dynamo.utils import counters
from torch._inductor import metrics
def read(path):return json.loads(path.read_text())
def targets(m,k,record,kind):
    if kind=='P':return list(dict.fromkeys(record['sites']['P']))
    if kind=='Q':
        groups=record['sites']['Q']
        return list(dict.fromkeys(n for pair in groups for n in pair))
    if kind=='V':
        if k in ('hf02','hf10'):
            return [n for n,t in m.named_modules() if type(t).__name__ in ('T5LayerFF','T5LayerCrossAttention','T5LayerSelfAttention','LlamaDecoderLayer')]
        if k=='timm07':return [n+'.proj' for n,t in m.named_modules() if type(t).__name__=='CrossCovarianceAttn']
        if k=='timm11':return [n for n,t in m.named_modules() if n.endswith(('.proj_l','.proj_w')) and type(t) is nn.Linear and t.bias is not None]
        if k=='hf03':return [n for n,t in m.named_modules() if n.endswith('.conv_kernel_layer') and type(t) is nn.Linear]
        return [name for name,mod in m.named_modules() if type(mod).__name__ in ['FalconLinear','MobileBertLMPredictionHead'] and getattr(mod,'bias',True) is not None]
    return []

@contextmanager
def capture(kind,events,off=False):
    from torch._inductor import lowering
    from torch._inductor.virtualized import V
    from torch._inductor.fx_passes import freezing_patterns as fr,post_grad
    if kind=='P':
        op=torch.ops.aten.sum.dim_IntList
        orig=lowering.lowerings[op]
        def reduce(x,*args,**kwargs):
            node=V.get_current_node()
            prod=node.args[0]
            if getattr(prod,'target',None)==torch.ops.aten.mul.Tensor and 'channel_sum' in str(node.meta.get('stack_trace','')):
                before=type(x.data.data).__name__
                if off:
                    x.realize()
                    V.graph.no_fuse_buffer_names.add(x.get_name())
                if events is not None:events.append(dict(node=node.name,source=str(node.meta.get('stack_trace',''))[-500:],product=prod.name,ir=before,after=type(x.data.data).__name__,shape=list(x.get_size())))
            return orig(x,*args,**kwargs)
        with patch.dict(lowering.lowerings,{op:reduce}):yield
    elif kind=='Q':
        fr.lazy_init()
        entries={id(e):e for group in fr.pass_patterns[0].patterns.values() for e in group
                 if getattr(inspect.getclosurevars(e.extra_check).nonlocals.get('search_fn'),'__name__','')=='matmul_fuse_pattern_two'}
        assert len(entries)==1
        e=next(iter(entries.values()));orig=e.apply
        def applied(*args,**kw):
            r=orig(*args,**kw)
            if events is not None:events.append({'rule':'matmul_fuse_pattern_two'})
            return r
        with patch.object(e,'extra_check',lambda m:False) if off else patch.object(e,'apply',applied):yield
    else:
        import contextlib
        with contextlib.ExitStack() as stack:
            def watch(fn):
                def wrap(*a,**kw):
                    r=fn(*a,**kw)
                    if events is not None:events.append({'rule':'post_grad.addmm'})
                    return r
                return wrap
            unique={id(e):e for group in post_grad.pass_patterns[2].patterns.values() for e in group if getattr(e,'handler',None) is post_grad.addmm}
            assert len(unique)==2
            for e in unique.values():
                stack.enter_context(patch.object(e,'extra_check',lambda m:False) if off else patch.object(e,'handler',watch(e.handler)))
            yield
@torch.inference_mode()
def run(k,kind,path):
    configure(k);record=read(root/'raw'/k/'status.json')
    m,cpu,info=load(k);x=cpu().cuda()
    names=targets(m,k,record,kind)
    res=dict(model=k,kind=kind,names=names,registered=record['counts'][kind],compiles=[],checks=[],state='unmapped',gpu=os.environ.get('CUDA_VISIBLE_DEVICES'))
    def save():
        (path/'result.json').write_text(json.dumps(res,indent=1,default=str))
    save()
    if not names:return
    res['state']='mapped'
    try:
        a=modify(m,names,kind,'A');b=modify(m,names,kind,'B')
        classes={}
        for n in names:
            mod=a.get_submodule(n)
            cls=type(mod).__qualname__
            if cls not in classes:classes[cls]=dict(original=inspect.getsource(type(mod).forward),original_file=inspect.getfile(type(mod)),line=inspect.getsourcelines(type(mod).forward)[1],patch=inspect.getsource(b.get_submodule(n).forward))
        res['source']=classes;save()
        compiled={}
        for label,model in [('A',a),('B',b)]:
            config.trace.enabled=True;config.trace.debug_dir=str((path/label).resolve())
            metrics.reset();before=counters['stats']['unique_graphs'];events=[]
            t=time.perf_counter()
            with capture(kind,events):
                fn=torch.compile(model,backend='inductor',fullgraph=True,dynamic=False)
                fn(x);torch.cuda.synchronize()
            compiled[label]=fn
            f=graph(path/label);evidence=scan(f)
            res['compiles'].append(dict(label=label,elapsed=time.perf_counter()-t,graphs=counters['stats']['unique_graphs']-before,events=events,generated=metrics.generated_kernel_count,counts=evidence['counts'],ops=evidence['op_counts']))
            save()
        res['state']='compiled'
        for seed in [0,7,37]:
            gen=torch.Generator(device='cuda').manual_seed(seed)
            if seed==0:v=x
            elif x.dtype.is_floating_point:v=torch.randn(x.shape,device='cuda',generator=gen)
            else:v=torch.randint(4,m.net.get_input_embeddings().weight.shape[0],x.shape,device='cuda',generator=gen)
            ae,be,ac,bc=a(v),b(v),compiled['A'](v),compiled['B'](v)
            for pair,u,w in [('Ae-Be',ae,be),('Ae-Ac',ae,ac),('Ae-Bc',ae,bc),('Ac-Bc',ac,bc)]:
                res['checks'].append(dict(seed=seed,pair=pair,outputs=checks(u,w)))
        ca,cb=res['compiles']
        res['net_events']=len(cb['events'])-len(ca['events'])
        res['l3']=res['net_events']>0 and cb['counts'][kind]<ca['counts'][kind] and (kind!='P' or all(e['ir']=='Pointwise' for e in cb['events']))
        res['correct']=all(not (o['outside'] or o['nonfinite']) for item in res['checks'] for o in item['outputs'])
        res['state']='complete';save()
    except Exception as err:
        traceback.print_exc();res['error']=repr(err)[:1000];save()
if __name__=='__main__':
    k,kind=sys.argv[1:3];p=Path(sys.argv[3]);p.mkdir(parents=True,exist_ok=bool(os.environ.get('SURVEY_CLAIMED')));run(k,kind,p)
