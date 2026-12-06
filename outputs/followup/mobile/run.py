import sys, argparse, random, contextlib, copy, types, time, json, inspect
from pathlib import Path
import torch
from torch._inductor import config
from torch._inductor.fx_passes import freezing_patterns as frozen
from torch._dynamo.utils import counters
from transformers import MobileBertForPreTraining
from transformers.models.mobilebert.modeling_mobilebert import ALL_ATTENTION_FUNCTIONS, eager_attention_forward
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'model'))
from run_model import Full, compare,log
sys.path.insert(0,str(HERE.parents[1]/'model'/'sensitivity'))
import importlib.util
spec_source=importlib.util.spec_from_file_location("mobile_sensitivity",(HERE.parents[1]/"model"/"sensitivity"/"run.py")); sourcelib=importlib.util.module_from_spec(spec_source);spec_source.loader.exec_module(sourcelib)
independent_function,tensors=sourcelib.independent_function,sourcelib.tensors

def qk_sep(self,query_tensor,key_tensor,value_tensor,attention_mask=None,**kwargs):
    input_shape=query_tensor.shape[:-1]
    hs=(*input_shape,-1,self.attention_head_size)
    qf=query_tensor.reshape(-1,query_tensor.shape[-1])
    kf=key_tensor.reshape(-1,key_tensor.shape[-1])
    query_layer=((qf @ self.query.weight.T)+self.query.bias).view(*hs).transpose(1,2)
    key_layer=((kf @ self.key.weight.T)+self.key.bias).view(*hs).transpose(1,2)
    value_layer=self.value(value_tensor).view(*hs).transpose(1,2)
    interface=ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation,eager_attention_forward)
    output,weights=interface(self,query_layer,key_layer,value_layer,attention_mask,
                             dropout=0.0 if not self.training else self.dropout.p,scaling=self.scaling,**kwargs)
    return output.reshape(*input_shape,-1).contiguous(),weights

def bottleneck_flat(self,hidden_states):
    flat=hidden_states.reshape(-1,hidden_states.shape[-1])
    return self.LayerNorm(self.dense(flat)).reshape(*hidden_states.shape[:-1],-1)

def entries():
    frozen.lazy_init()
    out=[]
    done=set()
    for es in frozen.pass_patterns[0].patterns.values():
        for e in es:
            if id(e) in done:continue
            done.add(id(e))
            c=inspect.getclosurevars(e.extra_check).nonlocals
            name=getattr(c.get('search_fn'),'__name__','')
            if name=='matmul_fuse_pattern_two': out.append(e)
    if len(out)!=1: raise RuntimeError(f'found target entries {out}')
    return out

@contextlib.contextmanager
def intervention(off, trace, sink):
    if not off and not trace: yield; return
    from unittest.mock import patch
    with contextlib.ExitStack() as stack:
        for ent in entries():
            if trace:sink('registered',pattern=repr(ent.pattern),original_check=ent.extra_check.__qualname__,off=off)
            prior=ent.extra_check
            def check(match):
                ok=prior(match)
                if trace:sink('matched', passed=bool(ok),return_value=bool(ok and not off),nodes=[str(n) for n in match.nodes])
                return False if off else ok
            stack.enter_context(patch.object(ent,'extra_check',check))
            if trace:
                original=ent.apply
                def apply(*args,**kwargs):
                    before=[str(n) for n in args[1].nodes]
                    ret=original(*args,**kwargs)
                    after=[str(n) for n in args[1].nodes]
                    sink('applied',removed=list(set(before)-set(after)),added=list(set(after)-set(before)))
                    return ret
                stack.enter_context(patch.object(ent,'apply',apply))
        yield

def inputs(seq,seed):
    if seed==0:
        vocab=json.loads((HERE/'source/token-ids.json').read_text())
        sentences=['the temperature in the city was lower than expected today .','which book did the student read in the library ?']
        ids=torch.zeros((2,seq),device='cuda',dtype=torch.long)
        for i,s in enumerate(sentences):
            tokens=['[CLS]']+s.split()+['[SEP]']
            ids[i,:len(tokens)]=torch.tensor([vocab[t] for t in tokens],device='cuda')
        return ids,(ids!=0).long()
    gen=torch.Generator(device='cuda').manual_seed(seed)
    ids=torch.randint(1,30522,(2,seq),device='cuda',generator=gen)
    mask=torch.ones_like(ids)
    if seed%2==0:
        ids[0,-4:]=0; mask[0,-4:]=0
    return ids,mask

def make(base, family, arms):
    params=tensors(base);memo={id(t):t for t in params.values()}
    models={}
    for label in arms:
        model=copy.deepcopy(base,memo.copy())
        mt=tensors(model)
        assert all(t is mt[k] for k,t in params.items())
        count=1 if label=='one' else 24
        for i,layer in enumerate(model.mobilebert.encoder.layer):
            if family=='qk':
                objs=[layer.attention.self];replacement=qk_sep
            else:
                objs=[layer.bottleneck.input,layer.bottleneck.attention];replacement=bottleneck_flat
            for j,obj in enumerate(objs):
                if label not in ('A','Aprime') and i<count:
                    obj.forward=types.MethodType(replacement,obj)
                elif label=='Aprime':
                    orig=type(obj).forward
                    obj.forward=types.MethodType(orig,obj)
        cls=type('Wrapper_'+label,(Full,),{'forward':independent_function(Full.forward,'forward_'+label)})
        models[label]=cls(model).eval()
    return models

def dump(obj,dest):dest.write_text(json.dumps(obj,default=str,indent=2)+'\n')

@torch.inference_mode()
def main(args):
    from torch._functorch import config as fc
    config.freezing=True
    config.triton.cudagraphs=False
    config.max_autotune=config.max_autotune_gemm=False
    config.enable_linear_binary_folding=(args.family=='bn')
    if args.job=='trace':
        config.trace.enabled=True
        config.force_disable_caches=True
    config.fx_graph_cache=(args.job=='screen' and args.setting=='on')
    if args.job!='screen' or args.setting=='off':fc.enable_autograd_cache=False
    torch.backends.cuda.matmul.fp32_precision='ieee'
    torch.backends.cudnn.fp32_precision='ieee'
    torch.set_num_threads(1)
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    src,info=MobileBertForPreTraining.from_pretrained('work/model/checkpoint',local_files_only=True,output_loading_info=True)
    assert not any(info.values()),info
    base=src.cuda().eval()
    eager=make(base,args.family,args.arms);compiled={}
    x=inputs(args.seq,0); order=list(eager);rng=random.Random(9101+args.rep)
    rng.shuffle(order)
    dump(dict(freezing=config.freezing,tf32=torch.backends.cuda.matmul.fp32_precision,attn=base.config._attn_implementation,shape=list(x[0].shape),inputs=x[0].tolist(),storage=len(tensors(base)),torch=torch.__version__,commit=torch.version.git_version,order=order),out/'environment.json')
    for label in order:
        print('compile',label,flush=True)
        if args.job=='trace':config.trace.debug_dir=str((out/label).resolve())
        from torch._inductor.codecache import PyCodeCache
        prior_mods=len(PyCodeCache.modules)
        before=counters['stats']['unique_graphs']
        st=time.perf_counter()
        def sink(ev,**data):log(dict(arm=label,event=ev,**data),out/'match.jsonl')
        with intervention(args.setting=='off', args.job=='trace' and args.family=='qk',sink):
            fn=torch.compile(eager[label], backend='inductor',fullgraph=True,dynamic=False)
            fn(*x);torch.cuda.synchronize()
        compiled[label]=fn
        constants=[]
        for mod in PyCodeCache.modules[prior_mods:]:
            vals={k:{'ptr':v.untyped_storage().data_ptr(),'offset':v.storage_offset(),'shape':list(v.shape),'stride':list(v.stride())} for k,v in vars(mod).items() if k.startswith('_frozen_param') and isinstance(v,torch.Tensor)}
            if vals:constants.append({'module':str(mod.__file__),'items':vals})
        dump(constants,out/(label+'-frozen-storage.json'))
        log(dict(arm=label,first_s=time.perf_counter()-st,graphs=counters['stats']['unique_graphs']-before,inductor=dict(counters['inductor'])),out/'compile.jsonl')
    if args.job in ('trace','check','screen'):
        for seed in ([0,1,2,3,4] if args.job=='check' else [0]):
            inp=inputs(args.seq,seed)
            reference=eager['A'](*inp); ar=compiled['A'](*inp)
            for l in order:
                ev=eager[l](*inp);cv=compiled[l](*inp)
                for ka,va,kb,vb in [('A_eager',reference,l+'_eager',ev),('A_eager',reference,l+'_compiled',cv),('A_compiled',ar,l+'_compiled',cv)]:
                    for i,(u,v) in enumerate(zip(va,vb)):log(dict(seed=seed,ref=ka,other=kb,idx=i,**compare(u,v)),out/'correctness.jsonl')
    if args.job=='trace':
        for l,fn in compiled.items():
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as pp:
                fn(*x);torch.cuda.synchronize()
            events=[dict(name=e.name,us=e.time_range.elapsed_us()) for e in pp.events() if e.device_type==torch.autograd.DeviceType.CUDA]
            dump(events,out/(l+'-kernels.json'))
        return
    if args.job=='check':return
    for l in order:
        for _ in range(20): compiled[l](*x)
    torch.cuda.synchronize()
    captures={};refs={}
    for l in order:
        cg=torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):refs[l]=compiled[l](*x)
        cg.replay();torch.cuda.synchronize()
        captures[l]=cg
        eager_ref=eager['A'](*x)
        ordinary_ref=compiled[l](*x)
        for kind,ref in [('A_eager',eager_ref),(l+'_ordinary',ordinary_ref)]:
            for i,(a,b) in enumerate(zip(ref,refs[l])):
                check=compare(a,b)
                log(dict(arm=l,reference=kind,idx=i,**check),out/'capture-correctness.jsonl')
                if not check['close']:
                    raise RuntimeError(f'CUDA graph output mismatch for {l}, {kind}, {i}')
        del eager_ref,ordinary_ref
    for mode in (['replay','ordinary'] if args.rep%2==0 else ['ordinary','replay']):
        cal={l:(captures[l].replay if mode=='replay' else lambda fn=compiled[l]:fn(*x)) for l in order}
        cal['A2']=cal['A']
        for _ in range(10):
            for g in cal.values():g()
        torch.cuda.synchronize()
        e,f=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        count=6;blocks=8 if args.job=='screen' else 18
        for b in range(blocks):
            ls=list(cal);rng.shuffle(ls)
            for l in ls:
                torch.cuda.synchronize(); start=time.perf_counter_ns();e.record()
                for _ in range(count):cal[l]()
                f.record();f.synchronize()
                wall=(time.perf_counter_ns()-start)/1000/count
                log(dict(rep=args.rep,mode=mode,block=b,arm=l,event_us=e.elapsed_time(f)*1000/count,wall_us=wall),out/'time.jsonl')
    (out/'done').touch()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('setting',choices=['on','off'])
    p.add_argument('job',choices=['trace','screen','final','check'])
    p.add_argument('--family',default='qk',choices=['qk','bn'])
    p.add_argument('--rep',default=0,type=int)
    p.add_argument('--seq',default=64,type=int)
    p.add_argument('--arms',default=['A','all','Aprime','one'],nargs='+')
    p.add_argument('--out',required=True,type=Path)
    main(p.parse_args())
