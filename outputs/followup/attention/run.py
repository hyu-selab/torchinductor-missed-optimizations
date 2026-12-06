"""Whole-model ConvBERT-small on stock TorchInductor with a local dynamic-convolution source edit."""
import argparse
import contextlib
import copy
import difflib
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
from unittest.mock import patch
import random
import re
import statistics
import textwrap
import time
import types
import torch
from tokenizers import BertWordPieceTokenizer
from transformers import ConvBertModel
from transformers.models.convbert import modeling_convbert as cb
from torch._dynamo.utils import counters
from torch._inductor import config,metrics

HERE=Path(__file__).resolve().parent
ATTN=cb.ConvBertSelfAttention
EXTRA_DIAGNOSTICS=True
BASE=textwrap.dedent(inspect.getsource(ATTN.forward))
MUL_SOURCE='conv_out_layer = torch.matmul(conv_out_layer, conv_kernel_layer)'
MUL_REPLACEMENT='conv_out_layer = (conv_out_layer * conv_kernel_layer.transpose(1, 2)).sum(dim=-1, keepdim=True)'
BEGIN='    conv_out_layer = torch.reshape(conv_out_layer, [input_shape[0], -1, self.all_head_size])'
END='    conv_out_layer = torch.reshape(conv_out_layer, [-1, self.all_head_size])'
WINDOW_REPLACEMENT="""    width = self.conv_kernel_size
    pad = (width - 1) // 2
    windows = torch.nn.functional.pad(conv_out_layer, (0, 0, pad, pad)).unfold(1, width, 1)
    windows = windows.reshape(*input_shape, self.num_attention_heads, self.attention_head_size, width)
    weights = conv_kernel_layer.reshape(*input_shape, self.num_attention_heads, 1, width)
    conv_out_layer = (windows * weights).sum(dim=-1)
"""
def candidate_source(kind):
    if kind in ('A','P'):
        return BASE
    if kind=='mul':
        assert BASE.count(MUL_SOURCE)==1
        return BASE.replace(MUL_SOURCE,MUL_REPLACEMENT)
    if kind=='view':
        return BASE[:BASE.index(BEGIN)]+WINDOW_REPLACEMENT+BASE[BASE.index(END):]
    raise ValueError(kind)

def source_fn(kind):
    if kind=='A':return ATTN.forward
    code=candidate_source(kind)
    fn_scope={}
    exec(compile(code,f'<ConvBertSelfAttention_{kind}>','exec'),vars(cb),fn_scope)
    return fn_scope['forward']

def qualify(label):
    kind=label.split('-')[0]
    if kind in ('A','P'):return kind,0 if kind=='A' else 12
    return kind,1 if '1' in label.split('-') else 12

class Whole(torch.nn.Module):
    def __init__(self,m):
        super().__init__();self.model=m
    def forward(self,ids,mask):
        return self.model(input_ids=ids,attention_mask=mask).last_hidden_state

class WholeEmbeds(Whole):
    def forward(self,embeddings,mask):
        return self.model(inputs_embeds=embeddings,attention_mask=mask).last_hidden_state

def independent(fn,name):
    return types.FunctionType(fn.__code__.replace(co_name=name,co_qualname=name),fn.__globals__,name)

def dump(p,data):
    p.write_text(json.dumps(data,indent=1,ensure_ascii=False,allow_nan=False,default=str))
def append(p,data):
    with p.open('a') as f: print(json.dumps(data,allow_nan=False,default=str),file=f)

def tensors(m):
    return dict(list(m.named_parameters(remove_duplicate=False))+list(m.named_buffers(remove_duplicate=False)))

def models(args):
    model,info=ConvBertModel.from_pretrained(args.checkpoint,local_files_only=True,output_loading_info=True)
    dump(args.out/'load.json',info)
    assert not any(info.values()),info
    model.cuda().eval()
    ts=tensors(model)
    memo={id(t):t for t in ts.values()}
    arms={}
    for label in args.labels:
        k,n=qualify(label)
        m=copy.deepcopy(model,dict(memo))
        assert all(tensors(m)[name] is t for name,t in ts.items())
        layers=[x for x in m.modules() if isinstance(x,ATTN)]
        assert len(layers)==12
        fn=source_fn(k)
        for layer in layers[:n]:layer.forward=types.MethodType(fn,layer)
        wrapper=WholeEmbeds if args.inputs_embeds else Whole
        cls=type('Whole'+label.replace('-','_'),(wrapper,),{'forward':independent(wrapper.forward,'whole_'+label.replace('-','_'))})
        arms[label]=cls(m).eval()
        if k not in ('A','P'):
            (args.out/(k+'.patch')).write_text(''.join(difflib.unified_diff(BASE.splitlines(True),candidate_source(k).splitlines(True),fromfile='upstream/ConvBertSelfAttention.forward',tofile='revised/ConvBertSelfAttention.forward')))
    dump(args.out/'storage.json',dict(named_parameter_buffer_objects=len(ts),shared_identical_objects=True,
                                    upstream_file_sha256=hashlib.sha256(Path(inspect.getfile(ATTN)).read_bytes()).hexdigest(),
                                    modification_sites={l:qualify(l) for l in args.labels}))
    return arms

def inputs(args,seed=0):
    shape=(4,args.seq)
    if seed==0:
        tok=BertWordPieceTokenizer(str(args.checkpoint/'vocab.txt'),lowercase=True)
        orig=(HERE/'text-input.txt').read_text()
        ids0=tok.encode(orig,add_special_tokens=False).ids
        docs=[]
        for i in range(4):
            c=ids0[i*args.seq:i*args.seq+args.seq-2]
            docs.append([tok.token_to_id('[CLS]')]+c+[tok.token_to_id('[SEP]')])
        ids=torch.tensor(docs,dtype=torch.long)
        mask=torch.ones_like(ids)
    else:
        g=torch.Generator(device='cpu').manual_seed(seed+1982)
        ids=torch.randint(0,30522,shape,generator=g,dtype=torch.long)
        mask=torch.ones_like(ids)
        if seed==3:
            for i in range(4):
                stop=max(2,args.seq//(i+1))
                ids[i,stop:]=0;mask[i,stop:]=0
        if seed==4:
            ids[0].fill_(0);ids[1].fill_(30521)
    return ids.cuda(),mask.cuda()

def model_inputs(args, arms, seed=0):
    ids,mask=inputs(args,seed)
    if not args.inputs_embeds:return ids,mask
    assert args.mode=='check'
    base=arms['A'].model.get_input_embeddings()(ids)
    if seed==0:return base,mask
    rng=torch.Generator(device='cpu').manual_seed(1441+seed)
    embeddings=torch.randn(base.shape,generator=rng,dtype=base.dtype).cuda()
    if seed in (2,3):embeddings*=100. if seed==2 else 1e20
    if seed==4:
        embeddings[0,1,2]=float('nan')
        embeddings[1,3,4]=float('inf')
        embeddings[2,5,6]=float('-inf')
    return embeddings,mask

def compare(a,b):
    assert a.shape==b.shape and a.dtype==b.dtype==torch.float32
    finite=a.isfinite()&b.isfinite()
    av,bv=a[finite].double(),b[finite].double()
    err=(av-bv).abs()
    rel=torch.where(err==0,0.,err/av.abs())
    mr=rel.max().item() if rel.numel() else 0.
    bitdiff=(a.contiguous().view(torch.int32)!=b.contiguous().view(torch.int32)).sum().item()
    bad=(~torch.isclose(b,a,atol=5e-4,rtol=1e-4,equal_nan=True)).sum().item()
    extra={}
    if EXTRA_DIAGNOSTICS:
        extra=dict(outside_reverse=(~torch.isclose(a,b,atol=5e-4,rtol=1e-4,equal_nan=True)).sum().item(),
                   reference_nonfinite=(~a.isfinite()).sum().item(),observed_nonfinite=(~b.isfinite()).sum().item())
    return dict(shape=list(a.shape),dtype=str(a.dtype),n=a.numel(),outside=bad,close=not bad,
                bits_different=bitdiff,bits_different_fraction=bitdiff/a.numel(),
                max_abs=err.max().item() if err.numel() else None,max_rel=mr if math.isfinite(mr) else 'Infinity',
                **extra,nonfinite_class_mismatch=((a.isnan()!=b.isnan())|(a.isposinf()!=b.isposinf())|(a.isneginf()!=b.isneginf())).sum().item())

def correctness(eager,compiled,inp,out,seed):
    vals={k:fn(*inp) for k,fn in eager.items()}
    cs={k:fn(*inp) for k,fn in compiled.items()}
    ref='A' if 'A' in eager else next(iter(eager))
    for k in compiled:
        for pair,a,b in [('eager-eager',vals[ref],vals[k]),('eager-origcompiled',vals[ref],cs[ref]),('eager-compiled',vals[ref],cs[k]),('compiled-compiled',cs[ref],cs[k])]:
            append(out/'accuracy.jsonl',dict(seed=seed,arm=k,pair=pair,**compare(a,b)))

def trace(fn,inp,out):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as pr:
        fn(*inp)
        torch.cuda.synchronize()
    pr.export_chrome_trace(str(out/'profile.json'))
    trace=json.loads((out/'profile.json').read_text())['traceEvents']
    ev=[dict(name=e['name'],us=e['dur'],ts=e['ts']) for e in trace if e.get('cat')=='kernel' and e.get('ph')=='X']
    dump(out/'kernels.json',dict(events=ev,kernel_count=len(ev),kernel_sum_us=sum(e['us'] for e in ev)))

def timing(fns,inp,args):
    assert 'A' in fns
    rng=random.Random(33841+args.rep*53+int(args.mode=='screen'))
    graphs={}; lease={}
    for k,fn in fns.items():
        for _ in range(25):fn(*inp)
    torch.cuda.synchronize()
    for k,fn in fns.items():
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g): lease[k]=fn(*inp)
        g.replay();torch.cuda.synchronize()
        append(args.out/'replay-check.jsonl',dict(arm=k,**compare(fn(*inp),lease[k])))
        graphs[k]=g
    methods=['ordinary','replay']
    if args.rep%2:methods.reverse()
    for method in methods:
        runners={k:(g.replay if method=='replay' else lambda fn=fns[k]:fn(*inp)) for k,g in graphs.items()}
        runners['AA']=runners['A']
        for _ in range(15):
            for call in runners.values():call()
        torch.cuda.synchronize()
        labels=list(runners)
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record();end.record();end.synchronize()
        for square in range(2 if args.mode=='screen' else 4):
            rng.shuffle(labels)
            shifts=list(range(len(labels)));rng.shuffle(shifts)
            for block,i in enumerate(shifts):
                for pos,k in enumerate(labels[i:]+labels[:i]):
                    wall=time.perf_counter_ns()
                    start.record()
                    for _ in range(6):runners[k]()
                    end.record();end.synchronize()
                    host=(time.perf_counter_ns()-wall)/6000
                    append(args.out/'times.jsonl',dict(arm=k,method=method,rep=args.rep,block=square*len(labels)+block,pos=pos,event_us=start.elapsed_time(end)*1000/6,host_us=host))

@contextlib.contextmanager
def window_lowering(label, seq, cell, diagnostic, boundary):
    """Place a materialization boundary only on the model's dynamic window clone."""
    from torch._inductor.graph import GraphLowering
    original = GraphLowering.run_node
    count = 0
    handled = 0
    consumers = {}
    blocked = label.endswith('-off')
    window_shape = (4, seq, 128, 9)
    if not blocked and not diagnostic:
        yield
        return
    def run_lowering(graph,node):
        nonlocal count, handled
        if node in consumers:
            window = consumers.pop(node)
            eligible = node.target == torch.ops.aten.mul.Tensor
            before_type = type(window.data.data).__name__
            if blocked and eligible:
                window.realize()
                graph.no_fuse_buffer_names.add(window.get_name())
            result = original(graph,node)
            if diagnostic:
                append(cell/'consumer-lowering.jsonl', dict(consumer=node.name,
                       target=str(node.target),eligible=eligible,off=blocked,before=before_type,
                       after=type(window.data.data).__name__))
            handled += 1
            return result
        result = original(graph,node)
        if node.target != torch.ops.aten.clone.default:
            return result
        if tuple(node.meta["val"].shape) != window_shape:
            return result
        users = list(node.users)
        # This specific clone has exactly the K-window contraction's reshape consumer.
        assert len(users)==1 and tuple(users[0].meta["val"].shape)==(8*seq,64,9),users
        count += 1
        before = str(type(result.data.data).__name__)
        if boundary == 'consumer':
            next_users = list(users[0].users)
            assert len(next_users)==1,next_users
            consumer = next_users[0]
            if consumer.target == torch.ops.aten.expand.default:
                next_users = list(consumer.users)
                assert len(next_users)==1,next_users
                consumer = next_users[0]
            assert consumer.target in (torch.ops.aten.bmm.default,torch.ops.aten.mul.Tensor),consumer
            consumers[consumer] = result
        elif blocked:
            result.realize()
            graph.no_fuse_buffer_names.add(result.get_name())
        if diagnostic:
            append(cell/'window-lowering.jsonl', dict(node=node.name,source=node.meta.get('stack_trace',''),
                   fx_consumer=users[0].name,shape=window_shape,off=blocked,before=before,
                   after=type(result.data.data).__name__,buffer=result.get_name() if blocked and boundary=="producer" else None))
        return result
    with patch.object(GraphLowering,'run_node',run_lowering):
        yield
    assert count==12, (label,count)
    if boundary=="consumer":
        assert handled == count and not consumers

@torch.inference_mode()
def run(args):
    global EXTRA_DIAGNOSTICS
    EXTRA_DIAGNOSTICS=not args.initial_diagnostics
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);torch.manual_seed(15)
    torch.backends.cuda.matmul.fp32_precision='ieee';torch.backends.cudnn.fp32_precision='ieee'
    config.triton.cudagraphs=False;config.max_autotune=False
    if args.mode != 'screen':
        config.fx_graph_cache=False
        import torch._functorch.config as fc_config
        fc_config.enable_autograd_cache=False
    seq=args.seq
    eager=models(args); inp=model_inputs(args,eager)
    dump(args.out/'environment.json',dict(device=str(torch.cuda.get_device_properties(0)),torch=torch.__version__,commit=torch.version.git_version,
        config={k:str(v) for k,v in config.get_config_copy().items()},
        **({} if args.initial_diagnostics else dict(input_kind='embeddings' if args.inputs_embeds else 'ids')),
        token_ids=(inp[0] if args.initial_diagnostics else inputs(args)[0]).tolist(),mask=inp[1].tolist()))
    fns={}
    order=list(eager)
    random.Random(1161+args.rep).shuffle(order)
    for k in order:
        cell=args.out/k
        cell.mkdir()
        if args.mode=='trace':config.force_disable_caches=True;config.trace.enabled=True;config.trace.debug_dir=str(cell.resolve())
        metrics.reset();before=counters['stats']['unique_graphs'];t0=time.perf_counter()
        fn=torch.compile(eager[k],backend='inductor',fullgraph=True,dynamic=False)
        with window_lowering(k,seq,cell,args.mode=='trace' and not k.startswith('view'),args.boundary):
            fn(*inp);torch.cuda.synchronize()
        fns[k]=fn
        dump(cell/'compile.json',dict(seconds=time.perf_counter()-t0,graphs=counters['stats']['unique_graphs']-before,generated=metrics.generated_kernel_count))
        assert counters['stats']['unique_graphs']-before==1
        if args.mode=='trace':
            for _ in range(7):fn(*inp)
            trace(fn,inp,cell)
    with torch.compiler.set_stance('fail_on_recompile'):
        if args.mode in ('screen','check','trace'):
            for seed in (range(5) if args.mode=='check' else [0]):correctness(eager,fns,model_inputs(args,eager,seed),args.out,seed)
        if args.mode in ('screen','final'):timing(fns,inp,args)
    (args.out/'done').touch()
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('mode',choices=['trace','screen','final','check'])
 p.add_argument('--labels',nargs='+',required=True)
 p.add_argument('--boundary',choices=['producer','consumer'],default='producer')
 p.add_argument('--inputs-embeds',action='store_true')
 p.add_argument('--initial-diagnostics',action='store_true')
 p.add_argument('--seq',type=int,default=128);p.add_argument('--rep',type=int,default=0)
 p.add_argument('--checkpoint',type=Path,default=Path('work/followup-attention/checkpoint'))
 p.add_argument('--out',type=Path,required=True)
 run(p.parse_args())
