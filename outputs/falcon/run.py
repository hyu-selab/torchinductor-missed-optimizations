"""Falcon-RW-1B, one modified first-layer QKV projection, FP32 prefill inference."""
import argparse
from contextlib import ExitStack, nullcontext
import copy
import gzip
import json
import os
from pathlib import Path
import random
import sys
import time
import types

import torch
from torch._inductor import config, metrics
from transformers import FalconForCausalLM

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiment1'))
from instrument import observe_target, disable_target
from trace_case import forward_profile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'model'))
from run_model import compare


def moved(self, input):
    if self.bias is None:
        return input @ self.weight.T
    flat = input.reshape(-1, self.weight.shape[1])
    return ((flat @ self.weight.T) + self.bias).reshape(*input.shape[:-1], self.weight.shape[0])


class Full(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, ids):
        return self.model(input_ids=ids, use_cache=False, return_dict=True).logits


def save(path, data):
    path.write_text(json.dumps(data,indent=2,default=str,allow_nan=False)+'\n')


def append(path, **data):
    with path.open('a') as f:
        print(json.dumps(data,default=str,allow_nan=False),file=f)


def get_inputs(model,scope,seed,length):
    gen=torch.Generator(device='cuda').manual_seed(seed)
    ids=torch.randint(0,model.config.vocab_size,(2,length),generator=gen,device='cuda')
    if seed==3:
        ids[0].zero_()
        ids[1].fill_(model.config.vocab_size-1)
    if scope=='full':
        return (ids,)
    block=model.transformer.h[0]
    # This checkpoint has parallel_attn=False, its first attention receives this activation.
    x=block.input_layernorm(model.transformer.word_embeddings(ids))
    if seed==4:
        x[0,0].fill_(-0.0)
        x[1,0,0]=float('nan')
        x[1,1,0]=float('inf')
        x[1,2,0]=-float('inf')
    return (x,)


@torch.inference_mode()
def main(args):
    out=args.out;out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.fp32_precision='ieee'
    torch.backends.cudnn.fp32_precision='ieee'
    config.triton.cudagraphs=False
    config.max_autotune=config.max_autotune_gemm=config.max_autotune_pointwise=False
    # Ensure isolated graph variants even if both variants initially lower to the same FX graph.
    config.fx_graph_cache=False
    config.fx_graph_remote_cache=False
    import torch._functorch.config as ft
    ft.enable_autograd_cache=ft.enable_remote_autograd_cache=False
    model,info=FalconForCausalLM.from_pretrained(args.ckpt,local_files_only=True,dtype=torch.float32,
                                                attn_implementation='sdpa',output_loading_info=True)
    save(out/'weights.json',info)
    if any(info.values()):
        raise RuntimeError('Incomplete pretrained loading: '+str(info))
    model=model.eval().cuda()
    # Share actual parameter storage; only module objects and the singled-out method differ.
    clone=copy.deepcopy(model,memo={id(p):p for p in model.parameters()})
    a=model.transformer.h[0].self_attention.query_key_value
    b=clone.transformer.h[0].self_attention.query_key_value
    assert a.weight is b.weight and a.bias is b.bias and a.bias is not None and a.weight.dtype==torch.float32
    b.forward=types.MethodType(moved,b)
    modules={'A':a,'B':b} if args.scope=='qkv' else {'A':Full(model),'B':Full(clone)}
    inputs=get_inputs(model,args.scope,101,args.seq)
    compiled={}
    order=['A-on','B-on','A-off','B-off']
    random.Random(717+args.rep).shuffle(order)
    for arm in order:
        print('compiling',arm,flush=True)
        label,state=arm.split('-');metrics.reset()
        # Each arm owns its own Dynamo code object, and the mutable global is a
        # private globals dictionary per wrapper. Do not reset while other arms are live.
        def invoke(*inputs):
            return module(*inputs)
        code=invoke.__code__.replace(co_name=arm,co_qualname=arm)
        wrapper=types.FunctionType(code,dict(globals(),module=modules[label]),arm)
        with ExitStack() as stack:
            if args.job=='trace':
                asc=out/arm;asc.mkdir()
                config.trace.enabled=True; config.trace.debug_dir=str(asc.resolve())
                fp=stack.enter_context(gzip.open(asc/'matcher.jsonl.gz','wt'))
                def emit(event,**data):
                    fp.write(json.dumps(dict(event=event,**data),default=str)+'\n')
                stack.enter_context(observe_target(emit,off=state=='off'))
            elif state=='off':
                stack.enter_context(disable_target())
            start=time.perf_counter()
            fn=torch.compile(wrapper,fullgraph=True,dynamic=False,backend='inductor')
            fn(*inputs);torch.cuda.synchronize()
            compiled[arm]=fn
            append(out/'compilation.jsonl',arm=arm,sec=time.perf_counter()-start,generated=metrics.generated_kernel_count)
            if args.job=='trace':
                # Profile immediately, before the next compiler intervention.
                for _ in range(4):fn(*inputs)
                save(asc/'kernels.json',forward_profile(fn,inputs,asc/'kineto.json'))
        if args.job=='trace':
            continue
    if args.job=='trace':return
    with torch.compiler.set_stance('fail_on_recompile'):
        if args.job=='verify':
            for seed in [1,2,3,4]:
                sample=get_inputs(model,args.scope,seed,args.seq)
                results={arm:fn(*sample) for arm,fn in compiled.items()}
                results.update({arm+'-eager':fn(*sample) for arm,fn in modules.items()})
                pairs=[('A-eager','B-eager')]+[('A-eager',arm) for arm in compiled]+[
                    ('A-on','B-on'),('A-off','B-off'),('A-on','A-off'),('B-on','B-off')]
                for f,t in pairs:
                    append(out/'accuracy.jsonl',seed=seed,reference=f,candidate=t,**compare(results[f],results[t]))
        else:
            ran=random.Random(9937+args.rep)
            arms=dict(compiled);arms['A-repeat']=arms['A-on']
            for _ in range(10 if args.scope=='full' else 40):
                for fn in arms.values():fn(*inputs)
            torch.cuda.synchronize()
            calls=2 if args.scope=='full' else 24
            for square in range(2):
                labels=list(arms);ran.shuffle(labels);shifts=list(range(len(labels)));ran.shuffle(shifts)
                for i,shift in enumerate(shifts):
                    for pos,arm in enumerate(labels[shift:]+labels[:shift]):
                        start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                        wall=time.perf_counter_ns();start.record()
                        for _ in range(calls): arms[arm](*inputs)
                        end.record();end.synchronize()
                        append(out/'timings.jsonl',rep=args.rep,block=square*5+i,pos=pos,arm=arm,calls=calls,
                               event_us=start.elapsed_time(end)*1000/calls,wall_us=(time.perf_counter_ns()-wall)/1000/calls)
            if args.rep==4:
                # Check the very tensors used for these timing measurements, after the final block.
                vals={arm:fn(*inputs) for arm,fn in compiled.items()}
                vals.update({key+'-eager':module(*inputs) for key,module in modules.items()})
                for ref,cand in [('A-eager','B-eager')]+[('A-eager',arm) for arm in compiled]+[('A-on','B-on'),('A-off','B-off')]:
                    append(out/'timing_input_accuracy.jsonl',seed=101,reference=ref,candidate=cand,
                           **compare(vals[ref],vals[cand]))
    save(out/'complete.json',{'job':args.job,'scope':args.scope,'rep':args.rep,'B':2,'T':args.seq})


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('scope',choices=['qkv','full']);ap.add_argument('job',choices=['trace','verify','time']);ap.add_argument('--rep',type=int,default=0);ap.add_argument('--seq',type=int,default=32);ap.add_argument('--ckpt',default='work/falcon/checkpoint');ap.add_argument('--out',type=Path,required=True);main(ap.parse_args())
