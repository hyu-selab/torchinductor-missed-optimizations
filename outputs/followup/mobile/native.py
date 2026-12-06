"""Ordinary compiled API calls with stock Inductor-managed CUDA Graphs explicitly enabled."""
import argparse
import json
import random
import statistics as st
import time
from pathlib import Path

from run import compare, config, dump, inputs, intervention, log, make, tensors
import torch
from torch._dynamo.utils import counters
from torch._functorch import config as fc
from torch._inductor.codecache import PyCodeCache
from transformers import MobileBertForPreTraining


def clone_outputs(outputs):
    return tuple(t.clone() for t in outputs)


@torch.inference_mode()
def main(args):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.fp32_precision='ieee'
    torch.backends.cudnn.fp32_precision='ieee'
    config.freezing=True
    config.triton.cudagraphs=True
    config.max_autotune=config.max_autotune_gemm=False
    config.enable_linear_binary_folding=False
    config.fx_graph_cache=False
    fc.enable_autograd_cache=False
    model,info=MobileBertForPreTraining.from_pretrained('work/model/checkpoint',local_files_only=True,output_loading_info=True)
    assert not any(info.values()),info
    base=model.cuda().eval()
    arms=['A','all','Aprime','one']
    eager=make(base,'qk',arms)
    x=inputs(args.seq,0)
    rng=random.Random(19101+args.rep)
    order=list(arms);rng.shuffle(order)
    out=args.out;out.mkdir(parents=True,exist_ok=False)
    dump(dict(arms=arms,order=order,cudagraphs=True,freezing=True,storage=len(tensors(base)),seq=args.seq,seed=0),out/'environment.json')
    compiled={}
    for arm in order:
        before=counters['stats']['unique_graphs']; t0=time.perf_counter();print('compile',arm,flush=True)
        with intervention(args.setting=='off',False,None):
            fn=torch.compile(eager[arm],fullgraph=True,dynamic=False,backend='inductor')
            for _ in range(4):fn(*x)
            torch.cuda.synchronize()
        compiled[arm]=fn
        log(dict(arm=arm,first_s=time.perf_counter()-t0,graphs=counters['stats']['unique_graphs']-before,inductor=dict(counters['inductor'])),out/'compile.jsonl')
    if args.job in ['screen','check']:
        for seed in ([0] if args.job=='screen' else range(5)):
            inp=inputs(args.seq,seed)
            a_eager=clone_outputs(eager['A'](*inp)); a_compiled=clone_outputs(compiled['A'](*inp))
            for arm in order:
                b_eager=clone_outputs(eager[arm](*inp));b_compiled=clone_outputs(compiled[arm](*inp))
                for left,right,r,s in [('A_eager',arm+'_eager',a_eager,b_eager),('A_eager',arm+'_compiled',a_eager,b_compiled),('A_compiled',arm+'_compiled',a_compiled,b_compiled)]:
                    for idx,(aa,bb) in enumerate(zip(r,s)):
                        stat=compare(aa,bb)
                        log(dict(seed=seed,ref=left,other=right,idx=idx,**stat),out/'correctness.jsonl')
                        if not stat['close']:raise RuntimeError('declared output tolerance failed')
        if args.job=='check':(out/'done').touch();return
        for arm in order:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as p:
                compiled[arm](*x);torch.cuda.synchronize()
            ev=[e.name for e in p.events() if 'graphlaunch' in e.name.lower()]
            log(dict(arm=arm,graph_launch=ev),out/'graph-launch.jsonl')
            if not ev:raise RuntimeError('no native CUDA graph launch observed')
    for arm in order:
        for _ in range(20):compiled[arm](*x)
    torch.cuda.synchronize()
    calls={arm:(lambda fn=compiled[arm]:fn(*x)) for arm in order}
    calls['A2']=calls['A']
    for _ in range(10):
        for call in calls.values():call()
    torch.cuda.synchronize()
    event,done=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    for block in range(8 if args.job=='screen' else 18):
        labels=list(calls);rng.shuffle(labels)
        for arm in labels:
            torch.cuda.synchronize();t0=time.perf_counter_ns();event.record()
            for _ in range(6):calls[arm]()
            done.record();done.synchronize()
            wall=(time.perf_counter_ns()-t0)/1000/6
            log(dict(rep=args.rep,mode='native_graph',block=block,arm=arm,event_us=event.elapsed_time(done)*1000/6,wall_us=wall),out/'time.jsonl')
    (out/'done').touch()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('setting',choices=['on','off']);p.add_argument('job',choices=['screen','final','check'])
    p.add_argument('--seq',type=int,default=64);p.add_argument('--rep',type=int,default=0);p.add_argument('--out',required=True,type=Path)
    main(p.parse_args())
