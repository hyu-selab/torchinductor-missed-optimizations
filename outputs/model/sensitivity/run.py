"""Compare ordinary launches and graph replay with shared immutable model storage."""
import argparse
import copy
import json
import os
import random
import sys
import time
import types
from pathlib import Path

import torch
from transformers import MobileBertForPreTraining

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_model import Full, compare, log, make_inputs, moved_reshape


def independent_function(function, name):
    code = function.__code__.replace(co_name=name, co_qualname=name)
    replacement = types.FunctionType(code, function.__globals__, name, function.__defaults__, function.__closure__)
    replacement.__kwdefaults__ = function.__kwdefaults__
    assert replacement.__code__.co_code == function.__code__.co_code
    return replacement


def tensors(model):
    return {**dict(model.named_parameters(remove_duplicate=False)), **dict(model.named_buffers(remove_duplicate=False))}


def setup(args):
    base,info = MobileBertForPreTraining.from_pretrained(args.checkpoint, local_files_only=True, output_loading_info=True)
    assert not any(info.values()), info
    base = base.cuda().eval()
    orig = tensors(base)
    memo = {id(t):t for t in orig.values()}
    b, c = copy.deepcopy(base,memo.copy()), copy.deepcopy(base,memo.copy())
    models = dict(A=base,B=b,C=c)
    for l in models:
        other = tensors(models[l])
        assert orig.keys() == other.keys()
        assert all(orig[k] is other[k] and orig[k].data_ptr() == other[k].data_ptr() for k in orig)
        if l!='A':
            assert all(module is not dict(base.named_modules())[name] for name,module in models[l].named_modules())
    c_orig = independent_function(type(c.cls.predictions).forward,"original_head_copy")
    c.cls.predictions.forward = types.MethodType(c_orig,c.cls.predictions)
    b.cls.predictions.forward = types.MethodType(moved_reshape,b.cls.predictions)
    wrappers={}
    for label,m in models.items():
        # Distinct Python code objects with the same body force independent frontend entry points.
        entry = independent_function(Full.forward,"full_" + label)
        wrapper_type=type("Full_"+label,(Full,),dict(forward=entry))
        wrappers[label]=wrapper_type(m).eval()
    (args.out/'storage.json').write_text(json.dumps(
        dict(all_named_parameters_and_buffers_identical_objects_and_data_ptrs=True,
             named_tensors=len(orig),distinct_tensors=len({id(t) for t in orig.values()}),
             distinct_model_objects=3,shared_input_objects=True,
             module_count=len(list(base.modules()))),indent=2))
    return wrappers, make_inputs("full",base,1,64)


@torch.inference_mode()
def run(args):
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(913)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    eager, inputs=setup(args)
    rng=random.Random(4701+args.rep)
    order=list(eager)
    rng.shuffle(order)
    compiled={}
    from torch._dynamo.utils import counters
    for label in order:
        before=counters['stats']['unique_graphs']
        fn=torch.compile(eager[label],backend='inductor',fullgraph=True,dynamic=False)
        outputs=fn(*inputs)
        torch.cuda.synchronize()
        compiled[label]=fn
        log(dict(label=label,unique_graphs_before=before,unique_graphs_after=counters['stats']['unique_graphs']),
            args.out/'compile.jsonl')
        assert counters['stats']['unique_graphs'] > before, label
    baseline=eager['A'](*inputs)
    for label in order:
        for reference_name,source,fn_name,target in [('A_eager',baseline,label+'_eager',eager[label](*inputs)),
                                                       ('A_eager',baseline,label+'_compiled',compiled[label](*inputs)),
                                                       ('A_compiled',compiled['A'](*inputs),label+'_compiled',compiled[label](*inputs))]:
            for i,(x,y) in enumerate(zip(source,target,strict=True)):
                log(dict(ref=reference_name,other=fn_name,output=i,**compare(x,y)),args.out/'correctness.jsonl')
    for _ in range(30):
        for label in order:
            compiled[label](*inputs)
    torch.cuda.synchronize()
    graphs={}
    leases={}
    for label in order:
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            saved=compiled[label](*inputs)
        graph.replay()
        torch.cuda.synchronize()
        for i,(x,y) in enumerate(zip(compiled[label](*inputs),saved,strict=True)):
            log(dict(ref=label+'_compiled',other=label+'_replay',output=i,**compare(x,y)),args.out/'correctness.jsonl')
        graphs[label]=graph
        leases[label]=saved
    ordinary={l:(lambda fn=compiled[l]:fn(*inputs)) for l in order}
    replay={l:graphs[l].replay for l in order}
    modes={'ordinary':ordinary,'replay':replay}
    mode_order=list(modes)
    if args.rep%2:
        mode_order.reverse()
    captures=counters['stats']['unique_graphs']
    for mode in mode_order:
        calls=modes[mode]
        for _ in range(30):
            for label in order: calls[label]()
        torch.cuda.synchronize()
        for block in range(20):
            labels=['A','B','C','A_control']
            rng.shuffle(labels)
            for label in labels:
                fn=calls['A' if label=='A_control' else label]
                a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize()
                wall=time.perf_counter_ns()
                a.record()
                for _ in range(6):
                    fn()
                b.record()
                b.synchronize()
                wall=(time.perf_counter_ns()-wall)/6000
                log(dict(rep=args.rep,mode=mode,block=block,label=label,cuda_us=a.elapsed_time(b)*1000/6,
                         host_us=wall),args.out/'timings.jsonl')
    assert counters['stats']['unique_graphs']==captures, "recompiled during measurements"
    if args.rep==0:
        for mode,calls in modes.items():
            for label,fn in calls.items():
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                        torch.profiler.ProfilerActivity.CUDA]) as prof:
                    fn()
                    torch.cuda.synchronize()
                ev=[dict(name=e.name,duration_us=e.time_range.elapsed_us()) for e in prof.events()
                    if e.device_type==torch.autograd.DeviceType.CUDA]
                (args.out/f"profile-{mode}-{label}.json").write_text(json.dumps(ev))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--rep',type=int,required=True)
    p.add_argument('--out',type=Path,required=True)
    run(p.parse_args())
