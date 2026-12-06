"""Supplementary host-starvation sensitivity check, stock dispatch and CUDA events."""
import argparse
import json
import random
from pathlib import Path
import torch
import run


def measure(fn, args, start, stop):
    attempts = []
    for cycles in (6000000,18000000,45000000):
        # The existing PyTorch delay kernel is before both timed events.
        # If the start event has not executed by the time all work is issued,
        # the entire interval was enqueued before measurement began.
        torch.cuda._sleep(cycles)
        start.record()
        for _ in range(12):
            fn(*args)
        stop.record()
        queued = not start.query()
        stop.synchronize()
        us = start.elapsed_time(stop)*1000/12
        attempts.append(dict(cycles=cycles, confirmed=queued, event_us=us))
        if queued:
            return us, attempts
    raise RuntimeError(f'Unable to verify device prequeue: {attempts}')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--process',required=True,type=int)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--appendix',action='store_true')
    a=p.parse_args()
    run.setup()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with (torch.no_grad() if a.appendix else torch.inference_mode()), torch.autocast('cuda',enabled=False), a.output.open('x',buffering=1) as out:
        def log(event,**fields):
            print(json.dumps(dict(event=event,process=a.process,**fields),allow_nan=False),file=out)
        log('protocol',appendix=a.appendix,gpu=str(torch.cuda.get_device_properties(0).uuid))
        shapes = [run.SHAPES[0]] if a.appendix else run.SHAPES[a.process%3:] + run.SHAPES[:a.process%3]
        for shape in shapes:
            if a.appendix:
                g=torch.Generator(device='cpu').manual_seed(20261031)
                args=[x.cuda() for x in (torch.randn(shape[:3],generator=g),torch.randn((shape[3],shape[2]),generator=g)*0.02,torch.randn(shape[3],generator=g))]
            else:
                args=run.inputs(shape,20261202)
            fns=run.build(shape,args,a.process,log)
            fns['A_repeat']=fns['A_on']
            rng=random.Random(95171+a.process*23+shape[1])
            start,stop=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            with torch.compiler.set_stance('fail_on_recompile'):
                for _ in range(100):
                    for f in fns.values():
                        f(*args)
                torch.cuda.synchronize()
                start.record()
                stop.record()
                stop.synchronize()
                for square in range(4):
                    order=list(fns)
                    rng.shuffle(order)
                    shifts=list(range(6))
                    rng.shuffle(shifts)
                    for row, shift in enumerate(shifts):
                        for pos,key in enumerate(order[shift:]+order[:shift]):
                            us,attempts=measure(fns[key],args,start,stop)
                            log('time',shape=shape,arm=key,block=square*6+row,position=pos,calls=12,
                                gpu_event_us=us,attempts=attempts)
        log('complete')

if __name__=='__main__':
    main()
