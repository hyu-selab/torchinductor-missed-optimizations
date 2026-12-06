import os,sys,json,time,random,copy,types,traceback
from pathlib import Path
from contextlib import nullcontext
from variant import capture
from models import *
from torch._dynamo.utils import counters

class Site(nn.Module):
    def __init__(self,arms):
        super().__init__();self.ops=nn.ModuleList(arms)
    def forward(self,x):
        return tuple(m(x) for m in self.ops)

def tupled(y):return y if type(y) in (tuple,list) else (y,)
def host_request(fn,cpu):
    y=fn(cpu().cuda())
    return [v.cpu().argmax(-1) for v in tupled(y)]

@torch.inference_mode()
def run(k,kind,i,d):
    configure(k)
    info=json.loads((root/'variants'/f'{k}-{kind}'/'result.json').read_text())
    assert info['correct'] and info['l3']
    names=info['names'];seed=7291+i+int(os.environ.get('SEED_OFFSET','0'))
    rng=random.Random(seed)
    a,cpu,_=load(k);x=cpu().cuda()
    labels=['A','B','P']
    if k in ['tv00','tv03'] or kind=='Q' or os.environ.get('EXTRA_OFF')=='1':labels+=['Aoff','Boff']
    eager={l:(a if l=='A' else modify(a,names,kind,l)) for l in labels}
    num=len(list(a.parameters()))+len(list(a.buffers()))
    def log(name,**m):
        with (d/(name+'.jsonl')).open('a') as f:print(json.dumps(m,default=str),file=f)
    rng.shuffle(labels)
    log('env',pid=os.getpid(),model=k,kind=kind,rep=i,time=time.time(),seed=seed,gpu=os.getenv('CUDA_VISIBLE_DEVICES'),order=labels,params_and_buffers=num)
    compiled={};graphs={};returns={}
    reference=a(x)
    for label in labels:
        fn=torch.compile(eager[label],backend='inductor',fullgraph=True,dynamic=False)
        start=time.perf_counter();before=counters['stats']['unique_graphs']
        with capture(kind,None,True) if label.endswith('off') else nullcontext():
            result=fn(x);torch.cuda.synchronize()
        log('compile',label=label,seconds=time.perf_counter()-start,graphs=counters['stats']['unique_graphs']-before)
        test=checks(reference,result)
        log('verify',label=label,kind='eagerA',values=test)
        assert all(v['outside']==v['nonfinite']==0 for v in test)
        compiled[label]=fn
        for _ in range(15):fn(x)
        torch.cuda.synchronize()
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):returns[label]=fn(x)
        g.replay();torch.cuda.synchronize()
        cc=checks(result,returns[label]);log('verify',label=label,kind='replay',values=cc)
        assert all(v['outside']==v['nonfinite']==0 for v in cc)
        graphs[label]=g
    def timing(mode,runners,n,cycles):
        runners['AA']=runners['A']
        for _ in range(5):
            for f in runners.values():f()
        torch.cuda.synchronize()
        start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
        for cycle in range(cycles):
            order=list(runners);rng.shuffle(order)
            positions=list(range(len(order)));rng.shuffle(positions)
            for off in positions:
                for pos,label in enumerate(order[off:]+order[:off]):
                    f=runners[label]
                    torch.cuda.synchronize()
                    if mode!='request':start.record()
                    t=time.perf_counter_ns()
                    for _ in range(n):f()
                    if mode=='request':torch.cuda.synchronize()
                    else:end.record();end.synchronize()
                    elapsed=(time.perf_counter_ns()-t)*1e-3/n
                    log('times',mode=mode,arm=label,cycle=cycle,block=cycle*len(order)+off,position=pos,n=n,wall_us=elapsed,event_us=None if mode=='request' else start.elapsed_time(end)*1e3/n)
    with torch.compiler.set_stance('fail_on_recompile'):
        modes=['ordinary','replay','request']
        rng.shuffle(modes)
        for mode in modes:
            if mode=='request':runners={l:lambda fn=f:host_request(fn,cpu) for l,f in compiled.items()}
            elif mode=='ordinary':runners={l:lambda fn=f:fn(x) for l,f in compiled.items()}
            else:runners={l:g.replay for l,g in graphs.items()}
            timing(mode,runners,3 if mode=='request' else 6,3)
    (d/'whole.done').touch()
    if kind=='P' or kind=='Q' or (kind=='V' and k not in ['hf02','hf10']):
        subnames=names[:2] if kind=='Q' else names[:1]
        store=[]
        hook=a.get_submodule(subnames[0]).register_forward_pre_hook(lambda s,arg:store.append(arg[0]))
        a(x);hook.remove()
        z=store[0]
        site={}
        for label in ['A','B']:
            block=Site([eager[label].get_submodule(s) for s in subnames])
            f=torch.compile(block,fullgraph=True,dynamic=False)
            t=time.perf_counter();f(z);torch.cuda.synchronize()
            log('site',arm=label,input=list(z.shape),names=subnames,seconds=time.perf_counter()-t)
            site[label]=lambda f=f:f(z)
        timing('local',site,32,2)
    (d/'done').touch()
if __name__=='__main__':
    k,kind=sys.argv[1].split('-');i=int(sys.argv[2]);d=Path(sys.argv[3]);d.mkdir(exist_ok=False,parents=True)
    try:run(k,kind,i,d)
    except Exception as exc:
        (d/'failure.txt').write_text(traceback.format_exc())
        raise
