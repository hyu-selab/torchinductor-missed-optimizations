"""One supervised/diagnostic training step. Training is a separate exploratory cohort."""
from models import *
from detect import scan
from torch._dynamo.utils import counters
import sys,traceback,time

def step(model,x,k,compiled,d):
    config.trace.enabled=True;config.trace.debug_dir=str(d.resolve())
    model.train()
    opt=torch.optim.SGD(model.parameters(),lr=1e-4)
    opt.zero_grad(set_to_none=True)
    before=counters['stats']['unique_graphs']
    forward=torch.compile(model,fullgraph=True,dynamic=False) if compiled else model
    torch.manual_seed(884)
    t=time.perf_counter();y=forward(x)
    if k=='hf11':
        loss=nn.functional.cross_entropy(y[:,:-1].flatten(0,1),x[:,1:].flatten())
    elif k=='hf04':
        loss=y[:,:,0].square().mean()
    else:loss=nn.functional.cross_entropy(y,torch.tensor([258,258],device='cuda'))
    loss.backward()
    grads={n:p.grad.detach().cpu() for n,p in model.named_parameters() if p.grad is not None}
    opt.step();torch.cuda.synchronize()
    result=dict(loss=float(loss.detach()),elapsed_s=time.perf_counter()-t,n_grad=len(grads),graphs=counters['stats']['unique_graphs']-before,
                grad_finite=all(bool(t.isfinite().all()) for t in grads.values()))
    records={}
    for f in d.rglob('fx_graph_transformed.py'):
        records[str(f.relative_to(d))]=scan(f)
    result['fx']=records
    return result,dict(output={'y':y.detach().cpu()},grads=grads,updated={n:p.detach().cpu() for n,p in model.named_parameters() if n in grads},
                       buffers={n:b.detach().cpu() for n,b in model.named_buffers()})

def compare_all(a,b):
    out={}
    for tag,s in a.items():
        assert set(s)==set(b[tag])
        vals=[]
        for n,t in s.items():
            w=b[tag][n]
            diff=int((~torch.isclose(w,t,atol=5e-4,rtol=1e-4)).sum()) if t.is_floating_point() else int((t!=w).sum())
            vals.append((n,t.numel(),diff))
        out[tag]=dict(tensors=len(vals),elements=sum(v[1] for v in vals),outside=sum(v[2] for v in vals),examples=[r for r in vals if r[2]][:10])
    return out

if __name__=='__main__':
    k=sys.argv[1];out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=False)
    res=dict(k=k,arms={},comparisons={})
    try:
        configure(k);config.freezing=False
        base,cpu,_=load(k);x=cpu().cuda()
        if x.ndim==4:x=torch.cat([x,x.flip(-1)])
        record=root/'retry'/k/'status.json'
        if not record.is_file():record=root/'raw'/k/'status.json'
        names=json.loads(record.read_text())['sites']['P']
        res['input_shape']=list(x.shape);res['locations']=names
        states={}
        for arm in (['Ae','Ac','Be','Bc'] if names else ['Ae','Ac']):
            m=copy.deepcopy(base)
            if arm.startswith('B'):m=modify(m,names,'P',arm)
            r,z=step(m,x,k,arm.endswith('c'),out/arm)
            res['arms'][arm]=r;states[arm]=z
            del m
        for a,b in [('Ae','Ac'),('Ae','Be'),('Ae','Bc'),('Ac','Bc')]:
            if b in states:res['comparisons'][a+'-'+b]=compare_all(states[a],states[b])
        res['state']='complete'
    except Exception as exc:traceback.print_exc();res.update(state='failed',error=repr(exc)[:1000])
    (out/'result.json').write_text(json.dumps(res,indent=1,default=str))
