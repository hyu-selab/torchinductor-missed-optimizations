from variant import *
from train import step,compare_all
from bench import Site
@torch.inference_mode()
def infer(k,kind,case,d):
    configure(k)
    m,cpu,_=load(k);x=cpu().cuda()
    names=read(root/'variants'/f'{k}-{kind}'/'result.json')['names']
    arms=['A','B'] if case=='shape' else ['Aoff','Boff']
    if case=='shape':
        if x.ndim==4:x=torch.cat([x,x.flip(-1),x,x.flip(-2)])
        else:x=torch.cat([x[:1],x[:1,:16]],1)
    res=dict(input=list(x.shape),arms={},comparison={},device=os.environ['CUDA_VISIBLE_DEVICES'])
    results={}
    for label in arms:
        mod=modify(m,names,kind,label)
        config.trace.enabled=True;config.trace.debug_dir=str((d/label).resolve())
        results[label[0]+'e']=mod(x)
        events=[];t=time.perf_counter()
        with capture(kind,events,case=='off'):
            y=torch.compile(mod,fullgraph=True,dynamic=False)(x);torch.cuda.synchronize()
        results[label[0]+'c']=y
        f=graph(d/label);code=(f.parent/'output_code.py').read_text()
        res['arms'][label]=dict(seconds=time.perf_counter()-t,events=events,counts=scan(f)['counts'],conv=code.count('extern_kernels.convolution('),mm=code.count('extern_kernels.mm('),addmm=code.count('extern_kernels.addmm('))
    for a,b in [('Ae','Ac'),('Ae','Be'),('Ae','Bc'),('Ac','Bc')]:
        u,v=results[a],results[b]
        res['comparison'][a+'-'+b]=checks(u,v)
        if k=='hf00':
            res.setdefault('nsp',{})[a+'-'+b]=[u[1].tolist(),v[1].tolist()]
    return res

def train_control(d):
    k='tv00';configure(k);config.freezing=False
    base,cpu,_=load(k);x=cpu().cuda();x=torch.cat([x,x.flip(-1)])
    names=read(root/'variants'/'tv00-P'/'result.json')['names']
    prior={}
    for n,m in base.named_modules():
        if isinstance(m,nn.Dropout):prior[n]=m.p;m.p=0.
    res=dict(dropout=prior,arms={},comparison={})
    outputs={}
    for label in ['Ae','Ac','Be','Bc']:
        m=copy.deepcopy(base)
        if label.startswith('B'):m=modify(m,names,'P',label)
        res['arms'][label],outputs[label]=step(m,x,k,label.endswith('c'),d/label)
    for a,b in [('Ae','Ac'),('Ae','Be'),('Ae','Bc'),('Ac','Bc')]:
        res['comparison'][a+'-'+b]=compare_all(outputs[a],outputs[b])
    return res

@torch.inference_mode()
def local_check(i,d):
    k='timm11';configure(k)
    base,cpu,_=load(k);x=cpu().cuda()
    names=read(root/'variants'/'timm11-V'/'result.json')['names']
    name=next(n for n in names if n.endswith('proj_w'))
    store=[];hook=base.get_submodule(name).register_forward_pre_hook(lambda s,a:store.append(a[0]))
    base(x);hook.remove();v=store[0]
    result=dict(name=name,shape=list(v.shape),events={},times=[],compile={})
    funcs={};ys={}
    for label in (['A','B'] if i%2==1 else ['B','A']):
        mod=modify(base,names,'V',label).get_submodule(name);fn=torch.compile(Site([mod]),fullgraph=True,dynamic=False)
        events=[];t=time.perf_counter()
        with capture('V',events):ys[label]=fn(v);torch.cuda.synchronize()
        result['compile'][label]=time.perf_counter()-t
        result['events'][label]=events;funcs[label]=fn
        for _ in range(20):fn(v)
    result['check']=checks(ys['A'],ys['B'])
    start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
    for j in range(12):
        row={}
        for l in ('AB' if (i+j)%2 else 'BA'):
            torch.cuda.synchronize();start.record()
            for _ in range(32):funcs[l](v)
            end.record();end.synchronize();row[l]=start.elapsed_time(end)*1000/32
        result['times'].append(row)
    return result
if __name__=='__main__':
    case,key=sys.argv[1:];d=root/'extra'/(case+'-'+key);d.mkdir(parents=True,exist_ok=False)
    if case=='dropout':r=train_control(d)
    elif case=='local':r=local_check(int(key),d)
    else:r=infer(*key.split('-'),case,d)
    (d/'result.json').write_text(json.dumps(r,indent=1,default=str))
