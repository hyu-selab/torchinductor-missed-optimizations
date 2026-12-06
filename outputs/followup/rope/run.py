import argparse
import copy
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import types
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'source'))
import model as m
sys.path.insert(0,str(HERE.parent/'fire'))
import fire


def rotated(xq,xk,freqs_cos,freqs_sin):
    def apply(x):
        z=x.float().unflatten(-1,(-1,2))
        a,b=z.unbind(-1)
        rotation=torch.stack((-b,a),dim=-1)
        c=freqs_cos.view(1,z.shape[1],1,z.shape[3],1)
        s=freqs_sin.view(1,z.shape[1],1,z.shape[3],1)
        return (z*c+rotation*s).flatten(-2).type_as(x)
    return apply(xq),apply(xk)


def build(checkpoint,labels):
    data=torch.load(checkpoint,map_location='cpu',weights_only=True)
    model=m.Transformer(m.ModelArgs(**data['model_args']))
    # Older checkpoint uses DDP prefixes on its training wrapper if present.
    weights={k.removeprefix('_orig_mod.'):v for k,v in data['model'].items()}
    model.load_state_dict(weights,strict=True)
    model=model.cuda().eval()
    fns={}
    for arm in labels:
        net=copy.deepcopy(model)
        net.load_state_dict(model.state_dict(keep_vars=True),assign=True)
        # The upstream constructor registers nonpersistent cosine/sine tables.
        for name,buf in model.named_buffers():
            parent,key=name.rsplit('.',1) if '.' in name else ('',name)
            setattr(net.get_submodule(parent),key,buf)
        for k,v in model.state_dict().items():
            assert v.data_ptr()==net.state_dict()[k].data_ptr()
        assert all(b is dict(net.named_buffers())[k] for k,b in model.named_buffers())
        for idx,block in enumerate(net.layers):
            if arm=='A':continue
            active=arm=='B6' or (arm=='B1' and idx==0)
            glob=dict(m.Attention.forward.__globals__,apply_rotary_emb=rotated if active else m.apply_rotary_emb)
            fn=types.FunctionType(m.Attention.forward.__code__,glob)
            block.attention.forward=types.MethodType(fn,block.attention)
        fn=types.FunctionType(fire.forward.__code__.replace(co_name='outer_'+arm,co_qualname='outer_'+arm),globals())
        wrapper=type('Stories_'+arm,(nn.Module,),{'forward':fn})()
        wrapper.network=net
        fns[arm]=wrapper.eval()
    return fns


def prompt(n=128):
    data=json.loads((HERE/'input/prompts.json').read_text())['ids']
    return torch.tensor(data,dtype=torch.long,device='cuda')[:,:n].contiguous()


def validation(x):
    out={'natural31':prompt(31), 'constant':torch.ones_like(x)}
    for i in [1,17,91]:
        out[f'token-seed-{i}']=torch.randint(0,32000,x.shape,device='cuda',generator=torch.Generator(device='cuda').manual_seed(i))
    return out


@contextmanager
def observe(folder):
    # Capture threshold evaluations from the actual installed lowering;
    # retain evaluated return values and source nodes without modifying decisions.
    from torch._inductor import ir
    from torch._inductor.virtualized import V
    old=sys.getprofile(); records=[]
    def hook(frame,event,ret):
        if event!='return' or frame.f_code.co_name not in {'has_large_inner_fn','has_exceeded_max_reads','should_realize_on_reuse'}:return
        if frame.f_code.co_filename!=ir.__file__:return
        n=V.current_node
        if n is None:return
        records.append(dict(method=frame.f_code.co_name,node=n.name,op=str(n.target),ret=bool(ret),
            inputs=[str(i.target) for i in n.all_input_nodes],users=[str(i.target) for i in n.users]))
    try:
        sys.setprofile(hook)
        yield
    finally:
        sys.setprofile(old)
        (folder/'realize-decisions.json').write_text(json.dumps(records))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['trace','check','time'])
    p.add_argument('--out',type=Path,required=True);p.add_argument('--ckpt',type=Path,required=True)
    p.add_argument('--arms',default='A,B1,B6,C');p.add_argument('--rep',type=int,default=0)
    fire.make_wrappers=build;fire.read_image=prompt
    fire.main(p.parse_args(),source_validation=validation,observer=observe)
