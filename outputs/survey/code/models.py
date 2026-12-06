from pathlib import Path
import random, os, json, inspect, types, copy, collections
import torch
from torch import nn
from torch._inductor import config
from torch._functorch import config as ft
from panel import panel

root=Path(__file__).resolve().parents[1]
weights=Path('work/survey/weights')
def configure(k):
    torch.manual_seed(1974);torch.set_num_threads(1)
    torch.backends.cuda.matmul.fp32_precision='ieee'
    torch.backends.cudnn.fp32_precision='ieee'
    config.max_autotune=False
    config.triton.cudagraphs=False
    config.fx_graph_cache=False
    config.fx_graph_remote_cache=False
    ft.enable_autograd_cache=False
    ft.enable_remote_autograd_cache=False
    config.freezing=panel[k]['freeze']

class Whole(nn.Module):
    def __init__(self,m,kind):
        super().__init__();self.net=m;self.kind=kind
    def forward(self,x):
        if self.kind=='encoder-decoder':
            return self.net(input_ids=x,decoder_input_ids=x[:,:16],use_cache=False,return_dict=True).last_hidden_state
        if self.kind=='decoder':
            return self.net(input_ids=x,use_cache=False,return_dict=True).logits
        if self.kind=='encoder':
            out=self.net(input_ids=x,attention_mask=torch.ones_like(x),return_dict=True)
            if hasattr(out,'prediction_logits'):return out.prediction_logits,out.seq_relationship_logits
            return out.last_hidden_state
        return self.net(x)

def load(k):
    rec=json.loads((root/'env/weights'/f'{k}.json').read_text())
    if not rec.get('ready'):raise RuntimeError(rec.get('error'))
    lib=rec['lib'];n=rec['name'];kind=rec['kind'];d=Path(rec.get('local',weights/k))
    info={}
    if lib=='tv':
        import torchvision as tv
        if n in ('densenet121','googlenet'):
            w=tv.models.get_model_weights(n).DEFAULT
            cache=Path(torch.hub.get_dir())/'checkpoints'/Path(w.url).name
            cache.parent.mkdir(parents=True,exist_ok=True)
            if not cache.exists():os.link(d/'state.pth',cache)
            model=tv.models.get_model(n,weights=w)
        else:
            model=tv.models.get_model(n,weights=None)
            model.load_state_dict(torch.load(d/'state.pth',map_location='cpu',weights_only=True),strict=True)
        transform=tv.models.get_model_weights(n).DEFAULT.transforms()
    elif lib=='timm':
        import timm
        model=timm.create_model(n,pretrained=True,pretrained_cfg_overlay={'file':str(d/rec['weights'])})
        transform=timm.data.create_transform(**timm.data.resolve_model_data_config(model),is_training=False)
    else:
        from transformers import AutoModel,AutoModelForCausalLM,MobileBertForPreTraining
        cls=MobileBertForPreTraining if k=='hf00' else AutoModelForCausalLM if kind=='decoder' else AutoModel
        if k=='hf04':
            from transformers import BertModel
            cls=BertModel
        model,info=cls.from_pretrained(str(d),local_files_only=True,dtype=torch.float32,output_loading_info=True)
        if any(info.get(key) for key in ('missing_keys','mismatched_keys','error_msgs')):raise ValueError(str(info)[:1300])
    net=Whole(model,kind).eval().cuda()
    if lib!='hf':
        from PIL import Image
        img=Image.open('work/vision-follow/dog.jpg').convert('RGB')
        def cpu():return transform(img).unsqueeze(0)
    else:
        n_vocab=model.get_input_embeddings().weight.shape[0]
        ids=torch.randint(4,n_vocab,(2,32),generator=torch.Generator().manual_seed(203))
        def cpu():return ids.clone()
    return net,cpu,info

def separate(self,x):
    flat=x.reshape(-1,x.shape[-1])
    return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])

def channel_sum(self,x):
    # Only selected standard Conv2d on a 1x1 field with unit kernel and no padding.
    v=x.flatten(1)
    y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
    if self.bias is not None:y=y+self.bias
    return y[:,:,None,None]

def head(self,hidden_states):
    x=self.transform(hidden_states)
    w=torch.cat([self.decoder.weight.t(),self.dense.weight],dim=0)
    return (x.reshape(-1,w.shape[0])@w+self.decoder.bias).reshape(*x.shape[:-1],w.shape[1])

def eligible(net,x):
    refs=[];ps=[];hooks=[];linears=collections.defaultdict(list);other=[]
    def hook(name):
        def observe(m,args,o):
            z=args[0]
            if isinstance(m,nn.Conv2d):
                if z.shape[-2:]==(1,1) and m.kernel_size==(1,1) and m.groups==1 and m.padding==(0,0) and m.stride==(1,1) and m.dilation==(1,1):
                    if type(m).forward is nn.Conv2d.forward:ps.append(name)
                    else:other.append(name)
            elif type(m).forward is nn.Linear.forward and m.bias is not None:
                refs.append(z)
                linears[id(z)].append(name)
        return observe
    for n,m in net.named_modules():
        if isinstance(m,(nn.Conv2d,nn.Linear)):hooks.append(m.register_forward_hook(hook(n)))
    try:y=net(x)
    finally:
        for h in hooks:h.remove()
    q=[v for v in linears.values() if len(v)==2 and len(set(v))==2]
    return y,dict(P=ps,Q=q,other=other)

def residual_forward(cls):
    import linecache,textwrap
    forward=inspect.unwrap(cls.forward)
    code=textwrap.dedent(inspect.getsource(forward))
    initial=code
    for left,right in [('hidden_states','self.dropout(forwarded_states)'),('hidden_states','self.dropout(attention_output)'),('residual','hidden_states')]:
        old=left+' + '+right
        new=f"({left}.flatten(0,1) + {right}.flatten(0,1)).reshape_as({left})"
        code=code.replace(old,new)
    if code==initial:raise ValueError(cls)
    name='<residual_'+cls.__name__+'>'
    linecache.cache[name]=(len(code),None,code.splitlines(True),name)
    ns={}
    exec(compile(code,name,'exec'),dict(forward.__globals__),ns)
    return ns['forward']

def modify(base,names,kind,label):
    tensors=dict(list(base.named_parameters())+list(base.named_buffers()))
    m=copy.deepcopy(base,{id(t):t for t in tensors.values()})
    ptrs=dict(list(m.named_parameters())+list(m.named_buffers()))
    assert all(t is ptrs[n] for n,t in tensors.items())
    for name in names:
        sub=m.get_submodule(name)
        if label.startswith('B'):
            if type(sub).__name__ in ('T5LayerFF','T5LayerCrossAttention','T5LayerSelfAttention','LlamaDecoderLayer'):
                fn=residual_forward(type(sub))
            else:fn=channel_sum if kind=='P' else head if type(sub).__name__=='MobileBertLMPredictionHead' else separate
        else:fn=type(sub).forward
        sub.forward=types.MethodType(fn,sub)
    fn=Whole.forward
    outer=types.FunctionType(fn.__code__.replace(co_name='whole_'+label,co_qualname='whole_'+label),globals())
    m.forward=types.MethodType(outer,m)
    return m

def checks(a,b):
    if isinstance(a,(tuple,list)):return [r for x,y in zip(a,b,strict=True) for r in checks(x,y)]
    assert a.dtype==b.dtype==torch.float32 and a.shape==b.shape
    finite=torch.isfinite(a)&torch.isfinite(b)
    errors=(a-b).abs()[finite]
    return [dict(shape=list(a.shape),dtype=str(a.dtype),max_abs=float(errors.max()) if errors.numel() else None,
             outside=int((~torch.isclose(b,a,atol=5e-4,rtol=1e-4)).sum()),nonfinite=int((~finite).sum()),
             bits=int((a.contiguous().view(torch.int32)!=b.contiguous().view(torch.int32)).sum()),n=a.numel())]
