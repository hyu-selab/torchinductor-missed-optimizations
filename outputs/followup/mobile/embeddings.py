"""Exercise the public MobileBERT embedding-input API using the two original experimental arms."""
import argparse
from pathlib import Path

from run import compare, config, dump, independent_function, inputs, log, make, tensors
import torch
from torch._dynamo.utils import counters
from torch._functorch import config as fc
from transformers import MobileBertForPreTraining


class WithEmbeddings(torch.nn.Module):
    def __init__(self,model):
        super().__init__()
        self.model=model

    def forward(self,embedding,mask):
        out=self.model(inputs_embeds=embedding,attention_mask=mask)
        return out.prediction_logits,out.seq_relationship_logits


def nonfinite(x):
    finite=x.isfinite()
    return dict(nan=x.isnan().sum().item(),posinf=x.isposinf().sum().item(),neginf=x.isneginf().sum().item(),max_abs_finite=x[finite].abs().max().item() if finite.any().item() else None)


@torch.inference_mode()
def main(out):
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.fp32_precision='ieee'
    torch.backends.cudnn.fp32_precision='ieee'
    config.freezing=True;config.triton.cudagraphs=False;config.fx_graph_cache=False
    config.max_autotune=config.max_autotune_gemm=False;config.enable_linear_binary_folding=False
    fc.enable_autograd_cache=False
    checkpoint='work/model/checkpoint'
    base,info=MobileBertForPreTraining.from_pretrained(checkpoint,local_files_only=True,output_loading_info=True)
    assert not any(info.values()),info
    base=base.cuda().eval()
    eager={}
    for arm,wrapped in make(base,'qk',['A','all']).items():
        cls=type('WithEmbeddings_'+arm,(WithEmbeddings,),{'forward':independent_function(WithEmbeddings.forward,'embedding_'+arm)})
        eager[arm]=cls(wrapped.model)
    ids,mask=inputs(17,0)
    words=base.get_input_embeddings()(ids)
    normal=torch.randn(words.shape,device=words.device,dtype=words.dtype,generator=torch.Generator(device='cuda').manual_seed(3801))
    dump(dict(torch=str(torch.__version__),actual_shape=list(words.shape),checkpoint=checkpoint,original_named_tensors=len(tensors(base)),mask=mask.tolist(),ids=ids.tolist(),seed=3801),out/'environment.json')
    compiled={}
    for arm,mod in eager.items():
        print('compile',arm,flush=True);n=counters['stats']['unique_graphs'];fn=torch.compile(mod,fullgraph=True,dynamic=False,backend='inductor');fn(words,mask);torch.cuda.synchronize();compiled[arm]=fn
        log(dict(arm=arm,unique_graphs=counters['stats']['unique_graphs']-n),out/'compile.jsonl')
    actual_ids=base(input_ids=ids,attention_mask=mask)
    word_result=eager['A'](words,mask)
    for i,(u,v) in enumerate(zip((actual_ids.prediction_logits,actual_ids.seq_relationship_logits),word_result)):
        log(dict(idx=i,**compare(u,v)),out/'word_lookup_parity.jsonl')
    cases={'word_lookup':words,**{f'normal_x{scale:g}':normal*scale for scale in (1,4,100,1e4,1e20)}}
    for tag,x in cases.items():
        log(dict(case=tag,**nonfinite(x)),out/'inputs.jsonl')
        values={name:mod(x,mask) for name,mod in {'A_eager':eager['A'],'B_eager':eager['all'],'A_compiled':compiled['A'],'B_compiled':compiled['all']}.items()}
        for name,vals in values.items():
            for i,v in enumerate(vals):log(dict(case=tag,arm=name,idx=i,**nonfinite(v)),out/'outputs.jsonl')
        for left,right in [('A_eager','B_eager'),('A_eager','A_compiled'),('A_eager','B_compiled'),('A_compiled','B_compiled')]:
            for i,(u,v) in enumerate(zip(values[left],values[right])):
                res=compare(u,v);viol=(~torch.isclose(u,v,rtol=1e-4,atol=5e-4,equal_nan=True)).sum().item();log(dict(case=tag,ref=left,other=right,idx=i,outside_tolerance=viol,**res),out/'comparisons.jsonl')
    (out/'done').touch()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);main(p.parse_args().out)
