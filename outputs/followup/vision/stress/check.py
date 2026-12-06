"""Post-confirmation stress on one common FP32 draw, using the frozen nine-site transformation."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
import torchvision

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run import WORK, close, setup, subject


def categories(x):
    return {'finite':int(x.isfinite().sum()),'nan':int(x.isnan().sum()),
            'posinf':int(x.isposinf().sum()),'neginf':int(x.isneginf().sum())}


def values(t):
    return t.cpu().reshape(-1).tolist()


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    setup()
    model=torchvision.models.mobilenet_v3_small(weights=None)
    model.load_state_dict(torch.load(WORK/'mobilenet.pth',weights_only=True))
    model=model.eval().cuda()
    eager={k:subject(model,k,'se') for k in ['A','B']}
    compiled={k:torch.compile(m,backend='inductor',fullgraph=True,dynamic=False) for k,m in eager.items()}
    generator=torch.Generator(device='cuda').manual_seed(20261202)
    x0=torch.randn((1,3,224,224),device='cuda',dtype=torch.float32,generator=generator)
    all_outputs={}
    stats=[]
    for scale in (1.,4.,100.,10000.,1e20):
        x=x0*scale
        outputs={'Ae':eager['A'](x),'Be':eager['B'](x),'Ac':compiled['A'](x),'Bc':compiled['B'](x)}
        torch.cuda.synchronize()
        all_outputs[str(scale)]={k:v.contiguous().cpu() for k,v in outputs.items()}
        in_stats=categories(x)
        for k,l in [('Ae','Be'),('Ae','Ac'),('Ae','Bc'),('Ac','Bc')]:
            ref,cand=outputs[k],outputs[l]
            bad=~torch.isclose(ref,cand,atol=5e-4,rtol=1e-4,equal_nan=True)
            ix=bad.reshape(-1).nonzero().reshape(-1)[:8]
            example=[]
            for i,u,v in zip(values(ix), values(ref.flatten()[ix]), values(cand.flatten()[ix])):
                example.append({'index':i,'ref':repr(u),'candidate':repr(v)})
            r={'scale':scale,'input':in_stats,'input_absmax':x.abs().max().item(),'pair':k+'/'+l,
               'ref':categories(ref),'candidate':categories(cand),'outside':int(bad.sum()),
               'bad_examples':example,'ref_top1':ref.argmax(1).item() if ref.isfinite().all() else None,
               'candidate_top1':cand.argmax(1).item() if cand.isfinite().all() else None,**close(ref,cand)}
            assert r['pass_tol']==(r['outside']==0)
            stats.append(r)
    torch.save(all_outputs,a.out/'logits.pt')
    (a.out/'comparisons.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in stats))
    (a.out/'environment.json').write_text(json.dumps({'torch':torch.__version__,'torch_git':torch.version.git_version,
        'torchvision':torchvision.__version__,'gpu':torch.cuda.get_device_name(),'seed':20261202,'base_shape':list(x0.shape),
        'base_input_sha256':hashlib.sha256(x0.cpu().numpy().tobytes()).hexdigest()},indent=2)+'\n')


if __name__=='__main__':
    main()
