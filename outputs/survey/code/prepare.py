import concurrent.futures,hashlib,sys,subprocess,json,os,shutil,time
from pathlib import Path
from panel import panel
from urllib.parse import urlparse
import torchvision as tv
import timm
base=Path('work/survey/weights');meta=Path('outputs/survey/env/weights')
base.mkdir(exist_ok=True,parents=True);meta.mkdir(exist_ok=True,parents=True)
def curl(url,path):
    temp=path.with_suffix(path.suffix+'.part')
    subprocess.run(['curl','-sfSL','--max-time','210','--retry','2','--retry-delay','1',url,'-o',str(temp)],check=True)
    temp.replace(path)
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def fetch(k):
    rec=panel[k].copy();n=rec['name'];lib=rec['lib']
    d=base/k;d.mkdir(exist_ok=True)
    out=meta/(k+'.json')
    previous=json.loads(out.read_text()) if out.exists() else {}
    rec['time']=time.time();rec['files']={}
    try:
        local=dict(hf00='work/model/checkpoint',hf01='work/falcon/checkpoint',hf03='work/followup-attention/checkpoint')
        if k in local and Path(local[k]).exists():
            d=Path(local[k]);rec['local']=str(d)
            for p in d.iterdir():
                if p.is_file():rec['files'][p.name]=sha(p)
        elif lib=='tv':
            w=tv.models.get_model_weights(n).DEFAULT
            u=w.url
            rec['url']=u;rec['enum']=str(w)
            path=d/'state.pth'
            prior={'tv06':'work/vision-follow/mobilenet.pth','tv02':'work/vision-follow/shuffle.pth','tv05':'work/followup/fire/squeezenet.pth'}.get(k)
            if prior and Path(prior).exists():shutil.copyfile(prior,path)
            if not path.exists():curl(u,path)
            rec['files'][path.name]=sha(path)
            assert rec['files'][path.name].startswith(Path(u).stem.split('-')[-1])
        else:
            repo=timm.get_pretrained_cfg(n).hf_hub_id if lib=='timm' else n
            rec['repo']=repo
            snap=previous.get('rev')
            if not snap:
                curl('https://huggingface.co/api/models/'+repo,d/'metadata.json')
                data=json.loads((d/'metadata.json').read_text());snap=data['sha']
            rec['rev']=snap
            if previous.get('weights'):weight=previous['weights']
            else:
                tags=[x['rfilename'] for x in data['siblings']]
                weight=next(x for x in ['model.safetensors','pytorch_model.bin'] if x in tags)
            rec['weights']=weight
            for fname in (['config.json',weight] if lib=='hf' else [weight]):
                p=d/fname
                if not p.is_file():curl(f'https://huggingface.co/{repo}/resolve/{snap}/{fname}',p)
                rec['files'][fname]=sha(p)
        rec['ready']=True
        if previous.get('ready'):assert rec['files']==previous['files'],k
    except Exception as exc:
        rec.update(ready=False,error=repr(exc))
    rec['elapsed']=time.time()-rec['time']
    out.write_text(json.dumps(rec,indent=1));print(k,n,rec['ready'],rec.get('error',''),flush=True)
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(5) as pool:list(pool.map(fetch,sys.argv[1:] or panel))
