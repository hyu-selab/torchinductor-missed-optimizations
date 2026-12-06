from variant import *
from PIL import Image
import hashlib
@torch.inference_mode()
def check(k):
    configure(k)
    d=root/'extra'/('photos-'+k);d.mkdir(parents=True,exist_ok=False)
    base,cpu,_=load(k);transform=inspect.getclosurevars(cpu).nonlocals['transform']
    files=sorted(Path('work/vision-follow/images').glob('*.jpg'))
    assert len(files)==4
    x=torch.stack([transform(Image.open(f).convert('RGB')) for f in files]).cuda()
    names=read(root/'variants'/(k+'-P')/'result.json')['names']
    res=dict(model=k,hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files},shape=list(x.shape),checks={},compiles={},gpu=os.environ['CUDA_VISIBLE_DEVICES'])
    z={}
    for arm in 'AB':
        m=modify(base,names,'P',arm)
        z[arm+'e']=m(x)
        events=[]
        t=time.perf_counter()
        with capture('P',events):
            z[arm+'c']=torch.compile(m,fullgraph=True,dynamic=False)(x);torch.cuda.synchronize()
        res['compiles'][arm]=dict(s=time.perf_counter()-t,events=events)
    for a,b in [('Ae','Be'),('Ae','Ac'),('Ae','Bc'),('Ac','Bc')]:
        res['checks'][a+'-'+b]=dict(values=checks(z[a],z[b]),decisions=int((z[a].argmax(-1)!=z[b].argmax(-1)).sum()))
    (d/'result.json').write_text(json.dumps(res,indent=1,default=str))
if __name__=='__main__':check(sys.argv[1])
