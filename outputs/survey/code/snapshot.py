import sys,platform,hashlib,subprocess,shutil,importlib.metadata as md
from models import *
from torch._dynamo import config as dc
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
out=root/'env'
def cfg(c):
    return {k:str(v) for k,v in c.get_config_copy().items() if not any(s in k.lower() for s in ['password','token','credential','secret','key_id'])}
configure('tv00')
record=dict(python=sys.version,platform=platform.platform(),cuda=torch.version.cuda,torch=torch.__version__,commit=torch.version.git_version,cudnn=torch.backends.cudnn.version(),build=torch.__config__.show(),threads=torch.get_num_threads(),dynamo=cfg(dc),aot=cfg(ft),inductor=cfg(config),freezing='true only for text inference',space=shutil.disk_usage('.')._asdict(),gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,uuid,memory.total,driver_version','--format=csv'],text=True),dog=sha(Path('work/vision-follow/dog.jpg')),dependencies={p.metadata['Name']:p.version for p in md.distributions()})
(out/'runtime.json').write_text(json.dumps(record,indent=1))
src=Path(torch.__file__).parent/'_inductor'
with (out/'compiler.txt').open('w') as fp:
    for name,ranges in [('fx_passes/freezing_patterns.py',[(172,200),(248,285)]),('fx_passes/post_grad.py',[(2082,2106),(2212,2267)]),('kernel/conv.py',[(450,475),(575,605)]),('lowering.py',[(734,748),(7415,7464),(8076,8096)]),('ir.py',[(1250,1261)])]:
        f=src/name
        print(name,sha(f),file=fp)
        for l,h in ranges:
            for i,line in enumerate(f.read_text().splitlines(),1):
                if l<=i<=h:print('%5d'%i,line,file=fp)
