from models import *
from detect import graph,scan
import sys, traceback,time
from torch._dynamo.utils import counters
from torch._inductor import metrics

@torch.inference_mode()
def run(k,path):
    configure(k)
    config.trace.enabled=True
    config.trace.debug_dir=str(path.resolve())
    t=time.time();res=dict(**panel[k],start=t,device=os.environ.get('CUDA_VISIBLE_DEVICES'))
    def save(state):
        res['state']=state;res['elapsed']=time.time()-t
        tmp=path/'status.tmp';tmp.write_text(json.dumps(res,indent=1,default=str));tmp.replace(path/'status.json')
    try:
        save('load')
        m,cpu,info=load(k);x=cpu().cuda()
        res.update(load_info=info,params=sum(p.numel() for p in m.parameters()),input=list(x.shape),source=inspect.getfile(type(m.net)),model_class=type(m.net).__name__)
        save('eager')
        y,sites=eligible(m,x);res['sites']=sites
        save('compile')
        metrics.reset()
        before=counters['stats']['unique_graphs']
        fn=torch.compile(m,fullgraph=True,backend='inductor',dynamic=False)
        start=time.perf_counter();z=fn(x);torch.cuda.synchronize()
        res.update(first_s=time.perf_counter()-start,graphs=counters['stats']['unique_graphs']-before,kernels=metrics.generated_kernel_count,executed=True)
        save('detect')
        res['baseline']=checks(y,z)
        f=graph(path); res['scan']=scan(f);res['graph_file']=str(f.relative_to(path))
        res['counts']=res['scan']['counts'].copy()
        if not res['freeze']:res['counts']['Q']=0
        save('complete')
    except Exception as err:
        traceback.print_exc()
        res['error']=repr(err)[:1200];res['failed_stage']=res['state'];save('failed')
if __name__=='__main__':
    k=sys.argv[1];p=Path(sys.argv[2]);p.mkdir(exist_ok=bool(os.environ.get('SURVEY_CLAIMED')),parents=True);run(k,p)
