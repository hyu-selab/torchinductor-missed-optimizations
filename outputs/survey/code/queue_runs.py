"""One foreground job per visible GPU, with immutable job folders."""
import json,os,sys,time,threading,subprocess
from pathlib import Path
from panel import panel
from concurrent.futures import ThreadPoolExecutor
base=Path(os.environ.get('SURVEY_OUT','outputs/survey'))
lock=threading.Lock()
def worker(g):
    while True:
        with lock:
            task=None
            # Prefer untested checkpoints before individual candidate programs.
            for k in panel:
                if (base/'raw'/k).exists() or not (base/'env/weights'/f'{k}.json').is_file():continue
                task=('raw',k,'');break
            if not task:
                for k in panel:
                    file=base/'raw'/k/'status.json'
                    if not file.exists():continue
                    r=json.loads(file.read_text())
                    if r['state']!='complete':continue
                    for kind,n in r['counts'].items():
                        if n and not (base/'variants'/f'{k}-{kind}').exists():
                            task=('variants',k,kind);break
                    if task:break
            if task:
                group,k,kind=task
                d=base/group/(k+('-'+kind if kind else ''))
                d.mkdir(parents=True,exist_ok=False)
                args=['run.py',k] if not kind else ['variant.py',k,kind]
            elif all((base/'raw'/k).exists() for k in panel):return
        if not task:
            time.sleep(4);continue
        cmd=[sys.executable,'outputs/survey/code/'+args[0],*args[1:],str(d)]
        with (d/'runner.log').open('w') as f:
            print(time.time(),g,group,k,kind,'start',flush=True)
            try:
                code=subprocess.run(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=g,SURVEY_CLAIMED='1'),stdout=f,stderr=f,timeout=540).returncode
            except subprocess.TimeoutExpired:code='timeout'
            print(time.time(),g,group,k,kind,code,flush=True)
if __name__=='__main__':
    gpu=sys.argv[1:]
    with ThreadPoolExecutor(len(gpu)) as p:list(p.map(worker,gpu))
