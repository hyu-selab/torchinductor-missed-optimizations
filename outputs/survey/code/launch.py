from panel import panel
import sys,os,subprocess,pathlib,concurrent.futures,time,json
from pathlib import Path
out=Path(os.environ.get('SURVEY_OUT','outputs/survey/raw'))
out.mkdir(parents=True,exist_ok=True)
def worker(args):
    gpu,keys=args
    for k in keys:
        d=out/k
        if d.exists():continue
        if not Path(f'outputs/survey/env/weights/{k}.json').is_file():raise RuntimeError('missing weights record '+k)
        with (out/(k+'.log')).open('w') as log:
            print(time.time(),gpu,k,'start',flush=True)
            try:
                ret=subprocess.run([sys.executable,'outputs/survey/code/run.py',k,str(d)],stdout=log,stderr=log,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),timeout=420)
                print(time.time(),gpu,k,'end',ret.returncode,flush=True)
            except subprocess.TimeoutExpired:print(time.time(),gpu,k,'timeout',flush=True)
if __name__=='__main__':
    keys=(sys.argv[1:] or list(panel));gpus=os.environ.get('GPUS','0,1,2,3').split(',')
    with concurrent.futures.ThreadPoolExecutor(len(gpus)) as pool:list(pool.map(worker,[(g,keys[i::len(gpus)]) for i,g in enumerate(gpus)]))
