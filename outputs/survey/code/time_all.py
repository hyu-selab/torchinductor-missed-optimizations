"""Schedule the predeclared timing cohort. One device per case across its replicates."""
from panel import panel
import os,time,json,sys,subprocess,concurrent.futures
from pathlib import Path

root=Path('outputs/survey')
def process(gpu,keys):
    for key in keys:
        f=root/'variants'/key/'result.json'
        if not f.is_file():
            print(key,'missing',flush=True);continue
        x=json.loads(f.read_text())
        if not (x.get('l3') and x.get('correct')):continue
        folder=root/'timing'/key;folder.mkdir(exist_ok=True,parents=True)
        for i in range(1,6):
            d=folder/str(i)
            if d.exists():continue
            with (folder/f'{i}.log').open('x') as log:
                print(time.time(),gpu,key,i,'start',flush=True)
                try:
                    code=subprocess.run([sys.executable,'outputs/survey/code/bench.py',key,str(i),str(d)],stdout=log,stderr=log,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),timeout=480).returncode
                except subprocess.TimeoutExpired:code='timeout'
                print(time.time(),gpu,key,i,'end',code,flush=True)
                if code and not (d/'whole.done').exists():break
if __name__=='__main__':
    groups={'0':['hf00-Q','timm08-P','timm07-V','timm11-V'],
            '1':['tv03-P','hf02-V','timm09-P','tv12-P'],
            '2':['tv00-P','hf00-V','timm02-P','tv04-P','hf03-V'],
            '3':['hf10-V','tv06-P','timm10-P']}
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        fs=[pool.submit(process,gpu,groups[gpu]) for gpu in (sys.argv[1:] or groups)]
        for f in fs:f.result()
