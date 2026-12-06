from pathlib import Path
import time,subprocess,sys,json,os
dest=Path(sys.argv[1])
with dest.open('x') as fp:
    while not dest.with_suffix('.stop').exists():
        def query(q):
            return subprocess.check_output(['nvidia-smi','--query-'+q,'--format=csv,noheader,nounits'],text=True).splitlines()
        apps=query('compute-apps=gpu_uuid,pid,used_memory')
        owners={}
        for app in apps:
            pid=app.split(',')[1].strip()
            try:
                tags=Path('/proc/'+pid+'/cmdline').read_bytes()
                owners[pid]='survey' if b'survey/code' in tags else 'other-or-worker'
            except OSError:owners[pid]='exited'
        print(json.dumps(dict(time=time.time(),gpu=query('gpu=index,uuid,clocks.sm,temperature.gpu,power.draw,memory.used,utilization.gpu'),apps=apps,owners=owners)),file=fp,flush=True)
        time.sleep(3)
