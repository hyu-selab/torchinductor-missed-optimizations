"""Aggregate completed JSONL data at independent-process level. Python stdlib only."""
import csv
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path
import sys

T = 2.3060041352  # t(.975, 8)
def interval(x):
    if len(x)!=9:
        raise ValueError(f'Expected 9 independent process estimates, found {len(x)}')
    m=st.mean(x)
    d=T*st.stdev(x)/math.sqrt(len(x))
    return {'mean':m,'lo':m-d,'hi':m+d,'variance':st.variance(x),'sd':st.stdev(x)}

def readfile(p):
    rows=[json.loads(l) for l in p.read_text().splitlines()]
    if rows[-1]['event']!='complete':
        raise ValueError(f'Unfinished: {p}')
    return rows

def main():
    raw=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent/'raw'
    dest=raw.parent/'summary'
    dest.mkdir(exist_ok=True)
    records=[]
    for folder in ['.','appendix','prequeue','appendix/prequeue']:
        by_key=defaultdict(lambda:defaultdict(list))
        for proc in range(9):
            rows=readfile(raw/folder/f'time-{proc}.jsonl')
            for r in rows:
                if r['event']!='time':
                    continue
                for metric in ['gpu_event_us','synchronized_host_us']:
                    if metric in r:
                        by_key[(tuple(r['shape']),metric)][(r['arm'],proc)].append(r[metric])
        for (shape,metric),by_arm in sorted(by_key.items()):
            if any(len(x)!=24 for x in by_arm.values()):
                raise ValueError('Expected 24 blocks per cell')
            arms=sorted({arm for arm,proc in by_arm})
            pmed={arm:[st.median(by_arm[(arm,i)]) for i in range(9)] for arm in arms}
            effects={}
            for a,b in [('A_on','B_on'),('A_off','B_off'),('A_on','A_repeat'),('A_on','C_on')]:
                rates=[math.log(x/y) for x,y in zip(pmed[a],pmed[b])]
                fit=interval(rates)
                speed,lo,hi=[math.exp(fit[k]) for k in ('mean','lo','hi')]
                effects[a+'/'+b]={'speedup':speed,'lo':lo,'hi':hi,'reduction_pct':100*(1-1/speed),
                                  'reduction_lo':100*(1-1/lo),'reduction_hi':100*(1-1/hi),
                                  'paired_log_variance':fit['variance']}
            did=[a-b-c+d for a,b,c,d in zip(*(pmed[k] for k in ['A_on','B_on','A_off','B_off']))]
            records.append(dict(series=folder,shape=shape,metric=metric,arms={k:interval(pmed[k]) for k in arms},
                                process_medians=pmed,effects=effects,difference_in_differences_us=interval(did)))
    (dest/'time.json').write_text(json.dumps(records,indent=2)+'\n')
    for series in ('.','appendix'):
        rows=[r for r in readfile(raw/series/'correctness.jsonl') if r['event']=='accuracy']
        with (dest/('accuracy-'+('general' if series=='.' else series)+'.csv')).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

if __name__=='__main__':
    main()
