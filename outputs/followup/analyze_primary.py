"""Common process-level analysis for all finalized model measurements.

One process median per arm (one process per on/off setting for MobileBERT).
Confidence intervals are t intervals over independent process replicates.
"""
from collections import defaultdict
import csv
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
T = {2:12.706205,3:4.302653,4:3.182446,5:2.776445,6:2.570582,7:2.446912,8:2.364624,9:2.306004,10:2.262157,11:2.228139,12:2.200985}


def read(path):
    return [json.loads(row) for row in path.read_text().splitlines()]


def interval(sample):
    n=len(sample)
    mean=statistics.mean(sample)
    width=T[n]*statistics.stdev(sample)/math.sqrt(n)
    return [mean,mean-width,mean+width]


def reduced(sample):
    return [100*(-math.expm1(-x)) for x in interval(sample)]


def runs(model):
    if model=='mobile':
        folder=ROOT/'mobile/runs'
        for i in range(1,8):
            on=folder/f'qk-final-on-{i}-64'
            off=folder/f'qk-final-off-{i}-64'
            if not all((k/'done').is_file() for k in [on,off]):continue
            yield i, [(read(k/'time.jsonl'),k==off) for k in [on,off]]
    elif model=='convbert':
        for p in sorted((ROOT/'attention/raw').glob('final-*')):
            if p.is_dir() and (p/'done').is_file():
                yield p.name,[(read(p/'times.jsonl'),False)]
    else:
        folder=ROOT/('vision/data' if model=='vision' else 'vision_batch4/raw')
        for f in sorted(folder.glob(('confirm-*' if model=='vision' else 'rep-*')+'/time.jsonl')):
            rows=read(f)
            if len(rows)==294:
                yield f.parent.name,[(rows,False)]


def model_stats(model):
    process_data={}
    labels=dict(A='A',AA='AA',A2='AA',Aprime='P',P='P',all='B',one='S',S='S',B='B')
    labels.update({'mul-1':'S','mul-all':'B','A-off':'Af','mul-all-off':'Bf','B-off':'Bf'})
    for rep,files in runs(model):
        medians=defaultdict(list)
        for rows,off in files:
            for r in rows:
                mode=r.get('mode',r.get('method'))
                arm=labels[r['arm']]
                if off:
                    if arm not in ('A','B'):continue
                    arm += 'f'
                for var in ['event_us','wall_us']:
                    medians[(mode,var,arm)].append(r[var] if var in r else r['host_us'])
        process_data[str(rep)]={k:statistics.median(v) for k,v in medians.items()}
    if len(process_data)<2:return {}
    results={}
    for mode in ['ordinary','replay']:
        for metric in ['event_us','wall_us']:
            samples=[{arm:proc[(mode,metric,arm)] for arm in ['A','P','AA','S','B','Af','Bf']} for proc in process_data.values()]
            cells={arm:interval([d[arm] for d in samples]) for arm in samples[0]}
            pairs={}
            for a,b in [('A','S'),('A','B'),('P','B'),('A','AA'),('A','P'),('Af','Bf'),('A','Af'),('B','Bf')]:
                logratio=[math.log(d[a]/d[b]) for d in samples]
                pairs[a+'_'+b]=reduced(logratio)
            diff=interval([(d['A']-d['B'])-(d['Af']-d['Bf']) for d in samples])
            results[mode+'_'+metric]=dict(n=len(samples),arms=cells,reduction_pct=pairs,delta_delta_us=diff,
                order=list(process_data),process_medians=samples)
    return results


def main():
    dataset={}
    for case in ['mobile','vision','convbert','vision_batch4']:
        result=model_stats(case)
        if result:dataset[case]=result
    (ROOT/'combined-summary.json').write_text(json.dumps(dataset,indent=2)+'\n')
    with (ROOT/'combined-summary.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['model','method','n','estimate_kind','comparison','estimate','low95','high95'])
        for case,data in dataset.items():
            for method,row in data.items():
                for kind,series in [('time_us',row['arms']),('reduction_pct',row['reduction_pct']),('interaction_us',{'(A-B)on-(A-B)off':row['delta_delta_us']})]:
                    for name,stat in series.items():
                        writer.writerow([case,method,row['n'],kind,name,*stat])


if __name__=='__main__':main()
