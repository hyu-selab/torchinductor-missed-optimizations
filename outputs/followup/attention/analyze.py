"""Calculate statistics from completed, independent process outputs, without external packages."""
from collections import defaultdict
from pathlib import Path
import os
import csv
import json
import math
import re
import statistics
import sys

ROOT = Path(os.environ.get("ATTENTION_RESULT_DIR",Path(__file__).resolve().parent)).resolve()
RAW = ROOT / 'raw'
T975 = [None, 12.706205, 4.302653,3.182446,2.776445,2.570582,2.446912,2.364624,2.306004,2.262157,2.228139]
def read(p):
    return [json.loads(line) for line in p.read_text().splitlines()]
def ci(x):
    m = statistics.mean(x)
    if len(x) < 2:
        return [m,None,None]
    delta = T975[len(x)-1]*statistics.stdev(x)/math.sqrt(len(x))
    return [m,m-delta,m+delta]
def ratio(logs):
    estimate,lo,hi = ci(logs)
    return [100*(1-math.exp(estimate)),
            None if hi is None else 100*(1-math.exp(hi)),
            None if lo is None else 100*(1-math.exp(lo))]
def geometric(x):
    return [math.exp(z) if z is not None else None for z in ci([math.log(t) for t in x])]
def median_rows(p):
    d=defaultdict(list)
    for r in read(p/'times.jsonl'):
        for metric in ('event_us','host_us'):
            d[(r['method'],metric,r['arm'])].append(r[metric])
    return {k:statistics.median(v) for k,v in d.items()}
def allstats(dirs):
    medians=[median_rows(p) for p in dirs]
    arms=['A','AA','P','mul-1','mul-all','A-off','mul-all-off']
    pairs=[('A','AA'),('A','P'),('A','mul-1'),('A','mul-all'),('P','mul-all'),
           ('A','A-off'),('mul-all','mul-all-off'),('A-off','mul-all-off')]
    result={}
    for method in ['ordinary','replay']:
        result[method]={}
        for metric in ['event_us','host_us']:
            series = {arm:[m[method,metric,arm] for m in medians] for arm in arms}
            sigmas={f'{a}/{b}':ratio([math.log(y/x) for x,y in zip(series[a],series[b])]) for a,b in pairs}
            interaction_us = [(a-b)-(ao-bo) for a,b,ao,bo in zip(series['A'],series['mul-all'],series['A-off'],series['mul-all-off'])]
            on_over_off = [math.log(b/a)-math.log(bo/ao) for a,b,ao,bo in zip(series['A'],series['mul-all'],series['A-off'],series['mul-all-off'])]
            result[method][metric]=dict(geometric_mean_us={arm:geometric(vals) for arm,vals in series.items()},
                         per_process_median_us=series,shortening_percent=sigmas,
                         interaction_saved_us=ci(interaction_us),interaction_percent=ratio(on_over_off))
    return result
def inspect_window_ir(file):
    pre=file.read_text()
    packed=re.findall(r"^    (buf\d+)\.layout = .*size=\[4, 128, 128, 9\]",pre,re.M)
    sums={}
    for block in re.split(r"(?=^op\d+: )",pre,flags=re.M):
        if not re.search(r"^op\d+\.sizes = \(\[(1024, 64|4, 128, 2, 64)\], \[9\]\)",block,re.M):continue
        name=block.split(':',1)[0]
        operands=block.split('.min_input_distance',1)[0].split('.unmet_dependencies',1)[1]
        reads=set(re.findall(r"MemoryDep\('(buf\d+)'",operands))
        sums[name]=sorted(set(packed)&reads)
    return packed,sums

def write_csv(path,rows):
    with path.open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader();out.writerows(rows)
def main():
    for prefix in ('','consumer-'):
        dirs=sorted((p for p in RAW.glob(prefix+'final-*') if p.is_dir() and (p/'done').is_file()),key=lambda p:int(p.name.rsplit('-',1)[-1]))
        if dirs:
            res=allstats(dirs)
            (ROOT/(prefix+'final-summary.json')).write_text(json.dumps(dict(processes=[x.name for x in dirs],statistics=res),indent=2))
            rows=[]
            for met,metrics in res.items():
                for field,d in metrics.items():
                    for k,v in d['geometric_mean_us'].items():
                        rows.append(dict(method=met,metric=field,kind='absolute_us',comparison=k,estimate=v[0],low95=v[1],high95=v[2]))
                    for k,v in d['shortening_percent'].items():
                        rows.append(dict(method=met,metric=field,kind='shortening_percent',comparison=k,estimate=v[0],low95=v[1],high95=v[2]))
                    for k in ('interaction_saved_us','interaction_percent'):
                        v=d[k]
                        rows.append(dict(method=met,metric=field,kind=k,comparison='(A,B) vs (A-off,B-off)',estimate=v[0],low95=v[1],high95=v[2]))
            write_csv(ROOT/(prefix+'final-summary.csv'),rows)
    if (RAW/'screen'/'done').is_file():
        rows=[dict(method=k[0],metric=k[1],arm=k[2],median=v) for k,v in sorted(median_rows(RAW/'screen').items())]
        write_csv(ROOT/'screen.csv',rows)
    accuracy=[]
    for p in sorted(RAW.glob('*check*/accuracy.jsonl')):
        vals=defaultdict(list)
        for r in read(p):
            vals[(r['arm'],r['pair'])].append(r)
        for (arm,pair),v in vals.items():
            max_rel=max(float(x['max_rel']) for x in v)
            accuracy.append(dict(boundary='consumer' if p.parent.name.startswith('consumer-') else 'producer',input_seq=v[0]['shape'][1],arm=arm,pair=pair,seeds=len(v),
                output_elements=sum(x['n'] for x in v),atol=0.0005,rtol=0.0001,
                outside=sum(x['outside'] for x in v),nonfinite_class_mismatch=sum(x['nonfinite_class_mismatch'] for x in v),
                bitdifferences=sum(x['bits_different'] for x in v),max_abs=max(x['max_abs'] for x in v),
                max_rel=max_rel))
    if accuracy:write_csv(ROOT/'correctness.csv',accuracy)
    kernels=[]
    for root in [RAW/'trace-initial',RAW/'target-trace',RAW/'consumer-trace']:
        for file in sorted(root.glob('*/kernels.json')):
            d=json.loads(file.read_text())
            packed,sums=inspect_window_ir(next(file.parent.glob('**/ir_pre_fusion.txt')))
            kernels.append(dict(trace=root.name,arm=file.parent.name,
                launches=d['kernel_count'],sum_us=d['kernel_sum_us'],
                dynamic_external_gemvx=sum('internal::gemvx::kernel' in x['name'] for x in d['events']),
                packed_window_kernel=sum('im2col' in x['name'] and '_sum_' not in x['name'] for x in d['events']),
                window_in_contraction=sum(not materialized_input for materialized_input in sums.values()),
                sum_reading_packed_window=sum(bool(materialized_input) for materialized_input in sums.values()),
                cupti_kernel_name_contains_im2col_and_sum=sum('im2col' in x['name'] and '_sum_' in x['name'] for x in d['events'])))
    write_csv(ROOT/'kernel-summary.csv',kernels)
if __name__=='__main__':
    main()
