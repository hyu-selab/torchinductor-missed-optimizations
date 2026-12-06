"""Aggregate independently repeated process summaries and compiler trace observations."""
import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import statistics


def loadlines(path):
    with (gzip.open(path, 'rt') if path.suffix=='.gz' else path.open()) as f:
        return [json.loads(s) for s in f]


def interval(values):
    n=len(values)
    if not n: return None
    m=statistics.mean(values)
    if n==1: return {'processes':n,'mean':m,'values':values}
    sd=statistics.stdev(values);crit={2:12.7062,3:4.30265,4:3.18245,5:2.77645}[n]
    e=crit*sd/math.sqrt(n)
    return {'processes':n, 'mean':m,'sample_sd':sd,'sample_variance':sd*sd,'t95':[m-e,m+e],'values':values}


def ratio_summary(logs):
    dist=interval(logs)
    if not dist:return None
    out={'log_paired_process_ratios':dist,'geometric_speed_ratio':math.exp(dist['mean']),
            'time_reduction_percent':100*(1-math.exp(-dist['mean']))}
    if 't95' in dist:
        out['speed_ratio_t95']=list(map(math.exp,dist['t95']))
        out['reduction_percent_t95']=[100*(1-math.exp(-x)) for x in dist['t95']]
    return out


def main():
    ps=argparse.ArgumentParser();ps.add_argument('--root',type=Path,default=Path(__file__).with_name('raw'));ps.add_argument('--out',type=Path,default=Path(__file__).with_name('summary.json'));a=ps.parse_args()
    summary={}
    for scope in ['qkv','full']:
        detail={};summary[scope]=detail
        trace=a.root/f'{scope}-trace-0-32';case_rows={};detail['trace']=case_rows
        for arm_dir in sorted(trace.glob('*-*')):
            if not (arm_dir/'kernels.json').is_file():continue
            logs=loadlines(arm_dir/'matcher.jsonl.gz');k=json.loads((arm_dir/'kernels.json').read_text());gen=loadlines(trace/'compilation.jsonl')
            case_rows[arm_dir.name]={'matcher_events':dict(Counter(e['event'] for e in logs)),
                    'other_handler_names':dict(Counter(str(e['name'])for e in logs if e['event']=='entry_apply')),
                    'guard_true_returned':sum(e['returned'] for e in logs if e['event']=='guard'),
                    'generated_kernel_count':next(r['generated'] for r in gen if r['arm']==arm_dir.name),
                    'runtime_kernel_count':k['kernel_count'],'one_profile_kernel_us':k['kernel_total_us']}
        detail['accuracy']={}
        for path in sorted(a.root.glob(f'{scope}-verify-*/accuracy.jsonl')):
            data=loadlines(path);detail['accuracy'][path.parent.name]={}
            for ref,cand in sorted(set((r['reference'],r['candidate'])for r in data)):
                rows=[r for r in data if r['reference']==ref and r['candidate']==cand];detail['accuracy'][path.parent.name][f'{ref}/{cand}']={
                    'rows':len(rows),'outside_tolerance_seeds':[r['seed'] for r in rows if not r['close']],
                    'max_abs_finite':max(r['max_abs_finite_pairs'] or 0 for r in rows),
                    'bits_different_total':sum(r['bit_different']for r in rows),'elements_total':sum(r['total']for r in rows),
                    'nonfinite_mismatches_total':sum(r['nonfinite_class_mismatch']for r in rows)}
        perf_check=a.root/f'{scope}-time-4-32'/'timing_input_accuracy.jsonl'
        if perf_check.is_file():
            detail['timing_input_accuracy']=loadlines(perf_check)
        processes={}
        for path in sorted(a.root.glob(f'{scope}-time-*-32/timings.jsonl')):
            rows=loadlines(path)
            if not (path.parent/'done').is_file():continue
            proc=rows[0]['rep'];processes[proc]={}
            for arm in sorted(set(r['arm']for r in rows)):
                armdata=[r for r in rows if r['arm']==arm];assert len(armdata)==10
                processes[proc][arm]={k:statistics.median(r[k]for r in armdata) for k in ['event_us','wall_us']}
        detail['process_medians']=processes
        if not processes:continue
        detail['arm_summary']={arm:{k:interval([row[arm][k] for row in processes.values()]) for k in ['event_us','wall_us']} for arm in next(iter(processes.values()))}
        effects={};detail['effects']=effects
        for label,x,y in [('on','A-on','B-on'),('off','A-off','B-off'),('AA','A-on','A-repeat')]:
            effects[label]=ratio_summary([math.log(row[x]['event_us']/row[y]['event_us']) for row in processes.values()])
        effects['on_over_off_ratio']=ratio_summary([math.log((row['A-on']['event_us']/row['B-on']['event_us'])/(row['A-off']['event_us']/row['B-off']['event_us'])) for row in processes.values()])
    a.out.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
