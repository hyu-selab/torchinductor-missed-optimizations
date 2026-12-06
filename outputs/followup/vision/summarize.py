"""Aggregate the predeclared nine paired process medians, never the 189 blocks as n."""
import csv
import argparse
import json
import math
import statistics as st
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--data', type=Path, default=BASE/'data')
parser.add_argument('--out', type=Path, default=BASE)
args=parser.parse_args()
DATA=args.data
REPS = tuple(range(101, 110))
T_CRIT_DF8 = 2.306004135204166
ARMS = ('A','AA','P','S','B','A-off','B-off')
PAIRS = [('A','B'),('AA','B'),('P','B'),('A','AA'),('A','P'),('A','S'),('S','B'),
         ('A-off','B-off'),('A','A-off'),('B-off','B')]
def rows(path):
    return [json.loads(t) for t in path.open()]

def interval(values):
    assert len(values)==len(REPS)
    m=st.mean(values)
    err=T_CRIT_DF8*st.stdev(values)/math.sqrt(len(values))
    return [m,m-err,m+err]

def aggregate(runs):
    out={}
    for unit in ['event_us','wall_us']:
        cases={}
        for mode in ['ordinary','replay']:
            per=[r[mode][unit] for r in runs]
            abs_us={arm:interval([v[arm] for v in per]) for arm in ARMS}
            diffs={}
            pct={}
            for a,b in PAIRS:
                key=f'{a} versus {b}'
                diffs[key]=interval([v[a]-v[b] for v in per])
                lg=interval([math.log(v[b]/v[a]) for v in per])
                pct[key]=[(1-math.exp(lg[i]))*100 for i in [0,2,1]]
            d=[(v['A']-v['B'])-(v['A-off']-v['B-off']) for v in per]
            frac=[100*n/(v['A']-v['B']) for n,v in zip(d,per)]
            log_ratio=interval([math.log((v['A']/v['B'])/(v['A-off']/v['B-off'])) for v in per])
            cases[mode]={'arm_us':abs_us,'difference_us':diffs,'reduction_pct':pct,'interaction_difference_us':interval(d),
                'interaction_fraction_of_saving_percent':interval(frac),'interaction_speed_ratio':[math.exp(q) for q in log_ratio]}
        out[unit]=cases
    return out

def correctness():
    sigs={}
    result={}
    for rep in REPS:
        rec=rows(DATA/f'confirm-{rep}'/'accuracy.jsonl')
        corr=[r for r in rec if r['label']=='B']
        keys=[(r['input'],r['ref'],r['candidate']) for r in corr]
        assert len(set(keys))==len(keys)==13*4
        sigs[rep]=[(r['pass_tol'],r['bits'],r['max_abs_finite'],r.get('candidate_top1')) for r in corr]
        if rep!=REPS[0]: continue
        groups=defaultdict(list)
        for r in corr: groups[r['ref']+'-'+r['candidate']].append(r)
        for pair,subset in groups.items():
            rel=[r['max_rel_finite'] for r in subset if r['max_rel_finite'] is not None]
            result[pair]=dict(inputs=len(subset),passed=sum(r['pass_tol'] for r in subset),strict_passed=sum(r['pass_strict_diagnostic'] for r in subset),
                    bitwise_passed=sum(not r['bits'] for r in subset),max_abs=max(r['max_abs_finite'] or 0 for r in subset),
                    max_rel='Infinity' if 'Infinity' in rel else max(rel),sum_different_logits_bits=sum(r['bits'] for r in subset),
                    top1_equal_finite=sum(r['ref_top1']==r['candidate_top1'] for r in subset if 'ref_top1' in r),
                    special_types_disagree=sum(r['nonfinite_mismatch'] for r in subset))
    result['same_across_nine_processes']=all(s==sigs[REPS[0]] for s in sigs.values())
    return result

def main():
    runs=[]
    raw=[]
    for rep in REPS:
        path=DATA/f'confirm-{rep}'
        rec=rows(path/'time.jsonl')
        assert len(rec)==2*7*21
        labels=rows(path/'compile.jsonl')
        assert len(labels)==6 and all(z['unique_delta']==1 for z in labels)
        hist={}
        for mode in ('ordinary','replay'):
            hist[mode]={}
            for key in ('event_us','wall_us'):
                sums={}
                for label in ARMS:
                    selected=[r for r in rec if r['mode']==mode and r['arm']==label]
                    assert len(selected)==21 and set(Counter(r['position'] for r in selected).values())=={3}
                    v=st.median(r[key] for r in selected)
                    sums[label]=v
                    raw.append({'rep':rep,'mode':mode,'metric':key,'arm':label,'median':v})
                hist[mode][key]=sums
        runs.append(hist)
    with (args.out/'per-process.csv').open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(raw[0]));w.writeheader();w.writerows(raw)
    metrics=aggregate(runs)
    result={'unit':'microseconds; each array is [estimate,t95 lower,t95 upper]','repetitions':REPS,
            't_critical_df8':T_CRIT_DF8,'completed_utc':datetime.now(UTC).isoformat(),'metrics':metrics,'correctness':correctness()}
    with (args.out/'primary.json').open('x') as f:
        f.write(json.dumps(result,indent=2)+'\n')
    for name,bb in metrics['event_us'].items():
        print(name, {k:[round(q,3) for q in v] for k,v in bb['reduction_pct'].items()})
        print('difference-in-differences us:',bb['interaction_difference_us'])
if __name__=='__main__':
    main()
