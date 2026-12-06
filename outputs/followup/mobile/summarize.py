"""Summarize independent process medians. Invoke with the Python standard library."""
import argparse
import ast
import csv
import hashlib
import json
import math
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent
RUNS = BASE / 'runs'
OUT = BASE
T95 = [None,12.7062,4.3027,3.1824,2.7764,2.5706,2.4469,2.3646,2.3060,2.2622,2.2281,2.2010,2.1788,2.1604,2.1448]


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def write_json(name, obj):
    (OUT / name).write_text(json.dumps(obj,indent=2,ensure_ascii=False) + '\n')


def estimate(values, transform=lambda x:x):
    values = list(values)
    n = len(values)
    center = st.mean(values)
    e = T95[n-1] * st.stdev(values) / math.sqrt(n) if n > 1 else None
    lo,hi=sorted((transform(center-e),transform(center+e))) if e is not None else (None,None)
    return {'estimate':transform(center),'lo':lo,'hi':hi,'n':n}


def gain(log_ratio):
    return -100 * math.expm1(log_ratio)


def timings(folders, prefix=''):
    measures = {}
    summaries = []
    for f in sorted(folders):
        if not (f/'done').is_file():
            continue
        _,_,setting,rep,seq = f.name.rsplit('-',4)
        rep = int(rep)
        assert int(seq)==64
        groups = defaultdict(list)
        for x in rows(f/'time.jsonl'):
            for metric in ['event_us','wall_us']:
                groups[x['mode'],x['arm'],metric].append(x[metric])
        for (mode,arm,metric),vals in groups.items():
            assert len(vals)==18
            v=st.median(vals)
            measures[setting,rep,mode,arm,metric]=v
            summaries.append(dict(setting=setting,rep=rep,mode=mode,arm=arm,metric=metric,block_median_us=v))
    if not summaries:
        return
    with (OUT/(prefix+'process-medians.csv')).open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=summaries[0].keys());w.writeheader();w.writerows(summaries)
    records=[]
    modes=sorted({m for s,r,m,a,k in measures});arms=sorted({a for s,r,m,a,k in measures})
    pairs=[('A','A2'),('A','Aprime'),('A','one'),('A','all'),('Aprime','all'),('one','all')]
    for mode in modes:
        for metric in ['event_us','wall_us']:
            for setting in ['on','off']:
                reps=sorted({r for s,r,m,a,k in measures if s==setting and m==mode and k==metric})
                if not reps:continue
                get=lambda r,arm:measures[setting,r,mode,arm,metric]
                for arm in arms:
                    records.append(dict(mode=mode,metric=metric,setting=setting,kind='absolute_us',arm=arm,**estimate(get(r,arm) for r in reps)))
                for a,b in pairs:
                    if a not in arms or b not in arms:continue
                    ratios=[math.log(get(r,b)/get(r,a)) for r in reps]
                    records.append(dict(mode=mode,metric=metric,setting=setting,kind='gain_pct',a=a,b=b,raw_gain_pct=[gain(x) for x in ratios],**estimate(ratios,gain)))
            both=sorted({r for s,r,m,a,k in measures if ('on',r,mode,'all',metric) in measures and ('off',r,mode,'all',metric) in measures})
            if both:
                for b in ['all','one']:
                    if b not in arms:continue
                    diffs=[];absol=[]
                    for r in both:
                        ga=lambda s,a:measures[s,r,mode,a,metric]
                        diffs.append(math.log(ga('on',b)/ga('on','A'))-math.log(ga('off',b)/ga('off','A')))
                        absol.append((ga('on','A')-ga('on',b))-(ga('off','A')-ga('off',b)))
                    records.append(dict(mode=mode,metric=metric,setting='on_off',kind='ratio_of_ratios_gain_pct',a='A',b=b,**estimate(diffs,gain)))
                    records.append(dict(mode=mode,metric=metric,setting='on_off',kind='difference_in_differences_us',a='A',b=b,**estimate(absol)))
    write_json(prefix+'estimates.json',records)


def numerical(family="qk",prefix=""):
    groups=defaultdict(list)
    for f in sorted(RUNS.glob(f'{family}-check-*/correctness.jsonl')):
        _,_,setting,_,seq=f.parent.name.split('-')
        for rec in rows(f):
            k=setting,int(seq),rec['ref'],rec['other'],rec['idx']
            groups[k].append(rec)
    out=[]
    for (setting,seq,a,b,i),records in groups.items():
        assert len(records)==5
        diffs=sum(r['bit_different'] for r in records);n=sum(r['total'] for r in records)
        rel=[r['max_rel_finite_pairs'] for r in records]
        out.append(dict(setting=setting,seq=seq,a=a,b=b,output=['mlm','nsp'][i],input_batches=len(records),total=n,bit_different=diffs,bit_different_fraction=diffs/n,close_tests=sum(r['close'] for r in records),all_bit_exact=all(r['bit_equal'] for r in records),nonfinite_a=sum(r['nonfinite_a'] for r in records),nonfinite_b=sum(r['nonfinite_b'] for r in records),nonfinite_class_mismatch=sum(r['nonfinite_class_mismatch'] for r in records),max_abs=max(r['max_abs_finite_pairs'] for r in records),max_rel=('Infinity' if 'Infinity' in rel else max(rel))))
    if out:write_json(prefix+'correctness-summary.json',out)


def profile():
    out=[]
    for setting,name in [('on','qk-trace'),('off','qk-trace-off-0-64')]:
        d=RUNS/name
        if not d.is_dir():continue
        match=rows(d/'match.jsonl')
        for arm in ['A','all']:
            ev=json.loads((d/(arm+'-kernels.json')).read_text()); groups=defaultdict(list)
            for e in ev:
                n=e['name']
                if n.startswith(('Memset','Memcpy','[memory]')): cat='memory activity'
                elif 'cutlass' in n.lower():cat='CUTLASS'
                elif n.startswith('triton_'):cat='Triton'
                else:cat='other kernels'
                groups[cat].append(e['us'])
            wrapper=next((d/arm).rglob('output_code.py')); wrapper_ast=ast.parse(wrapper.read_text())
            body=next(n for n in ast.walk(wrapper_ast) if isinstance(n,ast.FunctionDef) and n.name=='call')
            host_calls=Counter(ast.unparse(c.func) for c in ast.walk(body) if isinstance(c,ast.Call))
            launches=dict(extern_mm=host_calls['extern_kernels.mm'],extern_addmm=host_calls['extern_kernels.addmm'],triton_run=sum(v for n,v in host_calls.items() if n.startswith('triton') and n.endswith('.run')),scaled_dot_product_efficient_attention=host_calls['torch.ops.aten._scaled_dot_product_efficient_attention.default'])
            out.append(dict(setting=setting,arm=arm,wrapper_hot_calls=launches,match_attempts=sum(x['event']=='matched' and x['arm']==arm and x['passed'] for x in match),matched_unique_pairs=len({tuple(sorted(x['nodes'])) for x in match if x['event']=='matched' and x['arm']==arm and x['passed']}),applied=sum(x['event']=='applied' and x['arm']==arm for x in match),cuda_activities=len(ev),sum_kernel_us=sum(sum(v) for c,v in groups.items() if c!='memory activity'),kernel_count=sum(len(v) for c,v in groups.items() if c!='memory activity'),groups={c:{'count':len(v),'sum_us':sum(v)} for c,v in groups.items()}))
    write_json('profile-summary.json',out)


def storage():
    out=[]
    digest_path=BASE/'compiled-module-ast.json'
    manifest=json.loads(digest_path.read_text()) if digest_path.is_file() else {}
    def ast_digest(r):
        key=r['module']
        if key not in manifest:
            parsed=ast.parse(Path(key).read_text())
            manifest[key]=hashlib.sha256(ast.dump(parsed,include_attributes=False).encode()).hexdigest()
        return manifest[key]
    for d in sorted(RUNS.glob('qk-final-*')):
        if not (d/'done').is_file():continue
        a,ap,b=[json.loads((d/(x+'-frozen-storage.json')).read_text())[0] for x in ['A','Aprime','all']]
        def sig(info):return (info['ptr'],info['offset'],tuple(info['shape']),tuple(info['stride']))
        def kin(x):return Counter(sig(v) for v in x['items'].values())
        def col(r,t):return {'n_ref':len(r['items']),'n_other':len(t['items']),'identical_storage_layout':sum((kin(r)&kin(t)).values()),'same_generated_module_file':r['module']==t['module'],'ast_hash_ref':ast_digest(r),'ast_hash_other':ast_digest(t)}
        out.append(dict(run=d.name,A_Aprime=col(a,ap),A_all=col(a,b)))
    write_json('storage-summary.json',out)
    write_json('compiled-module-ast.json',manifest)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--runs',type=Path,default=RUNS);parser.add_argument('--out',type=Path,default=OUT)
    args=parser.parse_args();RUNS=args.runs;OUT=args.out;OUT.mkdir(parents=True,exist_ok=True)
    timings(RUNS.glob('qk-final-*'))
    timings(RUNS.glob('native-final-*'),'native-')
    numerical();numerical('native','native-');profile();storage()
