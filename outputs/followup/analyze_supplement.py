"""Recalculate secondary case summaries with the Python standard library."""
import csv
import json
import math
from collections import Counter
from pathlib import Path
import statistics as st

BASE = Path(__file__).resolve().parent


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def columns(rows, name, value):
    groups = {}
    for row in rows:
        groups.setdefault(row[name], []).append(row[value])
    return {key: st.median(values) for key, values in groups.items()}


def describe_screen(case):
    folder = BASE / case
    tim = read_rows(folder / 'raw/time/data.jsonl')
    check = read_rows(folder / 'raw/check/data.jsonl')
    traces = read_rows(folder / 'raw/trace/data.jsonl')
    result = {}
    for mode in ['ordinary','replay']:
        rows = [r for r in tim if r.get('mode') == mode and r['event'] == 'time']
        result[mode] = {met: columns(rows, 'arm', met) for met in ['event_us','wall_us']}
    result['profile'] = {r['arm']: {'count':r['count'],'sum_us':r['us']} for r in traces if r['event']=='kernels'}
    result['accuracy'] = {}
    for arm in ['B1', 'B8' if case == 'fire' else 'B6']:
        result['accuracy'][arm] = {}
        for k in ['Ae-Be','Ae-Ac','Ae-Bc','Ac-Bc']:
            checks = [r for r in check if r['event']=='accuracy' and r['arm']==arm and r['pair']==k]
            assert len(checks)==6
            result['accuracy'][arm][k] = {'pass':sum(r['close'] for r in checks),'n_inputs':len(checks),
                'n_total_logits':sum(r['n'] for r in checks),'n_different_bits_values':sum(r['bit_different'] for r in checks),
                'abs_max':max(r['abs_max'] for r in checks),'nonfinite_mismatches':sum(r['nonfinite_mismatch'] for r in checks)}
    result['ir'] = {}
    for arm in result['profile']:
        if case=='fire':
            dec=json.loads((folder / f'raw/trace/{arm}/cat-decisions.json').read_text())
            values=Counter((d['result'],d['fields'].get('horizontal_fuse_cat'),d['fields'].get('fuse_pointwise_use'),d['fields'].get('pointwise_uses')) for d in dec)
            result['ir'][arm]=[{'result':x[0], 'horizontal_fuse_cat':x[1], 'fuse_pointwise_use':x[2], 'pointwise_uses':x[3], 'count':n} for x,n in values.items()]
        else:
            dec=json.loads((folder / f'raw/trace/{arm}/realize-decisions.json').read_text())
            count=Counter((d['op'],d['method'],d['ret']) for d in dec if d['op'] in ['aten.cat.default','aten.stack.default'])
            result['ir'][arm]=[{'op':x[0],'method':x[1],'return':x[2],'count':n} for x,n in count.items()]
    save(folder / 'screen-summary.json',result)


def t_interval(sample):
    critical = {5:2.7764451,6:2.5705818,7:2.4469119}[len(sample)]
    mu = st.mean(sample)
    width = critical * st.stdev(sample) / math.sqrt(len(sample))
    return [mu,mu-width,mu+width]


def describe_transfer():
    folder = BASE / 'vision_batch4'
    folders = sorted((folder/'raw').glob('rep-*/time.jsonl'))
    if len(folders)!=7:
        return
    result={}
    for mode in ['ordinary','replay']:
        result[mode]={}
        for metric in ['event_us','wall_us']:
            data=[]
            for f in folders:
                rows=[r for r in read_rows(f) if r['mode']==mode]
                if len(rows)!=21*7: return
                data.append(columns(rows,'arm',metric))
            arms={k:t_interval([x[k] for x in data]) for k in data[0]}
            pct={}
            for a,b in [('A','B'),('A','S'),('A','AA'),('A','P'),('P','B'),('A-off','B-off')]:
                mid,lo,hi = t_interval([math.log(d[a]/d[b]) for d in data])
                pct[a+'/'+b]=[100*(-math.expm1(-x)) for x in [mid,lo,hi]]
            interaction=t_interval([(d['A']-d['B'])-(d['A-off']-d['B-off']) for d in data])
            result[mode][metric]=dict(arms_us=arms,percent_saved=pct,interaction_us=interaction,process_medians=data)
    checks=[j for f in folders for j in read_rows(f.parent/'accuracy.jsonl') if j['label']=='B']
    result['validation']={'rows':len(checks),'passed':sum(j['pass_tol'] for j in checks),'max_abs':max(j['max_abs_finite'] for j in checks if j['max_abs_finite'] is not None),
        'Ac_Bc_bit_mismatches':sum(j['bits'] for j in checks if (j['ref'],j['candidate'])==('Ac','Bc'))}
    save(folder/'summary.json',result)


if __name__=='__main__':
    for case in ['fire','rope']: describe_screen(case)
    describe_transfer()
