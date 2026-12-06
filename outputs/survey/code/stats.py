"""Run with standard Python, from workspace root. No fitting or trial selection."""
from pathlib import Path
import math,json,csv,statistics as s,collections as c,sys
root=Path('outputs/survey');out=root/'summary';out.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text())
def lines(p):return [json.loads(v) for v in p.read_text().splitlines()] if p.exists() else []
def write(name,rows):
    if not rows:return
    with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
def critical(m=1):
    a,b=0.,100.
    for _ in range(100):
        t=(a+b)/2;u=t/math.sqrt(4+t*t)
        if .5+.75*(u-u**3/3)<1-.025/m:a=t
        else:b=t
    return b
def ci(v,m=1):
    assert len(v)==5
    mu=s.mean(v);d=s.stdev(v)/math.sqrt(len(v))*critical(m)
    return mu,mu-d,mu+d
def ratio(v,w,m=1):return [100*(1-math.exp(-x)) for x in ci([math.log(x/y) for x,y in zip(v,w)],m)]
def summ(v,prefix):
    mu,lo,hi=ci(v)
    return {prefix+'_'+k:x for k,x in zip(['mean','median','var','lo','hi'],[mu,s.median(v),s.variance(v),lo,hi])}
def evaluate(a,p,n):
    if a[1]>0 and (not p or p[1]>0) and a[0]>max(abs(n[0]),1):return 'reduction'
    if a[2]<0 and (not p or p[2]<0) and a[0]<-max(abs(n[0]),1):return 'increase'
    return 'inconclusive'
def stats():
    complete=[];rows=[];proc=[];compiles=[];through=[];other=[]
    targets=sorted(f.parent.name for f in (root/'variants').glob('*/result.json') if read(f).get('correct') and read(f).get('l3'))
    for key in targets:
        folder=root/'timing'/key
        ds=[folder/str(i) for i in range(1,6)]
        if not all((d/'whole.done').exists() for d in ds):continue
        complete.append(key)
        vals=c.defaultdict(list);rate=c.defaultdict(list);tot=c.defaultdict(float);ns=c.Counter();cost=c.defaultdict(list)
        for d in ds:
            env=lines(d/'env.jsonl')[0];records=lines(d/'times.jsonl')
            assert all(r['graphs']==1 for r in lines(d/'compile.jsonl'))
            assert all(v['outside']==v['nonfinite']==0 for r in lines(d/'verify.jsonl') for v in r['values'])
            for r in lines(d/'compile.jsonl'):cost[r['label']].append(r['seconds'])
            for r in lines(d/'site.jsonl'):cost['local_'+r['arm']].append(r['seconds'])
            by=c.defaultdict(list)
            for r in records:
                mode,arm=r['mode'],r['arm']
                if r['event_us'] is not None:by[mode,arm].append(r['event_us'])
                by['request' if mode=='request' else mode+'_wall',arm].append(r['wall_us'])
                if mode=='request':tot[arm]+=r['wall_us']*r['n'];ns[arm]+=r['n']
            for (mode,arm),v in by.items():
                assert len(v)==(6 if mode.startswith('local') else 3*(len(env['order'])+1))
                vals[mode,arm].append(s.median(v))
                if mode=='request':rate[arm].append(1e6/s.mean(v))
                proc.append(dict(case=key,rep=d.name,gpu=env['gpu'],mode=mode,arm=arm,blocks=len(v),median_us=s.median(v),mean_us=s.mean(v),sample_var=s.variance(v)))
        for arm,v in cost.items():
            if len(v)==5:compiles.append(dict(case=key,arm=arm,**summ(v,'first_s')))
        through.append(dict(case=key,n_per_arm=ns['A'],A_rps=1e6*ns['A']/tot['A'],B_rps=1e6*ns['B']/tot['B'],gain_pct=100*(tot['A']/tot['B']-1),**summ(rate['A'],'A'),**summ(rate['B'],'B'),**summ([100*(a/b-1) for a,b in zip(rate['B'],rate['A'])],'paired_gain_pct')))
        for mode in sorted(set(m for m,a in vals)):
            A,B,P,AA,Ao,Bo=(vals[mode,l] for l in ['A','B','P','AA','Aoff','Boff'])
            if len(A)!=5 or len(B)!=5:continue
            row=dict(case=key,mode=mode,gpu=env['gpu'],**summ(A,'A'),**summ(B,'B'))
            for l,v in [('P',P),('AA',AA),('Aoff',Ao),('Boff',Bo)]:
                if v:row.update(summ(v,l))
            for mult,tag in [(1,''),(len(targets)*2,'family_')]:
                a=ratio(A,B,mult);p=ratio(P,B,mult) if P else [];n=ratio(A,AA,mult)
                for k,v in [('reduction',a),('placebo',p),('noise',n)]:
                    row.update({tag+k+'_'+field:x for field,x in zip(['pct','lo','hi'],v)})
                row[tag+'result']=evaluate(a,p,n)
            if Ao:
                row.update(summ([a-b-x+y for a,b,x,y in zip(A,B,Ao,Bo)],'did_us'))
                row.update(summ([a-b for a,b in zip(A,B)],'delta_us'))
                row.update(summ([a-b for a,b in zip(Ao,Bo)],'off_delta_us'))
            rows.append(row)
    for name,items in [('times',rows),('process',proc),('throughput',through),('initial',compiles)]:write(name,items)
    if __name__=='__main__':
        print('completed',len(complete),'/',len(targets),'missing',set(targets)-set(complete))
        for r in rows:
            if r['mode']=='request':print(r['case'],*(round(r[k],2) for k in ['reduction_pct','reduction_lo','reduction_hi','placebo_pct','noise_pct']),r['result'],r['family_result'])
    return rows,through,compiles
if __name__=='__main__':stats()
