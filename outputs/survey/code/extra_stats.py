from stats import *
def extra():
    rootx=root/'extra';rows=[];local=[];photos=[];measure=[]
    for p in sorted(rootx.glob('*/result.json')):
        r=read(p);kind=p.parent.name
        if kind.startswith('photos-'):
            for pair,obs in r['checks'].items():
                photos.append(dict(model=r['model'],pair=pair,input=str(r['shape']),B_events=len(r['compiles']['B']['events']),argmax_changes=obs['decisions'],**obs['values'][0]))
        elif kind.startswith('local-'):
            local.append(dict(rep=kind[-1],name=r['name'],A=s.median(v['A'] for v in r['times']),B=s.median(v['B'] for v in r['times']),hits=len(r['events']['B']),outside=r['check'][0]['outside']))
        elif kind.startswith('dropout'):
            for pair,data in r['comparison'].items():
                rows.append(dict(test=kind,pair=pair,**{k:v['outside'] for k,v in data.items()}))
        else:
            for pair,data in r['comparison'].items():
                a,b=r['arms'].values()
                rows.append(dict(test=kind,pair=pair,input=str(r['input']),outside=sum(v['outside'] for v in data),nonfinite=sum(v['nonfinite'] for v in data),max_abs=max(v['max_abs'] for v in data),mm_A=a['mm'],mm_B=b['mm'],addmm_A=a['addmm'],addmm_B=b['addmm'],B_events=len(b['events']),B_forced=sum(ev.get('after')=='ComputedBuffer' for ev in b['events'])))
    write('photos',photos)
    if len(local)==5:
        v=ratio([x['A'] for x in local],[x['B'] for x in local]);measure.append(dict(test='proj_w',mode='local',reduction=v[0],lo=v[1],hi=v[2]))
    for control in ['t5','b1']:
        per=[]
        for i in range(1,6):
            d=rootx/control/str(i)
            if not (d/'done').exists():continue
            assert all(v['outside']==v['nonfinite']==0 for r in lines(d/'verify.jsonl') for v in r['values'])
            for mode in ['request','ordinary','replay']:
                values={arm:s.median(b['wall_us' if mode=='request' else 'event_us'] for b in lines(d/'times.jsonl') if b['mode']==mode and b['arm']==arm) for arm in ['A','B','P','AA','Aoff','Boff']}
                per.append(dict(rep=i,mode=mode,**values))
        write('extra_'+control,per)
        if len(per)==15:
            for mode in ['request','ordinary','replay']:
                sel=[r for r in per if r['mode']==mode]
                get=lambda k:[r[k] for r in sel]
                v=ratio(get('A'),get('B'));place=ratio(get('P'),get('B'));noise=ratio(get('A'),get('AA'))
                did=[r['A']-r['B']-r['Aoff']+r['Boff'] for r in sel]
                measure.append(dict(test=control,mode=mode,reduction=v[0],lo=v[1],hi=v[2],A_us=s.mean(get('A')),B_us=s.mean(get('B')),placebo=place[0],placebo_lo=place[1],placebo_hi=place[2],noise=noise[0],result=evaluate(v,place,noise),**summ(did,'did_us'),**summ([x['A']-x['B'] for x in sel],'delta_us'),**summ([x['Aoff']-x['Boff'] for x in sel],'off_delta_us')))
    for name,data in [('extra_checks',rows),('extra_local',local),('extra_effects',measure)]:write(name,data)
    return rows,local,measure
if __name__=='__main__':print(extra()[-1])
