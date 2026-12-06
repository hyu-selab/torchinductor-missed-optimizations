from stats import *
from aggregate import select,panel
def workload():
    mon=lines(root/'env/monitor.jsonl')
    timed={};trials=[];comp=[];site=[];verify=[];blocks=[];timings=[]
    for f in sorted((root/'timing').glob('*/*/env.jsonl')):
        d=f.parent;env=lines(f)[0];key=d.parent.name
        timed[str(env['pid'])]=env
        logs=[lines(d/(k+'.jsonl')) for k in ['compile','site','verify','times']]
        for lst,new in zip([comp,site,verify,blocks],logs):lst.extend(new)
        trials.append(dict(case=key,rep=env['rep'],gpu=env['gpu'],pid=env['pid'],started=env['time'],compile=len(logs[0]),site=len(logs[1]),verify=len(logs[2]),blocks=len(logs[3]),calls=sum(b['n'] for b in logs[3]),done=(d/'done').exists()))
    for name in ['request','ordinary','replay','local']:
        v=[r for r in blocks if r['mode']==name]
        timings.append(dict(mode=name,blocks=len(v),calls=sum(r['n'] for r in v),host_seconds=sum(r['wall_us']*r['n'] for r in v)/1e6))
    monitor=[]
    for pid,env in timed.items():
        samples=[];overlap=[]
        for row in mon:
            ids=[a.split(', ')[1] for a in row['apps'] if a.split(', ')[0]==row['gpu'][int(env['gpu'])].split(', ')[1]]
            if pid in ids:
                samples.append(row['gpu'][int(env['gpu'])].split(', '))
                overlap+=list(set(ids)-{pid})
        if samples:
            sm=[int(x[2]) for x in samples];mem=[int(x[5]) for x in samples]
            monitor.append(dict(case=env['model']+'-'+env['kind'],rep=env['rep'],gpu=env['gpu'],pid=pid,samples=len(sm),min_clock=min(sm),max_clock=max(sm),peak_sampled_MiB=max(mem),other_pid=','.join(sorted(set(overlap)))))
    base=[select(k)[1] for k in panel]
    variant=[read(f) for f in (root/'variants').glob('*/result.json')]
    trace=[a for v in variant for a in v['compiles']]
    check=[a for v in variant for a in v['checks']]
    train=[select(k,True)[1] for k in ['hf04','hf11','tv00','tv01']]
    results=dict(baselines=len(base),baseline_first_seconds=sum(v['first_s'] for v in base),baseline_comparisons=len(base),variant_first=len(trace),variant_first_trace_seconds=sum(a['elapsed'] for a in trace),variant_graphs=len(list((root/'variants').rglob('fx_graph_transformed.py'))),variant_checks=len(check),variant_outputs=sum(len(v['outputs']) for v in check),variant_elements=sum(r['n'] for v in check for r in v['outputs']),training_steps=sum(len(r['arms']) for r in train),training_fx=sum(len(a['fx']) for v in train for a in v['arms'].values()),training_compare=sum(len(v['comparisons']) for v in train),processes=len(trials),timed_first=len(comp),site_first=len(site),timed_first_seconds=sum(r['seconds'] for r in comp+site),verified=len(verify),blocks=len(blocks),calls=sum(b['n'] for b in blocks),block_seconds=sum(t['host_seconds'] for t in timings),monitor_samples=len(mon),observed_pids=len(monitor),overlap=sum(bool(v['other_pid']) for v in monitor),earliest_raw=min(v['start'] for v in base),first_timing=min(t['started'] for t in trials),latest_observed_timing=max(r['time'] for r in mon if set(timed)&set(r['owners'])))
    results['scope_first']=len(base)+len(trace)+len(comp)+len(site)
    results['scope_comparisons']=len(base)+len(check)+len(verify)
    write('trials',trials);write('monitor',monitor);write('blocks',timings)
    (out/'workload.json').write_text(json.dumps(results,indent=1))
    return results
if __name__=='__main__':print(workload())
