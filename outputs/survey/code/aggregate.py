from stats import *
from panel import panel
from detect import scan
import textwrap,difflib,re
from itertools import chain
def select(k,train=False):
    for folder in (('train-retry','train') if train else ('retry','raw')):
        p=root/folder/k/('result.json' if train else 'status.json')
        if p.exists() and read(p)['state']=='complete':return p,read(p)
    raise ValueError('No completed record '+k)
def rel(f):return str(f.relative_to(root))
desc={'Q':'Two addmm nodes do not match the two-mm freezing rule','P':'An external convolution hides the product and reduction','V':'A view or reshape separates mm from add'}
full={'Q':'Q · Concatenate frozen weights','P':'P · Inline multiplication into a reduction','V':'V · Recombine mm and add into addmm'}
def method(key):
    if key in ('hf02-V','hf10-V'):return 'Flatten the leading axes of both residual terms and restore the shape after addition'
    if key=='hf00-V':return 'Add bias immediately after the output projection and restore the shape'
    return {'Q':'Express both linear layers with 2D mm and separate bias','P':'Sum channel products at one spatial position and add bias','V':'Add bias directly after the 2D mm and restore the shape'}[key[-1]]
def ircount(f):
    data=f.read_text()
    return len(re.findall(r"= ops\.mul\([^)]*\)\s+reduction = ops\.reduction\(torch.float32, torch.float32, 'sum', mul\)",data))
def aggregate():
    measures,through,first=stats()
    time={(r['case'],r['mode']):r for r in measures}
    cases=[];models=[];ops=[];sources=[];evidence=[];baseline=[];training=[];instances=[];correct=[];funnel=[]
    (out/'diff').mkdir(exist_ok=True)
    for k,p in panel.items():
        f,r=select(k);hit=r['counts']
        assert r['executed'] and scan(f.parent/r['graph_file'])==r['scan']
        baseline.append(dict(**p,input=str(r['input']),parameters=r['params'],graphs=r['graphs'],first_s=r['first_s'],kernels=r['kernels'],baseline_outside=sum(q['outside'] for q in r['baseline']),baseline_nonfinite=sum(q['nonfinite'] for q in r['baseline']),eager_P=len(r['sites']['P']),eager_Q=len(r['sites']['Q']),raw_Q=r['scan']['counts']['Q'],**hit,occurrences=sum(hit.values()),cases=sum(v>0 for v in hit.values()),file=rel(f)))
        for h in r['scan']['hits']:
            instances.append(dict(model=k,kind=h['kind'],eligible=bool(hit[h['kind']]),nodes=','.join(h['nodes']),details=json.dumps(h['detail']),graph=rel(f.parent/r['graph_file'])))
        base=dict(ID=k,model=p['name'],library={'tv':'torchvision','hf':'Hugging Face','timm':'timm'}[p['lib']],architecture=p['kind'],mode='inference',compilation='success',execution='success',input=str(r['input']),baseline_outside=baseline[-1]['baseline_outside'],first_baseline_s=r['first_s'])
        if not sum(hit.values()):
            models.append(dict(**base,pattern='No signature detected',stage='N/A',occurrences=0,evidence=rel(f),reason='Baseline exceeds eager tolerance' if baseline[-1]['baseline_outside'] else ''));continue
        for typ,n in hit.items():
            if not n:continue
            key=k+'-'+typ;vfile=root/'variants'/key/'result.json';v=read(vfile);assert v['state'] in ['complete','unmapped']
            reasons={'tv17-V':'No safe direct rewrite identified for a residual with multiple consumers','hf01-V':'Both compiled variants exceed tolerance relative to original eager','timm07-V':'Shape changed but the addmm rule did not fire'}
            stage=1 if not v['names'] else 2 if not v['l3'] else 3 if not v['correct'] else 4
            t=time.get((key,'request'),{})
            if t.get('result')=='reduction':stage=5
            cases.append(dict(case=key,id=k,kind=typ,extension=k in ['hf02','hf10'],instances=n,modules=len(v['names']),events=v.get('net_events',0),correct=v.get('correct'),stage=stage,primary=t.get('result','unmeasured'),family=t.get('family_result','unmeasured')))
            row=dict(**base,pattern=full[typ],obstruction=desc[typ],stage='L'+str(stage),occurrences=n,targets=' | '.join(v['names']),rewrite=method(key) if v['names'] else '',validation=('pass' if v['correct'] else 'fail') if v['names'] else 'untested',additional_optimization='observed' if stage>=3 else 'not applied' if stage==2 else 'not attempted',net_events=v.get('net_events'),reason=reasons.get(key,''),evidence=rel(f)+' | '+rel(vfile)+(' | timing/'+key if t else ''),request_verdict=t.get('result','unmeasured'),simultaneous_verdict=t.get('family_result',''),scope='Exploratory residual rewrite' if k in ('hf02','hf10') else 'original')
            for mode,name in [('request','request_'),('ordinary','ordinary_'),('replay','replay_'),('local','local_')]:
                if (key,mode) not in time:continue
                z=time[key,mode]
                for i,j in [('A_mean','original_us'),('B_mean','modified_us'),('reduction_pct','reduction_pct'),('reduction_lo','lower'),('reduction_hi','upper')]:row[name+j]=z[i]
                row[name+'change_pct']=-z['reduction_pct']
            if t and stage<5:row['reason']='Request time increased' if t['result']=='increase' else 'Request reduction criteria not met'
            models.append(row)
            if not v['names']:continue
            diff=''
            for cl,src in v['source'].items():
                a,b=[textwrap.dedent(src[i]).rstrip()+'\n' for i in ('original','patch')]
                path=src['original_file'].split('site-packages/')[-1].split('/deps/')[-1]
                diff+=''.join(difflib.unified_diff(a.splitlines(True),b.splitlines(True),fromfile=path+'#'+cl+'.forward:'+str(src['line']),tofile=key+'/'+cl+'.py'))
                sources.append(dict(case=key,cls=cl,path=path,line=src['line'],method=method(key),diff='summary/diff/'+key+'.diff'))
            (out/'diff'/(key+'.diff')).write_text(diff)
            for check in v['checks']:
                for j,res in enumerate(check['outputs']):correct.append(dict(case=key,pair=check['pair'],seed=check['seed'],output=j,**res))
            a,b=v['compiles']
            for op in sorted(set(a['ops'])|set(b['ops'])):
                x=a['ops'].get(op,0);y=b['ops'].get(op,0)
                if x!=y:ops.append(dict(case=key,op=op,A=x,B=y,diff=y-x))
            for arm in v['compiles']:
                fs=sorted((vfile.parent/arm['label']).rglob('fx_graph_transformed.py'))
                fx=fs[0];assert scan(fx)['op_counts']==arm['ops']
                code=(fx.parent/'output_code.py').read_text()
                evidence.append(dict(case=key,arm=arm['label'],trigger=len(arm['events']),signature=arm['counts'][typ],generated=arm['generated'],extern_conv=code.count('extern_kernels.convolution('),extern_mm=code.count('extern_kernels.mm('),extern_addmm=code.count('extern_kernels.addmm('),inline_sum=ircount(fx.parent/'ir_pre_fusion.txt'),first_and_trace_s=arm['elapsed'],graph=rel(fx)))
    for k in ['tv00','tv01','hf04','hf11']:
        f,r=select(k,True);p=panel[k]
        for a,z in r['arms'].items():
            for fxfile,val in z['fx'].items():
                path=f.parent/a/fxfile
                training.append(dict(id=k,arm=a,direction='backward' if 'backward' in fxfile else 'forward',**val['counts'],inline_sum=ircount(path.parent/'ir_pre_fusion.txt'),step_s=z['elapsed_s'],loss=z['loss'],grads=z['n_grad'],finite=z['grad_finite'],log=rel(path)))
        test=r['comparisons']['Ae-Ac']
        ac = [x for x in training if x['id'] == k and x['arm'] == 'Ac']
        p_count = sum(x['P'] for x in ac if x['direction'] == 'forward')
        v_count = sum(x['V'] for x in ac if x['direction'] == 'backward')
        bc = [x for x in training if x['id'] == k and x['arm'] == 'Bc' and x['direction'] == 'forward']
        applied = p_count > 0 and bool(bc) and not sum(x['P'] for x in bc) and sum(x['inline_sum'] for x in bc) >= p_count
        failed = any(q['outside'] for pair in r['comparisons'].values() for q in pair.values())
        validation = 'Baseline only'
        if len(r['comparisons']) == 4:
            validation = 'Failed the four-way validation gate' if failed else 'Passed the four-way validation gate'
        models.append(dict(ID=k,model=p['name'],library='torchvision' if k.startswith('tv') else 'Hugging Face',
            architecture=p['kind'],mode='One training step',compilation='success',execution='success',
            input=str(r['input_shape']),baseline_outside=test['output']['outside'],
            pattern='P forward' if p_count else 'V backward' if v_count else 'No signature detected',
            stage='L3' if applied else 'L0' if v_count else 'N/A',occurrences=p_count+v_count,evidence=rel(f),
            targets=' | '.join(r['locations']),rewrite=method(k+'-P') if p_count else '',
            additional_optimization='observed' if applied else 'not attempted',validation=validation,
            reason='Baseline gradient violations '+str(test['grads']['outside']) if test['grads']['outside'] else '',
            obstruction=desc['P'] if p_count else 'Backward obstruction undetermined' if v_count else ''))
    for cohort in ['all','planned_rewrites','P','Q','V']:
        for level in range(6):
            selected=[v for v in cases if v['stage']>=level and (cohort=='all' or (cohort=='planned_rewrites' and (level<2 or not v['extension'])) or cohort==v['kind'])]
            funnel.append(dict(cohort=cohort,level=level,models=len(set(x['id'] for x in selected)),cases=len(selected),initial_occurrences=sum(x['instances'] for x in selected),net_events_in_cases=sum(x['events'] for x in selected)))
    for name,data in [('models',models),('cases',cases),('baseline',baseline),('fx_changes',ops),('source',sources),('codegen',evidence),('occurrences',instances),('correctness',correct),('training',training),('funnel',funnel)]:write(name,data)
    return locals()
if __name__=='__main__':
    z=aggregate()
    print(z['funnel'][:6])
