"""Read Inductor's actual post-grad debug graph. Do not execute its Python source."""
import ast
import collections
import json
from pathlib import Path
import re

def scan(file):
    lines=file.read_text().splitlines()
    nodes={}
    source=''
    # Generated names are unique. Ignore temporary deletion assignments.
    for line in lines:
        s=line.strip()
        if s.startswith('# File:'):
            source=s.split('site-packages/')[-1].split('/deps/')[-1].split('/outputs/')[-1]
        if not re.match(r'^\w+(?:: "[^"]*")? = torch\.ops\.',s):continue
        node=ast.parse(s.split(';',1)[0]).body[0]
        call=node.value
        if not isinstance(call,ast.Call):continue
        var=node.target.id if isinstance(node,ast.AnnAssign) else node.targets[0].id
        op=ast.unparse(call.func).removeprefix('torch.ops.aten.')
        args=[ast.unparse(x) for x in call.args]
        shape=re.search(r'"f32\[([\d, ]+)\]"',s)
        shape=list(map(int,shape[1].split(','))) if shape else []
        nodes[var]=dict(op=op,args=args,shape=shape,source=source)
    hits=[]
    def op(x):
        return nodes.get(x,{}).get('op')
    def hit(kind,names):
        hits.append(dict(kind=kind,nodes=names,detail=[nodes[n] for n in names]))
    pairs=collections.defaultdict(list)
    for name,v in nodes.items():
        a=v['args'];sh=v['shape']
        if v['op']=='addmm.default' and len(a)>=3 and len(sh)==2:
            pairs[a[1]].append(name)
        if v['op']=='add.Tensor':
            for arg in a[:2]:
                if op(arg) not in ['reshape.default','view.default']:continue
                mm=nodes[arg]['args'][0]
                if op(mm)=='mm.default' and len(nodes[arg]['shape'])>=3:
                    hit('V',[mm,arg,name])
        if v['op']=='convolution.default' and len(sh)==4 and sh[-2:]==[1,1] and len(a)>=9:
            ish=nodes.get(a[0],{}).get('shape',[])
            if len(ish)==4 and ish[-2:]==[1,1] and a[3:6]==['[1, 1]','[0, 0]','[1, 1]'] and a[6]=='False' and a[8]=='1':
                hit('P',[name])
    for n in pairs.values():
        if len(n)==2 and len({nodes[x]['args'][2] for x in n})==2:hit('Q',n)
    return dict(counts={k:sum(h['kind']==k for h in hits) for k in 'QPV'},hits=hits,
                op_counts=dict(collections.Counter(n['op'] for n in nodes.values())))
def graph(path):
    files=list(path.rglob('fx_graph_transformed.py'))
    if len(files)!=1:raise ValueError((str(path),len(files)))
    return files[0]
if __name__=='__main__':
    root=Path('outputs')
    tests=[('mobile','Q','followup/mobile/runs/qk-trace','A','all'),
           ('vision','P','followup/vision/data/se-causal-trace/trace','A','B'),
           ('falcon','V','falcon/raw/qkv-trace-0-32','A-on','B-on')]
    checked={}
    reference=json.loads((root/'survey/env/calibration.json').read_text())
    for model,k,path,a,b in tests:
        result={}
        for arm in [a,b]:
            f=graph(root/path/arm)
            result[arm]={'file':str(f),**scan(f)}
        checked[model]=result
        print(model,[v['counts'] for v in result.values()])
        assert result == reference[model], model
    print('Calibration data matched.')
