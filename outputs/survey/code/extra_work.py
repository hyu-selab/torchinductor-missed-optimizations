"""Additional exploratory workload, kept separate from the main trial accounting."""
from stats import *
def quantify():
    x=root/'extra';tab=[]
    for f in sorted(x.glob('*/result.json')):
        name=f.parent.name;r=read(f)
        if name.startswith('photos-'):
            a=r['compiles'];count=len(r['checks']);elapsed=sum(y['s'] for y in a.values())
        elif name.startswith('local-'):
            a=r['compile'];count=1;elapsed=sum(a.values())
        elif name.startswith('dropout'):
            a={k:v for k,v in r['arms'].items() if k.endswith('c')};count=len(r['comparison']);elapsed=sum(v['elapsed_s'] for v in a.values())
        else:
            a=r['arms'];count=len(r['comparison']);elapsed=sum(y['seconds'] for y in a.values())
        blocks=2*len(r.get('times',[]))
        tab.append(dict(run=name,first=len(a),comparisons=count,recorded_s=elapsed,timed_blocks=blocks,timed_calls=32*blocks))
    for f in sorted(x.glob('*/*/env.jsonl')):
        d=f.parent;a=lines(d/'compile.jsonl')+lines(d/'site.jsonl');blocks=lines(d/'times.jsonl')
        tab.append(dict(run=str(d.relative_to(x)),first=len(a),comparisons=len(lines(d/'verify.jsonl')),recorded_s=sum(y['seconds'] for y in a),timed_blocks=len(blocks),timed_calls=sum(y['n'] for y in blocks)))
    write('extra_work',tab)
    return {k:sum(r[k] for r in tab) for k in tab[0] if k!='run'}
if __name__=='__main__':print(quantify())
