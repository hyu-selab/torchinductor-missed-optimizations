"""Check the complete experimental design against the archived process logs."""
import json
from collections import Counter
from pathlib import Path

P=Path(__file__).resolve().parent
D=P/'runs'
load=lambda path:json.loads(path.read_text())
rows=lambda path:[json.loads(line) for line in path.read_text().splitlines()]
final=sorted(D.glob('qk-final-*/done'))
assert len(final)==14
capture=Counter();timed=0;compiles=0;ids=set()
for marker in final:
    d=marker.parent
    records=rows(d/'time.jsonl')
    assert Counter((x['mode'],x['block'],x['arm']) for x in records)==Counter((m,b,a) for m in ['ordinary','replay'] for b in range(18) for a in ['A','A2','Aprime','one','all'])
    assert all(x[k]>0 for k in ['event_us','wall_us'] for x in records)
    timed+=len(records)*6
    cs=rows(d/'compile.jsonl');assert len(cs)==4 and all(x['graphs']==1 for x in cs);compiles+=4
    cs=rows(d/'capture-correctness.jsonl');assert len(cs)==16 and all(x['close'] for x in cs)
    for x in cs:
        kind='ordinary_same_arm' if x['reference'].endswith('_ordinary') else 'A_eager'
        capture[kind]+=1
        if kind=='ordinary_same_arm':assert x['bit_equal']
    e=load(d/'environment.json');assert e['storage']==1122;ids.add(str(e['inputs']))
assert len(ids)==1
exact,within=Counter(),Counter();n=0
for f in sorted(D.glob('qk-check-*/correctness.jsonl')):
    cs=rows(f); assert len(cs)==90 and all(x['close'] for x in cs)
    pairs={('A_eager','all_eager'),('A_eager','A_compiled'),('A_eager','all_compiled'),('A_compiled','all_compiled')}
    for x in cs:
        pair=x['ref'],x['other']
        if pair in pairs:
            assert x['nonfinite_a']==0 and x['nonfinite_b']==0
            exact['/'.join(pair)]+=x['bit_equal'];within['/'.join(pair)]+=x['close'];n+=1
assert n==160
profile=load(P/'profile-summary.json'); assert [v['applied'] for v in profile]==[0,24,0,0] and [v['matched_unique_pairs'] for v in profile]==[0,24,0,24]
assert {v['kernel_count'] for v in profile}=={907}
assert not load(D/'native-screen-on-0-64'/'promotion.json')['passed']
store=load(P/'storage-summary.json');assert len(store)==14
assert all(x['A_Aprime']['ast_hash_ref']==x['A_Aprime']['ast_hash_other'] for x in store)
assert all((x['A_all']['ast_hash_ref']==x['A_all']['ast_hash_other'])==('-off-' in x['run']) for x in store)
result=dict(completed_final_processes=len(final),unique_graph_compiles_final=compiles,timed_whole_model_calls=timed,block_samples=timed//6,graph_capture_comparisons=dict(capture),all_ordinary_vs_replay_bit_exact=True,primary_output_comparisons=n,primary_within_tolerance=dict(within),primary_bit_exact=dict(exact),frozen_control_ast_identical=len(store),same_input_ids_across_final=True)
(P/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
