"""Validate the finished batch-four transport experiment."""
from collections import Counter
from pathlib import Path
import json

folder = Path(__file__).resolve().parent / 'vision_batch4'
def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

check = []
for rep in range(201,208):
    d=folder/'raw'/f'rep-{rep}'
    timed=read(d/'time.jsonl')
    clocks=Counter((r['mode'],r['arm'],r['position']) for r in timed)
    assert len(timed)==294 and len(clocks)==98 and set(clocks.values())=={3}
    env,=read(d/'environment.jsonl')
    assert env['run_id']==rep and env['batch']==4
    compile_rows=read(d/'compile.jsonl')
    assert len(compile_rows)==6 and all(q['unique_delta']==1 for q in compile_rows)
    acc=read(d/'accuracy.jsonl')
    assert len(acc)==312 and all(r['pass_tol'] for r in acc)
    assert len(set(r['input'] for r in acc))==13
    captures=read(d/'replay_accuracy.jsonl')
    assert len(captures)==6 and all(r['bits']==0 for r in captures)
    shared=read(d/'shared_tensors.jsonl')
    assert len(shared)==6 and all(r['total']==r['same_object']==r['same_address']==244 for r in shared)
    check.append({'rep':rep,'pid':env['pid'],'timing_blocks':len(timed),'four_way_rows':len(acc),
                  'distinct_inputs':13,'each_position_per_arm_per_mode':3,'new_fullgraphs':len(compile_rows),
                  'bitwise_capture_matches':len(captures),'shared_tensor_checks':shared})
assert len({r['pid'] for r in check})==7
(folder/'audit.json').write_text(json.dumps(check,indent=2)+'\n')
