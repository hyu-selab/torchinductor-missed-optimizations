"""Extract a compact, verifiable digest alongside the complete FX/IR/CUPTI records."""
from collections import Counter
from analyze import inspect_window_ir
import hashlib
import json
from pathlib import Path
import os
import re

ROOT=Path(os.environ.get("ATTENTION_RESULT_DIR",Path(__file__).resolve().parent)).resolve()
rows=[]
for cohort in ['target-trace','consumer-trace']:
    groups=ROOT/'raw'/cohort
    if not (groups/'done').is_file():continue
    for checkpoint in sorted(groups.iterdir()):
        if not checkpoint.is_dir():continue
        profiles=json.loads((checkpoint/'kernels.json').read_text())
        code_path=next(checkpoint.glob('**/output_code.py'))
        code=code_path.read_text().splitlines()
        wrapper=[s.strip() for s in code if 'extern_kernels.' in s or '.run(' in s]
        occurrences=[]
        for i,line in enumerate(code,1):
            if 'extern_kernels.bmm(' in line and '(1024, 64, 9)' in line:
                occurrences.append(dict(position=i,source=line.strip(),name='dynamic bmm'))
            if '.run(' in line and 'im2col' in line:
                occurrences.append(dict(position=i,source=line.strip(),name='window packing in generated call'))
        ir_path=next(checkpoint.glob('**/ir_pre_fusion.txt'))
        ir=ir_path.read_text()
        packed,sums=inspect_window_ir(ir_path)
        reductions=re.findall(r"^(op\d+)\.sizes = \(\[1024, 64\], \[9\]\)",ir,re.M)
        if checkpoint.name[:3]=='mul':
            assert len(reductions)==12
        dynamic=[e for e in profiles['events'] if 'im2col' in e['name'] or 'internal::gemvx::kernel' in e['name']]
        counts=Counter(e['name'] for e in dynamic)
        normalizations={
            'as_generated':hashlib.sha256('\n'.join(wrapper).encode()).hexdigest(),
            'kernel_invocations':len(wrapper),
            'argument_call_sha256':hashlib.sha256('\n'.join(s.split('  #')[0] for s in wrapper).encode()).hexdigest()}
        record=dict(cohort=cohort,arm=checkpoint.name,code=str(code_path.relative_to(ROOT)),
            ir=str(ir_path.relative_to(ROOT)),packed_buffers=packed,explicit_sum_irs=reductions,
            all_bmm_calls=sum('extern_kernels.bmm(' in l for l in wrapper),
            weighted_sum_to_packed_window_dependencies=sums,physical_packed_bytes=sum(4*128*128*9*4 for _ in packed),count_CUPTI=profiles['kernel_count'],
            dynamic_kernel_families=counts,wrapper_signature=normalizations,
            first_source_call_per_family=list({x['name']:x for x in reversed(occurrences)}.values()))
        if (checkpoint/'consumer-lowering.jsonl').is_file():
            hooks=[json.loads(l) for l in (checkpoint/'consumer-lowering.jsonl').read_text().splitlines()]
            record['consumer_before_after']=dict(Counter(f"{h['target']}: {h['before']} -> {h['after']}" for h in hooks))
        rows.append(record)
(ROOT/'compiler-evidence.json').write_text(json.dumps(rows,indent=2))
