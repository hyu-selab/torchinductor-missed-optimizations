"""Return a success exit status only when the prespecified secondary screen passes."""
import json
import statistics
import sys
from pathlib import Path

d=Path(sys.argv[1])
if not (d/'done').exists():
    raise SystemExit('Screen did not complete.')
rows=lambda n:[json.loads(s) for s in (d/n).read_text().splitlines()]
xs=rows('time.jsonl'); labels=['A','A2','Aprime','one','all']
med=lambda metric:{a:statistics.median(i[metric] for i in xs if i['arm']==a) for a in labels}
event=med('event_us');wall=med('wall_us')
score=(1-event['all']/event['A'])*100
controls=max(abs(1-event[k]/event['A'])*100 for k in ['A2','Aprime'])
graphs=rows('graph-launch.jsonl')
observed={v['arm'] for v in graphs if v['graph_launch']}=={'A','Aprime','one','all'}
numerical=rows('correctness.jsonl')
checks={(v['ref'],v['other'],v['idx']) for v in numerical}
required={(r,s,i) for r,s in [('A_eager','A_compiled'),('A_eager','all_eager'),('A_eager','all_compiled'),('A_compiled','all_compiled')] for i in (0,1)}
correct=required.issubset(checks) and all(v['close'] for v in numerical)
passed=observed and correct and score>controls and event['all']<event['Aprime']
result=dict(median_event_us=event,median_wall_us=wall,score_pct=score,control_max_pct=controls,all_four_graphs_observed=observed,all_screen_comparisons_pass=correct,passed=passed)
(d/'promotion.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
raise SystemExit(0 if passed else 1)
