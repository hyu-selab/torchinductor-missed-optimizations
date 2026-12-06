"""Inject specials into the active half of the split, selected after observing the passthrough checks."""
from pathlib import Path
import math
import torch
from run_case import compare, compile_fn, configure, dump, inputs, model_pair

out=Path(__file__).resolve().parent / "raw" / "activation" / "targeted_edges"
out.mkdir(parents=True,exist_ok=True)
configure(out,False)
with torch.inference_mode():
    a,b=model_pair("activation")
    f,g=compile_fn(a),compile_fn(b)
    rows=[]
    for small in (False,True):
        for label,val in [("NaN",math.nan),("+Inf",math.inf),("-Inf",-math.inf)]:
            x=inputs("activation",secondary=small)
            x[0,x.shape[1]//2,0,0]=val
            ae,be,ac,bc = a(x),b(x),f(x),g(x)
            for pair,ref,y in (("Ae-Be",ae,be),("Ae-Ac",ae,ac),("Ae-Bc",ae,bc),("Ac-Bc",ac,bc)):
                rows.append({"input":label,"index":[0,58,0,0],"input_shape":list(x.shape),"pair":pair,**compare(ref,y)})
    dump(out / "checks.json",rows)
